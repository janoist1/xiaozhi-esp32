// TLS client session resumption for every esp_tls_conn_new_sync() caller.
//
// The 78/esp-ml307 transport (EspSsl, used by WebSocket, HTTP and OTA) opens
// each connection with a full TLS handshake. On the ESP32-S3 that costs about
// 3 s of software elliptic-curve math (ECDHE plus ECDSA chain verification).
// A resumed TLS 1.2 handshake skips the key exchange and the certificate
// chain, so it needs no public-key operation at all.
//
// The linker wraps esp_tls_conn_new_sync() (see main/CMakeLists.txt), so the
// managed component stays untouched. Sessions are cached per host:port as
// serialized blobs in PSRAM. A rejected or expired ticket falls back to a full
// handshake inside mbedTLS. A failed connect drops the entry.

#include <sdkconfig.h>

#if CONFIG_ESP_TLS_CLIENT_SESSION_TICKETS

#include <esp_heap_caps.h>
#include <esp_log.h>
#include <esp_timer.h>
#include <esp_tls.h>
#include <mbedtls/ssl.h>

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace {

constexpr const char* TAG = "TlsSession";
constexpr size_t kMaxEntries = 4;
constexpr size_t kMaxBlobSize = 4096;

struct Entry {
    std::string key;
    unsigned char* blob = nullptr;
    size_t len = 0;
    int64_t last_use_us = 0;
};

std::mutex g_mutex;
Entry g_entries[kMaxEntries];

void* PsramAlloc(size_t size) {
    void* p = heap_caps_calloc(1, size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    return p != nullptr ? p : calloc(1, size);
}

void ClearEntry(Entry& e) {
    free(e.blob);
    e.blob = nullptr;
    e.len = 0;
    e.key.clear();
    e.last_use_us = 0;
}

Entry* FindLocked(const std::string& key) {
    for (auto& e : g_entries) {
        if (e.blob != nullptr && e.key == key) {
            return &e;
        }
    }
    return nullptr;
}

// Returns a session to offer on this connect, or nullptr. The caller frees it.
esp_tls_client_session_t* LoadSession(const std::string& key) {
    unsigned char* copy = nullptr;
    size_t len = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        Entry* e = FindLocked(key);
        if (e == nullptr) {
            return nullptr;
        }
        copy = static_cast<unsigned char*>(PsramAlloc(e->len));
        if (copy == nullptr) {
            return nullptr;
        }
        memcpy(copy, e->blob, e->len);
        len = e->len;
        e->last_use_us = esp_timer_get_time();
    }

    auto* session = static_cast<esp_tls_client_session_t*>(PsramAlloc(sizeof(esp_tls_client_session_t)));
    if (session != nullptr) {
        mbedtls_ssl_session_init(&session->saved_session);
        int ret = mbedtls_ssl_session_load(&session->saved_session, copy, len);
        if (ret != 0) {
            ESP_LOGW(TAG, "Dropping unreadable session for %s: -0x%04x", key.c_str(), -ret);
            esp_tls_free_client_session(session);
            session = nullptr;
        }
    }
    free(copy);
    return session;
}

void StoreSession(const std::string& key, esp_tls_t* tls) {
    esp_tls_client_session_t* fresh = esp_tls_get_client_session(tls);
    if (fresh == nullptr) {
        return;
    }
    size_t len = 0;
    mbedtls_ssl_session_save(&fresh->saved_session, nullptr, 0, &len);
    unsigned char* blob = nullptr;
    if (len > 0 && len <= kMaxBlobSize) {
        blob = static_cast<unsigned char*>(PsramAlloc(len));
    }
    if (blob != nullptr && mbedtls_ssl_session_save(&fresh->saved_session, blob, len, &len) != 0) {
        free(blob);
        blob = nullptr;
    }
    esp_tls_free_client_session(fresh);
    if (blob == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    Entry* slot = FindLocked(key);
    if (slot == nullptr) {
        // Reuse a free slot, else evict the least recently used one.
        slot = &g_entries[0];
        for (auto& e : g_entries) {
            if (e.blob == nullptr) {
                slot = &e;
                break;
            }
            if (e.last_use_us < slot->last_use_us) {
                slot = &e;
            }
        }
    }
    ClearEntry(*slot);
    slot->key = key;
    slot->blob = blob;
    slot->len = len;
    slot->last_use_us = esp_timer_get_time();
}

void DropSession(const std::string& key) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Entry* e = FindLocked(key);
    if (e != nullptr) {
        ClearEntry(*e);
    }
}

}  // namespace

extern "C" int __real_esp_tls_conn_new_sync(const char* hostname, int hostlen, int port,
                                            const esp_tls_cfg_t* cfg, esp_tls_t* tls);

extern "C" int __wrap_esp_tls_conn_new_sync(const char* hostname, int hostlen, int port,
                                            const esp_tls_cfg_t* cfg, esp_tls_t* tls) {
    // Leave callers alone that manage their own session or use plain TCP.
    if (hostname == nullptr || hostlen <= 0 || cfg == nullptr || tls == nullptr ||
        cfg->is_plain_tcp || cfg->client_session != nullptr) {
        return __real_esp_tls_conn_new_sync(hostname, hostlen, port, cfg, tls);
    }

    const std::string key = std::string(hostname, hostlen) + ":" + std::to_string(port);
    esp_tls_client_session_t* offered = LoadSession(key);
    const bool resuming = offered != nullptr;
    esp_tls_cfg_t local_cfg = *cfg;
    local_cfg.client_session = offered;

    const int64_t start_us = esp_timer_get_time();
    int ret = __real_esp_tls_conn_new_sync(hostname, hostlen, port, &local_cfg, tls);
    const int elapsed_ms = static_cast<int>((esp_timer_get_time() - start_us) / 1000);

    // esp-tls copied the offered session into the SSL context during the
    // handshake, so it can be released now.
    esp_tls_free_client_session(offered);

    if (ret == 1) {
        StoreSession(key, tls);
        ESP_LOGI(TAG, "%s connected in %d ms (%s)", key.c_str(), elapsed_ms,
                 resuming ? "session offered" : "full handshake");
    } else {
        DropSession(key);
        ESP_LOGW(TAG, "%s connect failed after %d ms", key.c_str(), elapsed_ms);
    }
    return ret;
}

#endif  // CONFIG_ESP_TLS_CLIENT_SESSION_TICKETS
