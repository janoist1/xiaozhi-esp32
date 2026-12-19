# microWakeWord models

Put each streaming model and its ESPHome v2 manifest in this directory with the
same basename. For example, use `mikrobi.tflite` with `mikrobi.json` and
`figyelj_robi.tflite` with `figyelj_robi.json`. Set the UTF-8 `wake_word`
values to `Mikrobi` and `Figyelj, Robi`, respectively. Supply the actual model
exports and their matching metadata.

The detector reads these fields from each manifest.

| Field | Required value |
| --- | --- |
| `wake_word` | Nonempty phrase used in detection events and the startup hint |
| `micro.probability_cutoff` | Number between 0 and 1, inclusive |
| `micro.sliding_window_size` | Positive integer giving the number of inference outputs to average |
| `micro.tensor_arena_size` | Positive integer giving the per-model arena size in bytes |
| `micro.feature_step_size` | Feature hop in milliseconds, currently 10 |

Export a streaming int8 input of shape `[1, stride, 40]` and one quantized
uint8 or int8 probability output. The detector reads the stride from the input
shape. Train the model with the 16 kHz, 30 ms window, 10 ms hop micro_speech
frontend configuration used in `../micro_wake_word.cc`.

Select `CONFIG_USE_MICRO_WAKE_WORD=y` on a supported board with PSRAM. CMake
embeds the pairs into the application image. Set
`CONFIG_MICRO_WAKE_WORD_MODEL_DIR` to use another directory relative to
`main/`. A missing manifest or an empty model directory stops configuration.
The board build script selects this detector with `--wake-word microwakeword`.
