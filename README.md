# TinyML keyword spotting on ESP32-C3

Train an eight-command CNN with TensorFlow, compile quantized models with TVM, and run streaming keyword detection on an ESP32-C3.

## Workflow

1. Use Python 3.10 and the dependencies in 1_train/requirements.txt. Run [MicroKWS](1_train/MicroKWS.ipynb) from its directory to train and quantize the CNN. The command order comes from 1_train/student/words.txt.
2. Follow [TVM setup](2_deploy/install_tvm.md) and run [TVMC](2_deploy/tutorial_tvmc.ipynb) from 2_deploy. This workflow uses a separate reference model with a different label order. Match the firmware labels to the model you compile.
3. Set up [ESP-IDF](3_run/setup_espidf.md) and run [MicroTVM](3_run/microtvm_tutorial_tvmc.ipynb) from 3_run to generate prj and prj_tuned. Use idf.py menuconfig to match the reference settings in configs.
4. For hardware tests, run idf.py set-target esp32c3 and idf.py build flash monitor from 3_run/prj_tuned/test. For the microphone demo, build and flash from 3_run/prj_tuned.

The [C++ detector](3_run/student/posterior/posterior.cc) uses a circular buffer, rolling class scores, confidence gating and a cooldown. Silence and unknown remain in the moving average but cannot start the cooldown in the microphone application. Live verification is pending.

This project builds on TUM MicroKWS. The training model, evaluation and resource estimation code and streaming detection logic have been modified. See individual source headers and bundled licenses for terms.

## Offline evaluation

The archived MicroKWS training run used eight commands plus silence and unknown.
The [test matrices](1_train/test_results.json) use the order silence, unknown, on, up, off, yes, down, right, no, left.
These results belong to the training exports. The TVM reference model has a different label order.

| Historical TFLite export | Correct / total | Accuracy | File size |
| --- | ---: | ---: | ---: |
| Float I/O, mixed internal precision | 3529 / 3915 | 90.14% | 56,256 bytes |
| INT8 | 3536 / 3915 | 90.32% | 55,016 bytes |

The original float I/O export also used quantized weights. Rerun the updated conversion cells on the same checkpoint for a true FP32 size comparison.

## Reproducing the cooldown issue

Run from the repository root with assertions enabled.

```sh
cd 3_run/student/posterior
g++ -std=c++14 -Ihost -Iinclude posterior.cc host/replay.cpp -o /tmp/kws-replay
/tmp/kws-replay
```

The replay uses 35 or 70 background frames, 25 command frames and 50 background frames at 20 ms intervals. It checks both background classes against all eight commands. These synthetic scores test trigger timing only.

## ESP32-C3 measurements

The board ran the TVM reference builds at 160 MHz (ESP32-C3 rev 0.3, 2 MB flash). Each build used the same 1,960 signed bytes, with input[i] = (i % 128) - 128. The benchmark task stops before audio initialization. P95 is the 95th sorted time of 100 calls.

| Metric | Baseline | Tuned |
| --- | ---: | ---: |
| Mean inference (µs) | 487421.76 | 155660.24 |
| P95 inference (µs) | 487424 | 155664 |
| Static D/IRAM (bytes) | 95326 | 95102 |
| Application binary (bytes) | 192160 | 193760 |

The tuned build achieved **3.131×** baseline throughput. Both builds returned the same INT8 vector on this input, `113,-127,-127,-127,-126,-127,-126,-127,-126,-125`. This checks a single input. Live recognition, end-to-end latency and energy consumption remain unmeasured. Static D/IRAM comes from esp_idf_size and excludes runtime heap and task stacks.

The separate training run reported 49,526 parameters and 90.37% final Keras test accuracy. The INT8 training export occupies 53.73 KiB. The bundled student and XS reference files in 2_deploy/data occupy 33,688 and 10,704 bytes respectively. The 32 host replay cases cover delayed and missed triggers in synthetic sequences.

### Reproduction

Regenerate both application projects from the updated template. In each application directory run `idf.py menuconfig`, match the ten labels and settings in configs, and enable `MICRO_KWS_BENCHMARK`. Run `idf.py build flash monitor` on the same ESP32-C3 at the same CPU frequency. Compare the KWS_BENCH output vectors first. Divide baseline mean_us by tuned mean_us for speedup. The timer covers model invocation only, with 10 warm-ups and 100 timed calls.

For microphone debugging disable `MICRO_KWS_BENCHMARK` and enable `MICRO_KWS_POSTERIOR_TRACE` with raw LED mode disabled. Compare raw, score, smooth and trigger. If smooth stays on silence during brief high scores, inspect the actual frame interval before changing the 35-frame window.
