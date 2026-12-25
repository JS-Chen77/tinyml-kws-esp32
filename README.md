# TinyML keyword spotting on ESP32-C3

Train an eight-command CNN with TensorFlow, compile quantized models with TVM, and run streaming keyword detection on an ESP32-C3.

## Workflow

1. Use Python 3.10 and the dependencies in 1_train/requirements.txt. Run [MicroKWS](1_train/MicroKWS.ipynb) from its directory to train and quantize the CNN. The command order comes from 1_train/student/words.txt.
2. Follow [TVM setup](2_deploy/install_tvm.md) and run [TVMC](2_deploy/tutorial_tvmc.ipynb) from 2_deploy. This workflow uses a separate reference model with a different label order. Match the firmware labels to the model you compile.
3. Set up [ESP-IDF](3_run/setup_espidf.md) and run [MicroTVM](3_run/microtvm_tutorial_tvmc.ipynb) from 3_run to generate prj and prj_tuned. Use idf.py menuconfig to match the reference settings in configs.
4. For hardware tests, run idf.py set-target esp32c3 and idf.py build flash monitor from 3_run/prj_tuned/test. For the microphone demo, build and flash from 3_run/prj_tuned.

The [C++ detector](3_run/student/posterior/posterior.cc) uses a circular buffer, rolling class scores, confidence gating and a cooldown. Live microphone recognition remains under investigation because the board repeatedly reported silence.

This project builds on TUM MicroKWS. The training model, evaluation and resource estimation code and streaming detection logic have been modified. See individual source headers and bundled licenses for terms.
