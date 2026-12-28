# dronetrack

[![CI](https://github.com/widegroundkitnip/dronetrack/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/widegroundkitnip/dronetrack/actions/workflows/ci.yml)

Track small objects in visible and thermal video with Python or C++20. The Python tracker needs only NumPy when you give it a box in the first frame. It reports when it has a new match, when it is predicting through a gap and when it has lost the object.

![A drone crosses the sky on the left. The tracker rejects a helicopter on the right.](assets/demo_multiclass_reject.gif)

*Recorded example with a separate detector.* The drone clip contributed training images. The helicopter clip was in validation. This illustrates how the tracker treats two different objects, not performance on new cameras. The detector weights are not part of this distribution.

## Try it without a model

Use Python 3.10 or later. From the project root in a Bash shell:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -rs
```

The recording tests generate their own clips. Both Python jobs in CI install and check `ffmpeg` and `ffprobe`. Locally, pytest skips the recording tests if either tool is missing from your `PATH`. The ViTTrack test needs a separate model and a compatible runtime.

This example moves a textured square six pixels to the right. The tracker sees two grayscale images and gets the box only for the first one.

```python
import numpy as np
from dronetrack import Tracker

rng = np.random.default_rng(7)
background = rng.integers(30, 90, size=(160, 240), dtype=np.uint8)
patch = rng.integers(100, 240, size=(24, 24), dtype=np.uint8)


def frame(x):
    image = background.copy()
    image[60:84, x:x + 24] = patch
    return image


tracker = Tracker()
tracker.lock(frame(48), (48, 60, 24, 24))
result = tracker.update(frame(54), dt=1 / 30)
print(result.state, result.box())
```

Expect `tracking` and a box near `(54, 60, 24, 24)`. The coordinates are `(left, top, width, height)` in pixels. `dt` is the time between frames in seconds. Check [the state](src/dronetrack/types.py) before using the box. A `predicted` position is an estimate without a fresh match. `unavailable` and `lost` mean the tracker cannot give you a reliable position.

## Use a recording

Install `ffmpeg` and `ffprobe` on your `PATH`. Replace the filename, starting box and frame rate below with values for your recording.

```bash
dronetrack input.mp4 --box 48,60,24,24 --fps 30 --max-frames 30 --out reports/tracks.json
```

`--max-frames` counts input frames. With `--box`, the first frame initializes the tracker. A 30-frame recording gives you 29 updates. A single frame is valid and produces an empty JSON array. Each update includes the frame number, state, box and confidence.

Use a separate report path. `dronetrack` and `dronetrack_edge` reject the recording, model files and links to those inputs as report destinations. They create missing report directories and replace an earlier report only after the run succeeds. If FFmpeg fails, returns an incomplete frame or produces no frames, the command exits with an error. Check the exit status before reading the report.

Python uses FFmpeg for recordings by default, including with `--downscale`. `--realtime` switches even a local file to OpenCV and can drop frames. Install `opencv-python` for that option, live capture or `--display`. The C++ runner accepts local recordings only.

`--downscale` takes a target width in pixels. Resizing only happens when the target is positive and smaller than the input width. Python and the C++ library keep each resized dimension at 32 pixels or more. For example, asking for a width of 16 on a 60 × 40 frame gives 32 × 32. The C++ runner requests even dimensions from FFmpeg without that minimum.

The Python CLI stops with an error if a camera disconnects or the threaded reader waits two seconds without a frame. It keeps the previous report. In the Python API, `LatestFrameCapture.read()` raises `TimeoutError` if the wait expires. You can retry the read. A failed camera read raises `RuntimeError`; the end of a local file returns `None`. The tracker omits camera URLs from its errors, but camera drivers can write their own diagnostics.

For an optional ONNX backend, install `python -m pip install -e ".[vit]"`. The [detector adapter](src/dronetrack/onnx_detector.py) expects a local ONNX file with channel-first box coordinates and class scores. The [ViTTrack matcher](src/dronetrack/vit_matcher.py) uses a separate model. Neither backend downloads files. The models and any rights to redistribute them must come from their respective providers.

## How tracking works

A camera pan moves the background as well as the object. The [motion estimator](src/dronetrack/gmc.py) estimates that shared movement first. The [single-object tracker](src/dronetrack/tracker.py) then compares the local image against a reference patch. It keeps the original patch so a bad update need not permanently change what it looks for.

For multiple objects, [MultiTracker](src/dronetrack/multi.py) accepts detections supplied by the caller or a compatible local detector. The [association code](src/dronetrack/tbd.py) matches detections to tracks and keeps track identities across missed observations.

The [C++ core](cpp/include/dronetrack/) exposes a [C interface](cpp/include/dronetrack/c_api.h). Its camera model estimates translation. Python also supports perspective changes. The two implementations do not have feature parity.

### Reading sensor health in Python

`result.state` describes the track. `result.sensor_health` describes the image. Both trackers expose the full [sensor report](src/dronetrack/health.py) as `last_health`. The Python CLI writes `health` and `freeze_source` on each output record, even when `tracks` is empty.

The `nuc_freeze` alert alone does not prove that the camera paused. Check `freeze_source`:

- `repeated_frame` means the sampled pixels barely changed. A stationary scene can do this. A locked tracker can still match its patch. `MultiTracker.step` skips its own detector on that frame but can use fresh detections supplied by the caller.
- `nuc_flag` means the caller passed `nuc_flag=True` to signal a camera calibration pause. The tracker reports predicted positions rather than new measurements.

Without a freeze alert, `freeze_source` is `None` in Python and `null` in JSON.

## Build and test C++

Use CMake and a C++20 compiler. The core library and its tests do not require a model, Python or an ONNX SDK.

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j4
ctest --test-dir cpp/build --output-on-failure
```

The [build configuration](cpp/CMakeLists.txt) can also build `dronetrack_edge` on Linux with a separate ONNX Runtime C++ SDK. Set `ONNXRUNTIME_DIR` as a CMake cache variable pointing to the unpacked SDK. The runner passes each filename directly to `ffprobe` and `ffmpeg` without a shell. Quote filenames that contain spaces when you type the command. If Python 3.10 or later and both video tools are available when you configure the build, CTest also runs the recording tests against the compiled runner.

## Measurements

Run the [CPU benchmark](benchmarks/bench_speed.py) after installing the Python package. It generates 640 × 512 images and measures updates with and without a visible patch.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/bench_speed.py
```

Compare the median update times on your machine. The printed frame rate is the reciprocal of the median time. It excludes video decoding, capture and display.

### Historical detector results

These results used two 640 × 640 detectors that are not distributed here. The [scoring script](benchmarks/bench_hard_domains.py) measures the drone class at confidence 0.25. It counts a match when an unmatched annotation and prediction have intersection over union of at least 0.45. F1 combines precision and recall at that setting.

To run the script, install `onnxruntime` and `opencv-python`. Point `--onnx` at a local model and `--stress-root` at a directory containing `ood_real`, `night_rgb`, `fpv_blur` and `rain_fog_glare`. Each split needs at least one `images/*.png` file and a matching `labels/*.txt` file for every image. Each label row contains a class ID and normalized center x, center y, width and height. Use an empty label file for an image with no objects.

The script reports how many images it found, decoded and scored in each split. The JSON field `images` counts scored images. Keep `--out` separate from the model, images and labels. The script checks this before loading the model. If a split is missing or empty, a file lacks its pair, or an input cannot be read, the run stops without printing partial scores or replacing the previous `--out` report.

| Input | Images | Earlier F1 | Later F1 | Later matches / false positives / misses |
|---|---:|---:|---:|---:|
| Real external photos | 625 | 0.0924 | 0.8739 | 582 / 79 / 89 |
| Simulated low light | 300 | 0.2303 | 0.8373 | 247 / 29 / 67 |
| Simulated motion blur | 300 | 0.6542 | 0.9030 | 270 / 14 / 44 |
| Simulated rain, fog or glare | 300 | 0.6417 | 0.9171 | 282 / 19 / 32 |

The real photos come from the [Drone Detection Dataset by Maciej Pawełczyk and Marek Wojtyra](https://github.com/Maciullo/DroneDetectionDataset). The training and evaluation rows were disjoint. The three simulations used the same 300 source images, including 107 of the real photos above. The 1,525 inputs represent 818 source image paths, not 1,525 independent scenes. Repeating the original experiment requires the corresponding models and prepared data.

The later model found more drones, but also mistook a rooftop detail for one. It produced one false track lasting 287 consecutive frames in a 300-frame skyline clip. The earlier model produced none. A short clip cannot establish an hourly false alarm rate. These offline measurements do not establish live performance on an embedded device.

## License and footage

The [MIT License](LICENSE) covers the original source code. This distribution includes no training datasets, pretrained weights or third-party runtimes.

The example uses excerpts of `V_DRONE_004.mp4` and `V_HELICOPTER_001.mp4` from the [Halmstad Drone Detection Dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset/tree/e7a6eaf9760fa3f9ecc37d09cd11a8cd20be90dd), released under [CC0 1.0](https://github.com/DroneDetectionThesis/Drone-detection-dataset/blob/e7a6eaf9760fa3f9ecc37d09cd11a8cd20be90dd/LICENSE). The project added the annotations and combined the clips. Credit: F. Svanström, C. Englund and F. Alonso-Fernandez (2020), *Real-Time Drone Detection and Tracking With Visible, Thermal and Acoustic Sensors*.
