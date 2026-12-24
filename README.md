# Multicam-perception

**Detect and track objects in 3D from six car-mounted cameras, by sharing the work across the different AI accelerators of an edge device.**

This repository contains the C++ perception application behind our paper in *IEEE Access* (2026). By balancing camera images across GPUs, DSPs, and NPUs, it cut maximum processing latency by **up to 80.7%** compared with first-come-first-served scheduling, and raised end-to-end throughput by **up to 5.05×**.

> **Philkyue Shin**, Seongsoo Hong, "Exploiting Model Replication and Heterogeneous Accelerator Parallelism for Low-Latency Multi-View Perception," *IEEE Access*, vol. 14, pp. 135147-135164, 2026. [[Paper]](https://doi.org/10.1109/ACCESS.2026.3728805)

## At a glance

| | |
|---|---|
| **Problem** | Self-driving systems must understand several camera views at once, but the powerful accelerators this usually needs are too costly and power-hungry for edge devices |
| **Solution** | Give each smaller accelerator its own copy of the model, and process the camera views in parallel |
| **Result** | Up to 80.7% lower maximum latency and up to 5.05× higher throughput |
| **Theory** | A scheduling algorithm proven to minimize both average and maximum latency for the currently measured accelerator speeds |
| **Application** | 3D object detection and tracking on the six-camera nuScenes driving dataset |
| **Hardware** | Qualcomm SA8195P (GPU and Hexagon DSP) with a Hailo-8 NPU; Intel i7-13800HAQ (GPU) with a Mobilint Aries NPU |
| **Built with** | C++17, multithreading, LiteRT (TensorFlow Lite), OpenCV, Eigen, GStreamer, OpenGL ES |

## The idea

Many multi-camera systems feed all views into one large network, which needs one large accelerator. This work treats each view as an independent job instead:

1. **Model replication.** Every accelerator holds its own copy of the same detector, compiled for that hardware.
2. **View-level parallelism.** The six images captured at each moment are processed at the same time on different accelerators.
3. **Adaptive scheduling.** Accelerators differ in speed, and their speed changes at runtime. The scheduler tracks each one's recent execution times with a moving average, then sends every image to the accelerator expected to finish it first. A slow device no longer holds up the rest, and no offline profiling is needed.

## Results

We compared the scheduler with two standard policies on the nuScenes mini dataset (14,052 images):

- **First-come-first-served (FCFS)** gives the next image to whichever accelerator is free, even a very slow one.
- **Weighted round-robin (WRR)** splits images by speeds measured in advance, so it cannot react when those speeds change.

To imitate overheating, we also slowed one accelerator down: the Hailo-8 NPU to 1/3 speed, or the Intel GPU to 1/2 speed.

| Metric | Model | Platform | Condition | FCFS | WRR | **Ours** |
|---|---|---|---|---|---|---|
| Maximum latency | YOLOv11x | Qualcomm + Hailo | Normal | 1,923 ms | Same as ours | **370.7 ms** |
| Maximum latency | YOLOv11x | Intel + Mobilint | GPU slowed | 484.1 ms | 484.1 ms | **279.1 ms** |
| Throughput | YOLOv11s | Intel + Mobilint | GPU slowed | - | 72.65 FPS | **94.83 FPS** |

- **Under normal conditions,** it matches WRR without needing any measurements in advance.
- **When an accelerator slows down,** it adapts within about three sets of camera images, while WRR keeps overloading the slowed device.

Latency is the mean over 2,342 sets of six images. Throughput is for `simultaneous` fusion, described below. Values are from the paper, which covers more models and conditions.

## How the pipeline works

```mermaid
flowchart LR
    A["6 camera images"] --> B["Preprocess<br/>(6 threads)"]
    B --> C{"Scheduler"}
    C --> D["GPU"]
    C --> E["DSP"]
    C --> F["NPUs"]
    D --> G["2D detections"]
    E --> G
    F --> G
    G --> H["Project to 3D"]
    H --> I["Fuse overlapping<br/>boxes"]
    I --> J["Track over time"]
    J --> K["3D objects with<br/>position and velocity"]
```

| Stage | What it does |
|---|---|
| **Overlapped execution** | Prepares the next set of images while the current set is still being processed |
| **CPU isolation** | Keeps image processing and inference control on separate CPU cores, so latency measurements stay reliable |
| **2D to 3D projection** | Estimates each object's 3D position from its 2D box, the camera calibration, and typical object sizes |
| **3D box fusion** | Merges duplicate detections of the same object, giving more weight to the more certain ones |
| **Multi-object tracking** | Follows objects over time with a Kalman filter, and matches detections to tracks by Mahalanobis distance |
| **Evaluation** | Reports latency along with nuScenes accuracy metrics (mAP, NDS, and error terms) |

Detections can be fused in two ways. The first depends on low average latency and the second on low maximum latency, and the scheduler minimizes both:

- **`sequential`** updates the tracker as each camera finishes, without waiting for the others.
- **`simultaneous`** waits for all six cameras, then fuses everything in one step.

## Where to look in the code

| Path | What it contains |
|---|---|
| [`src/run_multicam.cpp`](src/run_multicam.cpp) | The main research code: pipeline, 3D projection, fusion, tracking, and evaluation |
| [`src/run_multicam_demo.cpp`](src/run_multicam_demo.cpp) | The same pipeline with 3D visualization, saved as a video |
| [`src/tflite_post.hpp`](src/tflite_post.hpp), [`src/maccel_post.hpp`](src/maccel_post.hpp), [`src/hailo_post.hpp`](src/hailo_post.hpp) | Output decoding for each accelerator family |
| [`include_arm64/engine_interface.hpp`](include_arm64/engine_interface.hpp) | The API of the inference engine that schedules work across accelerators |

The inference engine, including the scheduler, is provided here as a prebuilt library (`libpkshin_engine.so`). It builds on our earlier work, whose source is available at [TFLite-for-Heterogeneous-Accelerators](https://github.com/Hozzu/TFLite-for-Heterogeneous-Accelerators).

<details>
<summary><b>Build and run</b></summary>

### Requirements

- Linux on ARM64 (Qualcomm platform) or x86-64, with more than four CPU cores
- OpenCV, GStreamer 1.0, Wayland, EGL, OpenGL ES 2.0, JSON-C, libturbojpeg, and Eigen3
- HailoRT and the Mobilint runtime (`qbruntime` or `maccel`), which are needed to build even if you do not use those NPUs
- On ARM64: the Qualcomm libraries `qcarcam_client`, `ais_client`, and `fastcvopt`, plus the Hexagon libraries in `/usr/lib`

Some of these libraries are bundled in `lib_arm64/` and `lib_x64/`. Model files and datasets are not included.

### Build

```bash
make              # detects the architecture
make ARCH=arm64   # or choose it: arm64 or x64
```

### Run the multi-camera pipeline

```bash
./pkshin_detect multicam yolov11s.all gpu /path/to/nuScenes_mini sequential result.json
```

The model's file extension selects the accelerators:

| Extension | Accelerators |
|---|---|
| `.tflite` | The one named in the next argument: `cpu`, `gpu`, or `dsp` |
| `.mxq` | Mobilint NPU |
| `.hef` | Hailo NPU |
| `.all` | All available accelerators in parallel |

`.all` is not a real file. It tells the engine to load the matching `.tflite`, `.mxq`, and `.hef` files.

### All modes

| Mode | Purpose | Arguments after the mode name |
|---|---|---|
| `multicam` | 3D detection and tracking on nuScenes | `MODEL ACCELERATOR DATASET_DIR FUSION_MODE RESULT [EXEC_TIMES]` |
| `multicam_demo` | Same, saved as a video | `MODEL ACCELERATOR DATASET_DIR FUSION_MODE VIDEO_OUT [EXEC_TIMES]` |
| `image` | 2D detection on a folder of JPEG images | `MODEL ACCELERATOR LABEL IMG_DIR RESULT [BATCH_SIZE] [SCORE_THRESHOLDS]` |
| `video` | 2D detection on a video file | `MODEL ACCELERATOR LABEL VIDEO [BATCH_SIZE]` |
| `demo` | Compares the given model file with its all-accelerator (`.all`) version on a video | `MODEL ACCELERATOR LABEL VIDEO [BATCH_SIZE]` |
| `camera` | 2D detection on live Qualcomm cameras | `MODEL ACCELERATOR LABEL DISPLAY` |

`EXEC_TIMES` is an optional list of four comma-separated execution times in milliseconds, one per accelerator type. The `run_*.sh` scripts contain complete examples.

### Supported models

The model type is read from the file name:

- SSD MobileNet, EfficientDet, EfficientDet-Lite
- YOLOv3, v5, v8, v9, v10, v11, and v12, plus oriented-box (OBB) variants
- DETR ResNet and RT-DETR

### Note on accuracy numbers

The detectors are trained on COCO, so the built-in evaluation covers the six nuScenes classes that COCO shares: car, truck, bus, pedestrian, motorcycle, and bicycle. Its mAP and NDS are averaged over those six classes and are not directly comparable to the official ten-class leaderboard. The paper uses these scores to check that the pipeline works consistently under each scheduling policy, not to compete with state-of-the-art 3D detectors.

</details>

## Citation

```bibtex
@article{shin2026exploiting,
  title   = {Exploiting Model Replication and Heterogeneous Accelerator Parallelism for Low-Latency Multi-View Perception},
  author  = {Shin, Philkyue and Hong, Seongsoo},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {135147--135164},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3728805}
}
```
