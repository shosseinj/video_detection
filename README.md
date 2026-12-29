# Person segmentation across video frames

[main.py](main.py) uses a YOLOv8 detection box as a prompt for Segment Anything. A video predictor propagates the mask through later frames. This avoids starting from a fresh detection on every frame, but an inaccurate initial box can affect the rest of the sequence.

## Inspecting the pipeline

1. **Detection** · `detect_objects` provides the boxes for a frame.
2. **Segmentation** · `segment_objects` generates masks from those boxes.
3. **Output** · `clean_person_mask` refines the foreground mask before OpenCV writes the result.

To check temporal consistency, compare the first mask with the mask just after an occlusion. Inspect initial detection and propagation separately.

## Implementation Notes

The code maintains a bounded temporal state and removes older frame data during long sequences to limit memory growth. The current prototype is configured primarily around person detection and foreground extraction, but the detection stage can be adapted to other classes supported by the detector.

## Requirements

The implementation uses PyTorch, Ultralytics YOLO, OpenCV, Segment Anything, and local SAM2 training/inference modules. Model checkpoints are expected to be available locally.

## Upstream Attribution

The `sam2_train/` tree contains code from Meta's [Segment Anything 2](https://github.com/facebookresearch/sam2) project, including files adapted from [Segment Anything](https://github.com/facebookresearch/segment-anything), and retains Meta copyright notices. This repository's integration experiments should not be interpreted as an original implementation of SAM or SAM 2.

## Status

Research prototype. The code emphasizes experimentation with detector-guided temporal segmentation rather than a packaged end-user application.


## Installation

Create an isolated Python environment and install PyTorch for the target CPU or CUDA platform. The remaining imports require OpenCV, Ultralytics, Segment Anything, and the dependencies used by the included SAM 2 code. Dependency versions are not pinned, so a reproducible environment should be recorded before experiments are compared.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision opencv-python ultralytics
python main.py
```

## Working with the Repository

Before running `main.py`, update its input/output paths and supply the YOLO, SAM, and SAM 2 checkpoints expected by the script. The `sam2_train/` directory is upstream model code; integration changes should normally remain in the top-level pipeline rather than altering the vendored implementation.
