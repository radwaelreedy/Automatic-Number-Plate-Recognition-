# Automatic Number Plate Recognition (ANPR)

A computer vision system that detects vehicle license plates in video using a
fine-tuned **YOLOv8** model, reads them with **EasyOCR**, and stabilizes the
output across frames using majority voting.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![Detection](https://img.shields.io/badge/Detection-YOLOv8-00FFFF?logo=ultralytics&logoColor=black)
![OCR](https://img.shields.io/badge/OCR-EasyOCR-green)
![Library](https://img.shields.io/badge/Library-OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Training](https://img.shields.io/badge/Training-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Roboflow-6706CE)
![Package Manager](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9?logo=uv&logoColor=white)


<p align="left">
  <img src="image/output.png" width="900" alt="Output example">
</p>


## Features

- License plate detection with a custom fine-tuned YOLOv8 model
- OCR preprocessing (grayscale, Otsu threshold, 2x upscaling) to improve accuracy
- Format-aware correction of common OCR mistakes (e.g. `0` ↔ `O`, `1` ↔ `I`)
- Regex validation of the plate format
- Temporal smoothing: majority vote over the last 10 readings per plate
- Annotated output video with bounding box, zoomed plate, and recognized text

## How It Works

<p align="center">
  <img src="image/diagram.png" width="500" alt="How it works">
</p>


## Tech Stack

- Python 3.11
- Ultralytics YOLOv8
- EasyOCR
- OpenCV
- NumPy
- [uv](https://github.com/astral-sh/uv) for dependency management

## Project Structure

```
Automatic-Number-Plate-Recognition/
├── main.py                  # Main script
├── license_plate_best.pt    # Fine-tuned YOLOv8 weights
├── pyproject.toml           # Dependencies
├── uv.lock
└── README.md
```

## Installation

```bash
git clone https://github.com/<your-username>/Automatic-Number-Plate-Recognition.git
cd Automatic-Number-Plate-Recognition
uv sync
```

## Usage

1. Put your input video in the project folder.
2. Set the file names in `main.py`:
   ```python
   input_video = "your_video.mp4"
   output_video = "output_with_licensev3.mp4"
   ```
3. Run:
   ```bash
   uv run python main.py
   ```
4. Press `q` in the video window to stop early.

The annotated video is saved as `output_with_licensev3.mp4`.

## Configuration

| Setting | Location | Description |
|---|---|---|
| `CONF_THRESH` | `main.py` | Minimum YOLO confidence (default `0.3`) |
| `gpu` | `easyocr.Reader(...)` | Set `True` if a CUDA GPU is available |
| `plate_pattern` | `main.py` | Regex for the plate format |

## Plate Format

The current format is **2 letters + 2 digits + 3 letters** (e.g. `AB12CDE`,
UK style). To support another country, update:

- `plate_pattern` (the regex)
- `correct_plate_format()` (expected length and letter/digit positions)

## Training the Model

The detector was fine-tuned from the pretrained `yolov8n.pt` weights on a
license plate dataset from [Roboflow Universe](https://universe.roboflow.com/)
(YOLOv8 format, ~100k images).

Training was done on **Google Colab with a GPU** (T4), because training on CPU
is very slow for a dataset of this size.

📓 **Training notebook:**
[Open in Google Colab](https://colab.research.google.com/drive/15nQemc4QCWuz70cfAPzQgP46-qmR_rSC)

### 0. Install dependencies

```bash
pip install roboflow ultralytics
```

### 1. Download the dataset

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("roboflow-universe-projects").project("license-plate-recognition-rxg4e")
version = project.version(13)
dataset = version.download("yolov8")
```

### 2. Fine-tune YOLOv8

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # pretrained YOLOv8 nano
model.train(
    data=dataset.location + "/data.yaml",
    epochs=5,
    imgsz=640,
    batch=16,
    workers=2,
    device=0  # GPU
)
```

The resulting `best.pt` weights are saved as `license_plate_best.pt` and used
locally for inference (on CPU or GPU) in `main.py`.

## Limitations

- OCR runs on every frame, so it is slow on CPU.
- Plate identity is approximated from box coordinates, not a real tracker.
  Fast-moving vehicles may reset their history.
- Accuracy depends on video quality and plate visibility.

## Future Improvements

- Use a real tracker (`model.track`) for stable vehicle IDs
- Run OCR every N frames to improve speed
- Support more plate formats
- Real-time webcam input
- Save recognized plates to a CSV file

## Acknowledgments

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [EasyOCR](https://github.com/JaidedAI/EasyOCR)
- [Roboflow Universe](https://universe.roboflow.com/) for the dataset

[def]: assets/flow.png