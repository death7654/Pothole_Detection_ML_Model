\# Pothole Detection



A YOLO11-based object detection pipeline for identifying potholes in road images, built for real-time deployment on a Raspberry Pi.



\## Results



Trained on a cleaned, combined dataset of \~2,360 annotated images.



| Metric | Baseline | Final (after data cleaning + retraining) |

|---|---|---|

| Precision | 0.756 | 0.767 |

| Recall | 0.669 | 0.695 |

| mAP50 | 0.683 | \*\*0.767\*\* |

| mAP50-95 | 0.444 | \*\*0.486\*\* |



Improvements came from three sources: fixing corrupted/out-of-bounds bounding box annotations, removing a small number of images with unrecoverable labels, and retraining with higher input resolution (832px), tuned augmentation, and adjusted loss weighting for tighter box localization.



\## Project structure



```

.

├── training/

│   ├── potholedetection.ipynb  # Training notebook (data loading, training, validation)

│   ├── remove\_empty\_labels.py  # Removes image+label pairs left with zero valid annotations after cleaning

│   ├── data.yaml                # Dataset config (paths, class count, class names)

│   ├── dataset/

│   │   ├── README.md            # Dataset sources, licenses, and citations

│   │   ├── train/labels/        # Cleaned YOLO-format label files (training split)

│   │   └── val/labels/          # Cleaned YOLO-format label files (validation split)

│   └── runs/                    # Training outputs (weights, metrics, plots) — generated locally, not tracked in git

│

└── Applications/

&#x20;   ├── detect.py                # Run inference on a single image, saves an annotated copy

&#x20;   └── requirements.txt         # Python dependencies

```



Image files are not committed to this repository — see \[`training/dataset/README.md`](training/dataset/README.md) for sources, licenses, and how to obtain them.



\## Setup



```bash

pip install -r Applications/requirements.txt

```



\## Usage



\### Run detection on an image



```bash

python Applications/detect.py --model training/runs/v2-5/weights/best.pt --source photo.jpg

```



This prints the number of potholes detected (with confidence scores) and saves an annotated copy (`annotated\_photo.jpg`) with bounding boxes drawn automatically.



Options:

\- `--conf` — confidence threshold (default `0.25`)

\- `--output` — custom output path (default: `annotated\_<original filename>`)



\### Retrain the model



Open `training/potholedetection.ipynb` and run the training cell. Key settings used for the final model:

\- Base model: `yolo11n.pt` (nano — kept small for eventual edge/Pi deployment)

\- Input resolution: 832px during training

\- `batch=-1` (autobatch — avoids GPU out-of-memory issues by probing available VRAM)

\- Augmentation tuned for road-surface imagery (rotation, perspective, HSV jitter for lighting/weather variation)

\- `close\_mosaic=15` — disables mosaic augmentation for the final 15 epochs to sharpen box precision



\### Clean a dataset before training



After fixing/removing malformed boxes, run this to drop any image+label pairs left with zero valid annotations:



```bash

python training/remove\_empty\_labels.py --dataset-root training/dataset          # dry run

python training/remove\_empty\_labels.py --dataset-root training/dataset --delete # remove now-empty pairs

```



\## Deployment notes



The model is trained as `yolo11n` (nano) specifically to stay viable on constrained hardware like a Raspberry Pi. For Pi deployment, export the trained model to NCNN format (faster than ONNX/TFLite for YOLO on ARM CPUs):



```python

from ultralytics import YOLO

model = YOLO("training/runs/v2-5/weights/best.pt")

model.export(format="ncnn", imgsz=640)

```



Copy the resulting `best\_ncnn\_model/` folder into `Applications/` and point `detect.py --model` at it — the script works unchanged against either a `.pt` checkpoint or an NCNN export.



\## Dataset \& credits



Training data combines two publicly licensed sources — see \[`training/dataset/README.md`](training/dataset/README.md) for full citations:

\- \[Potholes-Detection-YOLOv8 (Kaggle)](https://www.kaggle.com/datasets/anggadwisunarto/potholes-detection-yolov8) — CC0

\- Dib, Sirlantzis \& Howells (2023), \*An annotated water-filled, and dry potholes dataset for deep learning applications\*, \[Data in Brief](https://doi.org/10.1016/j.dib.2023.109206), University of Kent — CC BY 4.0



\## License



Code in this repository is licensed under \*\*AGPL-3.0\*\* — see \[`LICENSE`](LICENSE). This follows from Ultralytics' YOLO11, which is itself distributed under AGPL-3.0; any derivative or networked use of this code must also be released under AGPL-3.0 (or you'll need a commercial Ultralytics license instead). Dataset licensing is separate — see `training/dataset/README.md`.

