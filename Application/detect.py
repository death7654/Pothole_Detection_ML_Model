"""
Usage:
    python detect.py --model runs/v2/weights/best.pt --source photo.jpg
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to model (.pt file, or exported NCNN folder)")
    parser.add_argument("--source", required=True, help="Path to the image")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--output", default=None, help="Output path (default: annotated_<original name>)")
    args, _unknown = parser.parse_known_args()

    model = YOLO(args.model)
    results = model.predict(source=args.source, conf=args.conf, save=False)
    r = results[0]

    num_detections = len(r.boxes)
    if num_detections:
        confidences = [round(float(c), 3) for c in r.boxes.conf]
        print(f"{num_detections} pothole(s) detected, confidences: {confidences}")
    else:
        print("No potholes detected.")

    annotated = r.plot()  # boxes + confidence labels drawn automatically

    out_path = Path(args.output) if args.output else Path(f"annotated_{Path(args.source).name}")
    cv2.imwrite(str(out_path), annotated)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()