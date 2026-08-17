"""
Finds label files that are empty (zero valid annotation lines) — typically
the result of validate.py --fix dropping all lines in a file due to
severely malformed coordinates — and deletes the image + label pair.

An empty label file is NOT the same as "no pothole in this image" (background).
It usually means the original annotation was unusable, so keeping it would
train the model on a false negative. Safer to just remove these few images
than mislead training.

Run from your project root (same level as "dataset/"):
    python remove_empty_labels.py          # dry run — lists what would be deleted
    python remove_empty_labels.py --delete # actually deletes the pairs
"""

import argparse
from pathlib import Path


def find_empty_label_files(labels_dir: Path):
    empty = []
    for lf in sorted(labels_dir.glob("*.txt")):
        content = lf.read_text().strip()
        if content == "":
            empty.append(lf)
    return empty


def find_matching_image(images_dir: Path, stem: str):
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="dataset")
    parser.add_argument("--delete", action="store_true", help="Actually delete files (default: dry run)")
    args, _unknown = parser.parse_known_args()

    root = Path(args.dataset_root)
    total_deleted = 0

    for split in ("train", "val"):
        images_dir = root / split / "images"
        labels_dir = root / split / "labels"
        if not images_dir.exists() or not labels_dir.exists():
            continue

        print(f"\n=== {split.upper()} ===")
        empty_labels = find_empty_label_files(labels_dir)

        if not empty_labels:
            print("  No empty label files found.")
            continue

        for lf in empty_labels:
            img = find_matching_image(images_dir, lf.stem)
            tag = "DELETE" if args.delete else "DRY-RUN"
            if img:
                print(f"  [{tag}] {img.name}  +  {lf.name}")
            else:
                print(f"  [{tag}] {lf.name}  (no matching image found)")

            if args.delete:
                lf.unlink()
                if img:
                    img.unlink()
                total_deleted += 1

    if not args.delete:
        print(f"\nDry run complete. Re-run with --delete to actually remove these files.")
    else:
        print(f"\nDeleted {total_deleted} image+label pair(s).")


if __name__ == "__main__":
    main()