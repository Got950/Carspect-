# clean_labels.py
# Uses the trained model to fix noisy labels from the heuristic.
# Only corrects when model is really confident (>90%) and classes are adjacent
# (e.g. front->frontleft), never flips front<->rear.

import os
import csv
import argparse
import logging
from collections import Counter

import numpy as np
import torch
from torchvision import transforms
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CLASSES = ["front", "frontleft", "frontright", "rear", "rearleft", "rearright"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMG_SIZE = 288

# which classes are "neighbors" — only correct between these
ADJACENT = {
    frozenset({"front", "frontleft"}),
    frozenset({"front", "frontright"}),
    frozenset({"rear", "rearleft"}),
    frozenset({"rear", "rearright"}),
    frozenset({"frontleft", "rearleft"}),
    frozenset({"frontright", "rearright"}),
    frozenset({"frontleft", "frontright"}),
    frozenset({"rearleft", "rearright"}),
}


def is_adjacent(a, b):
    return frozenset({a, b}) in ADJACENT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels_csv', default=None)
    parser.add_argument('--model_path', default=None)
    parser.add_argument('--output_csv', default=None)
    parser.add_argument('--threshold', type=float, default=0.90)
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    if not args.labels_csv:
        args.labels_csv = os.path.join(base, 'labels.csv')
    if not args.model_path:
        args.model_path = os.path.join(base, 'output', 'best_model.pth')
    if not args.output_csv:
        args.output_csv = os.path.join(base, 'labels_cleaned.csv')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    from train import ViewpointModel
    model = ViewpointModel(num_classes=len(CLASSES), dropout=0.3)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device).eval()

    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # read all rows
    rows = []
    with open(args.labels_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    corrections = []
    skip_nonadj = 0
    skip_lowconf = 0
    checked = 0

    logger.info("Scanning %d images (threshold=%.2f)...", len(rows), args.threshold)

    with torch.no_grad():
        for row in rows:
            label = row['label']
            if label not in CLASS_TO_IDX:
                continue

            img_path = os.path.join(base, row['folder'], row['filename'])
            if not os.path.exists(img_path):
                continue

            try:
                img = Image.open(img_path).convert('RGB')
            except Exception:
                continue

            checked += 1
            inp = tf(img).unsqueeze(0).to(device)
            probs = torch.softmax(model(inp), dim=1)[0].cpu().numpy()
            pred_idx = int(np.argmax(probs))
            pred_label = CLASSES[pred_idx]
            conf = float(probs[pred_idx])

            if pred_label == label:
                continue
            if not is_adjacent(label, pred_label):
                skip_nonadj += 1
                continue
            if conf < args.threshold:
                skip_lowconf += 1
                continue

            corrections.append({
                "folder": row['folder'], "filename": row['filename'],
                "old": label, "new": pred_label, "conf": conf,
            })

    print(f"\nChecked {checked} images")
    print(f"Corrections: {len(corrections)}")
    print(f"Skipped (not adjacent): {skip_nonadj}")
    print(f"Skipped (low confidence): {skip_lowconf}")

    summary = Counter((c['old'], c['new']) for c in corrections)
    for (old, new), cnt in summary.most_common():
        print(f"  {old} -> {new}: {cnt}")

    if args.dry_run:
        print("\nDry run, not writing anything")
        return

    lookup = {(c['folder'], c['filename']): c['new'] for c in corrections}
    with open(args.output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            key = (row['folder'], row['filename'])
            if key in lookup:
                row['label'] = lookup[key]
                row['note'] = f"cleaned:{row.get('note', '')}"
            writer.writerow(row)

    print(f"Saved to {args.output_csv} ({len(corrections)} fixes)")


if __name__ == "__main__":
    main()
