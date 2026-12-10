# data_preparation.py
# Parses VIA VGG annotations and derives viewpoint labels from part-level polygons.
# The key idea: group parts into front/rear/left/right, compute polygon areas,
# and use area ratios to determine the viewpoint.

import json
import os
import csv
import logging
from pathlib import Path
from collections import Counter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# parts grouped by which side of the car they belong to
FRONT_PARTS = {
    "bonnet", "frontbumper", "frontws", "frontbumpergrille",
    "lowerbumpergrille", "leftheadlamp", "rightheadlamp",
    "leftfoglamp", "rightfoglamp", "headlightwasher", "logo",
    "partial_bonnet", "partial_frontbumper", "partial_frontws",
    "leftheadlampmissing", "frontbumpermissing",
}

REAR_PARTS = {
    "tailgate", "rearbumper", "rearws",
    "lefttaillamp", "righttaillamp",
    "leftbootlamp", "rightbootlamp",
    "partial_rearbumper", "partial_rearws",
}

LEFT_PARTS = {
    "leftfrontdoor", "leftreardoor", "leftfender", "leftqpanel",
    "leftorvm", "leftfrontdoorglass", "leftreardoorglass",
    "leftquarterglass", "leftrearventglass",
    "leftfrontdoorcladding", "leftreardoorcladding",
    "leftapillar", "leftbpillar", "leftcpillar",
    "leftroofside", "leftrunningboard", "leftwa",
    "partial_leftfender",
}

RIGHT_PARTS = {
    "rightfrontdoor", "rightreardoor", "rightfender", "rightqpanel",
    "rightorvm", "rightfrontdoorglass", "rightreardoorglass",
    "rightrearventglass",
    "rightapillar", "rightbpillar", "rightcpillar",
    "rightroofside", "rightrunningboard", "rightwa",
    "rightorvmbroken",
}

# these don't help figure out the viewpoint angle
NEUTRAL_PARTS = {
    "Roof", "doorhandle", "alloywheel", "tyre", "wheelcap",
    "antenna", "fuelcap", "wiper", "sensor", "namebadge",
    "footstep", "indicator", "Reflector", "towbarcover",
    "licenseplate",
}

DAMAGE_PARTS = {
    "scratch", "cracked", "shattered", "broken", "dirt",
    "bumperdent", "bumpertear", "clipsbroken", "sensordamage", "d2",
}

# precompute lowered versions for case-insensitive matching
_FRONT_LOWER = {p.lower() for p in FRONT_PARTS}
_REAR_LOWER = {p.lower() for p in REAR_PARTS}
_LEFT_LOWER = {p.lower() for p in LEFT_PARTS}
_RIGHT_LOWER = {p.lower() for p in RIGHT_PARTS}


def polygon_area(xs, ys):
    """Shoelace formula."""
    n = len(xs)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(area) / 2.0


def classify_viewpoint(front_area, rear_area, left_area, right_area,
                       side_ratio_threshold=0.10):
    total = front_area + rear_area + left_area + right_area
    if total == 0:
        return None, "no_annotated_parts"

    side_area = max(left_area, right_area)
    side_fraction = side_area / total
    is_left = left_area > right_area
    has_side = side_fraction > side_ratio_threshold

    end_diff = front_area - rear_area
    is_front = end_diff > 0

    if not has_side:
        if front_area == 0 and rear_area == 0:
            return None, "only_neutral_parts"
        return ("front" if is_front else "rear"), "pure_end_view"

    side_name = "left" if is_left else "right"
    end_name = "front" if is_front else "rear"
    return f"{end_name}{side_name}", "diagonal_view"


def parse_folder(folder_path):
    """Go through a folder's via_region_data.json and figure out viewpoint for each image."""
    json_path = os.path.join(folder_path, "via_region_data.json")
    if not os.path.exists(json_path):
        return []

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = []
    for _key, entry in data.items():
        filename = entry.get("filename", "")
        if not filename:
            continue

        regions = entry.get("regions", [])
        if not regions:
            continue

        front_area = rear_area = left_area = right_area = 0.0

        for region in regions:
            identity = region.get("region_attributes", {}).get("identity", "")
            if not identity:
                continue

            shape = region.get("shape_attributes", {})
            xs = shape.get("all_points_x", [])
            ys = shape.get("all_points_y", [])
            area = polygon_area(xs, ys)

            id_lower = identity.lower()
            if identity in FRONT_PARTS or id_lower in _FRONT_LOWER:
                front_area += area
            elif identity in REAR_PARTS or id_lower in _REAR_LOWER:
                rear_area += area
            elif identity in LEFT_PARTS or id_lower in _LEFT_LOWER:
                left_area += area
            elif identity in RIGHT_PARTS or id_lower in _RIGHT_LOWER:
                right_area += area
            # neutral/damage parts are just ignored

        label, note = classify_viewpoint(front_area, rear_area, left_area, right_area)

        image_path = os.path.join(folder_path, filename)
        results.append({
            "folder": os.path.basename(folder_path),
            "filename": filename,
            "label": label,
            "note": note,
            "image_exists": os.path.exists(image_path),
            "front_area": round(front_area, 1),
            "rear_area": round(rear_area, 1),
            "left_area": round(left_area, 1),
            "right_area": round(right_area, 1),
        })

    return results


def main():
    dataset_root = os.path.dirname(os.path.abspath(__file__))
    logger.info("Dataset root: %s", dataset_root)

    all_results = []
    folders = sorted([
        d for d in os.listdir(dataset_root)
        if os.path.isdir(os.path.join(dataset_root, d))
        and not d.startswith(".") and not d.startswith("__")
    ])
    logger.info("Found %d folders", len(folders))

    for folder_name in folders:
        folder_path = os.path.join(dataset_root, folder_name)
        results = parse_folder(folder_path)
        all_results.extend(results)
        if results:
            logger.info("  %s: %d images", folder_name, len(results))

    labeled = [r for r in all_results if r["label"] and r["image_exists"]]
    unlabeled = [r for r in all_results if r["label"] is None]
    missing = [r for r in all_results if not r["image_exists"]]

    print(f"\n{'='*50}")
    print(f"Total annotated: {len(all_results)}")
    print(f"Labeled:         {len(labeled)}")
    print(f"Ambiguous:       {len(unlabeled)}")
    print(f"Missing files:   {len(missing)}")

    label_counts = Counter(r["label"] for r in labeled)
    print("\nClass distribution:")
    for lbl in ["front", "frontleft", "frontright", "rear", "rearleft", "rearright"]:
        cnt = label_counts.get(lbl, 0)
        pct = cnt / len(labeled) * 100 if labeled else 0
        bar = "#" * int(pct / 2)
        print(f"  {lbl:<12s} {cnt:4d}  ({pct:5.1f}%)  {bar}")

    # write labels csv
    csv_path = os.path.join(dataset_root, "labels.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            "folder", "filename", "label", "note",
            "front_area", "rear_area", "left_area", "right_area",
        ])
        writer.writeheader()
        for r in labeled:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    print(f"\nWrote {len(labeled)} entries to {csv_path}")

    if unlabeled:
        unlabeled_path = os.path.join(dataset_root, "unlabeled_images.csv")
        with open(unlabeled_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                "folder", "filename", "note",
                "front_area", "rear_area", "left_area", "right_area",
            ])
            writer.writeheader()
            for r in unlabeled:
                writer.writerow({k: r[k] for k in writer.fieldnames})
        print(f"Wrote {len(unlabeled)} ambiguous entries to {unlabeled_path}")


if __name__ == "__main__":
    main()
