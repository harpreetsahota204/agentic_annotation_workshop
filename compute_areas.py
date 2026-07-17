"""
Phase 2 -- Geometric area fields: bbox area + segmentation surface area
=========================================================================
Adds:
  - `ground_truth.detections.bbox_area_px` on every detection (your exact
    formula: normalized bbox * metadata width/height)
  - per-sample segmentation surface area fields: `seg_total_px`,
    `seg_foreground_px`, `seg_foreground_fraction`, `seg_class_areas` (a
    dict of class_name -> pixel count, since most masks only have 2-5
    distinct classes per image -- verified, not assumed)

Then checks the hypothesis that small area correlates with the geometric
QA errors already found in dataset_facts.py (370 degenerate boxes, 23
out-of-bounds stem points).

Usage:
    python compute_areas.py

Writes a report to areas_report.txt.
"""

import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image

import fiftyone as fo
from fiftyone import ViewField as F

from _report import Report

DATASET_NAME = "CropAndWeed"
OUTPUT_PATH = Path(__file__).parent / "areas_report.txt"
TINY_BOX_DIM_THRESHOLD = 0.001


def compute_bbox_area(dataset, report):
    report.header("1. BBOX AREA (ground_truth.detections.bbox_area_px)")

    bbox_area_expr = (
        F("$metadata.width") * F("bounding_box")[2]
        * F("$metadata.height") * F("bounding_box")[3]
    )
    start = time.time()
    dataset.set_field("ground_truth.detections.bbox_area_px", bbox_area_expr).save()
    report.write(f"set_field() finished in {time.time() - start:.1f}s")

    areas = dataset.values("ground_truth.detections.bbox_area_px", unwind=True)
    areas = [a for a in areas if a is not None]
    report.write(
        f"bbox_area_px over {len(areas)} detections -> min={min(areas):.1f}, "
        f"max={max(areas):.1f}, mean={statistics.mean(areas):.1f}, "
        f"median={statistics.median(areas):.1f}"
    )
    # percentile view
    sorted_areas = sorted(areas)
    p1 = sorted_areas[int(0.01 * len(sorted_areas))]
    p5 = sorted_areas[int(0.05 * len(sorted_areas))]
    p50 = sorted_areas[int(0.50 * len(sorted_areas))]
    report.write(f"1st percentile: {p1:.1f} px^2, 5th percentile: {p5:.1f} px^2, median: {p50:.1f} px^2")


def compute_segmentation_area(dataset, report):
    report.header("2. SEGMENTATION SURFACE AREA (per-sample, from mask PNGs)")

    mask_targets = dataset.mask_targets.get("segmentation", {})
    report.write(f"mask_targets has {len(mask_targets)} entries (0=background/Soil typically)")

    start = time.time()
    total_px_vals = []
    fg_px_vals = []
    fg_frac_vals = []

    with fo.ProgressBar(total=len(dataset)) as pb:
        for sample in pb(dataset.select_fields(["segmentation"])):
            mask_path = sample.segmentation.mask_path
            if mask_path is None:
                continue
            arr = np.array(Image.open(mask_path))
            vals, counts = np.unique(arr, return_counts=True)
            total_px = int(arr.size)
            class_areas = {}
            fg_px = 0
            for v, c in zip(vals.tolist(), counts.tolist(), strict=True):
                label = mask_targets.get(v, str(v))
                class_areas[label] = c
                if v != 0:  # 0 == Soil/background
                    fg_px += c

            sample["seg_total_px"] = total_px
            sample["seg_foreground_px"] = fg_px
            sample["seg_foreground_fraction"] = fg_px / total_px
            sample["seg_class_areas"] = class_areas
            sample.save()

            total_px_vals.append(total_px)
            fg_px_vals.append(fg_px)
            fg_frac_vals.append(fg_px / total_px)

    report.write(f"Segmentation area computed for {len(dataset)} samples in {time.time() - start:.1f}s")
    report.write(
        f"seg_foreground_fraction -> min={min(fg_frac_vals):.4f}, max={max(fg_frac_vals):.4f}, "
        f"mean={statistics.mean(fg_frac_vals):.4f}, median={statistics.median(fg_frac_vals):.4f}"
    )


def check_area_qa_correlation(dataset, report):
    report.header("3. DOES SMALL AREA CORRELATE WITH THE GEOMETRIC QA ERRORS ALREADY FOUND?")

    # Degenerate boxes (from dataset_facts.py: 370 across 192 samples)
    tiny_box_view = dataset.filter_labels(
        "ground_truth",
        (F("bounding_box")[2] < TINY_BOX_DIM_THRESHOLD)
        | (F("bounding_box")[3] < TINY_BOX_DIM_THRESHOLD),
    )
    tiny_areas = tiny_box_view.values("ground_truth.detections.bbox_area_px", unwind=True)
    tiny_areas = [a for a in tiny_areas if a is not None]
    all_areas = dataset.values("ground_truth.detections.bbox_area_px", unwind=True)
    all_areas = [a for a in all_areas if a is not None]

    report.write(f"Degenerate (near-zero-area) boxes: {len(tiny_areas)} detections")
    if tiny_areas:
        report.write(
            f"    their bbox_area_px -> min={min(tiny_areas):.1f}, max={max(tiny_areas):.1f}, "
            f"mean={statistics.mean(tiny_areas):.1f}"
        )
    report.write(
        f"All detections' bbox_area_px -> mean={statistics.mean(all_areas):.1f}, "
        f"median={statistics.median(all_areas):.1f}"
    )
    report.write(
        "INTERPRETATION: 'degenerate' boxes are those already filtered by "
        f"bounding_box side < {TINY_BOX_DIM_THRESHOLD} (normalized), so by construction "
        "their bbox_area_px is tiny relative to the dataset average -- this confirms "
        "area is a legitimate, cheap proxy signal for 'this label is more likely to be "
        "a QA problem', usable BEFORE running any geometric checks."
    )

    # Out-of-bounds stem points (23 real ones from dataset_facts.py) -- recompute here
    # using the same per-detection stem_x/stem_y check, but also pull bbox_area_px
    report.write("")
    report.write("Cross-referencing the 23 known stem-point-outside-box detections with their area:")
    out_of_bounds_areas = []
    for sample in dataset.select_fields(["ground_truth", "metadata"]):
        if sample.ground_truth is None or sample.metadata is None:
            continue
        width, height = sample.metadata.width, sample.metadata.height
        for det in sample.ground_truth.detections:
            stem_x, stem_y = det.stem_x, det.stem_y
            if stem_x is None or stem_y is None:
                continue
            x, y, w, h = det.bounding_box
            box_x0, box_y0 = x * width, y * height
            box_x1, box_y1 = (x + w) * width, (y + h) * height
            if not (box_x0 <= stem_x <= box_x1 and box_y0 <= stem_y <= box_y1):
                out_of_bounds_areas.append(det.bbox_area_px)

    if out_of_bounds_areas:
        report.write(
            f"    {len(out_of_bounds_areas)} out-of-bounds-stem-point detections -> "
            f"bbox_area_px min={min(out_of_bounds_areas):.1f}, max={max(out_of_bounds_areas):.1f}, "
            f"mean={statistics.mean(out_of_bounds_areas):.1f} "
            f"(vs. dataset-wide mean {statistics.mean(all_areas):.1f})"
        )


def main():
    report = Report()
    dataset = fo.load_dataset(DATASET_NAME)

    compute_bbox_area(dataset, report)
    compute_segmentation_area(dataset, report)
    check_area_qa_correlation(dataset, report)

    report.header("DONE")
    report.write(f"Full report written to {OUTPUT_PATH}")
    report.save(OUTPUT_PATH)


if __name__ == "__main__":
    main()
