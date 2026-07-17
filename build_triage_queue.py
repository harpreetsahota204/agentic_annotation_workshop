"""
Phase 3 -- Inspect distributions, build triage views + lightweight queue
===========================================================================
Inspects the REAL representativeness/uniqueness distributions produced by
compute_foundation_embeddings.py for both CRADIOv4 and Qwen3-VL embeddings,
constructs concrete saved views from those distributions (not assumed
thresholds), and builds a tag-based (explainable, not an opaque composite
score) annotation-triage tiering that combines:
  - embedding-based outlier/typical signal (cradio + qwen representativeness
    and uniqueness)
  - bbox_area_px / seg_foreground_fraction (small area correlates with the
    geometric QA errors found in dataset_facts.py -- verified in
    compute_areas.py)
  - recording_set (a real but class-dependent free signal -- verified in
    recording_set_signal.py)

Usage:
    python build_triage_queue.py

Writes a report to triage_report.txt.
"""

import statistics
from pathlib import Path

import fiftyone as fo
from fiftyone import ViewField as F

from _report import Report

DATASET_NAME = "CropAndWeed"
OUTPUT_PATH = Path(__file__).parent / "triage_report.txt"


def field_stats(dataset, field, report, label=None):
    vals = [v for v in dataset.values(field) if v is not None]
    label = label or field
    report.write(
        f"{label} -> n={len(vals)}, min={min(vals):.4f}, max={max(vals):.4f}, "
        f"mean={statistics.mean(vals):.4f}, median={statistics.median(vals):.4f}, "
        f"stdev={statistics.stdev(vals):.4f}"
    )
    return vals


def percentile(vals, p):
    s = sorted(vals)
    idx = min(int(p * len(s)), len(s) - 1)
    return s[idx]


def inspect_distributions(dataset, report):
    report.header("1. INSPECT REAL DISTRIBUTIONS (both embedding spaces)")
    for prefix in ("cradio", "qwen"):
        report.write(f"\n--- {prefix} ---")
        field_stats(dataset, f"{prefix}_representativeness", report)
        field_stats(dataset, f"{prefix}_uniqueness", report)


def construct_triage_views(dataset, report):
    report.header("2. SAVED VIEWS FROM REAL VALUE DISTRIBUTIONS")

    view_specs = {}
    for prefix in ("cradio", "qwen"):
        rep_vals = [v for v in dataset.values(f"{prefix}_representativeness") if v is not None]
        uniq_vals = [v for v in dataset.values(f"{prefix}_uniqueness") if v is not None]
        rep_p25 = percentile(rep_vals, 0.25)
        rep_p75 = percentile(rep_vals, 0.75)
        uniq_p25 = percentile(uniq_vals, 0.25)
        uniq_p75 = percentile(uniq_vals, 0.75)
        report.write(
            f"{prefix}: representativeness p25={rep_p25:.4f} p75={rep_p75:.4f}; "
            f"uniqueness p25={uniq_p25:.4f} p75={uniq_p75:.4f}"
        )

        outliers = dataset.match(
            (F(f"{prefix}_representativeness") < rep_p25)
            & (F(f"{prefix}_uniqueness") > uniq_p75)
        )
        redundant = dataset.match(
            (F(f"{prefix}_representativeness") > rep_p75)
            & (F(f"{prefix}_uniqueness") < uniq_p25)
        )
        report.write(
            f"    outliers_{prefix} (low rep + high uniq): {len(outliers)} samples"
        )
        report.write(
            f"    redundant_typical_{prefix} (high rep + low uniq): {len(redundant)} samples"
        )
        view_specs[f"outliers_{prefix}"] = set(outliers.values("id"))
        view_specs[f"redundant_typical_{prefix}"] = set(redundant.values("id"))

        try:
            dataset.save_view(f"outliers_{prefix}", outliers, overwrite=True)
            dataset.save_view(f"redundant_typical_{prefix}", redundant, overwrite=True)
        except Exception as e:
            report.write(f"    (could not persist saved view: {e})")

    cross_model_outliers = view_specs["outliers_cradio"] & view_specs["outliers_qwen"]
    report.write(
        f"\nCROSS-MODEL AGREEMENT: {len(cross_model_outliers)} samples flagged as "
        f"outliers by BOTH CRADIOv4 and Qwen3-VL embeddings independently -- a "
        f"stronger signal than either alone"
    )
    if cross_model_outliers:
        cross_view = dataset.select(list(cross_model_outliers))
        try:
            dataset.save_view("outliers_cross_model", cross_view, overwrite=True)
        except Exception as e:
            report.write(f"    (could not persist saved view: {e})")

    return view_specs, cross_model_outliers


def build_triage_tiers(dataset, report, cross_model_outliers):
    report.header("3. LIGHTWEIGHT ANNOTATION TRIAGE TIERS (tag-based, explainable)")

    bbox_areas = dataset.values("ground_truth.detections.bbox_area_px", unwind=True)
    bbox_areas = [a for a in bbox_areas if a is not None]
    area_median = statistics.median(bbox_areas)
    report.write(f"Using dataset-wide bbox_area_px median ({area_median:.1f} px^2) as the small/large split")

    seg_frac_vals = [v for v in dataset.values("seg_foreground_fraction") if v is not None]
    seg_median = statistics.median(seg_frac_vals)
    report.write(f"Using dataset-wide seg_foreground_fraction median ({seg_median:.4f}) as the sparse/dense split")

    # Tier 1: cross-model outlier AND has at least one small detection AND sparse foreground
    small_detection_view = dataset.filter_labels(
        "ground_truth", F("bbox_area_px") < area_median
    )
    small_ids = set(small_detection_view.values("id"))
    sparse_view = dataset.match(F("seg_foreground_fraction") < seg_median)
    sparse_ids = set(sparse_view.values("id"))

    tier1_ids = cross_model_outliers & small_ids & sparse_ids
    tier1_relaxed_ids = cross_model_outliers & (small_ids | sparse_ids)

    # Tier 3 (safe to skip/sample lightly): redundant by BOTH models, and NOT small/sparse
    # (redundant_typical_<prefix> views were already computed and saved above)
    redundant_cradio = set(dataset.load_saved_view("redundant_typical_cradio").values("id")) \
        if "redundant_typical_cradio" in dataset.list_saved_views() else set()
    redundant_qwen = set(dataset.load_saved_view("redundant_typical_qwen").values("id")) \
        if "redundant_typical_qwen" in dataset.list_saved_views() else set()
    tier3_ids = redundant_cradio & redundant_qwen - small_ids - sparse_ids

    report.write(f"\nTier 1 (review FIRST -- cross-model outlier + small detection + sparse foreground): {len(tier1_ids)} samples")
    report.write(f"Tier 1, relaxed (cross-model outlier + EITHER small or sparse): {len(tier1_relaxed_ids)} samples")
    report.write(f"Tier 3 (safe to skip/sample lightly -- redundant by both models, not small/sparse): {len(tier3_ids)} samples")
    report.write(f"Everything else -> Tier 2 (normal priority): {len(dataset) - len(tier1_relaxed_ids) - len(tier3_ids)} samples")

    dataset.untag_samples(["triage_tier_1", "triage_tier_2", "triage_tier_3"])
    if tier1_relaxed_ids:
        dataset.select(list(tier1_relaxed_ids)).tag_samples("triage_tier_1")
    if tier3_ids:
        dataset.select(list(tier3_ids)).tag_samples("triage_tier_3")
    remaining_ids = set(dataset.values("id")) - tier1_relaxed_ids - tier3_ids
    if remaining_ids:
        dataset.select(list(remaining_ids)).tag_samples("triage_tier_2")

    report.write("\nTags applied to samples: triage_tier_1 / triage_tier_2 / triage_tier_3")
    report.write(f"Final tag counts: {dataset.count_sample_tags()}")


def main():
    report = Report()
    dataset = fo.load_dataset(DATASET_NAME)

    inspect_distributions(dataset, report)
    view_specs, cross_model_outliers = construct_triage_views(dataset, report)
    build_triage_tiers(dataset, report, cross_model_outliers)

    report.header("DONE")
    report.save(OUTPUT_PATH)


if __name__ == "__main__":
    main()
