"""
Workshop script -- Rare-Class Mining Loop, Multi-Seed Follow-Up
==================================================================
Follow-up to rare_class_mining_patches.py: a single seed patch recovered only
2/8 held-out `Black nightshade` true positives in the top 200 nearest patches
(vs. ~0.13 expected by chance) -- real, but incomplete, because one seed can't
represent every visual "mode" of the species (growth stage, lighting,
occlusion). This script reuses the SAME persisted patch-level CLIP similarity
index (no re-embedding) and reruns the query with 3 diverse seeds instead of 1,
to test whether recall improves -- and to directly motivate the abstract's
"verify missed-mode clusters got covered" step.

Usage:
    python rare_class_mining_multiseed.py

Writes a full report to rare_class_mining_multiseed.txt.
"""

import random
from pathlib import Path

import fiftyone as fo
from fiftyone import ViewField as F

from _report import Report

DATASET_NAME = "CropAndWeed"
TARGET_CLASS = "Black nightshade"
OUTPUT_PATH = Path(__file__).parent / "rare_class_mining_multiseed.txt"
SIM_BRAIN_KEY = "clip_patch_sim_mining_demo"
SEED = 51
N_BACKGROUND_SAMPLES = 1500
N_SEEDS = 3


def main():
    random.seed(SEED)
    report = Report()
    dataset = fo.load_dataset(DATASET_NAME)

    true_view = dataset.filter_labels("ground_truth", F("label") == TARGET_CLASS)
    true_sample_ids = sorted(true_view.values("id"))

    # Reconstruct the exact same bounded pool used to build the persisted index
    all_ids = dataset.values("id")
    other_ids = [i for i in all_ids if i not in set(true_sample_ids)]
    background_ids = random.sample(other_ids, min(N_BACKGROUND_SAMPLES, len(other_ids)))
    pool_ids = true_sample_ids + background_ids
    pool = dataset.select(pool_ids)
    patches_view = pool.to_patches("ground_truth")

    report.header("0. FRAMING")
    report.write(
        f"Single-seed patch mining (rare_class_mining_patches.py) recovered "
        f"2/8 held-out true positives in the top-200 nearest patches. This "
        f"reuses the SAME persisted CLIP patch similarity index (brain key "
        f"'{SIM_BRAIN_KEY}', no re-embedding) and reruns the query with "
        f"{N_SEEDS} diverse seeds instead of 1."
    )

    seed_sample_ids = true_sample_ids[:N_SEEDS]
    held_out_sample_ids = set(true_sample_ids[N_SEEDS:])
    report.write(f"Seed images ({N_SEEDS}): {seed_sample_ids}")
    report.write(f"Held-out true positives to try to recover: {len(held_out_sample_ids)}")

    seed_patch_ids = []
    for sid in seed_sample_ids:
        sample = dataset[sid]
        patch_id = next(
            d.id for d in sample.ground_truth.detections if d.label == TARGET_CLASS
        )
        seed_patch_ids.append(patch_id)
    report.write(f"Seed patch (detection) IDs: {seed_patch_ids}")

    report.header(f"MINE -- seeded similarity search from {N_SEEDS} known patches")
    for k in (10, 25, 50, 100, 200):
        results = patches_view.sort_by_similarity(seed_patch_ids, k=k, brain_key=SIM_BRAIN_KEY)
        result_labels = results.values("ground_truth.label")
        result_sample_ids = results.values("sample_id")
        n_target_patches = sum(1 for label in result_labels if label == TARGET_CLASS)
        recovered_images = held_out_sample_ids & set(result_sample_ids)
        report.write(
            f"Top-{k:>3} nearest patches to {N_SEEDS} seeds: {n_target_patches} are "
            f"actually '{TARGET_CLASS}' (from {len(recovered_images)}/"
            f"{len(held_out_sample_ids)} distinct held-out images)"
        )

    report.header("COMPARISON: 1 seed vs. 3 seeds, same review budget (top-200)")
    report.write("1 seed  (rare_class_mining_patches.py): 2/8 held-out images recovered")
    single_k200 = patches_view.sort_by_similarity(seed_patch_ids, k=200, brain_key=SIM_BRAIN_KEY)
    recovered_3seed = held_out_sample_ids & set(single_k200.values("sample_id"))
    report.write(f"{N_SEEDS} seeds (this script):                  {len(recovered_3seed)}/{len(held_out_sample_ids)} held-out images recovered")

    report.header("DONE")
    report.write(f"Full report written to {OUTPUT_PATH}")
    report.save(OUTPUT_PATH)


if __name__ == "__main__":
    main()
