"""
Workshop script -- Rare-Class Mining Loop, Patch-Level
========================================================
Follow-up to rare_class_mining.py: whole-image CLIP similarity found ZERO of
8 held-out `Black nightshade` samples even in the top 200 nearest neighbors of
a known seed image. Hypothesis: a single small plant instance gets diluted in
a whole-image embedding of a busy field scene dominated by dozens of other
plants. This script tests patch-level embeddings instead -- mining individual
plant crops (`ground_truth` patches), not whole images -- capped to a bounded
subset (all 9 true-positive images + ~1,500 random others) to keep runtime
reasonable for a verification pass.

Usage:
    python rare_class_mining_patches.py

Writes a full report to rare_class_mining_patches.txt.
"""

import random
import time
from pathlib import Path

import fiftyone as fo
import fiftyone.brain as fob
from fiftyone import ViewField as F

from _report import Report

DATASET_NAME = "CropAndWeed"
TARGET_CLASS = "Black nightshade"
OUTPUT_PATH = Path(__file__).parent / "rare_class_mining_patches.txt"
SIM_BRAIN_KEY = "clip_patch_sim_mining_demo"
SEED = 51
N_BACKGROUND_SAMPLES = 1500


def main():
    random.seed(SEED)
    report = Report()
    dataset = fo.load_dataset(DATASET_NAME)

    true_view = dataset.filter_labels("ground_truth", F("label") == TARGET_CLASS)
    true_sample_ids = sorted(true_view.values("id"))

    report.header("0. FRAMING")
    report.write(
        f"Whole-image CLIP similarity (rare_class_mining.py) found 0/8 held-out "
        f"'{TARGET_CLASS}' samples even in the top 200 nearest neighbors. This "
        f"script tests the fix: embed individual plant PATCHES from "
        f"ground_truth, not whole images, so the rare species' own crop drives "
        f"its embedding instead of being diluted by everything else in a busy "
        f"field scene. Capped to {N_BACKGROUND_SAMPLES} background images plus "
        f"the {len(true_sample_ids)} true-positive images, to keep runtime "
        f"reasonable for a verification pass (patch-level embedding over the "
        f"full 111,953-instance dataset would take considerably longer)."
    )

    # Build a bounded pool: all true-positive images + random background images
    all_ids = dataset.values("id")
    other_ids = [i for i in all_ids if i not in set(true_sample_ids)]
    background_ids = random.sample(other_ids, min(N_BACKGROUND_SAMPLES, len(other_ids)))
    pool_ids = true_sample_ids + background_ids
    pool = dataset.select(pool_ids)
    report.write(f"Pool size: {len(pool)} images ({len(true_sample_ids)} true-positive + {len(background_ids)} background)")

    seed_sample_id = true_sample_ids[0]
    held_out_sample_ids = set(true_sample_ids[1:])

    # Identify the specific seed PATCH (the Black nightshade detection itself,
    # not just the image) to query from.
    seed_sample = dataset[seed_sample_id]
    seed_patch_id = next(
        d.id for d in seed_sample.ground_truth.detections if d.label == TARGET_CLASS
    )
    report.write(f"Seed image: {seed_sample_id}; seed patch (detection) id: {seed_patch_id}")
    report.write(f"Held-out true-positive images to try to recover: {len(held_out_sample_ids)}")

    # ---- Embed at the PATCH level ----
    report.header("1. EMBED -- CLIP similarity index over individual plant PATCHES")
    start = time.time()
    fob.compute_similarity(
        pool,
        patches_field="ground_truth",
        model="clip-vit-base32-torch",
        brain_key=SIM_BRAIN_KEY,
    )
    n_patches = pool.count("ground_truth.detections")
    report.write(
        f"compute_similarity() (patch-level CLIP) finished in {time.time() - start:.1f}s "
        f"over {n_patches} plant-instance patches across {len(pool)} images"
    )

    # ---- Mine via seeded similarity, at the patch level ----
    report.header("2. MINE -- seeded similarity search from the ONE known patch")
    patches_view = pool.to_patches("ground_truth")
    recall_at_k = {}
    for k in (10, 25, 50, 100, 200):
        results = patches_view.sort_by_similarity(seed_patch_id, k=k, brain_key=SIM_BRAIN_KEY)
        result_labels = results.values("ground_truth.label")
        result_sample_ids = results.values("sample_id")
        n_target_patches = sum(1 for label in result_labels if label == TARGET_CLASS)
        recovered_images = held_out_sample_ids & set(result_sample_ids)
        recall_at_k[k] = (n_target_patches, len(recovered_images))
        report.write(
            f"Top-{k:>3} nearest patches to the seed: {n_target_patches} are "
            f"actually '{TARGET_CLASS}' (from {len(recovered_images)}/"
            f"{len(held_out_sample_ids)} distinct held-out images)"
        )

    # ---- Punchline check: patch mining vs. random patch review, same budget ----
    report.header("3. THE PUNCHLINE CHECK -- patch mining vs. random review, same budget")
    total_patches = n_patches
    total_target_patches = sum(
        1 for label in patches_view.values("ground_truth.label") if label == TARGET_CLASS
    )
    for k, (found, _n_images) in recall_at_k.items():
        expected_random = k * total_target_patches / total_patches
        report.write(
            f"Reviewing {k} patches: mining found {found} true '{TARGET_CLASS}' "
            f"patches; a random sample of {k} patches would be expected to find "
            f"~{expected_random:.2f} by chance ({total_target_patches} true "
            f"patches out of {total_patches} total in the pool)"
        )

    report.header("DONE")
    report.write(f"Full report written to {OUTPUT_PATH}")
    report.save(OUTPUT_PATH)


if __name__ == "__main__":
    main()
