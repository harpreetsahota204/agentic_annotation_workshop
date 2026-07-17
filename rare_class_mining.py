"""
Workshop script -- Rare-Class Mining Loop Verification
========================================================
Verifies, with real FiftyOne Brain runs, that the "compress -> embed -> mine
-> prioritize" funnel promised by the Annotation Curation workshop abstract
actually works on CropAndWeed, using `Black nightshade` (14 real instances
across 9 sessions) as the target rare class.

Framing: CropAndWeed is fully labeled, so there's no genuinely unlabeled pool
to mine. We simulate one honestly: pretend we only know about ONE seed sample
containing the species, mine the rest of the dataset via seeded similarity as
if it were unlabeled, then use the REAL ground truth (which we have, but a
genuinely unlabeled pool wouldn't) to grade the funnel's own recall -- same
"verify twice" discipline as dataset_facts.py.

Usage:
    python rare_class_mining.py

Writes a full report to rare_class_mining.txt.
"""

import time
import random
from pathlib import Path

import fiftyone as fo
import fiftyone.brain as fob
from fiftyone import ViewField as F

from _report import Report

DATASET_NAME = "CropAndWeed"
TARGET_CLASS = "Black nightshade"
OUTPUT_PATH = Path(__file__).parent / "rare_class_mining.txt"
SIM_BRAIN_KEY = "clip_sim_mining_demo"
SEED = 51


def main():
    random.seed(SEED)
    report = Report()
    dataset = fo.load_dataset(DATASET_NAME)

    report.header("0. FRAMING")
    report.write(
        f"CropAndWeed is fully labeled (111,953 real instances), so there's no "
        f"genuinely unlabeled pool to mine here. This script simulates one "
        f"honestly: pretend we only know about ONE seed sample containing "
        f"'{TARGET_CLASS}', mine the rest of the {len(dataset)}-image dataset via "
        f"seeded similarity as if it were unlabeled, then use the REAL ground "
        f"truth -- which we have, but a genuinely unlabeled pool wouldn't -- to "
        f"grade the funnel's own recall."
    )

    # ---- Ground truth, used ONLY for grading (not available in a real unlabeled pool) ----
    true_view = dataset.filter_labels("ground_truth", F("label") == TARGET_CLASS)
    true_ids = sorted(true_view.values("id"))
    report.header(f"GROUND TRUTH (grading only): '{TARGET_CLASS}'")
    report.write(f"Real samples containing '{TARGET_CLASS}': {len(true_ids)}")

    seed_id = true_ids[0]
    held_out_ids = set(true_ids[1:])
    report.write(f"Seed sample (the ONE we 'know about'): {seed_id}")
    report.write(f"Held-out true positives to try to recover: {len(held_out_ids)}")

    # ---- Stage 1: Embed (build once, reuse for compress AND mine) ----
    report.header("1. EMBED -- build a CLIP (modern vision backbone) similarity index")
    start = time.time()
    sim_index = fob.compute_similarity(
        dataset, model="clip-vit-base32-torch", brain_key=SIM_BRAIN_KEY
    )
    report.write(
        f"compute_similarity() with clip-vit-base32-torch finished in "
        f"{time.time() - start:.1f}s over {len(dataset)} images"
    )

    # ---- Stage 2: Compress (reusing the embeddings just built) ----
    report.header("2. COMPRESS -- exact + near-duplicate detection")
    start = time.time()
    dup_map = fob.compute_exact_duplicates(dataset)
    total_exact_dupes = sum(len(v) for v in dup_map.values())
    report.write(
        f"compute_exact_duplicates() finished in {time.time() - start:.1f}s -> "
        f"{len(dup_map)} duplicate groups, {total_exact_dupes} duplicate files"
    )

    start = time.time()
    near_dup_index = fob.compute_near_duplicates(
        dataset, similarity_index=sim_index, threshold=0.2
    )
    dup_ids = near_dup_index.duplicate_ids
    report.write(
        f"compute_near_duplicates() (reusing CLIP embeddings) finished in "
        f"{time.time() - start:.1f}s -> {len(dup_ids)} near-duplicate images flagged"
    )
    report.write(
        f"Pool size before compress: {len(dataset)}; after removing near-duplicates: "
        f"{len(dataset) - len(dup_ids)} ({len(dup_ids) / len(dataset):.1%} reduction)"
    )

    # ---- Stage 3: Mine via seeded similarity ----
    report.header("3. MINE -- seeded similarity search from the ONE known sample")
    recall_at_k = {}
    for k in (10, 25, 50, 100, 200):
        results = dataset.sort_by_similarity(seed_id, k=k, brain_key=SIM_BRAIN_KEY)
        result_ids = set(results.values("id"))
        recovered = held_out_ids & result_ids
        recall = len(recovered) / len(held_out_ids) if held_out_ids else 0
        recall_at_k[k] = (len(recovered), recall)
        report.write(
            f"Top-{k:>3} nearest neighbors of the seed: recovers "
            f"{len(recovered)}/{len(held_out_ids)} held-out true positives "
            f"(recall={recall:.0%})"
        )

    # ---- Stage 3b: Compare against random review of the same review budget ----
    report.header("3b. THE PUNCHLINE CHECK -- mining vs. random review, same budget")
    all_ids = dataset.values("id")
    for k, (found, recall) in recall_at_k.items():
        expected_random = k * len(held_out_ids) / len(all_ids)
        report.write(
            f"Reviewing {k} images: mining found {found} true positives "
            f"(recall={recall:.0%}); a random sample of {k} images would be "
            f"expected to find ~{expected_random:.2f} by chance"
        )

    # ---- Stage 4: Prioritize the top candidates ----
    report.header("4. PRIORITIZE -- representativeness + uniqueness among top-100 candidates")
    top_100 = dataset.sort_by_similarity(seed_id, k=100, brain_key=SIM_BRAIN_KEY)
    start = time.time()
    fob.compute_representativeness(top_100, representativeness_field="mining_representativeness")
    report.write(
        f"compute_representativeness() on top-100 candidates finished in "
        f"{time.time() - start:.1f}s"
    )
    start = time.time()
    fob.compute_uniqueness(top_100, uniqueness_field="mining_uniqueness")
    report.write(f"compute_uniqueness() on top-100 candidates finished in {time.time() - start:.1f}s")

    ranked = top_100.sort_by("mining_representativeness", reverse=True)
    ranked_ids = ranked.values("id")
    report.write("")
    report.write("Where do the real (held-out) true positives land in the priority ranking?")
    for tp_id in sorted(held_out_ids & set(ranked_ids)):
        rank = ranked_ids.index(tp_id) + 1
        report.write(f"    held-out true positive {tp_id} ranks #{rank} of 100 by representativeness")

    report.header("DONE")
    report.write(f"Full report written to {OUTPUT_PATH}")
    report.save(OUTPUT_PATH)


if __name__ == "__main__":
    main()
