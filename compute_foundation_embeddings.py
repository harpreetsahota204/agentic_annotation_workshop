"""
Phase 1 -- Foundation model embeddings + brain suite (CRADIOv4 + Qwen3-VL)
============================================================================
Computes whole-image embeddings on CropAndWeed using two foundation models
(CRADIOv4-H and Qwen3-VL-Embedding-2B), then runs the full FiftyOne Brain
suite -- visualization (3D UMAP), similarity, representativeness, and
uniqueness -- for each, reusing the same embeddings field (no re-embedding
per brain method).

Usage:
    python compute_foundation_embeddings.py [--stage STAGE]

Stages (run in order if omitted): cradio_embed, cradio_heatmap, qwen_embed,
qwen_text_query, brain_suite

Writes a running report to foundation_embeddings.txt (appended per stage so
partial progress survives if a later stage is slow/fails).
"""

import argparse
import time
from pathlib import Path

import fiftyone as fo
import fiftyone.brain as fob
import fiftyone.zoo as foz
from fiftyone import ViewField as F

DATASET_NAME = "CropAndWeed"
OUTPUT_PATH = Path(__file__).parent / "foundation_embeddings.txt"
TARGET_CLASS = "Black nightshade"

CRADIO_MODEL_NAME = "nv_labs/c-radio_v4-h"
QWEN_MODEL_NAME = "qwen3-vl-embedding-2b-torch"

CRADIO_EMB_FIELD = "cradio_embeddings"
QWEN_EMB_FIELD = "qwen_embeddings"


def log(text=""):
    print(text)
    with open(OUTPUT_PATH, "a") as f:
        f.write(text + "\n")


def stage_header(title):
    log("")
    log("=" * 80)
    log(title)
    log("=" * 80)


def stage_cradio_embed(dataset):
    stage_header("1. CRADIOv4-H WHOLE-IMAGE EMBEDDINGS (full dataset)")
    foz.register_zoo_model_source(
        "https://github.com/harpreetsahota204/CRADIOv4", overwrite=True
    )
    model = foz.load_zoo_model(CRADIO_MODEL_NAME)
    start = time.time()
    dataset.compute_embeddings(
        model, embeddings_field=CRADIO_EMB_FIELD, batch_size=32, num_workers=4
    )
    elapsed = time.time() - start
    log(f"CRADIOv4-H embeddings computed for {len(dataset)} samples in {elapsed:.1f}s "
        f"({len(dataset) / elapsed:.1f} samples/s)")
    sample = dataset.first()
    import numpy as np
    emb = np.array(sample[CRADIO_EMB_FIELD])
    log(f"Embedding dim: {emb.shape}")


def stage_cradio_heatmap(dataset):
    stage_header("2. CRADIOv4-H SPATIAL ATTENTION HEATMAPS (full dataset)")
    log(f"Computing spatial heatmaps for all {len(dataset)} samples -- no reason to "
        f"bound this to a subset now that whole-image embeddings are already done.")

    spatial_model = foz.load_zoo_model(
        CRADIO_MODEL_NAME,
        output_type="spatial",
        apply_smoothing=True,
        smoothing_sigma=1.51,
        feature_format="NCHW",
    )
    start = time.time()
    dataset.apply_model(spatial_model, "cradio_heatmap", batch_size=8, num_workers=4)
    elapsed = time.time() - start
    log(f"CRADIOv4-H spatial heatmaps computed for {len(dataset)} samples in {elapsed:.1f}s "
        f"({len(dataset) / elapsed:.1f} samples/s)")


def stage_qwen_embed(dataset):
    stage_header("3. QWEN3-VL-EMBEDDING-2B WHOLE-IMAGE EMBEDDINGS (full dataset)")
    model = foz.load_zoo_model(QWEN_MODEL_NAME)
    start = time.time()
    dataset.compute_embeddings(
        model, embeddings_field=QWEN_EMB_FIELD, batch_size=8, num_workers=2
    )
    elapsed = time.time() - start
    log(f"Qwen3-VL-Embedding-2B embeddings computed for {len(dataset)} samples in "
        f"{elapsed:.1f}s ({len(dataset) / elapsed:.1f} samples/s)")
    sample = dataset.first()
    import numpy as np
    emb = np.array(sample[QWEN_EMB_FIELD])
    log(f"Embedding dim: {emb.shape}")


def stage_qwen_text_query(dataset):
    stage_header("4. QWEN3-VL TEXT-PROMPT COLD-START MINING CHECK")
    true_view = dataset.filter_labels("ground_truth", F("label") == TARGET_CLASS)
    true_ids = set(true_view.values("id"))
    log(f"Ground truth (grading only): {len(true_ids)} samples contain '{TARGET_CLASS}'")

    try:
        fob.compute_similarity(
            dataset,
            embeddings=QWEN_EMB_FIELD,
            model=QWEN_MODEL_NAME,
            brain_key="qwen_sim_textquery_test",
        )
        query = "a small nightshade weed seedling with dark green oval leaves growing in soil"
        results = dataset.sort_by_similarity(query, k=50, brain_key="qwen_sim_textquery_test")
        result_ids = set(results.values("id"))
        recovered = true_ids & result_ids
        log(f"TEXT QUERY: {query!r}")
        log(f"Top-50 nearest images to this TEXT PROMPT (zero seed images used): "
            f"{len(recovered)}/{len(true_ids)} true '{TARGET_CLASS}' samples recovered")
        log("This is the cold-start claim: mining a rare class from a natural-language "
            "description alone, before a single labeled example exists.")
    except Exception as e:
        log(f"Text-prompt query FAILED with: {type(e).__name__}: {e}")
        log("Falling back: Qwen3-VL-Embedding may not register as a text-embeddable model "
            "for compute_similarity's `model=` passthrough the same way CLIP does -- noting "
            "this as a real finding, not assuming it would work.")


def stage_brain_suite(dataset):
    stage_header("5. BRAIN SUITE -- visualization (3D UMAP) + similarity + representativeness + uniqueness")
    for prefix, emb_field in (("cradio", CRADIO_EMB_FIELD), ("qwen", QWEN_EMB_FIELD)):
        log(f"\n--- {prefix} ({emb_field}) ---")

        start = time.time()
        fob.compute_visualization(
            dataset,
            embeddings=emb_field,
            method="umap",
            num_dims=3,
            brain_key=f"{prefix}_viz",
        )
        log(f"compute_visualization (UMAP, 3D) for {prefix}: {time.time() - start:.1f}s")

        start = time.time()
        fob.compute_similarity(dataset, embeddings=emb_field, brain_key=f"{prefix}_sim")
        log(f"compute_similarity for {prefix}: {time.time() - start:.1f}s")

        start = time.time()
        fob.compute_representativeness(
            dataset,
            embeddings=emb_field,
            representativeness_field=f"{prefix}_representativeness",
        )
        log(f"compute_representativeness for {prefix}: {time.time() - start:.1f}s")

        start = time.time()
        fob.compute_uniqueness(
            dataset, embeddings=emb_field, uniqueness_field=f"{prefix}_uniqueness"
        )
        log(f"compute_uniqueness for {prefix}: {time.time() - start:.1f}s")

        import statistics
        rep_vals = [v for v in dataset.values(f"{prefix}_representativeness") if v is not None]
        uniq_vals = [v for v in dataset.values(f"{prefix}_uniqueness") if v is not None]
        log(f"{prefix}_representativeness -> min={min(rep_vals):.4f} max={max(rep_vals):.4f} "
            f"mean={statistics.mean(rep_vals):.4f} median={statistics.median(rep_vals):.4f}")
        log(f"{prefix}_uniqueness -> min={min(uniq_vals):.4f} max={max(uniq_vals):.4f} "
            f"mean={statistics.mean(uniq_vals):.4f} median={statistics.median(uniq_vals):.4f}")


STAGES = {
    "cradio_embed": stage_cradio_embed,
    "cradio_heatmap": stage_cradio_heatmap,
    "qwen_embed": stage_qwen_embed,
    "qwen_text_query": stage_qwen_text_query,
    "brain_suite": stage_brain_suite,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=list(STAGES.keys()), default=None)
    args = parser.parse_args()

    dataset = fo.load_dataset(DATASET_NAME)

    if args.stage:
        STAGES[args.stage](dataset)
    else:
        for fn in STAGES.values():
            fn(dataset)

    log("\nDONE.")


if __name__ == "__main__":
    main()
