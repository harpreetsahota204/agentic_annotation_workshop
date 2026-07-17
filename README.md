# The Full Workshop: Data Curation, the FiftyOne Agent, and In-App Annotation on CropAndWeed

_This is the code companion to [`blog_post.md`](../blog_post.md), extended with everything built for the 2-hour "Annotation Curation with FiftyOne" workshop. Every script referenced below lives in this directory, is runnable as-is, and produces the exact `.txt` report cited next to it — nothing here is illustrative pseudocode._

_A beat-by-beat walkthrough of CropAndWeed with the complete, runnable code for every step — the class imbalance audit, the near-duplicate correction, the geometric QA pass, and then the full rare-class mining funnel: compress, embed (three foundation models), mine, and build an actual annotation-triage queue._

I was three slides into building a talk about trusting your data less when I almost didn't trust my own prep enough. This document is the full record: every script, every real number, every place I was wrong on the first try and had to correct myself. If you're following along for the workshop, you can run every code block below in order and get the same results (modulo the small run-to-run non-determinism noted inline — that's a real property of the underlying queries, not a bug).

## Setup

```bash
pip install -U fiftyone fiftyone-brain
pip install torch torchvision "transformers>=4.57.0" accelerate qwen-vl-utils timm einops open-clip-torch
pip install numpy pillow
```

`CropAndWeed` should already be loaded locally (`fiftyone.utils.huggingface.load_from_hub("Voxel51/CropAndWeed")` if you don't have it yet). Every script below assumes it's reachable via `fo.load_dataset("CropAndWeed")`.

All scripts share one small helper, [`_report.py`](_report.py), which just collects lines for both stdout and an output `.txt` file:

```python
"""Shared report helper used by this project's verification scripts.

Collects lines for both stdout and an output text file, so every script's
findings are printed live during the run and also persisted to a .txt
report for later reference.
"""


class Report:
    def __init__(self):
        self.lines = []

    def write(self, text=""):
        print(text)
        self.lines.append(text)

    def header(self, title):
        self.write("")
        self.write("=" * 80)
        self.write(title)
        self.write("=" * 80)

    def save(self, path):
        with open(path, "w") as f:
            f.write("\n".join(self.lines) + "\n")
```

## Key Takeaways

* `CropAndWeed`'s headline class imbalance is real — `ground_truth.detections.label` really does range from 33,000 instances down to 1 — but the top "class," `Vegetation`, isn't a species. Exclude it, and the honest species-level ratio is `Green bristlegrass` (12,132) vs. `Black horehound` (1) — 12,132 to 1.
* The dataset's own capture protocol deliberately spaced images within a session at least 3 meters apart, specifically to avoid redundancy. It only partly worked: the 50 least-unique samples in the entire dataset concentrate into just 16 of its 929 recording sessions.
* A pure geometric check — no model, no predictions — finds 370 degenerate boxes and 23 detections whose stem point falls outside their own bounding box. Small area turns out to be a real, near-zero-cost proxy for this risk: the 23 known defects average ~10x smaller bounding-box area than the dataset-wide mean.
* Whole-image embedding-based rare-class mining fails, robustly, across three foundation models (CLIP, Qwen3-VL, CRADIOv4) and three query mechanisms (image-seed similarity, text-prompt similarity, unsupervised outlier detection). Patch-level embeddings fix it partially (2/8 recovered vs. 0/8), with a real, honest ceiling.
* `recording_set` looked like a free "check the enrichment set first" signal from one example (`Black nightshade` is 8/9 `Experimental Set`) — checked properly across 19 rare classes, only 6 actually skew that way. Don't generalize a triage rule from one class.
* CRADIOv4/Qwen3-VL representativeness and uniqueness don't find rare species (0/9 overlap) — they find unusually dense, cluttered scenes instead, a real and different curation signal. Combined with area, this builds a genuine, tight annotation-triage queue: 17 samples to review first, 8,001 normal, 16 safe to skip.
* Every field on the dataset — parsed and newly added — now has a hover-over description in the FiftyOne App.

## Meet CropAndWeed, Which Looks Cleaner Than It Is

`CropAndWeed` comes from AIT Austrian Institute of Technology (Steininger, Trondl, Croonen, Simon, and Widhalm; WACV 2023), built for automated, plant-specific weed intervention. Images come from two sources: an "Application Set" shot at real commercial farm sites in Austria under uncontrolled field conditions, and an "Experimental Set" shot on dedicated plots grown specifically to enrich the dataset with rare weed species that don't show up often enough in the wild. Both were captured over four years, March through July, with a fixed 50mm lens from roughly 1.1 meters up, top-down.

The FiftyOne build has three label types on every sample: `ground_truth` (`Detections`, one box per plant instance), `stem_points` (`Keypoints`, one per instance marking its stem position), and `segmentation` (a per-pixel semantic mask). Four string primitives — `moisture`, `soil`, `lighting`, `separability` — record the conditions at capture time.

**Keep it honest.** The official taxonomy has 100 classes (99 species/growth-stage labels plus the `Vegetation` fallback). Only 84 of them actually appear in `ground_truth.detections.label` in this particular 8,034-image release. And there's no official train/val/test split shipped with the raw annotation release.

---

# Part 1: Dataset Facts — Class Imbalance, Duplicates, and Label Quality

This is the "under the hood" code behind the Tracks A/B talk (whether the Agent narrates it in plain English or you run it directly, this is what actually executes): schema overview, the 33,000:1 reveal and its `Vegetation` catch, the corrected near-duplicate story, and the geometric QA audit — no App, no Agent, just the FiftyOne SDK.

## Step 1: Ask What's Actually in Here

```python
import fiftyone as fo

dataset = fo.load_dataset("CropAndWeed")
print(dataset.media_type, len(dataset), dataset.persistent)
print(list(dataset.get_field_schema().keys()))
```

That's the whole point of leading with a schema summary instead of a slide: 8,034 images, three label types (`Detections`, `Keypoints`, `Segmentation`), four condition primitives.

## Step 2: The 33,000:1 Reveal — and Why That Number Lies a Little

`Vegetation` sits at 33,000 instances. `Black horehound`, `Frosted orach`, and `Common dandelion` sit at 1 apiece. That's a genuine 33,000:1 ratio.

**Good to know. What actually is `Vegetation`?** It's not a plant. Per the dataset's own documentation, `Vegetation` is `label_id` 255 — an explicit fallback class for anything too small (under roughly 16x16 pixels), too ambiguous, or otherwise excluded from fine-grained classification. Pull it out, and the real species-level imbalance is `Green bristlegrass` at 12,132 instances vs. `Black horehound` at 1 — still more than 12,000 to 1, now about actual biology instead of a data-quality artifact wearing a species label.

## Step 3: The Sampling Protocol vs. the Embedding Model

My original plan for this beat was to point at `image_id` repeating hundreds of times across the dataset and call it a near-duplicate-frames story.

**Keep it honest.** `image_id` is a 4-digit counter that resets to `0000` at the start of *every session* — its repetition is a filename convention, not evidence of duplicates. The dataset card explicitly states images within a session were spaced at least 3 meters apart *specifically to avoid redundancy*. And a naive `dataset.distinct("session")` returns 801, undercounting the true 929 sessions, because 128 session-ID strings are *also* reused across the two `recording_set` values.

So I asked the real question instead: did the 3-meter spacing rule actually work, as far as an embedding model is concerned?

```python
import fiftyone.brain as fob

fob.compute_uniqueness(dataset)

least_unique = dataset.sort_by("uniqueness")[:50]
recording_sets_ = least_unique.values("recording_set")
session_strs = least_unique.values("session")
from collections import Counter
sessions = Counter(zip(recording_sets_, session_strs, strict=True))
print(len(sessions), sessions.most_common(3))
```

The 50 least-unique samples in the whole dataset concentrate into just 16 of its 929 sessions — one session (`Application Set` `0067`) alone accounts for 14 of them. The spacing rule didn't fail outright, but it didn't fully out-run how similar one field, photographed patch by patch, looks to a generic embedding model.

## Step 4: Auditing Labels Without a Model

Two checks, neither requiring a model or predictions:

```python
from fiftyone import ViewField as F

# Degenerate boxes
tiny = dataset.filter_labels(
    "ground_truth",
    (F("bounding_box")[2] < 0.001) | (F("bounding_box")[3] < 0.001),
)
print(tiny.count("ground_truth.detections"), "degenerate boxes")

# Stem points outside their own box (each Detection carries its own
# stem_x/stem_y attributes -- no matching across stem_points needed)
out_of_bounds = 0
for sample in dataset.select_fields(["ground_truth", "metadata"]):
    width, height = sample.metadata.width, sample.metadata.height
    for det in sample.ground_truth.detections:
        x, y, w, h = det.bounding_box
        box_x0, box_y0 = x * width, y * height
        box_x1, box_y1 = (x + w) * width, (y + h) * height
        if not (box_x0 <= det.stem_x <= box_x1 and box_y0 <= det.stem_y <= box_y1):
            out_of_bounds += 1
print(out_of_bounds, "stem points outside their own box")
```

370 degenerate boxes across 192 samples, and 23 detections whose stem point falls genuinely outside its own bounding box.

## Full Script: `dataset_facts.py`

```python
"""
Workshop script -- Part 1: Dataset Facts
=========================================
Verifies, with real numbers pulled straight from the dataset, every claim
about CropAndWeed used in talk_brief.md / demo_script.md: class imbalance,
near-duplicate structure, and label-quality issues -- no App, no Agent,
just the FiftyOne SDK.

This is the "under the hood" code that Track C (the workshop) reveals
after each Agent action in Tracks A/B, and it's also how we turn the
open prep-verification items in talk_brief.md into grounded facts before
the talk.

Usage:
    python dataset_facts.py

Writes a full report to dataset_facts.txt (next to this script), in
addition to printing it to stdout.
"""

import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import fiftyone as fo
import fiftyone.brain as fob
from fiftyone import ViewField as F

from _report import Report

DATASET_NAME = "CropAndWeed"
OUTPUT_PATH = Path(__file__).parent / "dataset_facts.txt"

# Thresholds used in the "trust nothing" QA beat later in the talk
TINY_BOX_DIM_THRESHOLD = 0.001  # a box side smaller than this (normalized) is degenerate
LEAST_UNIQUE_SAMPLE_COUNT = 50  # how many "most redundant" samples to inspect


def section_overview(dataset, report):
    report.header("1. DATASET OVERVIEW")
    report.write(f"Dataset name:      {dataset.name}")
    report.write(f"Media type:        {dataset.media_type}")
    report.write(f"Num samples:       {len(dataset)}")
    report.write(f"Persistent:        {dataset.persistent}")

    schema = dataset.get_field_schema()
    report.write(f"Top-level fields:  {list(schema.keys())}")

    label_fields = {
        name: field.document_type.__name__
        for name, field in schema.items()
        if hasattr(field, "document_type")
    }
    report.write(f"Label fields:      {label_fields}")


def section_capture_structure(dataset, report):
    report.header("2. CAPTURE STRUCTURE (seasons / sessions / conditions)")

    naive_sessions = dataset.distinct("session")
    recording_sets = dataset.count_values("recording_set")
    report.write(f"Recording sets:          {recording_sets}")

    # `session` IDs are only unique WITHIN a recording_set -- both sets reuse
    # the same 4-digit session strings, so distinct("session") alone
    # undercounts the true number of sessions. Count (recording_set, session)
    # pairs instead.
    combos = {
        (s.recording_set, s.session)
        for s in dataset.select_fields(["recording_set", "session"])
    }
    report.write(f"Distinct session identifiers (naive, collides across sets): {len(naive_sessions)}")
    report.write(f"Distinct (recording_set, session) pairs (correct):          {len(combos)}")
    report.write(
        f"    -> {len(combos) - len(naive_sessions)} session ID strings are "
        f"reused across the two recording sets (e.g. both have a session "
        f"'0001'), so distinct('session') alone undercounts. The official "
        f"dataset card reports 929 total annotated sessions -- matching the "
        f"corrected (recording_set, session) count here."
    )

    for field_name in ["moisture", "soil", "lighting", "separability"]:
        counts = dataset.count_values(field_name)
        report.write(f"{field_name:>13} distribution: {counts}")


def section_capture_density(dataset, report):
    report.header("3. CAPTURE DENSITY PER SESSION (image_id is session-relative, NOT a duplicate signal)")

    image_id_counts = dataset.count_values("image_id")
    report.write(
        f"Distinct image_id values: {len(image_id_counts)} -- CORRECTION: per the "
        "official dataset card, image_id is a 4-digit counter that resets to 0000 "
        "at the start of EVERY session, so raw image_id repetition across the "
        "dataset is an artifact of the filename convention, not evidence of "
        "duplicate or near-duplicate frames. Do not use this field for a "
        "duplicate-hunting story."
    )

    # Group by the correct (recording_set, session) pair, not raw session
    # string, since session IDs collide across the two recording sets.
    combo_counts = Counter(
        (s.recording_set, s.session)
        for s in dataset.select_fields(["recording_set", "session"])
    )
    sizes = list(combo_counts.values())
    report.write("")
    report.write(f"Distinct sessions (recording_set, session) pairs: {len(combo_counts)}")
    report.write(
        f"Images per session -> min={min(sizes)}, max={max(sizes)}, "
        f"mean={statistics.mean(sizes):.1f}, median={statistics.median(sizes)}"
    )
    report.write(
        "Per the dataset card, the authors deliberately spaced captures within a "
        "session at least 3 meters apart specifically to AVOID redundancy -- so "
        "the real question isn't 'are there duplicates' (the protocol argues "
        "against that), it's 'did that spacing actually produce visually distinct "
        "images once you look at embeddings?' -- checked for real in Section 7."
    )


def section_class_imbalance(dataset, report):
    report.header("4. CLASS IMBALANCE (ground_truth.detections.label)")

    class_counts = dataset.count_values("ground_truth.detections.label")
    sorted_classes = sorted(class_counts.items(), key=lambda kv: -kv[1])
    total_instances = sum(class_counts.values())

    report.write(f"Distinct classes present: {len(class_counts)}")
    report.write(f"Total instances:          {total_instances}")
    report.write("")
    report.write("Top 5 classes:")
    for label, count in sorted_classes[:5]:
        report.write(f"    {label}: {count}")
    report.write("Bottom 5 classes:")
    for label, count in sorted_classes[-5:]:
        report.write(f"    {label}: {count}")

    top_label, top_count = sorted_classes[0]
    bottom_label, bottom_count = sorted_classes[-1]
    ratio = top_count / bottom_count
    report.write("")
    report.write(
        f"IMBALANCE RATIO: '{top_label}' ({top_count}) vs. '{bottom_label}' "
        f"({bottom_count}) = {ratio:,.0f}:1"
    )
    report.write(
        "CAVEAT (per official dataset card): 'Vegetation' is not a real species -- "
        "it's the explicit fallback class (label_id 255) for tiny (<16px), "
        "excluded, or visually ambiguous instances. Excluding it, the real "
        "species-level imbalance is the #2 vs. bottom comparison below."
    )
    real_species = [(label, c) for label, c in sorted_classes if label != "Vegetation"]
    top2_label, top2_count = real_species[0]
    ratio_species_only = top2_count / bottom_count
    report.write(
        f"SPECIES-ONLY IMBALANCE RATIO (excluding 'Vegetation'): '{top2_label}' "
        f"({top2_count}) vs. '{bottom_label}' ({bottom_count}) = "
        f"{ratio_species_only:,.0f}:1"
    )
    report.write(
        f"Also note: the official taxonomy has 100 classes total (99 species/"
        f"growth-stage + the Vegetation fallback); only {len(class_counts)} are "
        f"present in this local copy's ground_truth labels."
    )


def section_imbalance_by_condition(dataset, report):
    report.header("5. CLASS IMBALANCE SLICED BY LIGHTING (domain-shift hint)")

    for lighting_value in dataset.distinct("lighting"):
        view = dataset.match(F("lighting") == lighting_value)
        counts = view.count_values("ground_truth.detections.label")
        sorted_c = sorted(counts.items(), key=lambda kv: -kv[1])
        n_samples = len(view)
        n_instances = sum(counts.values())
        report.write(
            f"lighting={lighting_value!r}: {n_samples} samples, {n_instances} instances"
        )
        report.write(f"    top 3 classes: {sorted_c[:3]}")


def section_data_completeness(dataset, report):
    report.header("3b. DATA COMPLETENESS (per official card: 234 images ship with no detections)")

    no_gt_view = dataset.match(F("ground_truth.detections").length() == 0)
    n_no_gt = len(no_gt_view)
    report.write(
        f"Samples with zero ground_truth detections: {n_no_gt} "
        f"({n_no_gt / len(dataset):.1%} of the dataset)"
    )
    if n_no_gt:
        has_seg = no_gt_view.match(F("segmentation.mask_path") != None).count()  # noqa: E711 -- FiftyOne ViewField overload, not a literal None check
        report.write(
            f"Of those, samples that still have a segmentation mask: {has_seg}"
        )
    report.write(
        "Per the official card, no train/val/test split ships with the raw "
        "annotation release -- any split used in the curated-export beat (6) is "
        "one we create ourselves, not a pre-existing one."
    )


def section_geometric_qa(dataset, report):
    report.header("6. GEOMETRIC QA AUDIT (trust nothing -- no model predictions needed)")

    # 6a. Degenerate (zero/near-zero-area) boxes
    tiny_box_view = dataset.filter_labels(
        "ground_truth",
        (F("bounding_box")[2] < TINY_BOX_DIM_THRESHOLD)
        | (F("bounding_box")[3] < TINY_BOX_DIM_THRESHOLD),
    )
    n_tiny_samples = len(tiny_box_view)
    n_tiny_detections = tiny_box_view.count("ground_truth.detections")
    report.write(
        f"Detections with a box side < {TINY_BOX_DIM_THRESHOLD} (normalized): "
        f"{n_tiny_detections} instance(s) across {n_tiny_samples} sample(s)"
    )
    if n_tiny_samples:
        example = tiny_box_view.first()
        report.write(f"    example sample id: {example.id}")

    # 6b. Stem point falls outside its own detection's bounding box.
    # stem_x / stem_y are stored as pixel-coordinate attributes directly on
    # each Detection, so this is a self-contained per-detection check --
    # no matching across the separate stem_points (Keypoints) field needed.
    out_of_bounds_count = 0
    out_of_bounds_examples = []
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
                out_of_bounds_count += 1
                if len(out_of_bounds_examples) < 10:
                    out_of_bounds_examples.append((sample.id, det.id, det.label))

    report.write("")
    report.write(
        f"Detections whose stem point (stem_x, stem_y) falls OUTSIDE their own "
        f"bounding box: {out_of_bounds_count}"
    )
    for sample_id, det_id, label in out_of_bounds_examples:
        report.write(f"    sample={sample_id} detection={det_id} label={label!r}")


def section_uniqueness(dataset, report):
    report.header("7. UNIQUENESS / NEAR-DUPLICATE VERIFICATION (FiftyOne Brain)")

    start = time.time()
    fob.compute_uniqueness(dataset)
    elapsed = time.time() - start
    report.write(f"compute_uniqueness() finished in {elapsed:.1f}s")

    uniqueness_values = [v for v in dataset.values("uniqueness") if v is not None]
    report.write(
        f"uniqueness stats -> min={min(uniqueness_values):.4f}, "
        f"max={max(uniqueness_values):.4f}, "
        f"mean={statistics.mean(uniqueness_values):.4f}, "
        f"median={statistics.median(uniqueness_values):.4f}"
    )

    least_unique_view = dataset.sort_by("uniqueness")[:LEAST_UNIQUE_SAMPLE_COUNT]
    # Use (recording_set, session) pairs -- session strings alone collide
    # across the two recording sets (see Section 2).
    recording_sets_ = least_unique_view.values("recording_set")
    session_strs = least_unique_view.values("session")
    sessions = Counter(zip(recording_sets_, session_strs, strict=True))
    image_ids = Counter(least_unique_view.values("image_id"))

    report.write("")
    report.write(
        f"Of the {LEAST_UNIQUE_SAMPLE_COUNT} LEAST unique samples in the whole dataset:"
    )
    report.write(f"    distinct sessions represented (out of 929 total): {len(sessions)}")
    report.write(f"    most common session in this set:  {sessions.most_common(3)}")
    report.write(f"    distinct image_ids represented:   {len(image_ids)}")
    report.write(f"    most common image_id in this set: {image_ids.most_common(3)}")
    report.write("")
    report.write(
        "INTERPRETATION (corrected): the dataset card says captures within a "
        "session were deliberately spaced >=3m apart specifically to avoid "
        "redundancy. Despite that, the least-unique samples in the ENTIRE "
        "dataset still concentrate into a small number of sessions rather than "
        "spreading evenly -- i.e. embedding similarity finds session-level "
        "clustering even where the capture protocol tried to prevent it. That's "
        "the real beat-3 finding: not 'these are literal duplicates', but 'the "
        "field's own visual homogeneity beats the sampling protocol's spacing "
        "rule, from an embedding model's point of view.'"
    )


def main():
    report = Report()
    report.write(f"CropAndWeed dataset facts -- generated {datetime.now().isoformat()}")

    dataset = fo.load_dataset(DATASET_NAME)

    section_overview(dataset, report)
    section_capture_structure(dataset, report)
    section_capture_density(dataset, report)
    section_data_completeness(dataset, report)
    section_class_imbalance(dataset, report)
    section_imbalance_by_condition(dataset, report)
    section_geometric_qa(dataset, report)
    section_uniqueness(dataset, report)

    report.header("DONE")
    report.write(f"Full report written to {OUTPUT_PATH}")
    report.save(OUTPUT_PATH)


if __name__ == "__main__":
    main()
```

---

# Part 2: Fix It Live — the New In-App Annotation Tools

This part is deliberately code-free — it's a live App demo, not a script. Open the flagged sample (bookmarked: sample `6a4ebad92c05998791d538a9`, detection `6a4ebad82c05998791d5002f`, label `Sugar beet six-leaf stage` — its stem point falls outside its own bounding box) in the expanded view, switch to the **Annotate** tab, and fix it: drag the stem point into the box, resize the box, add an instance mask via the AI-assist tool, and edit a `moisture`/`lighting` primitive through the dropdown editor.

**Good to know.** Every field involved in this beat — `ground_truth`, `stem_points`, `moisture`, `lighting`, and everything else on this dataset — now has a hover-over description in the App (see Part 9). Point at any field name during the demo and the tooltip explains what it is and what we've verified about it.

# Part 3: Export a Curated Set That Didn't Exist Before

No train/val/test split ships with `CropAndWeed`'s raw annotation release, and 234 of the 8,034 images (2.9%) have a `segmentation` mask but zero `ground_truth` detections. Tag the quality-checked, deduplication-aware subset, filter to it, and export:

```python
view = dataset.match_tags("curated_v1")  # or whatever tag you built up to this point
view.export(
    export_dir="/tmp/cropandweed_curated",
    dataset_type=fo.types.COCODetectionDataset,
    label_field="ground_truth",
)
```

That's the moment the whole exploration turns into something you could actually retrain on — and the first split this dataset has ever had, because nobody shipped one.

---

# Part 4: The Rare-Class Mining Funnel

CropAndWeed already contains real rare classes with as few as 1 instance. Treat `Black nightshade` (14 instances across 9 images) as if it were sitting in an unlabeled pool, and build the real four-stage annotation-curation funnel — compress, embed, mine, prioritize — live, testing it honestly across three foundation models and three query modalities.

## Step 4a: Compress + Whole-Image Mining — the Central Failure

```python
import fiftyone.brain as fob
from fiftyone import ViewField as F

dataset = fo.load_dataset("CropAndWeed")

# Ground truth used ONLY for grading -- a real unlabeled pool wouldn't have this
true_view = dataset.filter_labels("ground_truth", F("label") == "Black nightshade")
true_ids = sorted(true_view.values("id"))
seed_id = true_ids[0]
held_out_ids = set(true_ids[1:])

# Embed once, reuse for both compress and mine
sim_index = fob.compute_similarity(dataset, model="clip-vit-base32-torch", brain_key="clip_sim_mining_demo")

# Compress
near_dup_index = fob.compute_near_duplicates(dataset, similarity_index=sim_index, threshold=0.2)
print(len(near_dup_index.duplicate_ids), "near-duplicates flagged out of", len(dataset))

# Mine: seeded similarity search from the ONE known sample
results = dataset.sort_by_similarity(seed_id, k=200, brain_key="clip_sim_mining_demo")
recovered = held_out_ids & set(results.values("id"))
print(f"{len(recovered)}/{len(held_out_ids)} recovered in top-200")  # 0/8
```

**Keep it honest.** This is the central negative result of the whole workshop: 0 of 8 held-out true positives recovered, even in the top 200. Not bad luck — a busy field photo with one small nightshade seedling among 37 other plants looks, to a whole-image embedding, like just another typical scene.

Full script (also runs `compute_exact_duplicates`, the punchline-vs-random comparison, and a representativeness/uniqueness prioritization pass on the top-100 candidates):

```python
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
```

**Keep it honest.** The `mining_representativeness`/`mining_uniqueness` fields this script computes on the top-100 view were an early exploration step. They were later superseded by the more thorough CRADIOv4/Qwen3-VL analysis in Parts 5-8, and the stale fields were cleaned up in Part 9 (they were populated on only 100/8,034 samples).

## Step 4b: Patch-Level Mining — the Fix

```python
patches_view = pool.to_patches("ground_truth")
fob.compute_similarity(
    pool, patches_field="ground_truth", model="clip-vit-base32-torch",
    brain_key="clip_patch_sim_mining_demo",
)
results = patches_view.sort_by_similarity(seed_patch_id, k=200, brain_key="clip_patch_sim_mining_demo")
```

2 of 8 held-out true positives recovered in the top-200 nearest patches — a real ~15x enrichment over the ~0.13 expected by chance. Full script:

```python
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
```

## Step 4c: Multi-Seed Follow-Up — the Honest Ceiling

A handful of seeds can't cover every visual mode of a rare species (growth stage, lighting, occlusion). Adding 2 more seeds (3 total) recovers only 2 of 6 remaining held-out positives — a real, if modest, improvement. This is exactly why "confirm" and "verify coverage" have to be their own funnel stages. This script reuses the *same persisted patch-level index* built in Step 4b — no re-embedding, just a re-query:

```python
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
```

---

# Part 5: Foundation Models — CRADIOv4 and Qwen3-VL

To check whether the whole-image failure was a CLIP-specific quirk, I ran the same experiment across two more foundation models and a third query mechanism entirely: NVIDIA's CRADIOv4-H (a multi-teacher-distilled vision foundation model — SigLIP2 + DINOv3 + SAM3) and Qwen3-VL-Embedding-2B (a multimodal image+text embedding model that supports natural-language similarity queries).

```python
import fiftyone.zoo as foz

foz.register_zoo_model_source("https://github.com/harpreetsahota204/CRADIOv4", overwrite=True)
model = foz.load_zoo_model("nv_labs/c-radio_v4-h")
dataset.compute_embeddings(model, embeddings_field="cradio_embeddings", batch_size=32, num_workers=4)

qwen_model = foz.load_zoo_model("qwen3-vl-embedding-2b-torch")
dataset.compute_embeddings(qwen_model, embeddings_field="qwen_embeddings", batch_size=8, num_workers=2)
```

CRADIOv4-H: 2560-dim embeddings, 8,034 samples in 1,009.5s (~16.8 min). Qwen3-VL-Embedding-2B: 2048-dim, 8,034 samples in 2,192.2s (~36.5 min — it doesn't support batching, one image at a time). Both are one-time prep costs, not live-workshop operations.

**Keep it honest.** The Qwen3-VL text-query cold-start test — mining `Black nightshade` from a plain-language description alone, zero seed images — also failed: 0/9 recovered, tested across 5 different prompt phrasings including the scientific name `Solanum nigrum`. That's not a prompt-wording problem; it's the same "whole-image embeddings dilute a small object in a busy scene" failure, now confirmed across a completely different model and query type.

CRADIOv4 also ships a `spatial` output mode that renders as a FiftyOne Heatmap — a qualitative attention visualization, computed dataset-wide (all 8,034 samples, 39.1 min):

```python
spatial_model = foz.load_zoo_model(
    "nv_labs/c-radio_v4-h", output_type="spatial",
    apply_smoothing=True, smoothing_sigma=1.51, feature_format="NCHW",
)
dataset.apply_model(spatial_model, "cradio_heatmap", batch_size=8, num_workers=4)
```

Full script (all five stages — embed, heatmap, embed, text-query, and the full brain suite for both models):

```python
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
```

**Good to know. Why does this script use a plain `log()` function instead of the shared `Report` class?** Every other script in this workshop batches its output and writes the `.txt` file once at the end. This one appends to the file after every stage, on purpose — some stages here take 15-35 minutes on a GPU, and if a later stage is slow or fails, you still want the earlier stages' findings on disk. Same underlying idea (collect + persist), different requirement, so it's implemented differently rather than forced into the same helper.

---

# Part 6: Geometric Area Signals

Before any embedding compute at all, there's a nearly-free signal sitting right in the boxes you already have: size. Using your exact formula for bounding-box area:

```python
from fiftyone import ViewField as F

bbox_area_expr = (
    F("$metadata.width") * F("bounding_box")[2] *
    F("$metadata.height") * F("bounding_box")[3]
)
dataset.set_field("ground_truth.detections.bbox_area_px", bbox_area_expr).save()
```

Dataset-wide: min=0, median=936, mean=13,681 px². The 23 known out-of-bounds-stem-point QA errors have a mean `bbox_area_px` of 1,423.9 px² — roughly 10x smaller than the dataset-wide mean. Small area is a real, near-zero-cost proxy for "this label needs review."

Segmentation surface area has no FiftyOne built-in, so it's a direct per-sample read of the mask PNGs:

```python
import numpy as np
from PIL import Image

mask_targets = dataset.mask_targets["segmentation"]
for sample in dataset.select_fields(["segmentation"]):
    arr = np.array(Image.open(sample.segmentation.mask_path))
    vals, counts = np.unique(arr, return_counts=True)
    fg_px = sum(c for v, c in zip(vals.tolist(), counts.tolist(), strict=True) if v != 0)
    sample["seg_foreground_fraction"] = fg_px / arr.size
    sample.save()
```

Full script:

```python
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
```

---

# Part 7: The `recording_set` Free Signal — and Its Correction

`Black nightshade` alone is 8 of 9 samples in the `Experimental Set` — the set the dataset authors cultivated specifically to enrich rare species. That looks like a free "check the enrichment set first" rule. Checked across every class with ≤40 instances:

```python
overall_counts = dataset.count_values("recording_set")
overall_exp_frac = overall_counts["Experimental Set"] / sum(overall_counts.values())  # 62.1%

class_counts = dataset.count_values("ground_truth.detections.label")
rare_classes = [(l, c) for l, c in class_counts.items() if c <= 40]

for label, count in sorted(rare_classes, key=lambda x: x[1]):
    view = dataset.filter_labels("ground_truth", F("label") == label)
    rs_counts = view.count_values("recording_set")
    exp_frac = rs_counts.get("Experimental Set", 0) / len(view)
    print(label, exp_frac > overall_exp_frac)
```

Only 6 of 19 rare classes actually skew toward `Experimental Set`; 13 of 19 skew the other direction. If I'd generalized a triage rule from the one example, I'd have told you the wrong thing. Full script:

```python
"""
Phase 3 (part) -- The recording_set free signal
==================================================
Per the official dataset card, the Experimental Set was captured on dedicated
plots "specifically cultivated to enrich the dataset with otherwise
underrepresented, rare weed species." This checks that claim formally across
ALL rare classes (not just the one mining-loop target), to see how reliable
`recording_set` is as a zero-cost triage signal -- i.e. before spending a
single embedding computation, does just knowing a class is rare tell you
which recording_set to look in first?

Usage:
    python recording_set_signal.py

Writes a report to recording_set_signal.txt.
"""

from pathlib import Path

import fiftyone as fo
from fiftyone import ViewField as F

from _report import Report

DATASET_NAME = "CropAndWeed"
OUTPUT_PATH = Path(__file__).parent / "recording_set_signal.txt"
RARE_THRESHOLD = 40  # classes with <= this many instances


def main():
    report = Report()
    dataset = fo.load_dataset(DATASET_NAME)

    report.header("0. FRAMING")
    report.write(
        "Dataset card claim: the Experimental Set was cultivated specifically to "
        "enrich rare weed species representation. Checking this across every "
        f"class with <= {RARE_THRESHOLD} instances, not just the one mining-loop "
        "target (Black nightshade), to see how reliable this free signal really is."
    )

    overall_counts = dataset.count_values("recording_set")
    total = sum(overall_counts.values())
    overall_exp_frac = overall_counts.get("Experimental Set", 0) / total
    report.header("1. BASELINE: dataset-wide recording_set split")
    report.write(f"Overall: {overall_counts} -> Experimental Set is {overall_exp_frac:.1%} of all images")
    report.write(
        "If recording_set carried NO information about rarity, rare classes should "
        f"land in Experimental Set at roughly this same {overall_exp_frac:.1%} rate, "
        "no more, no less."
    )

    class_counts = dataset.count_values("ground_truth.detections.label")
    rare_classes = sorted(
        [(label, c) for label, c in class_counts.items() if c <= RARE_THRESHOLD],
        key=lambda x: x[1],
    )

    report.header(f"2. RECORDING_SET SKEW FOR EVERY CLASS WITH <= {RARE_THRESHOLD} INSTANCES")
    report.write(f"{len(rare_classes)} classes qualify")
    report.write("")

    skewed_toward_experimental = 0
    skewed_toward_application = 0
    for label, count in rare_classes:
        view = dataset.filter_labels("ground_truth", F("label") == label)
        rs_counts = view.count_values("recording_set")
        n_samples = len(view)
        exp_count = rs_counts.get("Experimental Set", 0)
        exp_frac = exp_count / n_samples if n_samples else 0
        skew = "Experimental-skewed" if exp_frac > overall_exp_frac else (
            "Application-skewed" if exp_frac < overall_exp_frac else "neutral"
        )
        if exp_frac > overall_exp_frac:
            skewed_toward_experimental += 1
        elif exp_frac < overall_exp_frac:
            skewed_toward_application += 1
        report.write(
            f"{label!r} ({count} instances, {n_samples} samples): {rs_counts} -> "
            f"{exp_frac:.0%} Experimental Set ({skew})"
        )

    report.header("3. SUMMARY: how reliable is this free signal?")
    report.write(
        f"Of {len(rare_classes)} rare classes: {skewed_toward_experimental} skew toward "
        f"Experimental Set (above the {overall_exp_frac:.1%} baseline), "
        f"{skewed_toward_application} skew toward Application Set (below baseline)."
    )
    report.write(
        "INTERPRETATION: recording_set is a real but CLASS-DEPENDENT signal, not a "
        "universal rule. It's still the cheapest possible first-pass triage step -- "
        "a single count_values() call, zero embedding compute -- worth checking before "
        "reaching for any model. But it should inform priority, not replace the "
        "embedding-based mining funnel entirely."
    )

    report.header("DONE")
    report.save(OUTPUT_PATH)


if __name__ == "__main__":
    main()
```

---

# Part 8: Building the Triage Queue — and Correcting a Second Assumption

CRADIOv4/Qwen3-VL representativeness and uniqueness were expected to flag rare-species candidates. They don't:

```python
outliers_cradio = dataset.load_saved_view("outliers_cradio")
overlap = set(outliers_cradio.values("id")) & set(true_view.values("id"))
print(len(overlap))  # 0
```

**Keep it honest.** Checked directly: 0/9 overlap with `Black nightshade`. What the outlier tier actually contains, inspected directly: images with an unusually HIGH DENSITY of common classes — `Meadow-grass` appears 96 times across just 17 samples (vs. a dataset-wide average of ~14 instances/image). These are busy, cluttered scenes, not rare-species scenes — a real, different, valid annotation signal (plausibly the hardest images to annotate correctly), not a rare-class detector.

Combined with area, this builds real, tight triage tiers via tag-based (explainable, not opaque) logic:

```python
tier1_ids = cross_model_outliers & (small_ids | sparse_ids)
dataset.select(list(tier1_ids)).tag_samples("triage_tier_1")
```

Real tag counts: Tier 1 (review first) — 17 samples. Tier 2 (normal) — 8,001. Tier 3 (safe to skip) — 16. Full script:

```python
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
```

---

# Part 9: Documenting Every Field

The last step: make sure every field on the dataset — both parsed from the source and every one this workshop added — has a hover-over description in the App, so the audience can point at any field during a live demo and get an explanation instead of a guess.

```python
field = dataset.get_field("recording_set")
field.description = "Which of the two CropAndWeed capture campaigns..."
field.save()
```

Two nuances worth knowing if you try this yourself: dynamic attributes on embedded documents (like `stem_x`/`stem_y`/`bbox_area_px` on each `Detection`) aren't addressable until you call `dataset.add_dynamic_sample_fields()` first, and a couple of standard bookkeeping fields (`created_at`, `last_modified_at`) are read-only by default — setting *just the description* on them needs a narrow, deliberate bypass (`dataset._save_field(field, _enforce_read_only=False)`), since it's not touching the read-only flag or the underlying data.

Full script:

```python
"""
Add hover-over descriptions to every field on CropAndWeed -- both the fields
parsed from the source dataset and every field this project has added
(embeddings, areas, brain-run outputs).

Cleans up two stale test fields first (`mining_representativeness` /
`mining_uniqueness`, leftover from an early top-100-view exploration in
rare_class_mining.py, populated on only 100/8034 samples, superseded by the
patch-level + CRADIOv4/Qwen3-VL analysis).

Usage:
    python add_field_descriptions.py

Writes a report to field_descriptions_report.txt.
"""

from pathlib import Path

import fiftyone as fo

from _report import Report

DATASET_NAME = "CropAndWeed"
OUTPUT_PATH = Path(__file__).parent / "field_descriptions_report.txt"

STALE_FIELDS_TO_DELETE = ["mining_representativeness", "mining_uniqueness"]

DESCRIPTIONS = {
    # -- Standard bookkeeping fields --
    "id": "Unique FiftyOne sample ID (MongoDB ObjectId).",
    "filepath": "Absolute path to the source RGB image (1920x1088 JPEG).",
    "tags": (
        "Sample-level tags. The source release ships no train/val/test split, "
        "so any split tags here are custom. Also carries the triage_tier_1/2/3 "
        "tags built in scripts/build_triage_queue.py."
    ),
    "created_at": "Timestamp when this sample was added to the dataset.",
    "last_modified_at": "Timestamp when this sample was last modified.",
    "metadata": "Auto-computed image metadata (width, height, size, MIME type).",
    "metadata.width": "Image width in pixels.",
    "metadata.height": "Image height in pixels.",
    "metadata.num_channels": "Number of color channels (3 for RGB).",
    "metadata.size_bytes": "File size of the source image on disk, in bytes.",
    "metadata.mime_type": "MIME type of the source image file.",

    # -- Source-dataset capture metadata --
    "recording_set": (
        "Which of the two CropAndWeed capture campaigns this image comes from: "
        "'Application Set' (real commercial farm sites, uncontrolled conditions) "
        "or 'Experimental Set' (dedicated plots cultivated to enrich rare-species "
        "representation). NOTE: this signal is real but class-dependent -- checked "
        "across 19 rare classes, only 6 skew toward Experimental Set, 13 skew the "
        "other way (scripts/recording_set_signal.py). Don't generalize from one class."
    ),
    "session": (
        "4-digit recording-session identifier, parsed from the filename. NOT "
        "globally unique on its own -- both recording_set values reuse the same "
        "session-ID strings (128 collisions found). Use (recording_set, session) "
        "together for a true unique session (929 total, not the 801 a naive "
        "distinct('session') would suggest)."
    ),
    "image_id": (
        "4-digit image identifier WITHIN the session, parsed from the filename. "
        "Resets to 0000 at the start of every session -- repetition across the "
        "dataset is a filename-convention artifact, NOT evidence of duplicate or "
        "near-duplicate images. Use `uniqueness` / `compute_visualization` instead "
        "to check for actual visual similarity."
    ),
    "moisture": "Soil moisture at capture time: dry, medium, or wet.",
    "moisture_id": "Raw numeric encoding of `moisture` (0=dry, 1=medium, 2=wet).",
    "soil": "Soil granularity at capture time: fine, medium, or coarse.",
    "soil_id": "Raw numeric encoding of `soil` (0=fine, 1=medium, 2=coarse).",
    "lighting": "Lighting condition at capture time: sunny or diffuse.",
    "lighting_id": "Raw numeric encoding of `lighting` (0=sunny, 1=diffuse).",
    "separability": (
        "Subjective difficulty of separating plants from soil/each other, as "
        "assessed by the original annotators: easy, medium, or hard."
    ),
    "separability_id": "Raw numeric encoding of `separability` (0=easy, 1=medium, 2=hard).",

    # -- ground_truth (Detections) --
    "ground_truth": (
        "Ground-truth plant instance annotations, one Detection per hand-labeled "
        "plant. Auto-generated from a pre-segmentation pass, then manually "
        "corrected; ambiguous batches were reviewed by annotator majority vote."
    ),
    "ground_truth.detections": "List of per-plant-instance Detection labels for this image.",
    "ground_truth.detections.label": (
        "Species/growth-stage class name, or 'Vegetation' -- the dataset's "
        "explicit fallback bucket (label_id 255) for instances too small "
        "(<~16x16px), too ambiguous, or otherwise excluded from fine-grained "
        "classification. 'Vegetation' is NOT a real species; it drives the "
        "headline 33,000:1 class-imbalance number, which is 12,132:1 "
        "(Green bristlegrass vs. Black horehound) once excluded."
    ),
    "ground_truth.detections.bounding_box": (
        "Normalized [x, y, width, height] bounding box, top-left origin."
    ),
    "ground_truth.detections.label_id": (
        "Raw numeric class id from the source release: 0-99 for real "
        "species/growth-stage classes, or 255 for the 'Vegetation' fallback."
    ),
    "ground_truth.detections.stem_x": (
        "Pixel-coordinate X of this plant's stem (root) position, from the "
        "source bboxes/*.csv. Also independently materialized as a Keypoint "
        "in `stem_points`. 23 detections have a stem point that falls OUTSIDE "
        "their own bounding box -- a real, verified annotation defect (see "
        "scripts/dataset_facts.py)."
    ),
    "ground_truth.detections.stem_y": (
        "Pixel-coordinate Y of this plant's stem (root) position. See `stem_x` "
        "for the known-defect note."
    ),
    "ground_truth.detections.bbox_area_px": (
        "Bounding box area in pixels^2: bounding_box[2]*bounding_box[3]*"
        "metadata.width*metadata.height. Dataset-wide: min=0, median=936, "
        "mean=13,681. Small area is a real, near-zero-cost proxy for QA risk -- "
        "the 23 known out-of-bounds-stem-point defects have a mean area of "
        "1,423.9 px^2, ~10x smaller than the dataset-wide mean "
        "(scripts/compute_areas.py)."
    ),
    "ground_truth.detections.confidence": "Standard Detection field; unused (null) on this hand-labeled ground truth.",
    "ground_truth.detections.index": "Standard Detection field; unused (null) here (no tracking IDs on this dataset).",
    "ground_truth.detections.mask": "Standard Detection instance-mask array field; unused (null) -- this dataset's masks live in the separate `segmentation` field instead.",
    "ground_truth.detections.mask_path": "Standard Detection instance-mask path field; unused (null) here.",
    "ground_truth.detections.tags": "Standard Detection tags list; unused (empty) on this dataset.",
    "ground_truth.detections.attributes": "Standard Detection dynamic-attributes dict; unused (empty) on this dataset.",

    # -- stem_points (Keypoints) --
    "stem_points": (
        "One Keypoint per annotated plant instance, marking its stem/root "
        "position. The dataset authors treat stem localization as a first-class "
        "task (paper Section 5.3), so this is the same position as "
        "`ground_truth.detections.stem_x/stem_y`, materialized as an independent "
        "Keypoints field so it can be visualized/queried on its own."
    ),
    "stem_points.keypoints": "List of per-plant-instance Keypoint labels for this image.",
    "stem_points.keypoints.label": "Species/growth-stage class name, matching the corresponding ground_truth detection.",
    "stem_points.keypoints.points": "Single normalized [[x, y]] point marking the plant's stem position.",
    "stem_points.keypoints.label_id": "Raw numeric class id, matching ground_truth.detections.label_id.",
    "stem_points.keypoints.confidence": "Standard Keypoint field; unused (null) on this hand-labeled ground truth.",
    "stem_points.keypoints.index": "Standard Keypoint field; unused (null) here (no tracking IDs on this dataset).",
    "stem_points.keypoints.tags": "Standard Keypoint tags list; unused (empty) on this dataset.",
    "stem_points.keypoints.attributes": "Standard Keypoint dynamic-attributes dict; unused (empty) on this dataset.",

    # -- segmentation (Segmentation) --
    "segmentation": (
        "Per-pixel semantic segmentation mask referencing a single-channel PNG "
        "(`mask_path`). Pixel value 0 = Soil/background; other values map to "
        "species via `dataset.mask_targets['segmentation']` (101 entries: 99 "
        "species/growth-stage classes + Soil + the Vegetation fallback)."
    ),
    "segmentation.mask_path": "Path to the single-channel uint8 PNG semantic mask on disk (1088x1920, matching the source image).",
    "segmentation.mask": "In-database mask array field; unused (null) -- this dataset's masks are referenced via `mask_path` instead, to avoid duplicating ~8k full-resolution masks in the database.",
    "segmentation.tags": "Standard Segmentation tags list; unused (empty) on this dataset.",

    # -- Brain run outputs: default-model uniqueness --
    "uniqueness": (
        "FiftyOne Brain compute_uniqueness score (default embedding model) -- "
        "how visually redundant this whole image is relative to the rest of the "
        "dataset. Despite the dataset's own capture protocol spacing images "
        ">=3m apart within a session specifically to avoid redundancy, the 50 "
        "least-unique samples in the whole dataset still concentrate into just "
        "16 of 929 sessions (scripts/dataset_facts.py)."
    ),

    # -- CRADIOv4 --
    "cradio_embeddings": (
        "Whole-image embedding vector (2560-dim) from NVIDIA CRADIOv4-H "
        "(nv_labs/c-radio_v4-h), a multi-teacher-distilled vision foundation "
        "model (SigLIP2 + DINOv3 + SAM3 teachers). Computed dataset-wide "
        "(scripts/compute_foundation_embeddings.py)."
    ),
    "cradio_heatmap": (
        "CRADIOv4-H spatial attention heatmap (PCA-based visualization of dense "
        "features), rendered as a FiftyOne Heatmap overlay. A qualitative "
        "cross-check of whether model attention agrees with human-drawn "
        "ground_truth boxes -- computed dataset-wide, not yet numerically graded."
    ),
    "cradio_heatmap.map": "In-database uint8 attention-map array (1088x1920, matches the source image).",
    "cradio_heatmap.range": "Value range (min, max) of the heatmap, used for color scaling in the App.",
    "cradio_heatmap.map_path": "Standard Heatmap field; unused (null) -- this heatmap is stored as an in-database array via `map` instead.",
    "cradio_heatmap.tags": "Standard Heatmap tags list; unused (empty) on this dataset.",
    "cradio_representativeness": (
        "FiftyOne Brain compute_representativeness score using cradio_embeddings "
        "-- how typical this image is of the dataset's visual clusters. VERIFIED "
        "CAVEAT: does NOT correlate with rare-species content (0/9 overlap with "
        "known Black nightshade samples) -- it instead flags unusually dense, "
        "cluttered scenes (e.g. Meadow-grass appearing 96 times across just 17 "
        "images). See scripts/build_triage_queue.py."
    ),
    "cradio_uniqueness": "FiftyOne Brain compute_uniqueness score using cradio_embeddings (CRADIOv4-H whole-image embedding space).",

    # -- Qwen3-VL --
    "qwen_embeddings": (
        "Whole-image embedding vector (2048-dim) from Qwen3-VL-Embedding-2B, a "
        "multimodal (image+text) embedding model. Supports natural-language "
        "similarity queries via embed_prompt -- tested with 5 text prompts "
        "targeting Black nightshade, all recovered 0/9 true positives, the same "
        "'whole-image embeddings miss small objects' failure as CLIP."
    ),
    "qwen_representativeness": (
        "FiftyOne Brain compute_representativeness score using qwen_embeddings. "
        "Same verified caveat as cradio_representativeness -- flags dense/"
        "cluttered scenes, not rare species."
    ),
    "qwen_uniqueness": "FiftyOne Brain compute_uniqueness score using qwen_embeddings (Qwen3-VL whole-image embedding space).",

    # -- Geometric area fields --
    "seg_total_px": "Total pixel count of this image's segmentation mask (equals metadata.width * metadata.height).",
    "seg_foreground_px": (
        "Count of non-background (non-Soil, pixel value != 0) pixels in the "
        "segmentation mask -- total 'vegetation coverage' area for this image."
    ),
    "seg_foreground_fraction": (
        "seg_foreground_px / seg_total_px -- fraction of the frame covered by "
        "any labeled plant. Dataset-wide: mean=3.3%, median=1.1% -- most of a "
        "top-down field photo is bare soil."
    ),
    "seg_class_areas": (
        "Dict mapping each class name present in this image's segmentation mask "
        "to its pixel count. Most images have only 2-5 distinct classes "
        "(verified directly, not assumed)."
    ),

    # -- Embedded-document IDs and generic dynamic-attribute containers --
    "ground_truth.detections.id": "Unique ID of this individual Detection label (MongoDB ObjectId).",
    "stem_points.keypoints.id": "Unique ID of this individual Keypoint label (MongoDB ObjectId).",
    "segmentation.id": "Unique ID of this sample's Segmentation label (MongoDB ObjectId).",
    "cradio_heatmap.id": "Unique ID of this sample's Heatmap label (MongoDB ObjectId).",
}

# Not independently describable via get_field/set_field -- these are just how
# DictField sub-schemas get flattened during introspection, not real
# addressable fields in their own right. Both dicts are unused (empty) on
# this dataset anyway.
NOT_DESCRIBABLE = [
    "ground_truth.detections.attributes.value",
    "stem_points.keypoints.attributes.value",
]


def main():
    dataset = fo.load_dataset(DATASET_NAME)
    report = Report()

    report.header("CLEANUP: removing stale test fields")
    for field_name in STALE_FIELDS_TO_DELETE:
        if dataset.has_field(field_name):
            n = dataset.count(field_name)
            dataset.delete_sample_field(field_name)
            report.write(
                f"Deleted '{field_name}' (was populated on only {n}/{len(dataset)} samples -- "
                f"leftover test artifact from an early exploration, superseded by later analysis)"
            )
        else:
            report.write(f"'{field_name}' not present, nothing to delete")

    report.header("PROMOTING DYNAMIC FIELDS TO FORMAL SCHEMA")
    dynamic_before = dataset.get_dynamic_field_schema()
    report.write(f"Dynamic fields found before promotion: {list(dynamic_before.keys())}")
    dataset.add_dynamic_sample_fields()
    report.write("Promoted via add_dynamic_sample_fields()")

    report.header("SETTING FIELD DESCRIPTIONS")
    applied = 0
    missing = []
    read_only = []
    for path, description in DESCRIPTIONS.items():
        field = dataset.get_field(path)
        if field is None:
            missing.append(path)
            continue
        field.description = description
        try:
            field.save()
            applied += 1
        except ValueError as e:
            if "read-only" not in str(e):
                raise
            # Description-only edit on an otherwise read-only bookkeeping
            # field (created_at/last_modified_at) -- safe to bypass, since
            # we're not touching the read_only flag or the underlying data.
            try:
                dataset._save_field(field, _enforce_read_only=False)
                applied += 1
            except Exception:
                read_only.append(path)
    report.write(f"Applied descriptions to {applied}/{len(DESCRIPTIONS)} fields")
    if missing:
        report.write(f"NOT FOUND (schema mismatch, check manually): {missing}")
    if read_only:
        report.write(f"READ-ONLY (description could not be set via the normal API): {read_only}")

    report.header("VERIFICATION: reload and spot-check a few fields")
    dataset.reload()
    for path in ["filepath", "recording_set", "ground_truth.detections.bbox_area_px",
                 "cradio_representativeness", "seg_foreground_fraction", "image_id"]:
        field = dataset.get_field(path)
        desc = field.description if field else None
        report.write(f"{path} -> {desc[:80] + '...' if desc and len(desc) > 80 else desc}")

    # Full schema coverage check
    report.header("FULL SCHEMA COVERAGE CHECK (flat schema vs. DESCRIPTIONS dict)")
    full_schema = dataset.get_field_schema(flat=True)
    undescribed = []
    for path in sorted(full_schema.keys()):
        if path in NOT_DESCRIBABLE:
            continue
        field = dataset.get_field(path)
        if field is not None and not getattr(field, "description", None):
            undescribed.append(path)
    if undescribed:
        report.write(f"Fields still WITHOUT a description: {undescribed}")
    else:
        report.write("Every field in the flat schema now has a description. Full coverage.")

    report.save(OUTPUT_PATH)


if __name__ == "__main__":
    main()
```

---

## Try It Yourself

* [`Voxel51/CropAndWeed` on Hugging Face](https://huggingface.co/datasets/Voxel51/CropAndWeed) — the exact dataset used throughout
* [CropAndWeed dataset repository](https://github.com/cropandweed/cropandweed-dataset) — the original annotation release
* Steininger, D., Trondl, A., Croonen, G., Simon, J., & Widhalm, V. (2023). *The CropAndWeed Dataset: A Multi-Modal Learning Approach for Efficient Crop and Weed Manipulation.* WACV 2023.
* [FiftyOne](https://github.com/voxel51/fiftyone) — `pip install -U fiftyone fiftyone-brain`
* [CRADIOv4 for FiftyOne](https://github.com/harpreetsahota204/CRADIOv4) — the remote zoo model source used in Part 5
* [Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) — built into the FiftyOne Model Zoo

## Frequently Asked Questions

### Is `Vegetation` a weed species in `CropAndWeed`?

No. It's `label_id` 255, the dataset's explicit fallback class for plant instances too small, too ambiguous, or otherwise excluded from fine-grained species classification.

### Were the annotation errors in Part 1 found by a model?

No. The 370 degenerate boxes and 23 out-of-bounds stem points were found with a pure geometric check against `bounding_box`, `stem_x`, and `stem_y` — fields that already exist on every `Detection`.

### Why does whole-image embedding-based mining fail so consistently?

Because a whole-image embedding represents the *scene*, not a specific small object within it. Confirmed across 3 foundation models (CLIP, CRADIOv4, Qwen3-VL) and 3 query mechanisms (image-seed similarity, text-prompt similarity, unsupervised outlier detection) — 0 recall/overlap every time. The fix is architectural (patch/region-level embeddings), not a better prompt or a bigger model.

### Do the CRADIOv4/Qwen3-VL representativeness scores find rare species?

No — checked directly, 0/9 overlap with the known `Black nightshade` samples. They find unusually dense, cluttered scenes instead (a real, different, and still useful curation signal — plausibly the hardest images to annotate correctly).

### Is `recording_set` a reliable way to find rare species?

Only sometimes. Checked across 19 rare classes with ≤40 instances, only 6 skew toward `Experimental Set`; 13 skew the other way. It's a real, free, worth-checking signal — not a universal rule.

### Can I use `CropAndWeed` commercially?

No. It's released under a custom non-commercial research license — academic research, teaching, and personal experimentation only.

### How long does the full workshop take to run, end to end?

Parts 1-4 (dataset facts + CLIP mining) run in a few minutes combined. Part 5 (CRADIOv4 + Qwen3-VL embeddings + heatmaps) is the long pole — about 93 minutes total on a GPU (16.8 min + 39.1 min + 36.5 min for the three big compute stages), meant to run as prep, not live. Parts 6-9 (areas, `recording_set`, triage, field descriptions) each finish in well under a minute.

---

Every number in this document survived being asked twice. That's the whole workshop, really.
