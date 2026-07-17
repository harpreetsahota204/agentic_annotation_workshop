# Data Curation, the FiftyOne Agent, and In-App Annotation: A CropAndWeed Walkthrough

_Data Curation, Agriculture, FiftyOne Agent_

_A beat-by-beat walkthrough of CropAndWeed, verified with the FiftyOne SDK before I take it on stage — including the moment I caught myself about to tell a room of people something that wasn't quite true._

I was three slides into building a talk about trusting your data less when I almost didn't trust my own prep enough.

The plan was simple: open `CropAndWeed`, a real, hand-labeled dataset of 111,953 crop and weed instances across 8,034 field images, and let a FiftyOne Agent narrate its way through a class imbalance, a batch of near-identical frames, and a handful of genuinely broken labels — live, in front of an audience, mostly without touching a terminal.

Then I actually ran the numbers instead of assuming them, and one of my three "messy realities" turned out to be a filename convention wearing a data-quality problem's clothes. This post is that verification pass, written down so I internalize it before I say any of it out loud — and so the version of this talk I actually give is the one backed by numbers I've checked twice, not the one that sounded good in a planning doc.

The verification pass didn't stop there. `CropAndWeed` already has real rare classes hiding in it — species with as few as one labeled instance — so I used one of them to build and test an actual rare-class mining funnel: compress, embed across three different foundation models, mine, and turn the results into a real annotation-triage queue. Steps 1 through 6 below are the original data-centric audit; steps 7 through 12 are that funnel, including the two times it told me something I had to go verify was actually true before I believed it. This post keeps the code light — full, runnable scripts for everything here live in the [`agentic_annotation`](https://github.com/harpreetsahota204/agentic_annotation) repo.

## Key Takeaways

* `CropAndWeed`'s headline class imbalance is real — `ground_truth.detections.label` really does range from 33,000 instances down to 1 — but the top "class," `Vegetation`, isn't a species. It's the dataset's own fallback bucket (`label_id` 255) for anything too tiny or ambiguous to classify. Exclude it, and the honest species-level ratio is `Green bristlegrass` (12,132) vs. `Black horehound` (1) — 12,132 to 1.
* The dataset's own capture protocol deliberately spaced images within a session at least 3 meters apart, specifically to avoid redundancy. `fiftyone.brain.compute_uniqueness` shows it only partly worked: the 50 least-unique samples in the entire 8,034-image dataset concentrate into just 16 of its 929 recording sessions, not spread evenly — one session alone (`Application Set` `0067`) accounts for 14 of those 50.
* A pure geometric check — no model, no predictions, just each detection's own `bounding_box` and its `stem_x`/`stem_y` attributes — finds 370 degenerate (near-zero-area) boxes across 192 samples, and 23 detections whose stem point falls outside their own bounding box. Those are real annotation defects, caught without running a single model.
* 234 of the 8,034 images (2.9%) ship with a `segmentation` mask but zero `ground_truth` detections — worth knowing before anyone trains a detector off this dataset without checking first.
* Whole-image embedding search cannot find a rare class hiding in a busy scene — not with CLIP, not with Qwen3-VL-Embedding-2B on a text prompt, not with an unsupervised outlier check on CRADIOv4 or Qwen3-VL. All three foundation models, all three query mechanisms, zero of eight held-out `Black nightshade` samples recovered. Patch-level embedding search is the actual fix, and it comes with a real, honest ceiling, not a magic bullet.
* Bounding-box area is a nearly-free triage signal that needed zero new model compute: the 23 known stem-point defects average 1,423.9 px², roughly 10x smaller than the dataset-wide mean of 13,681.3 px².
* The tempting rule "rare classes hide in the `Experimental Set`" only holds for 6 of 19 rare classes checked — 13 skew the other way. A pattern that fits one example isn't a rule until it's checked against more than one example.
* Every number in this post came from either a sentence typed into the FiftyOne Agent or a script short enough to read in one sitting (`scripts/dataset_facts.py`) — no separate analysis notebook, no manual counting in a spreadsheet.

## Meet CropAndWeed, Which Looks Cleaner Than It Is

`CropAndWeed` comes from AIT Austrian Institute of Technology (Steininger, Trondl, Croonen, Simon, and Widhalm; WACV 2023), built for automated, plant-specific weed intervention. Images come from two sources: an "Application Set" shot at real commercial farm sites in Austria under uncontrolled field conditions, and an "Experimental Set" shot on dedicated plots grown specifically to enrich the dataset with rare weed species that don't show up often enough in the wild. Both were captured over four years, March through July, with a fixed 50mm lens from roughly 1.1 meters up, top-down.

The FiftyOne build I'm working with has three label types living on every sample: `ground_truth` (`Detections`, one box per plant instance), `stem_points` (`Keypoints`, one per instance marking its stem position), and `segmentation` (a per-pixel semantic mask). Four string primitives — `moisture`, `soil`, `lighting`, `separability` — record the conditions at capture time.

**Keep it honest.** The official taxonomy has 100 classes (99 species/growth-stage labels plus the `Vegetation` fallback). Only 84 of them actually appear in `ground_truth.detections.label` in this particular 8,034-image release — the other 16 exist in the spec but not in this specific set of annotated images. And there's no official train/val/test split shipped with the raw annotation release; whatever curated subset comes out of this workflow is one I build myself, not one that already existed.

## Step 1: Ask the Agent What's Actually in Here

Instead of opening with a slide about the dataset, I open the FiftyOne App with `CropAndWeed` loaded and type into the Agent panel:

> "Give me a quick overview of this dataset — media type, label fields, and anything unusual in the metadata."

The agent comes back narrating the three label types, the four condition primitives, and the session structure — the same facts above, just spoken instead of bullet-pointed. That's the whole point of leading with the agent instead of a slide: the audience hears the dataset describe itself, and nobody had to write `dataset.get_field_schema()` on a whiteboard to make it happen.

**🎬 GIF opportunity — `gif-01-agent-overview`.** Screen-record typing the exact prompt above into the Agent panel and the response streaming in. Loop point: start on the empty input box, end the moment the response finishes rendering. 6-10 seconds.

## Step 2: The 33,000:1 Reveal — and Why That Number Lies a Little

Next:

> "Show me the distribution of ground_truth.detections.label as a chart, sorted descending."

The chart is dramatic. `Vegetation` sits at 33,000 instances. `Black horehound`, `Frosted orach`, and `Common dandelion` sit at 1 apiece. That's a genuine 33,000:1 ratio, and it's tempting to just land on that number and move on.

**Good to know. What actually is `Vegetation`?** It's not a plant. Per the dataset's own documentation, `Vegetation` is `label_id` 255 — an explicit fallback class assigned to any instance too small (under roughly 16x16 pixels), too ambiguous, or otherwise excluded from fine-grained classification. It shows up in both `ground_truth` and `segmentation`. In other words, the single most common "class" in this dataset is a data-quality signal wearing a species label.

Pull it out, and the real species-level imbalance is `Green bristlegrass` at 12,132 instances vs. `Black horehound` at 1 — still more than 12,000 to 1, and now it's a claim about actual biology instead of an artifact of how the annotation pipeline handles hard cases. I'll lead with 33,000:1 for the shock value, then immediately hand the audience the correction, because the correction is the more useful lesson: check what's actually inside your biggest bucket before you build a talk, a slide, or a rebalancing strategy around it.

**🎬 GIF opportunity — `gif-02-imbalance-reveal`.** Open the Histograms panel on `ground_truth.detections.label`, sorted descending. Record the bar chart rendering, then hover/click the `Vegetation` bar (33,000) and the `Black horehound` bar (1) in sequence so both tooltips are legible. 8-12 seconds. A second, shorter clip re-filtering to exclude `Vegetation` (via the view-stage bar: `match_labels` excluding that one label) to land on the `Green bristlegrass` (12,132) bar makes a good second half or a follow-up GIF.

## Step 3: The Sampling Protocol vs. the Embedding Model

Here's where I almost told the room something wrong.

My original plan for this beat was to point at `image_id` — a field that repeats hundreds of times across the dataset (`0002` shows up 519 times, `0004` shows up 505 times) — and call it a near-duplicate-frames story. It's a satisfying idea: drone-style top-down field imagery, shot in bursts, probably has redundant frames, right?

**Keep it honest.** I checked the dataset card before saying that out loud, and `image_id` is a 4-digit counter that resets to `0000` at the start of *every session*. Its repetition across the dataset is just a filename convention — every session numbers its own images starting from zero, so of course the string `"0002"` shows up hundreds of times across the dataset's 929 recording sessions. It says nothing about duplicate frames. (That 929 number took its own correction, too: a naive `dataset.distinct("session")` returns only 801, because 128 session-ID strings are *also* reused across the two recording sets — the same `"0001"` exists in both. Group by `(recording_set, session)` instead and you get the 929 the dataset card actually reports.) Worse, the card explicitly states that images within a session were captured at least 3 meters apart *specifically to avoid redundancy*. My hunch wasn't just unverified, it was aimed at a field designed to disprove it.

So I asked the actual question instead: did that 3-meter rule work, as far as an embedding model is concerned? I ran `fiftyone.brain.compute_uniqueness` on the full dataset (18-20 seconds on a GPU) and sorted for the least-unique samples:

```python
import fiftyone as fo
import fiftyone.brain as fob

dataset = fo.load_dataset("CropAndWeed")
fob.compute_uniqueness(dataset)

least_unique = dataset.sort_by("uniqueness")[:50]
print(least_unique.count_values("session"))
```

The 50 least-unique samples in the whole 8,034-image dataset concentrate into just 16 of its 929 recording sessions — one session (`Application Set` `0067`) alone accounts for 14 of those 50 samples. If uniqueness were spread evenly across sessions, you'd expect something closer to 50 different sessions represented, not 16. The spacing rule didn't fail outright, but it didn't fully out-run how similar one field, photographed patch by patch, looks to a generic embedding model. That's a more honest and, I think, more interesting beat than "these are duplicates" — it's a story about the limits of a sampling protocol, not a story about sloppy data collection.

**🎬 GIF opportunity — `gif-03-embeddings-cluster`.** Requires `compute_visualization` (UMAP) run in advance — not done yet as of this post, add it to the prep checklist alongside the `compute_uniqueness` already run. Open the Embeddings panel colored by `uniqueness`, then lasso-select the tightest, darkest cluster on the plot. Record the grid updating to show that cluster, then color the sidebar/label overlay to reveal those samples share the `Application Set` `0067` session. 10-15 seconds — this is likely your best single GIF in the whole post, since it's the one place a picture does more work than the number.

## Step 4: Auditing Labels Without a Model

Every one of the 111,953 instances in `ground_truth` was hand-drawn, then reviewed by majority vote among annotators for the hardest image batches, per the dataset's own annotation process. That's about as close to "trustworthy" as a label gets. I still checked.

Two checks, neither requiring a model or predictions of any kind:

**Degenerate boxes.** Any detection with a bounding box side under 0.001 (normalized) is functionally a point, not a box:

```python
from fiftyone import ViewField as F

tiny = dataset.filter_labels(
    "ground_truth",
    (F("bounding_box")[2] < 0.001) | (F("bounding_box")[3] < 0.001),
)
```

370 instances, across 192 samples.

**Stem points outside their own box.** Each `Detection` in `ground_truth` carries its own `stem_x`/`stem_y` attributes in pixel coordinates — so checking whether a plant's marked stem position actually falls inside its own bounding box doesn't require matching across the separate `stem_points` field at all, just comparing a detection against itself:

```python
for sample in dataset.select_fields(["ground_truth", "metadata"]):
    width, height = sample.metadata.width, sample.metadata.height
    for det in sample.ground_truth.detections:
        x, y, w, h = det.bounding_box
        box_x0, box_y0 = x * width, y * height
        box_x1, box_y1 = (x + w) * width, (y + h) * height
        if not (box_x0 <= det.stem_x <= box_x1 and box_y0 <= det.stem_y <= box_y1):
            # flag it
            ...
```

23 detections fail that check. One of them is a `Sugar beet six-leaf stage` instance — a real crop, not the `Vegetation` catch-all — which makes it a better on-screen example than a generic fallback label. I bookmarked that exact sample (`6a4ebad92c05998791d538a9`, detection `6a4ebad82c05998791d5002f`) as a saved view before the talk, so beat 5 always has a real target even if the live filter surfaces something different on the day.

**🎬 GIF opportunity — `gif-04-geometric-qa`.** Type the `filter_labels` expression for degenerate boxes directly into the view-stage bar and record the grid narrowing from 8,034 samples down to 192. A second short clip: zoom into the bookmarked `Sugar beet six-leaf stage` sample and visibly show the stem point (a dot) sitting outside its own bounding box — this is the single clearest "look, a real mistake" image in the post, worth a static screenshot even if the GIF doesn't happen. 8-10 seconds.

## Step 5: Fix It Live, No Code

This is the part the rest of the workflow was building toward: opening that bookmarked sample in the App's expanded view, switching to the **Annotate** tab, and fixing the stem point by dragging it into the actual bounding box — no code, no notebook, just the new in-App annotation editor.

From there, the tour extends to the other label types on the same dataset: resizing a `ground_truth` box, adding an instance mask to a detection via the AI-assist tool (click one positive point, get a mask), and editing a `moisture` or `lighting` value through the primitive dropdown editor. Three label types plus four editable primitives, all on one dataset, is most of what the in-App annotation surface can do, in one sample.

**Keep it honest.** The AI-assist mask tool is the one beat in this whole workflow I haven't dry-run yet. Everything else in this post is backed by a script I actually ran against the real data. This one still needs a rehearsal pass in the App itself before I promise it on stage.

**🎬 GIF opportunity — `gif-05-annotate-fix` (highest priority to nail).** This is the headline visual of the entire talk — the "look, no code" moment — so it's worth extra rehearsal time to get right. Sequence: open the bookmarked `Sugar beet six-leaf stage` sample → Annotate tab → drag the stem keypoint from outside the box to the correct position inside it → show the auto-save indicator confirm. 10-12 seconds, and it should be the single most-replayed clip in the post.

## Step 6: Export a Curated Set That Didn't Exist Before

No train/val/test split ships with `CropAndWeed`'s raw annotation release, and 234 of the 8,034 images (2.9%) have a `segmentation` mask but zero `ground_truth` detections — meaning a naive "just train a detector on everything" approach would silently include images with nothing to detect. Tag the quality-checked, deduplication-aware subset, filter to it, and export — that's the moment the whole exploration turns into something you could actually retrain on, and it's also the first split this dataset has ever had, because nobody shipped one.

**🎬 GIF opportunity — `gif-06-curated-export`.** Tag the current (quality-checked, deduplicated) view as `curated_v1` via the tagging UI, then open the export dialog and select COCO format. Record from the tag button through the export confirmation. 8-10 seconds — a good closing visual since it's the one beat that produces a tangible artifact (a file) rather than just an updated view.

## Step 7: Mining a Rare Class That's Already Hiding in Plain Sight

`Black nightshade` has 14 instances across 9 images in `CropAndWeed` — a real rare class, no simulation needed. I treated it like an unlabeled pool: pretend I only know about one image containing it, then try to find the rest by embedding search.

```python
import fiftyone.brain as fob
from fiftyone import ViewField as F

seed_view = dataset.filter_labels("ground_truth", F("label") == "Black nightshade")
seed_id = sorted(seed_view.values("id"))[0]

fob.compute_similarity(dataset, model="clip-vit-base32-torch", brain_key="clip_sim")
results = dataset.sort_by_similarity(seed_id, k=200, brain_key="clip_sim")
```

**Keep it honest.** Zero of 8 held-out true positives recovered, even in the top 200. I tried to explain it away as a CLIP problem — so I re-ran the same search with Qwen3-VL-Embedding-2B, seeded with plain-language text instead of an image (five phrasings, including the scientific name `Solanum nigrum`). Zero, every time. Then I checked whether an entirely unsupervised approach — CRADIOv4's and Qwen3-VL's own representativeness and uniqueness scores, no seed of any kind — flagged it as an outlier. Also zero.

Three foundation models, three different query mechanisms, all zero. That's not bad luck — a whole-image embedding represents the *scene*, not the one small plant sitting among 37 other detections in the frame.

## Step 8: Going to the Patch Level — the Fix, and Its Honest Ceiling

The fix is architectural, not a better prompt: embed individual plant crops instead of whole images.

```python
fob.compute_similarity(
    pool, patches_field="ground_truth",
    model="clip-vit-base32-torch", brain_key="clip_patch_sim",
)
patches_view = pool.to_patches("ground_truth")
results = patches_view.sort_by_similarity(seed_patch_id, k=200, brain_key="clip_patch_sim")
```

2 of 8 held-out positives recovered in the top-200 — a real ~15x enrichment over the ~0.13 expected by chance. Adding two more seed patches (three total) recovers 2 of the remaining 6. That's a genuine improvement, and a genuine ceiling in the same breath: a handful of seeds can't cover every visual mode of a rare species — growth stage, lighting, occlusion — which is exactly why a real mining funnel needs "confirm" and "verify coverage" as their own steps, not an afterthought.

## Step 9: A Second Foundation Model, and a New Diagnostic Tool

While I had embeddings loaded, I also brought in NVIDIA's CRADIOv4-H, a vision foundation model distilled from three teachers (SigLIP2, DINOv3, SAM3) that ships a `spatial` output mode FiftyOne renders as a `Heatmap` — a live, qualitative check of whether a model's attention agrees with where a human actually drew a box.

```python
import fiftyone.zoo as foz

foz.register_zoo_model_source("https://github.com/harpreetsahota204/CRADIOv4")
model = foz.load_zoo_model("nv_labs/c-radio_v4-h", output_type="spatial")
dataset.apply_model(model, label_field="cradio_heatmap")
```

**Good to know.** CRADIOv4-H embeddings are 2560-dim; Qwen3-VL-Embedding-2B embeddings are 2048-dim. Computing embeddings, similarity, uniqueness, representativeness, a 3D UMAP visualization, and — for CRADIOv4 — a spatial heatmap, across all 8,034 images for both models, is roughly 53 minutes combined on a GPU. A one-time prep cost, not something to run live on stage.

**🎬 GIF opportunity — `gif-07-cradio-heatmap`.** Open a sample with a dense cluster of small detections, toggle the `cradio_heatmap` field on in the sample viewer, and let the attention overlay render over the raw image. 6-10 seconds — a genuinely striking visual with zero narration needed.

## Step 10: Area — the Signal That Was Free All Along

Before spending any embedding compute at all, there's a nearly-free signal sitting in the boxes I already had: size.

```python
bbox_area_expr = (
    F("$metadata.width") * F("bounding_box")[2] *
    F("$metadata.height") * F("bounding_box")[3]
)
dataset.set_field("ground_truth.detections.bbox_area_px", bbox_area_expr).save()
```

The 23 known out-of-bounds stem-point defects from Step 4 have a mean `bbox_area_px` of 1,423.9 px² — roughly 10x smaller than the dataset-wide mean of 13,681.3 px². Small area is a real, cheap proxy for "this label probably deserves a second look," and it costs nothing beyond a field I'd already computed.

## Step 11: The Free Signal That Wasn't as Free as It Looked

`Black nightshade` is 8 of its 9 samples in the `Experimental Set` — the plots the dataset's authors cultivated specifically to enrich rare species. Tempting rule: check the enrichment set first when hunting rare classes.

**Keep it honest.** Checked across all 19 classes with 40 or fewer instances: only 6 actually skew toward `Experimental Set`. Thirteen skew the *other* direction. Generalizing a triage rule from the one example that happened to fit the story would have meant telling an audience something wrong.

## Step 12: Building an Actual Triage Queue — and Correcting a Second Assumption

I expected CRADIOv4's and Qwen3-VL's representativeness and uniqueness scores to flag rare-species candidates the way the mining funnel was supposed to. Checked directly against the real `Black nightshade` samples: zero overlap.

What the "outlier" tier actually contains, inspected directly, is images with an unusually high density of common classes — `Meadow-grass` shows up 96 times across just 17 images. Busy, cluttered scenes, not rare-species scenes — a real, useful signal (plausibly the hardest images to annotate correctly), just not the one I went looking for.

Combined with bounding-box area, that becomes a real, tag-based annotation-triage queue:

```python
tier1_ids = cross_model_outlier_ids & (small_bbox_area_ids | sparse_detection_ids)
dataset.select(list(tier1_ids)).tag_samples("triage_tier_1")
```

17 images land in tier 1 (review first), 8,001 at normal priority, 16 safe to skip.

**🎬 GIF opportunity — `gif-08-triage-tier`.** Filter the grid to `tags == "triage_tier_1"` via the view-stage bar, showing it narrow from 8,034 down to 17. A natural closing beat for the mining-funnel half of the talk, since it's the one artifact a reviewer could act on Monday morning. 6-8 seconds.

## Suggested GIF Shot List (Consolidated)

| # | File | Step | App feature | Prep needed |
|---|------|------|-------------|--------------|
| 1 | `gif-01-agent-overview` | 1 — Ask the agent | Agent chat panel | Provider configured, smoke-tested against `CropAndWeed` |
| 2 | `gif-02-imbalance-reveal` | 2 — The 33,000:1 reveal | Histograms panel | None |
| 3 | `gif-03-embeddings-cluster` | 3 — Sampling protocol vs. embeddings | Embeddings panel | Run `compute_visualization` (not done yet) |
| 4 | `gif-04-geometric-qa` | 4 — Auditing without a model | View-stage bar / sidebar filter | None — expression already verified |
| 5 | `gif-05-annotate-fix` | 5 — Fix it live | Annotate tab | Dry run not yet done |
| 6 | `gif-06-curated-export` | 6 — Curated export | Tagging + Export dialog | None |
| 7 | `gif-07-cradio-heatmap` | 9 — A second foundation model | Sample viewer, `Heatmap` overlay | CRADIOv4 spatial heatmaps computed dataset-wide |
| 8 | `gif-08-triage-tier` | 12 — Building the triage queue | View-stage bar / tags filter | Triage tiers tagged |

**Keep it honest.** Two of eight (3 and 5) still need a prep step that hasn't happened yet as of this post — get those two on the calendar first rather than assuming the whole list is equally ready.

## Try It Yourself

* [`agentic_annotation` on GitHub](https://github.com/harpreetsahota204/agentic_annotation) — the full, runnable code for everything in this post: every script referenced here, the rare-class mining funnel end to end, and the triage-queue builder. Start there if you want to run this yourself instead of just reading about it.
* [`Voxel51/CropAndWeed` on Hugging Face](https://huggingface.co/datasets/Voxel51/CropAndWeed) — the exact dataset used in this post
* [CropAndWeed dataset repository](https://github.com/cropandweed/cropandweed-dataset) — the original annotation release and label-remapping scripts
* Steininger, D., Trondl, A., Croonen, G., Simon, J., & Widhalm, V. (2023). *The CropAndWeed Dataset: A Multi-Modal Learning Approach for Efficient Crop and Weed Manipulation.* WACV 2023.
* [CRADIOv4](https://github.com/harpreetsahota204/CRADIOv4) — the FiftyOne zoo model source used for embeddings and spatial heatmaps in steps 7-12
* [Qwen3-VL-Embedding-2B model card](https://docs.voxel51.com/model_zoo/models/qwen3_vl_embedding_2b_torch.html) — the text-and-image embedding model used alongside CRADIOv4
* [FiftyOne](https://github.com/voxel51/fiftyone) — `pip install -U fiftyone`
* `scripts/dataset_facts.py` — the verification script behind every number in steps 1-6
* `scripts/rare_class_mining.py`, `rare_class_mining_patches.py`, `rare_class_mining_multiseed.py`, `compute_foundation_embeddings.py`, `compute_areas.py`, `recording_set_signal.py`, `build_triage_queue.py` — the scripts behind every number in steps 7-12

## Frequently Asked Questions

### Is `Vegetation` a weed species in `CropAndWeed`?

No. It's `label_id` 255, the dataset's explicit fallback class for plant instances too small (under roughly 16x16 pixels), too ambiguous, or otherwise excluded from fine-grained species classification. It's the most common label in `ground_truth.detections.label` (33,000 instances) precisely because it's a catch-all, not because one species dominates the field.

### Were the annotation errors in this post found by a model?

No. The 370 degenerate boxes and 23 out-of-bounds stem points were found with a pure geometric check against `bounding_box`, `stem_x`, and `stem_y` — fields that already exist on every `Detection`. No inference, no predictions, no model of any kind was involved.

### Is `image_id` a reliable way to find duplicate images in `CropAndWeed`?

No. `image_id` is a 4-digit counter that resets to `0000` at the start of every recording session, so its repetition across the dataset (hundreds of times for values like `0002` or `0004`) reflects the filename convention, not duplicate content. `(recording_set, session)` combined with `fiftyone.brain.compute_uniqueness` is the right way to check for visual similarity — note that `session` alone also isn't globally unique, since both recording sets reuse the same session-ID strings.

### Can I use `CropAndWeed` commercially?

No. It's released under a custom non-commercial research license — academic research, teaching, and personal experimentation only. Redistributing the dataset itself isn't permitted either; derivative works like trained model weights are.

### How long does it take to verify numbers like these?

The full script behind this post — schema summary, session/capture-density stats, class-imbalance counts, the geometric QA checks, and a real `fiftyone.brain.compute_uniqueness` run over all 8,034 images — finishes in under 35 seconds on a GPU machine.

### Can whole-image embedding search find a rare class hiding in a busy scene?

Not reliably. Across CLIP, Qwen3-VL-Embedding-2B, and CRADIOv4 — image-seeded search, text-prompt search, and unsupervised outlier detection — zero of eight held-out `Black nightshade` samples were recovered. A whole-image embedding represents the scene, not the one small instance inside it. Patch-level embedding search (embedding each detection crop individually) is the fix, and it comes with a real ceiling of its own: a handful of seed patches can't cover every visual mode of a rare species.

### Where's the full code for the rare-class mining funnel and the triage queue?

In the [`agentic_annotation`](https://github.com/harpreetsahota204/agentic_annotation) GitHub repo. This post sprinkles in the key snippets; the repo has the complete, runnable scripts behind every number in steps 7-12.

---

Every number in this post survived being asked twice. That's the whole talk, really.
