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
