"""How well does the state classifier work on real car photos, cropped by our own detector?

The classifier's test scores come from clean, close-up plate photos. Here every plate is cut out
of a whole car photo exactly as pipeline.py does it (detector box + 5% margin), so the crops are
small, blurry, at an angle and often half hidden by a dealer frame.

Photos: the OpenALPR US end-to-end benchmark (222 photos, never used for training). Its labels have
no state, so results/openalpr_us_states.csv gives one for 180 of them, read off each plate by hand:
evidence "name" = the state name is readable on the plate, "design" = known from the plate design
(colors, layout, number format), no name readable. The other 42 plates were too unclear to label.

    python src/eval_states.py --openalpr benchmarks/endtoend/us --classifiers a.pt b.pt

Writes one row per classifier to results/state_eval.csv.
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import pandas as pd

from eval_ocr import iou, load_openalpr
from plate_reader.pipeline import STATE_MIN_CONF, StateClassifier, load_detector, read_plates


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", default="models/plate_detector.pt")
    ap.add_argument("--openalpr", required=True, type=Path, help="benchmarks/endtoend/us folder")
    ap.add_argument("--labels", type=Path, default=Path("results/openalpr_us_states.csv"))
    ap.add_argument("--classifiers", nargs="+", required=True, help="state classifier checkpoints")
    ap.add_argument("--names", nargs="+", help="a short name per checkpoint for the table")
    ap.add_argument("--out", type=Path, default=Path("results/state_eval.csv"))
    ap.add_argument("--min-conf", type=float, default=STATE_MIN_CONF,
                    help="the 'state unsure' threshold to report answered / right-when-answered for")
    a = ap.parse_args()

    labels = pd.read_csv(a.labels).set_index("image")
    every = load_openalpr(a.openalpr)
    detector = load_detector(a.detector)
    for it in every:  # detect once, every classifier sees the same crops
        plates = read_plates(it["img"], detector)
        best = max(plates, key=lambda p: iou(p["box"], it["box"]), default=None)
        it["crop"] = best["crop"] if best is not None and iou(best["box"], it["box"]) >= 0.5 else None
    items = [it for it in every if it["name"] in labels.index]
    for it in items:
        it["state"], it["evidence"] = labels.loc[it["name"], ["state", "evidence"]]
    found = [it for it in items if it["crop"] is not None]
    # plates too unclear for a person to name the state: ideally the classifier is unsure too
    unclear = [it for it in every if it["name"] not in labels.index and it["crop"] is not None]
    print(f"{len(items)} labelled photos, plate found in {len(found)}; {len(unclear)} unclear plates")

    rows = []
    for k, ckpt in enumerate(a.classifiers):
        name = a.names[k] if a.names and k < len(a.names) else Path(ckpt).parent.name or Path(ckpt).stem
        clf = StateClassifier(ckpt)
        right = collections.Counter()
        total = collections.Counter(it["evidence"] for it in found)
        top3 = answered = answered_right = 0
        mixups = collections.Counter()
        for it in found:
            prob = clf.probs(it["crop"])
            ranked = sorted(range(len(prob)), key=lambda i: -prob[i])
            pred = clf.classes[ranked[0]]
            ok = pred == it["state"]
            if prob[ranked[0]] >= a.min_conf:
                answered += 1
                answered_right += ok
            right[it["evidence"]] += ok
            top3 += it["state"] in {clf.classes[i] for i in ranked[:3]}
            if not ok:
                mixups[f"{it['state'].title()}->{pred.title()}"] += 1
        n = len(found)
        row = {
            "classifier": name,
            "plates": n,
            "accuracy_pct": round(100 * sum(right.values()) / n, 1),
            "accuracy_name_visible_pct": round(100 * right["name"] / max(1, total["name"]), 1),
            "accuracy_design_only_pct": round(100 * right["design"] / max(1, total["design"]), 1),
            "top3_pct": round(100 * top3 / n, 1),
            "min_conf": a.min_conf,
            "answered_pct": round(100 * answered / n, 1),
            "accuracy_when_answered_pct": round(100 * answered_right / max(1, answered), 1),
            "unclear_answered_pct": round(100 * sum(max(clf.probs(it["crop"])) >= a.min_conf for it in unclear)
                                          / max(1, len(unclear)), 1),
            "top_mixups": ", ".join(f"{m} ({c})" for m, c in mixups.most_common(5)),
            "checkpoint": str(ckpt),
        }
        rows.append(row)
        print(f"{name}: {row['accuracy_pct']}% right ({row['accuracy_name_visible_pct']}% where the name is "
              f"readable, {row['accuracy_design_only_pct']}% design only), top-3 {row['top3_pct']}%; "
              f"most common mix-ups: {row['top_mixups'] or '-'}\n  sure enough (>= {a.min_conf}) on "
              f"{row['answered_pct']}% of plates, right on {row['accuracy_when_answered_pct']}% of those; "
              f"still names a state on {row['unclear_answered_pct']}% of the unclear plates")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
