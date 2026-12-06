"""Make slide-ready charts and a markdown summary from the experiment CSVs.

Reads results/detector_experiments.csv and/or results/classifier_experiments.csv
(plus the per-epoch curves saved next to them) and writes:
    results/figures/<task>_<chart>.png         one dot plot per tuning question vs the baseline
    results/figures/<task>_curves_<chart>.png  validation curves for the same runs
    results/figures/detector_data_size.png     test score vs number of training images
    results/figures/<task>_speed_vs_accuracy.png
    results/summary.md                         every run, as tables to paste into slides

Runs that were later re-run fairly (early-stopped by the warm-up dip) are left out of the charts
but stay in summary.md.

Usage:
    python src/plot_results.py
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

# Colors: categorical slots in fixed order (validated for color-blind separation), neutral gray for
# the baseline / reference marks, text in text inks only.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
PRIMARY, SECOND = SLOTS[0], SLOTS[1]
BASE_GRAY, REF_GRAY, GRID = "#9c9c9c", "#c7c7c7", "#ececec"
TEXT, TEXT_2 = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.edgecolor": REF_GRAY, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT,
    "text.color": TEXT, "axes.titlelocation": "left", "figure.dpi": 100,
})

TASKS = {
    "detector": dict(
        metric="test_mAP50_95", axis="mAP@50-95",
        primary_label="Test set (same source as training)",
        second="us_mAP50_95", second_label="OpenALPR US photos (different source)",
        curve_col="metrics/mAP50-95(B)", curve_label="validation mAP@50-95",
        table_cols=["name", "changed", "test_mAP50", "test_mAP50_95", "test_precision", "test_recall",
                    "us_mAP50", "us_mAP50_95", "train_images", "inference_ms_per_img", "params_M",
                    "train_minutes"],
        # chart -> (title, [(run name, label shown on the slide), ...]) in display order, top to bottom
        charts={
            "models": ("Model family and size", [
                ("baseline", "YOLO11n (baseline)"), ("model_size=yolo11s.pt", "YOLO11s"),
                ("yolo11m_full20", "YOLO11m"), ("yolo_version=yolo26n.pt", "YOLO26n"),
                ("yolo_version=yolo26s.pt", "YOLO26s")]),
            "image_size": ("Input image size", [
                ("image_size=416", "416 px"), ("baseline", "640 px (baseline)"), ("image_size=832", "832 px")]),
            "learning_rate": ("Learning rate (SGD)", [
                ("learning_rate=0.001", "0.001"), ("baseline", "0.01 (baseline)"),
                ("learning_rate=0.02", "0.02")]),
            "optimizer": ("Optimizer", [
                ("baseline", "SGD, lr 0.01 (baseline)"), ("optimizer=AdamW", "AdamW, lr 0.001")]),
            "augmentation": ("Data augmentation", [
                ("augmentation=none", "none"), ("baseline", "default (baseline)"),
                ("augmentation=heavy", "heavy")]),
            "pretraining": ("Transfer learning", [
                ("baseline", "COCO-pretrained (baseline)"), ("from_scratch", "from scratch, 40 epochs")]),
            "final": ("Final model vs baseline", [
                ("baseline", "Baseline: YOLO11n, 5k images, 640 px"),
                ("yolo_version=yolo26s.pt", "Best sweep run: YOLO26s"),
                ("final_tuned", "Final: YOLO26s, 25k images, 832 px, 50 epochs")]),
        },
        data_size=[("train_500_full20", "500"), ("train_2000_full20", "2,000"),
                   ("baseline", "5,000 (baseline)"), ("train_25k_full", "25,470 (all)")],
        speed=[("baseline", "YOLO11n"), ("model_size=yolo11s.pt", "YOLO11s"), ("yolo11m_full20", "YOLO11m"),
               ("yolo_version=yolo26n.pt", "YOLO26n"), ("yolo_version=yolo26s.pt", "YOLO26s"),
               ("final_tuned", "Final (YOLO26s, 832 px)")],
        superseded={"train_500", "train_2000", "model_size=yolo11m.pt"},
    ),
    "classifier": dict(
        metric="test_acc", axis="accuracy",
        primary_label="Test set (same source as training)",
        second="external_acc", second_label="Other state dataset (different source)",
        curve_col="val_acc", curve_label="validation accuracy",
        table_cols=["name", "changed", "test_acc", "test_macro_f1", "best_val_acc", "external_acc",
                    "best_epoch", "inference_ms_per_img", "params_M", "train_minutes"],
        charts={
            "architecture": ("Architecture", [
                ("baseline", "ResNet18 (baseline)"), ("architecture=resnet50", "ResNet50"),
                ("architecture=efficientnet_b0", "EfficientNet-B0"),
                ("architecture=mobilenet_v3_large", "MobileNetV3-Large")]),
            "learning_rate": ("Learning rate (AdamW)", [
                ("learning_rate=0.0001", "0.0001"), ("learning_rate=0.0003", "0.0003"),
                ("baseline", "0.001 (baseline)"), ("learning_rate=0.003", "0.003")]),
            "batch_size": ("Batch size", [
                ("batch_size=32", "32"), ("baseline", "64 (baseline)"), ("batch_size=128", "128")]),
            "augmentation": ("Data augmentation", [
                ("augmentation=none", "none"), ("baseline", "light (baseline)"),
                ("augmentation=strong", "strong")]),
            "label_smoothing": ("Label smoothing", [
                ("baseline", "off (baseline)"), ("label_smoothing=0.1", "0.1")]),
            "transfer": ("Transfer learning", [
                ("baseline", "fine-tune ImageNet weights (baseline)"), ("frozen_backbone", "frozen backbone"),
                ("from_scratch", "from scratch, 30 epochs")]),
            "final": ("Final models vs baseline", [
                ("baseline", "Baseline: ResNet18"), ("final_fast", "Final fast: ResNet18 + label smoothing"),
                ("final_tuned", "Final: ResNet50 + label smoothing"),
                ("final_fast_realistic", "Final realistic: ResNet18 + LS + realistic aug")]),
        },
        speed=[("baseline", "ResNet18 (baseline)"), ("architecture=resnet50", "ResNet50"),
               ("architecture=efficientnet_b0", "EfficientNet-B0"),
               ("architecture=mobilenet_v3_large", "MobileNetV3-L"),
               ("final_fast", "Final fast (ResNet18 + LS)"), ("final_tuned", "Final (ResNet50 + LS)")],
        superseded=set(),
    ),
}


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def pretty(name: str) -> str:
    """Readable label for a run that has no hand-written one: 'model_size=yolo11s.pt' -> 'YOLO11s'."""
    v = name.split("=", 1)[-1].removesuffix(".pt")
    return re.sub(r"yolo(\d+)", r"YOLO\1", v).replace("_", " ")


def _style(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _header(fig, ax, title: str, height_in: float, bottom: float = 0.0) -> None:
    """Title and legend in their own band at the top-left of the figure. Anchored to the figure,
    not the axes, so long row labels can never push them off the right edge."""
    fig.text(0.012, 1 - 0.10 / height_in, title, ha="left", va="top", fontsize=13, fontweight="bold")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.006, 1 - 0.40 / height_in), ncol=2,
               frameon=False, fontsize=9, handletextpad=0.3, columnspacing=1.5, borderaxespad=0)
    fig.tight_layout(rect=(0, bottom, 1, 1 - 0.72 / height_in))


def _rows(df: pd.DataFrame, spec) -> list[tuple[str, str, pd.Series]]:
    by_name = df.set_index("name")
    return [(n, lbl, by_name.loc[n]) for n, lbl in spec if n in by_name.index]


def dot_chart(df: pd.DataFrame, task: str, cfg: dict, key: str, title: str, spec, out: Path) -> None:
    """One row per run, two dots per row (same-source test set, different-source test set), the
    difference from the baseline written next to the main score. Dots, not bars, so the axis can
    zoom in on the differences without exaggerating a bar's length."""
    rows = _rows(df, spec)
    if len(rows) < 2:
        return
    n = len(rows)
    ys = list(range(n))[::-1]
    p = [float(r[cfg["metric"]]) for _, _, r in rows]
    s = [float(r[cfg["second"]]) if cfg["second"] in r and pd.notna(r[cfg["second"]]) else None for _, _, r in rows]
    base = next((v for (nm, _, _), v in zip(rows, p) if nm == "baseline"), None)
    vals = p + [v for v in s if v is not None]
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 0.02)

    height = 1.55 + 0.62 * n
    fig, ax = plt.subplots(figsize=(7.5, height))
    for y, a, b in zip(ys, p, s):
        if b is not None:
            ax.plot([a, b], [y, y], color=REF_GRAY, lw=1.2, zorder=1)
    if base is not None:
        ax.axvline(base, color=REF_GRAY, lw=1, ls="-", zorder=0)
    ax.scatter(p, ys, s=80, color=PRIMARY, marker="o", edgecolor="white", linewidth=2, zorder=3,
               label=cfg["primary_label"])
    if any(v is not None for v in s):
        ax.scatter([v for v in s if v is not None], [y for y, v in zip(ys, s) if v is not None], s=70,
                   color=SECOND, marker="D", edgecolor="white", linewidth=2, zorder=3, label=cfg["second_label"])

    for (nm, _, _), y, a, b in zip(rows, ys, p, s):
        txt = f"{a:.3f}" if nm == "baseline" or base is None else f"{a:.3f} ({a - base:+.3f})"
        ax.annotate(txt, (a, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9,
                    color=TEXT, fontweight="bold" if a == max(p) else "normal")
        if b is not None:
            ax.annotate(f"{b:.3f}", (b, y), xytext=(0, -15), textcoords="offset points", ha="center",
                        fontsize=8.5, color=TEXT_2)

    ax.set_yticks(ys, [lbl for _, lbl, _ in rows])
    for t, v in zip(ax.get_yticklabels(), p):
        if v == max(p):
            t.set_fontweight("bold")
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(lo - 0.18 * span, hi + 0.18 * span)
    ax.set_xlabel(cfg["axis"])
    _style(ax)
    _header(fig, ax, f"{task.capitalize()}: {title}", height)
    fig.savefig(out / f"{task}_{_safe(key)}.png", dpi=200)
    plt.close(fig)


def curve_chart(df: pd.DataFrame, task: str, cfg: dict, key: str, title: str, spec, curves_dir: Path,
                out: Path) -> None:
    rows = [(n, lbl) for n, lbl, _ in _rows(df, spec)]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    drawn, slot = 0, 0
    for n, lbl in rows:
        f = curves_dir / f"{_safe(n)}.csv"
        if not f.exists():
            continue
        c = pd.read_csv(f)
        c.columns = [x.strip() for x in c.columns]
        if cfg["curve_col"] not in c:
            continue
        if n == "baseline":
            color, lw = BASE_GRAY, 2.0
        else:
            color, lw = SLOTS[slot % len(SLOTS)], 2.0
            slot += 1
        ax.plot(c["epoch"], c[cfg["curve_col"]], label=lbl, color=color, lw=lw)
        drawn += 1
    if drawn:
        ax.set_xlabel("epoch")
        ax.set_ylabel(cfg["curve_label"])
        ax.set_title(f"{task.capitalize()} training curves: {title[0].lower() + title[1:]}", pad=10)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(fontsize=9, frameon=False, loc="lower right")
        ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / f"{task}_curves_{_safe(key)}.png", dpi=200)
    plt.close(fig)


def data_size_chart(df: pd.DataFrame, task: str, cfg: dict, spec, out: Path) -> None:
    rows = _rows(df, spec)
    if len(rows) < 2:
        return
    x = [float(r["train_images"]) for _, _, r in rows]
    p = [float(r[cfg["metric"]]) for _, _, r in rows]
    s = [float(r[cfg["second"]]) for _, _, r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(x, p, color=PRIMARY, lw=2, marker="o", ms=8, mec="white", mew=2, label=cfg["primary_label"])
    ax.plot(x, s, color=SECOND, lw=2, marker="D", ms=7, mec="white", mew=2, label=cfg["second_label"])
    for xi, a, b in zip(x, p, s):
        above_p = a >= b
        ax.annotate(f"{a:.3f}", (xi, a), xytext=(0, 9 if above_p else -16), textcoords="offset points",
                    ha="center", fontsize=9, color=TEXT)
        ax.annotate(f"{b:.3f}", (xi, b), xytext=(0, -16 if above_p else 9), textcoords="offset points",
                    ha="center", fontsize=8.5, color=TEXT_2)
    ax.set_xscale("log")
    ax.set_xticks(x, [lbl for _, lbl, _ in rows])
    ax.minorticks_off()
    ax.set_xlim(min(x) / 1.6, max(x) * 1.6)
    lo, hi = min(p + s), max(p + s)
    ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))
    ax.set_xlabel("training images (log scale)")
    ax.set_ylabel(cfg["axis"])
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.99, 0.01, "YOLO11n, 640 px, 20 epochs each, no early stopping", ha="right", va="bottom",
             fontsize=8, color=TEXT_2)
    _header(fig, ax, f"{task.capitalize()}: more training data", 4.4, bottom=0.03)
    fig.savefig(out / f"{task}_data_size.png", dpi=200)
    plt.close(fig)


def speed_chart(df: pd.DataFrame, task: str, cfg: dict, spec, out: Path) -> None:
    rows = _rows(df, spec)
    if len(rows) < 2:
        return
    # runs at the same spot (same speed and score) share one dot and one label
    pts: dict[tuple, list] = {}
    for n, lbl, r in rows:
        k = (round(float(r["inference_ms_per_img"]), 3), round(float(r[cfg["metric"]]), 4))
        pts.setdefault(k, []).append((n, lbl))
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    xs = [k[0] for k in pts]
    ys = [k[1] for k in pts]
    ax.scatter(xs, ys, s=80, color=PRIMARY, edgecolor="white", linewidth=2, zorder=3)
    best_y = max(ys)
    texts = []
    for (x, y), members in sorted(pts.items(), key=lambda kv: -kv[0][1]):
        label = " = ".join(lbl for _, lbl in members)
        texts.append(ax.annotate(label, (x, y), xytext=(8, 0), textcoords="offset points", va="center",
                                 fontsize=9, fontweight="bold" if y == best_y else "normal"))
    xr = max(xs) - min(xs) or max(xs)
    ax.set_xlim(min(xs) - 0.08 * xr, max(xs) + 0.45 * xr)
    yr = max(ys) - min(ys) or 0.01
    ax.set_ylim(min(ys) - 0.15 * yr, max(ys) + 0.15 * yr)
    # push labels apart vertically until none overlap
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for i, t in enumerate(texts):
        for _ in range(40):
            bb = t.get_window_extent(renderer).expanded(1.02, 1.25)
            if not any(bb.overlaps(texts[j].get_window_extent(renderer)) for j in range(i)):
                break
            dx, dy = t.xyann
            t.xyann = (dx, dy - 4)
    ax.set_xlabel("inference time per image (ms, GPU)")
    ax.set_ylabel(f"test {cfg['axis']}")
    ax.grid(color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{task.capitalize()}: accuracy vs speed", pad=10)
    fig.tight_layout()
    fig.savefig(out / f"{task}_speed_vs_accuracy.png", dpi=200)
    plt.close(fig)


def real_photo_chart(results: Path, out: Path) -> None:
    """State accuracy on plates our detector cut out of real car photos (src/eval_states.py)."""
    f = results / "state_eval.csv"
    if not f.exists():
        return
    ev = pd.read_csv(f)
    labels = {"final_tuned": "Before: ResNet50, light augmentation",
              "final_fast_realistic": "After: ResNet18, realistic augmentation"}
    metrics = [("accuracy_pct", "All plates"), ("accuracy_name_visible_pct", "State name readable"),
               ("accuracy_design_only_pct", "Name hidden (design only)"), ("top3_pct", "Right state in top 3"),
               ("accuracy_when_answered_pct", "Right when sure (else \"unsure\")")]
    metrics = [m for m in metrics if m[0] in ev.columns]
    rows = [r for _, r in ev.iterrows() if r["classifier"] in labels]
    if not rows:
        return
    height = 1.55 + 0.62 * len(metrics)
    fig, ax = plt.subplots(figsize=(7.5, height))
    ys = list(range(len(metrics)))[::-1]
    for (col, _), y in zip(metrics, ys):
        vals = [float(r[col]) for r in rows]
        ax.plot([min(vals), max(vals)], [y, y], color=REF_GRAY, lw=1.2, zorder=1)
    for r in rows:
        before = r["classifier"] == "final_tuned"
        xs = [float(r[c]) for c, _ in metrics]
        ax.scatter(xs, ys, s=80, color=BASE_GRAY if before else PRIMARY, marker="o", edgecolor="white",
                   linewidth=2, zorder=3, label=labels[r["classifier"]])
        for x, y in zip(xs, ys):
            ax.annotate(f"{x:.0f}%", (x, y), xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=9, color=TEXT_2 if before else TEXT, fontweight="normal" if before else "bold")
    ax.set_yticks(ys, [m for _, m in metrics])
    ax.set_ylim(-0.7, len(metrics) - 0.3)
    ax.set_xlim(-4, 104)
    ax.set_xlabel(f"correct state (%), {int(rows[0]['plates'])} plates cut from OpenALPR US car photos")
    _style(ax)
    _header(fig, ax, "Classifier on real car photos", height)
    fig.savefig(out / "classifier_real_photos.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", type=Path)
    a = ap.parse_args()

    out = a.results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Experiment summary", "", "Generated by `src/plot_results.py`.", ""]

    for task, cfg in TASKS.items():
        csv = a.results / f"{task}_experiments.csv"
        if not csv.exists():
            continue
        for old in out.glob(f"{task}_*.png"):  # charts are rebuilt from scratch, so none go stale
            old.unlink()
        df = pd.read_csv(csv).drop_duplicates("name", keep="last")
        charted = df[~df["name"].isin(cfg["superseded"])]
        curves_dir = a.results / f"{task}_curves"

        charts = dict(cfg["charts"])
        covered = {n for _, spec in charts.values() for n, _ in spec}
        covered |= {n for n, _ in cfg.get("data_size", [])}
        for group in charted["group"].unique():  # a group with no hand-written chart still gets one
            names = charted[charted["group"] == group]["name"].tolist()
            if group not in ("baseline", "-") and not set(names) <= covered:
                charts[group] = (group.replace("_", " "),
                                 [("baseline", "baseline")] + [(n, pretty(n)) for n in names])

        for key, (title, spec) in charts.items():
            dot_chart(charted, task, cfg, key, title, spec, out)
            curve_chart(charted, task, cfg, key, title, spec, curves_dir, out)
        if cfg.get("data_size"):
            data_size_chart(charted, task, cfg, cfg["data_size"], out)
            curve_chart(charted, task, cfg, "data_size", "Training-set size", cfg["data_size"], curves_dir, out)
        speed_chart(charted, task, cfg, cfg["speed"], out)

        best = df.loc[df[cfg["metric"]].idxmax()]
        base = df[df["group"] == "baseline"]
        label = f"Test {cfg['axis']}"
        md += [f"## {task.capitalize()}", ""]
        if len(base):
            b = base.iloc[-1][cfg["metric"]]
            md.append(f"- Baseline {label}: **{b:.4f}**")
        md.append(f"- Best run: **{best['name']}** ({best['changed']}): {label} **{best[cfg['metric']]:.4f}**")
        if len(base):
            md.append(f"- Improvement from tuning: **{best[cfg['metric']] - b:+.4f}**")
        if cfg["superseded"]:
            md.append(f"- Left out of the charts (early-stopped, re-run without early stopping): "
                      f"{', '.join(sorted(cfg['superseded']))}")
        table = df[[c for c in cfg["table_cols"] if c in df]]
        try:
            md += ["", table.to_markdown(index=False), ""]
        except ImportError:  # `tabulate` not installed
            md += ["", "```", table.to_string(index=False), "```", ""]
        print(f"{task}: {len(df)} runs, best = {best['name']} ({best[cfg['metric']]:.4f})")

    real_photo_chart(a.results, out)
    f = a.results / "state_eval.csv"
    if f.exists():
        ev = pd.read_csv(f).drop(columns=["checkpoint"], errors="ignore")
        md += ["## State classifier on real car photos", "",
               "Plates cut out of the OpenALPR US photos by our detector, states read off the plates by hand "
               "(`results/openalpr_us_states.csv`, `src/eval_states.py`). Below confidence `min_conf` the "
               "package says \"state unsure\": `answered_pct` is how often it names a state, "
               "`accuracy_when_answered_pct` how often that state is right, `unclear_answered_pct` how often "
               "it still names one for the plates a person could not.", ""]
        try:
            md += [ev.to_markdown(index=False), ""]
        except ImportError:
            md += ["```", ev.to_string(index=False), "```", ""]
    (a.results / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Figures -> {out}\nSummary -> {a.results / 'summary.md'}")


if __name__ == "__main__":
    main()
