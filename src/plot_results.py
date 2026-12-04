"""Make slide-ready charts and a markdown summary from the experiment CSVs.

Reads results/detector_experiments.csv and/or results/classifier_experiments.csv
(plus the per-epoch curves saved next to them) and writes:
    results/figures/<task>_<group>.png      one bar chart per tuning group vs baseline
    results/figures/<task>_curves_<group>.png  validation curves for that group
    results/figures/<task>_speed_vs_accuracy.png
    results/summary.md                      tables to paste into slides

Usage:
    python src/plot_results.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TASKS = {
    "detector": dict(metric="test_mAP50_95", metric2="test_mAP50", label="Test mAP@50-95",
                     second="us_mAP50_95", second_label="OpenALPR US mAP@50-95",
                     curve_col="metrics/mAP50-95(B)", curve_label="val mAP@50-95",
                     table_cols=["name", "changed", "test_mAP50", "test_mAP50_95", "test_precision",
                                 "test_recall", "us_mAP50", "us_mAP50_95", "train_images", "inference_ms_per_img", "params_M", "train_minutes"]),
    "classifier": dict(metric="test_acc", metric2="test_macro_f1", label="Test accuracy",
                       second="external_acc", second_label="Other-dataset accuracy",
                       curve_col="val_acc", curve_label="val accuracy",
                       table_cols=["name", "changed", "test_acc", "test_macro_f1", "best_val_acc",
                                   "external_acc", "best_epoch", "inference_ms_per_img", "params_M", "train_minutes"]),
}

BASE_COLOR, RUN_COLOR, BEST_COLOR, SECOND_COLOR = "#9aa5b1", "#4c78a8", "#f58518", "#b7d3ea"


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def bar_charts(df: pd.DataFrame, task: str, cfg: dict, out: Path) -> None:
    """One chart per tuning group: baseline vs each run. If a second test set was used
    (OpenALPR US photos / another state dataset) its score is drawn as a lighter second bar."""
    base = df[df["group"] == "baseline"].tail(1)
    second = cfg["second"] if cfg["second"] in df and df[cfg["second"]].notna().any() else None
    for group in [g for g in df["group"].unique() if g not in ("baseline", "-")]:
        sub = pd.concat([base, df[df["group"] == group]])
        labels = sub["name"].tolist()
        if group == "data_size" and "train_images" in sub and sub["train_images"].notna().all():
            sub = sub.sort_values("train_images")
            labels = [f"{int(n):,} imgs" + (" (baseline)" if nm == "baseline" else "")
                      for n, nm in zip(sub["train_images"], sub["name"])]
        vals = sub[cfg["metric"]].tolist()
        colors = [BASE_COLOR if n == "baseline" else RUN_COLOR for n in labels]
        colors[max(range(len(vals)), key=vals.__getitem__)] = BEST_COLOR

        x = list(range(len(vals)))
        width = 0.4 if second else 0.7
        fig, ax = plt.subplots(figsize=(max(5, 1.5 * len(vals)), 4))
        bars = ax.bar([i - width / 2 if second else i for i in x], vals, width, color=colors, label=cfg["label"])
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
        shown = list(vals)
        if second:
            v2 = sub[cfg["second"]].tolist()
            b2 = ax.bar([i + width / 2 for i in x], v2, width, color=SECOND_COLOR, label=cfg["second_label"])
            ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=8)
            shown += [v for v in v2 if pd.notna(v)]
            ax.legend(fontsize=8, loc="lower right")
        ax.set_xticks(x, labels, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel(cfg["label"])
        lo = min(shown)
        ax.set_ylim(max(0, lo - 0.1 * (1 - lo) - 0.05), min(1.0, max(shown) + 0.06))
        ax.set_title(f"{task.capitalize()}: {group.replace('_', ' ')}")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / f"{task}_{_safe(group)}.png", dpi=160)
        plt.close(fig)

def curve_charts(df: pd.DataFrame, task: str, cfg: dict, curves_dir: Path, out: Path) -> None:
    if not curves_dir.exists():
        return
    for group in [g for g in df["group"].unique() if g not in ("baseline", "-")]:
        names = ["baseline"] + df[df["group"] == group]["name"].tolist()
        fig, ax = plt.subplots(figsize=(6, 4))
        drawn = 0
        for n in names:
            f = curves_dir / f"{_safe(n)}.csv"
            if not f.exists():
                continue
            c = pd.read_csv(f)
            c.columns = [x.strip() for x in c.columns]
            if cfg["curve_col"] not in c:
                continue
            ax.plot(c["epoch"], c[cfg["curve_col"]], label=n,
                    color=BASE_COLOR if n == "baseline" else None, lw=2 if n == "baseline" else 1.5)
            drawn += 1
        if drawn:
            ax.set_xlabel("epoch"); ax.set_ylabel(cfg["curve_label"])
            ax.set_title(f"{task.capitalize()} training curves: {group.replace('_', ' ')}")
            ax.legend(fontsize=8); ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(out / f"{task}_curves_{_safe(group)}.png", dpi=160)
        plt.close(fig)


def speed_chart(df: pd.DataFrame, task: str, cfg: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(df["inference_ms_per_img"], df[cfg["metric"]], color=RUN_COLOR)
    for _, r in df.iterrows():
        ax.annotate(r["name"], (r["inference_ms_per_img"], r[cfg["metric"]]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("inference time (ms / image)"); ax.set_ylabel(cfg["label"])
    ax.set_title(f"{task.capitalize()}: accuracy vs speed")
    ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / f"{task}_speed_vs_accuracy.png", dpi=160)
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
        df = pd.read_csv(csv).drop_duplicates("name", keep="last")
        bar_charts(df, task, cfg, out)
        curve_charts(df, task, cfg, a.results / f"{task}_curves", out)
        speed_chart(df, task, cfg, out)

        best = df.loc[df[cfg["metric"]].idxmax()]
        base = df[df["group"] == "baseline"]
        md += [f"## {task.capitalize()}", ""]
        if len(base):
            b = base.iloc[-1][cfg["metric"]]
            md.append(f"- Baseline {cfg['label']}: **{b:.4f}**")
        md.append(f"- Best run: **{best['name']}** ({best['changed']}): {cfg['label']} **{best[cfg['metric']]:.4f}**")
        if len(base):
            md.append(f"- Improvement from tuning: **{best[cfg['metric']] - b:+.4f}**")
        table = df[[c for c in cfg["table_cols"] if c in df]]
        try:
            md += ["", table.to_markdown(index=False), ""]
        except ImportError:  # `tabulate` not installed
            md += ["", "```", table.to_string(index=False), "```", ""]
        print(f"{task}: {len(df)} runs, best = {best['name']} ({best[cfg['metric']]:.4f})")

    (a.results / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Figures -> {out}\nSummary -> {a.results / 'summary.md'}")


if __name__ == "__main__":
    main()
