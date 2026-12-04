"""Small helpers shared by the training and tuning scripts."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml


def load_sweep(path: str | Path) -> tuple[dict, list[dict]]:
    """Read a sweep YAML and expand it into a list of experiments.

    The YAML has a `base` config and `groups`. Each group changes ONE setting
    from the base (one-factor-at-a-time), which keeps the comparison easy to
    explain on a slide:

        base: {epochs: 50, lr0: 0.01}
        groups:
          learning_rate: {param: lr0, values: [0.001, 0.01, 0.02]}
          combo:                       # optional: several settings at once
            runs:
              - {name: best_guess, lr0: 0.005, imgsz: 832}

    Returns (base, experiments); each experiment is a dict with `name`,
    `group`, `changed` (what differs from base) and the full `params`.
    """
    cfg = yaml.safe_load(Path(path).read_text())
    base = cfg["base"]
    experiments = [{"name": "baseline", "group": "baseline", "changed": "-", "params": dict(base)}]
    seen = {"baseline"}

    for group, spec in (cfg.get("groups") or {}).items():
        if "param" in spec:
            for value in spec["values"]:
                if base.get(spec["param"]) == value:
                    continue  # identical to the baseline run, don't train it twice
                name = f"{group}={value}"
                experiments.append({
                    "name": name, "group": group, "changed": f"{spec['param']}={value}",
                    "params": {**base, spec["param"]: value},
                })
        for run in spec.get("runs", []):
            run = dict(run)
            name = run.pop("name")
            experiments.append({
                "name": name, "group": group,
                "changed": ", ".join(f"{k}={v}" for k, v in run.items()),
                "params": {**base, **run},
            })
        for e in experiments:
            if e["group"] == group:
                e["manual"] = bool(spec.get("manual", False))

    for e in experiments:
        if e["name"] in seen and e["group"] != "baseline":
            raise ValueError(f"Duplicate experiment name in sweep: {e['name']}")
        seen.add(e["name"])
    return base, experiments


def append_row(csv_path: str | Path, row: dict) -> None:
    """Append one result row to a CSV, adding new columns if needed."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if csv_path.exists():
        new = pd.concat([pd.read_csv(csv_path), new], ignore_index=True)
    new.to_csv(csv_path, index=False)


def done_names(csv_path: str | Path) -> set[str]:
    """Experiment names already in the results CSV (lets a sweep resume after a Colab disconnect)."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    return set(df["name"]) if "name" in df else set()
