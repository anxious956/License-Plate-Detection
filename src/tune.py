"""Run a hyperparameter sweep (detector or state classifier) from a YAML file.

Each experiment changes one setting from the baseline (see configs/*_sweep.yaml).
Results are appended to results/<task>_experiments.csv. Finished experiments are
skipped, so re-running after a Colab disconnect continues where it stopped.

Usage:
    python src/tune.py detector   --data data/plates_yolo/data.yaml
    python src/tune.py classifier --data "data/new plates"
    python src/tune.py detector   --data ... --only model_size learning_rate
    python src/tune.py detector   --data ... --only final       # the manual final combo
    python src/tune.py classifier --data ... --list              # print the plan only
"""
from __future__ import annotations

import argparse

from sweep_utils import done_names, load_sweep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["detector", "classifier"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--sweep", help="default: configs/<task>_sweep.yaml")
    ap.add_argument("--only", nargs="*", help="run only these groups (baseline always included)")
    ap.add_argument("--epochs", type=int, help="override epochs for every run (quick tests)")
    ap.add_argument("--project", help="where run folders go (default runs/detect or runs/classify)")
    ap.add_argument("--results-csv", help="default: results/<task>_experiments.csv")
    ap.add_argument("--device", default=None, help="detector only: 0, cpu, ...")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--extra-test", help="second test set: detector = OpenALPR US data.yaml, "
                                         "classifier = folder of state sub-folders (e.g. archive/data)")
    ap.add_argument("--list", action="store_true", help="print the experiments and exit")
    a = ap.parse_args()

    sweep = a.sweep or f"configs/{a.task}_sweep.yaml"
    results_csv = a.results_csv or f"results/{a.task}_experiments.csv"
    _, experiments = load_sweep(sweep)
    if a.only:
        experiments = [e for e in experiments if e["group"] in {"baseline", *a.only}]
    else:  # groups marked `manual: true` (the final combo) only run when named in --only
        experiments = [e for e in experiments if not e.get("manual")]
    finished = done_names(results_csv)

    for i, e in enumerate(experiments, 1):
        status = "done" if e["name"] in finished else "todo"
        print(f"[{i:2d}/{len(experiments)}] {status}  {e['group']:15s} {e['name']:30s} {e['changed']}")
    if a.list:
        return

    for e in experiments:
        if e["name"] in finished:
            continue
        params = dict(e["params"])
        if a.epochs:
            params["epochs"] = a.epochs
        print(f"\n===== {e['name']}  ({e['changed']}) =====")
        common = dict(results_csv=results_csv, group=e["group"], changed=e["changed"],
                      workers=a.workers, extra_test=a.extra_test)
        if a.task == "detector":
            from train_detector import run_experiment
            run_experiment(e["name"], a.data, params, project=a.project or "runs/detect",
                           device=a.device, **common)
        else:
            from train_classifier import run_experiment
            run_experiment(e["name"], a.data, params, out_dir=a.project or "runs/classify", **common)


if __name__ == "__main__":
    main()
