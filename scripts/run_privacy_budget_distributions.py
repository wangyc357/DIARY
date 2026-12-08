"""Run three privacy-budget distributions on one DIARY dataset.

Examples:
    python scripts/run_privacy_budget_distributions.py --dataset mnist
    python scripts/run_privacy_budget_distributions.py --dataset fmnist --runs 5
    python scripts/run_privacy_budget_distributions.py --dataset mnist --dry-run

The fully resolved source configuration is saved once per batch. Every experiment
reloads that backup, changes only Fed_dp.budgets_setting, and saves its own YAML.
Completed logs and a summary survive interruption of later experiments.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DISTRIBUTIONS = ("ThreeLevels", "BoundedPareto", "BoundedMixGauss")
# Pareto and mixture parameters come from the examples in config/dp/Fed_dp.yaml.
# Their values exceed that file's max_epsilon=10, so the common default bound
# below is 20. This is explicit in each saved configuration.
PARAMETERS = {
    "ThreeLevels": [[0.3, 0.4, 0.3], [5.0, 8.0, 10.0]],
    "BoundedPareto": [2, 12],
    "BoundedMixGauss": [[0.2, 0.3, 0.5],
                        [[8.0, 0.5], [12.0, 0.5], [16.0, 0.5]]],
}


def read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def write_yaml(path: Path, value: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(value, handle, sort_keys=False, allow_unicode=True)


def resolve_config(source: Path) -> dict:
    """Apply the same top-level section precedence as main.py's parse_yaml."""
    user_config = read_yaml(source)
    fl = user_config["FL"]
    paths = [
        ROOT / "config" / "_base_" / f"{fl['dataset']}.yaml",
        ROOT / "config" / "sampler" / f"{fl['sampler']}.yaml",
    ]
    for enabled, folder, name in (
        (fl.get("with_DP"), "dp", "dp"),
        (fl.get("with_attack"), "attack", "attack"),
        (fl.get("with_defense"), "defense", "defense"),
        (fl.get("with_recover"), "recover", "recover"),
    ):
        if enabled:
            paths.append(ROOT / "config" / folder / f"{fl[name]}.yaml")
    config = {}
    for path in paths:
        config.update(read_yaml(path))
    config.update(user_config)
    return config


def make_variant(backup: dict, distribution: str, max_epsilon: float) -> dict:
    variant = copy.deepcopy(backup)
    setting = variant["Fed_dp"]["budgets_setting"]
    setting["name"] = distribution
    setting["args"] = copy.deepcopy(PARAMETERS[distribution])
    setting["max_epsilon"] = max_epsilon
    return variant


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", choices=("mnist", "fmnist", "cifar10"),
                        default="mnist", help="Select config/test/<dataset>.yaml")
    source.add_argument("--config", type=Path,
                        help="Use another dataset test YAML")
    parser.add_argument("--runs", type=int, default=1,
                        help="Complete three-distribution repetitions (default: 1)")
    parser.add_argument("--distributions", nargs="+", choices=DISTRIBUTIONS,
                        default=DISTRIBUTIONS,
                        help="Distributions to run, in order (default: all three)")
    parser.add_argument("--max-epsilon", type=float, default=20.0,
                        help="Shared clipping upper bound (default: 20)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show variants without training or writing files")
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if len(set(args.distributions)) != len(args.distributions):
        parser.error("--distributions cannot contain duplicates")
    source_path = (args.config or ROOT / "config" / "test" /
                   f"{args.dataset}.yaml").resolve()
    backup = resolve_config(source_path)
    fl = backup["FL"]
    if not fl.get("with_DP"):
        parser.error("The selected config must set FL.with_DP: true")
    if args.max_epsilon <= backup["Fed_dp"]["budgets_setting"]["min_epsilon"]:
        parser.error("--max-epsilon must exceed min_epsilon")
    dataset = fl["dataset"]
    for distribution in args.distributions:
        setting = make_variant(backup, distribution, args.max_epsilon)["Fed_dp"]["budgets_setting"]
        print(f"{distribution}: {setting}", flush=True)
    if args.dry_run:
        return 0

    log_root = ROOT / "logs" / dataset
    batch = log_root / "privacy_budget_comparison" / (
        "batch_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    batch.mkdir(parents=True)
    backup_path = batch / "source_config.yaml"
    write_yaml(backup_path, backup)
    print(f"Source config backup: {backup_path}", flush=True)

    for run in range(1, args.runs + 1):
        for distribution in args.distributions:
            # Reload the saved source for every experiment; never build a variant
            # from the preceding run's modified YAML.
            variant = make_variant(read_yaml(backup_path), distribution,
                                   args.max_epsilon)
            case = batch / f"run_{run}" / distribution
            case.mkdir(parents=True)
            config_path = case / "config.yaml"
            write_yaml(config_path, variant)
            before = set(log_root.glob("*.log"))
            print(f"[{run}/{args.runs}] {dataset} {distribution}: running...",
                  flush=True)
            result = subprocess.run(
                [sys.executable, "main.py", "--config", str(config_path)],
                cwd=ROOT, check=False,
            )
            created = sorted(set(log_root.glob("*.log")) - before)
            saved = []
            for log_path in created:
                destination = case / log_path.name
                shutil.copy2(log_path, destination)
                saved.append(str(destination))
                print(f"Saved log: {destination}", flush=True)
            record = {"run": run, "distribution": distribution,
                      "config": str(config_path), "logs": saved,
                      "exit_code": result.returncode}
            with (batch / "summary.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if result.returncode:
                print(f"{dataset} {distribution} failed (exit {result.returncode}); "
                      f"completed cases remain in {batch}", file=sys.stderr)
                return result.returncode
            if not saved:
                print(f"No new log found for {dataset} {distribution}; "
                      f"check {log_root}", file=sys.stderr)
                return 1
            print(f"[{run}/{args.runs}] {dataset} {distribution}: finished",
                  flush=True)
    print(f"All results: {batch}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
