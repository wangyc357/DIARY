"""Run CN, SN, IPLN, and DIPLN on one dataset with the same other settings.

Examples:
    python scripts/run_four_noise_strategies.py --dataset mnist
    python scripts/run_four_noise_strategies.py --dataset fmnist --runs 5
    python scripts/run_four_noise_strategies.py --dataset mnist --budget-distribution BoundedPareto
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
METHODS = ("CN", "SN", "IPLN", "DIPLN")
BUDGET_DISTRIBUTIONS = ("ThreeLevels", "BoundedPareto", "BoundedMixGauss")
# Pareto and mixture parameters follow the examples in config/dp/Fed_dp.yaml.
BUDGET_ARGS = {
    "ThreeLevels": [[0.3, 0.4, 0.3], [5.0, 8.0, 10.0]],
    "BoundedPareto": [2, 12],
    "BoundedMixGauss": [[0.2, 0.3, 0.5],
                        [[8.0, 0.5], [12.0, 0.5], [16.0, 0.5]]],
}


def parse_recalculate_overrides(values: list[str], parser: argparse.ArgumentParser) -> dict[str, bool]:
    overrides = {}
    for value in values:
        method, separator, choice = value.partition("=")
        method = method.upper()
        choice = choice.lower()
        if not separator or method not in METHODS or choice not in ("true", "false"):
            parser.error("--recalculate-noise must be METHOD=true|false "
                         "(METHOD: CN, SN, IPLN, DIPLN)")
        if method in overrides:
            parser.error(f"--recalculate-noise given twice for {method}")
        overrides[method] = choice == "true"
    if overrides.get("DIPLN") is False:
        parser.error("DIPLN requires recalculate_noise=true; select IPLN "
                     "to run without recalculation")
    return overrides


def read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        value = yaml.safe_load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def effective_section(config: dict, section: str, base_path: Path) -> dict:
    """Match parse_yaml's top-level replacement of a base config section."""
    if section in config:
        return copy.deepcopy(config[section])
    return copy.deepcopy(read_yaml(base_path)[section])


def apply_budget_distribution(dp: dict, distribution: str | None,
                              max_epsilon: float | None) -> dict:
    result = copy.deepcopy(dp)
    setting = result["budgets_setting"]
    if distribution is not None:
        if setting.get("name") != distribution:
            setting["args"] = copy.deepcopy(BUDGET_ARGS[distribution])
        setting["name"] = distribution
        # The example Pareto lower bound is 12 and mixture means reach 16;
        # max_epsilon=10 would collapse Pareto budgets to 10.
        if max_epsilon is None and distribution != "ThreeLevels":
            setting["max_epsilon"] = max(float(setting["max_epsilon"]), 20.0)
    if max_epsilon is not None:
        setting["max_epsilon"] = max_epsilon
    return result


def method_config(
    config: dict,
    dp: dict,
    recovery: dict,
    method: str,
    sn_decay_rate: float,
    sn_rounds: int,
    ipln_decay_rate: float,
    recovery_decay_rate: float,
    recalculate_noise: bool | None = None,
) -> dict:
    variant = copy.deepcopy(config)
    variant["Fed_dp"] = copy.deepcopy(dp)
    variant["Recover"] = copy.deepcopy(recovery)

    if method == "CN":
        variant["Fed_dp"]["noise_config"] = {"type": "CN"}
    elif method == "SN":
        variant["Fed_dp"]["noise_config"] = {
            "type": "SN",
            "decay_rate": sn_decay_rate,
            "rounds": sn_rounds,
        }
    else:
        variant["Fed_dp"]["noise_config"] = {
            "type": "IPLN",
            "decay_rate": ipln_decay_rate,
        }

    # Baselines keep their original noise schedule through recovery. DIPLN
    # recalculates the remaining budget and starts the new IPLN schedule.
    variant["Recover"]["args"]["recalculate_noise"] = (
        method == "DIPLN" if recalculate_noise is None else recalculate_noise
    )
    if method == "DIPLN":
        variant["Fed_dp"]["new_noise_config"] = {
            "type": "IPLN",
            "decay_rate": recovery_decay_rate,
        }
    return variant


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", choices=("mnist", "fmnist", "cifar10"),
                        default="fmnist", help="Select config/test/<dataset>.yaml")
    source.add_argument("--config", type=Path,
                        help="Use an existing test YAML instead of --dataset")
    parser.add_argument("--runs", type=int, default=1,
                        help="Number of complete four-method runs (default: 1)")
    parser.add_argument("--methods", nargs="+", choices=METHODS,
                        default=METHODS,
                        help="Noise types to run, in the given order (default: all four)")
    parser.add_argument("--budget-distribution", choices=BUDGET_DISTRIBUTIONS,
                        help="Use this privacy-budget distribution for every noise method; "
                             "default keeps the selected YAML setting")
    parser.add_argument("--budget-max-epsilon", type=float,
                        help="Override the budget clipping upper bound; Pareto and "
                             "MixGauss otherwise use at least 20")
    parser.add_argument("--recalculate-noise", action="append", default=[],
                        metavar="METHOD=true|false",
                        help="Override recovery noise recalculation for one method; repeat as needed")
    parser.add_argument("--sn-decay-rate", type=float, default=0.8)
    parser.add_argument("--sn-rounds", type=int,
                        help="SN step interval; default is FL.rounds + FL.recover_rounds")
    parser.add_argument("--ipln-decay-rate", type=float,
                        help="Training IPLN rate; default comes from Fed_dp.yaml")
    parser.add_argument("--recovery-decay-rate", type=float,
                        help="DIPLN recovery IPLN rate; default comes from Fed_dp.yaml")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the four configurations without training")
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if len(set(args.methods)) != len(args.methods):
        parser.error("--methods cannot contain duplicates")
    recalculate_overrides = parse_recalculate_overrides(args.recalculate_noise, parser)
    config_path = (args.config or ROOT / "config" / "test" /
                   f"{args.dataset}.yaml").resolve()
    config = read_yaml(config_path)
    fl = config["FL"]
    if not (fl.get("with_DP") and fl.get("with_recover")):
        parser.error("The chosen config must enable FL.with_DP and FL.with_recover")
    dataset = fl["dataset"]
    dp = effective_section(config, "Fed_dp", ROOT / "config" / "dp" /
                           f"{fl['dp']}.yaml")
    dp = apply_budget_distribution(dp, args.budget_distribution,
                                   args.budget_max_epsilon)
    setting = dp["budgets_setting"]
    if setting["max_epsilon"] <= setting["min_epsilon"]:
        parser.error("Budget max_epsilon must exceed min_epsilon")
    if (setting["name"] == "BoundedPareto" and
            setting["max_epsilon"] <= setting["args"][1]):
        parser.error("BoundedPareto max_epsilon must exceed its lower bound")
    recovery = effective_section(config, "Recover", ROOT / "config" /
                                 "recover" / f"{fl['recover']}.yaml")
    if recovery.get("name") != "DIARY":
        parser.error("This script requires FL.recover: DIARY")

    sn_rounds = (args.sn_rounds if args.sn_rounds is not None else
                 fl["rounds"] + fl["recover_rounds"])
    if sn_rounds < 1 or not 0 < args.sn_decay_rate <= 1:
        parser.error("SN requires --sn-rounds >= 1 and 0 < --sn-decay-rate <= 1")
    active_noise = dp["noise_config"]
    ipln_rate = (args.ipln_decay_rate if args.ipln_decay_rate is not None else
                 active_noise.get("decay_rate", 0.5)
                 if active_noise.get("type") == "IPLN" else 0.5)
    new_noise = dp.get("new_noise_config", {})
    recovery_rate = (args.recovery_decay_rate
                     if args.recovery_decay_rate is not None else
                     new_noise.get("decay_rate", 0.1)
                     if new_noise.get("type") == "IPLN" else 0.1)
    if ipln_rate < 0 or recovery_rate < 0:
        parser.error("IPLN decay rates must be non-negative")

    variants = {
        method: method_config(config, dp, recovery, method,
                              args.sn_decay_rate, sn_rounds, ipln_rate,
                              recovery_rate, recalculate_overrides.get(method))
        for method in args.methods
    }
    for method, variant in variants.items():
        print(f"{method}: training={variant['Fed_dp']['noise_config']}, "
              f"recalculate_noise={variant['Recover']['args']['recalculate_noise']}, "
              f"budgets={variant['Fed_dp']['budgets_setting']}",
              flush=True)
    if args.dry_run:
        return 0

    log_dir = ROOT / "logs" / dataset
    batch_dir = log_dir / "four_noise_strategies" / setting["name"] / (
        "batch_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    batch_dir.mkdir(parents=True)
    source_backup = batch_dir / "source_config.yaml"
    # Save every effective section, including the dataset/model/sampler/attack
    # settings normally inherited by main.py from separate YAML files.
    source_config = {}
    inherited = [ROOT / "config" / "_base_" / f"{dataset}.yaml",
                 ROOT / "config" / "sampler" / f"{fl['sampler']}.yaml"]
    for enabled, folder, name in (
        (fl.get("with_DP"), "dp", "dp"),
        (fl.get("with_attack"), "attack", "attack"),
        (fl.get("with_defense"), "defense", "defense"),
        (fl.get("with_recover"), "recover", "recover"),
    ):
        if enabled:
            inherited.append(ROOT / "config" / folder / f"{fl[name]}.yaml")
    for path in inherited:
        source_config.update(read_yaml(path))
    source_config.update(config)
    with source_backup.open("w", encoding="utf-8") as file:
        yaml.safe_dump(source_config, file, sort_keys=False)
    print(f"Source config backup: {source_backup}", flush=True)
    for run in range(1, args.runs + 1):
        for method in args.methods:
            # Reload the original snapshot so no preceding method's changes leak in.
            original = read_yaml(source_backup)
            fresh_dp = apply_budget_distribution(original["Fed_dp"],
                                                 args.budget_distribution,
                                                 args.budget_max_epsilon)
            variant = method_config(original, fresh_dp, original["Recover"], method,
                                    args.sn_decay_rate, sn_rounds, ipln_rate,
                                    recovery_rate, recalculate_overrides.get(method))
            case_dir = batch_dir / f"run_{run}" / method
            case_dir.mkdir(parents=True)
            temp_config = case_dir / "config.yaml"
            with temp_config.open("w", encoding="utf-8") as file:
                yaml.safe_dump(variant, file, sort_keys=False)
            before = set(log_dir.glob("*.log"))
            print(f"[{run}/{args.runs}] {dataset}-{method}: running...",
                  flush=True)
            result = subprocess.run(
                [sys.executable, "main.py", "--config", str(temp_config)],
                cwd=ROOT,
                check=False,
            )
            created = sorted(set(log_dir.glob("*.log")) - before)
            saved = []
            for path in created:
                destination = case_dir / path.name
                shutil.copy2(path, destination)
                saved.append(str(destination))
                print(f"Saved log: {destination}", flush=True)
            with (batch_dir / "summary.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps({"run": run, "method": method,
                                       "distribution": fresh_dp["budgets_setting"]["name"],
                                       "config": str(temp_config), "logs": saved,
                                       "exit_code": result.returncode}) + "\n")
            if result.returncode:
                print(f"{dataset}-{method} failed (exit {result.returncode}); "
                      "stopping the batch.", file=sys.stderr)
                return result.returncode
            if not saved:
                print(f"{dataset}-{method} produced no new log; stopping the batch.",
                      file=sys.stderr)
                return 1
            print(f"[{run}/{args.runs}] {dataset}-{method}: finished",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
