"""Run isolated-group DIARY with random, FedCIO, or noise-aware grouping.

Examples:
    python scripts/run_grouped_diary.py --datasets mnist --num-groups 3
    python scripts/run_grouped_diary.py --datasets mnist fmnist --runs 3
    python scripts/run_grouped_diary.py --mnist-target 5 --fmnist-target 2 --dry-run
    python scripts/run_grouped_diary.py --datasets fmnist --methods noise_aware --dry-run
    python scripts/run_grouped_diary.py --datasets mnist --methods noise_aware --all-targets --runs 3

All methods use the same seed and source configuration for a given trial.
With --all-targets, repeat each target (0-9) independently using the same seed
sequence. Each target has its own target_N/batch_* directory for plotting.
Random grouping skips pretraining. Both spectral methods use private pilot updates
from all clients with a separate target epsilon of 1 per client.
Only noise_aware uses the optional spectral screen before grouping.
All methods use FIND (HDBSCAN) within each active group during formal training.
Only the final training and recovery models are evaluated.
With one group, the original FedAvg/DIARY path runs without pilot training.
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

if __package__:
    from .run_four_noise_strategies import BUDGET_DISTRIBUTIONS, apply_budget_distribution
else:
    from run_four_noise_strategies import BUDGET_DISTRIBUTIONS, apply_budget_distribution


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("random", "fedcio", "noise_aware")
# ThreeLevels
# BoundedPareto
# BoundedMixGauss
DEFAULT_BUDGET_DISTRIBUTION = "ThreeLevels"

# DBA target labels for both training and BA evaluation (0-9).
MNIST_TARGET = 2
FMNIST_TARGET = 2


def read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        result = yaml.safe_load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return result


def source_config(dataset: str) -> dict:
    test = read_yaml(ROOT / "config" / "test" / f"{dataset}.yaml")
    fl = test["FL"]
    if not (fl.get("with_DP") and fl.get("with_attack") and
            fl.get("with_defense") and fl.get("with_recover")):
        raise ValueError("The dataset config must enable DP, attack, FIND, and recovery")
    if fl["defense"] != "FIND" or fl["recover"] != "DIARY":
        raise ValueError("The dataset config must use FIND and DIARY")

    paths = [ROOT / "config" / "_base_" / f"{dataset}.yaml",
             ROOT / "config" / "sampler" / f"{fl['sampler']}.yaml",
             ROOT / "config" / "dp" / f"{fl['dp']}.yaml",
             ROOT / "config" / "attack" / f"{fl['attack']}.yaml",
             ROOT / "config" / "defense" / f"{fl['defense']}.yaml",
             ROOT / "config" / "recover" / f"{fl['recover']}.yaml"]
    merged = {}
    for path in paths:
        merged.update(read_yaml(path))
    merged.update(test)
    return merged


def case_config(source: dict, method: str, groups: int, pilot_rounds: int,
                noise_weight: float, prefilter_find: bool, seed: int) -> dict:
    config = copy.deepcopy(source)
    fl = config["FL"]
    use_pilot = groups > 1 and method != "random"
    fl.update(name="GroupedFedAvg", grouping_method=method, num_groups=groups,
              grouping_pretrain_rounds=pilot_rounds if use_pilot else 0,
              grouping_pretrain_epsilon=1.0 if use_pilot else 0.0,
              grouping_prefilter_find=groups > 1 and method == "noise_aware" and prefilter_find,
              group_noise_weight=noise_weight)
    config["seed"] = seed
    # The group count comes from FL.num_clients; align the selector for K=1,
    # where training delegates to the original FedAvg implementation.
    config["Selector"]["args"]["num_clients"] = fl["num_clients"]
    dp = config["Fed_dp"]
    train_decay = dp["noise_config"].get("decay_rate", 0.5)
    recover_decay = dp["new_noise_config"].get("decay_rate", 0.05)
    dp["noise_config"] = {"type": "IPLN", "decay_rate": train_decay}
    dp["new_noise_config"] = {"type": "IPLN", "decay_rate": recover_decay}
    config["Recover"]["args"]["recalculate_noise"] = True
    return config


def write_yaml(path: Path, value: dict) -> None:
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(value, stream, sort_keys=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("mnist", "fmnist"),
                        default=("mnist", "fmnist"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--all-targets", action="store_true",
                        help="Run every DBA target from 0 through 9 for each selected dataset")
    parser.add_argument("--mnist-target", type=int, choices=range(10),
                        help=f"MNIST DBA target digit (default: {MNIST_TARGET})")
    parser.add_argument("--fmnist-target", type=int, choices=range(10),
                        help=f"Fashion-MNIST DBA target class (default: {FMNIST_TARGET})")
    parser.add_argument("--budget-distribution", choices=BUDGET_DISTRIBUTIONS,
                        default=DEFAULT_BUDGET_DISTRIBUTION,
                        help="Privacy budget distribution (default: %(default)s)")
    parser.add_argument("--num-groups", type=int, default=3)
    parser.add_argument("--pilot-rounds", type=int, default=1,
                        help="Private pilot rounds sharing epsilon=1 per client (default: %(default)s)")
    parser.add_argument("--noise-weight", type=float, default=0.3,
                        help="Noise similarity weight for noise_aware grouping")
    parser.add_argument("--no-prefilter-find", dest="prefilter_find",
                        action="store_false", help="Disable spectral screening before noise_aware grouping")
    parser.add_argument("--runs", type=int, default=1,
                        help="Repetitions per dataset, method and target (default: 1)")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results" / "grouped_diary")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if len(set(args.datasets)) != len(args.datasets) or len(set(args.methods)) != len(args.methods):
        parser.error("datasets and methods cannot contain duplicates")
    if args.runs < 1 or args.pilot_rounds < 0 or not 0 <= args.noise_weight <= 1:
        parser.error("runs must be positive; pilot-rounds >= 0; noise-weight must be in [0, 1]")
    if args.num_groups > 1 and args.pilot_rounds == 0 and any(m != "random" for m in args.methods):
        parser.error("Spectral grouping requires at least one pilot round")

    if args.all_targets and (args.mnist_target is not None or args.fmnist_target is not None):
        parser.error("--all-targets cannot be combined with --mnist-target or --fmnist-target")
    targets = {
        "mnist": MNIST_TARGET if args.mnist_target is None else args.mnist_target,
        "fmnist": FMNIST_TARGET if args.fmnist_target is None else args.fmnist_target,
    }
    sources = {}
    for dataset in args.datasets:
        source = source_config(dataset)
        source["Fed_dp"] = apply_budget_distribution(
            source["Fed_dp"], args.budget_distribution, max_epsilon=None
        )
        num_clients = source["FL"]["num_clients"]
        if not 1 <= args.num_groups <= num_clients // 3:
            parser.error(f"{dataset}: --num-groups must be 1..{num_clients // 3} "
                         "so every group has at least three clients")
        for target in (range(10) if args.all_targets else [targets[dataset]]):
            if type(target) is not int or not 0 <= target <= 9:
                parser.error(f"{dataset}: target must be an integer from 0 to 9")
            original = copy.deepcopy(source)
            original["Attack"]["args"]["poison_label_swap"] = target
            sources[dataset, target] = original

    print(f"Planned cases: {len(sources) * len(args.methods) * args.runs} "
          f"({args.runs} run(s) per dataset, method and target)", flush=True)
    for (dataset, target), source in sources.items():
        for method in args.methods:
            case = case_config(source, method, args.num_groups, args.pilot_rounds,
                               args.noise_weight, args.prefilter_find, source["seed"])
            print(f"{dataset} {method}: groups={args.num_groups}, "
                  f"poison_label_swap={target}, "
                  f"pilot_rounds={case['FL']['grouping_pretrain_rounds']}, "
                  f"pilot_epsilon={case['FL']['grouping_pretrain_epsilon']}, "
                  f"spectral_prefilter={case['FL']['grouping_prefilter_find']}, "
                  f"training_FIND_HDBSCAN={case['FL']['with_defense']}, "
                  f"training={case['Fed_dp']['noise_config']}, "
                  f"recovery={case['Fed_dp']['new_noise_config']}, "
                  f"budget={case['Fed_dp']['budgets_setting']['name']}, "
                  f"recovery_args={case['Recover']['args']}", flush=True)
    if args.dry_run:
        return 0

    output = args.output_dir.resolve()
    batch_name = "batch_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for (dataset, target), source in sources.items():
        parent = output / f"target_{target}" if args.all_targets else output
        batch = parent / batch_name
        summary = batch / "summary.jsonl"
        dataset_dir = batch / dataset
        dataset_dir.mkdir(parents=True)
        snapshot = dataset_dir / "source_config.yaml"
        write_yaml(snapshot, source)
        log_dir = ROOT / "logs" / dataset
        for run in range(1, args.runs + 1):
            for method in args.methods:
                # Reload the snapshot so settings cannot leak between cases.
                original = read_yaml(snapshot)
                case = case_config(original, method, args.num_groups, args.pilot_rounds,
                                   args.noise_weight, args.prefilter_find,
                                   original["seed"] + run - 1)
                case_dir = dataset_dir / f"run_{run}" / method
                case_dir.mkdir(parents=True)
                config_path = case_dir / "config.yaml"
                label = f"target{target}_run{run}"
                console_path = case_dir / f"console_{label}.log"
                write_yaml(config_path, case)
                budget_name = case["Fed_dp"]["budgets_setting"]["name"]
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                log_name = (f"DIARY_DIPLN_{method}_K{args.num_groups}_{budget_name}_"
                            f"{label}_{timestamp}.log")
                log_path = log_dir / log_name
                progress = f"[{dataset} target={target} {run}/{args.runs} {method}]"
                print(f"{progress} running", flush=True)
                with console_path.open("w", encoding="utf-8") as console:
                    result = subprocess.run(
                        [sys.executable, "main.py", "--config", str(config_path),
                         "--log-name", log_name],
                        cwd=ROOT, stdout=console, stderr=subprocess.STDOUT, check=False,
                    )
                saved = []
                if log_path.is_file():
                    destination = case_dir / log_name
                    shutil.copy2(log_path, destination)
                    saved.append(str(destination))
                with summary.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"dataset": dataset, "run": run,
                                             "method": method, "num_groups": args.num_groups,
                                             "poison_label_swap": target, "seed": case["seed"],
                                             "console": str(console_path),
                                             "config": str(config_path), "logs": saved,
                                             "exit_code": result.returncode}) + "\n")
                if result.returncode or not saved:
                    print(f"Case failed; see {console_path}", file=sys.stderr)
                    return result.returncode or 1
                print(f"{progress} saved {saved}", flush=True)
        print(f"Finished {dataset} target={target}. Summary: {summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
