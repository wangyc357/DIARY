"""Run CN, SN, IPLN, and DIPLN on one dataset with the same other settings.

Examples:
    python scripts/run_four_noise_strategies.py --dataset mnist
    python scripts/run_four_noise_strategies.py --dataset fmnist --runs 5
"""

from __future__ import annotations

import argparse
import copy
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("CN", "SN", "IPLN", "DIPLN")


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
    parser.add_argument("--recalculate-noise", action="append", default=[],
                        metavar="METHOD=true|false",
                        help="Override recovery noise recalculation for one method; repeat as needed")
    parser.add_argument("--sn-decay-rate", type=float, default=0.8)
    parser.add_argument("--sn-rounds", type=int,
                        help="SN step interval; default is FL.rounds * Trainer.local_epochs")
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
    recovery = effective_section(config, "Recover", ROOT / "config" /
                                 "recover" / f"{fl['recover']}.yaml")
    if recovery.get("name") != "DIARY":
        parser.error("This script requires FL.recover: DIARY")

    sn_rounds = (args.sn_rounds if args.sn_rounds is not None else
                 fl["rounds"] * config["Trainer"]["local_epochs"])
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
              f"recalculate_noise={variant['Recover']['args']['recalculate_noise']}",
              flush=True)
    if args.dry_run:
        return 0

    log_dir = ROOT / "logs" / dataset
    with tempfile.TemporaryDirectory(prefix="diary_noise_") as temp_dir:
        for run in range(1, args.runs + 1):
            for method in args.methods:
                temp_config = Path(temp_dir) / f"{dataset}_{method}.yaml"
                with temp_config.open("w", encoding="utf-8") as file:
                    yaml.safe_dump(variants[method], file, sort_keys=False)
                before = set(log_dir.glob("*.log")) if log_dir.exists() else set()
                print(f"[{run}/{args.runs}] {dataset}-{method}: running...",
                      flush=True)
                result = subprocess.run(
                    [sys.executable, "main.py", "--config", str(temp_config)],
                    cwd=ROOT,
                    check=False,
                )
                created = sorted(set(log_dir.glob("*.log")) - before)
                for path in created:
                    print(f"Saved log: {path}", flush=True)
                if result.returncode:
                    print(f"{dataset}-{method} failed (exit {result.returncode}); "
                          "stopping the batch.", file=sys.stderr)
                    return result.returncode
                print(f"[{run}/{args.runs}] {dataset}-{method}: finished",
                      flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
