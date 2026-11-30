"""Run the Figure 7 experiment combinations on a selected dataset."""

import argparse
import csv
import statistics
from datetime import datetime
from pathlib import Path

import yaml

from run_fig5 import BUDGET_ARGS, run_experiment
from run_fig7 import METHODS, final_recovery_accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['mnist', 'fmnist', 'cifar10'],
                        default='cifar10')
    parser.add_argument('--budgets', nargs='+', choices=list(BUDGET_ARGS),
                        default=list(BUDGET_ARGS))
    parser.add_argument('--methods', nargs='+', choices=METHODS,
                        default=list(METHODS))
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--output-dir', default='results/fig12')
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be at least 1')

    root = Path(__file__).resolve().parents[1]
    output_root = (root / args.output_dir / f'batch_{datetime.now():%Y%m%d_%H%M%S_%f}').resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    args.output_dir = str(output_root)
    summary_path = output_root / 'figure12_summary.csv'
    config_path = root / 'config/test' / f'{args.dataset}.yaml'
    with config_path.open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)

    with summary_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['dataset', 'budget_distribution', 'noise_method', 'runs',
                         'final_mean_main_accuracy_percent',
                         'final_std_main_accuracy_percent', 'result_directory'])
        stream.flush()
        total = len(args.budgets) * len(args.methods)
        completed = 0
        for budget in args.budgets:
            for method in args.methods:
                completed += 1
                print(f'Combination {completed}/{total}: '
                      f'{args.dataset} {budget} {method}', flush=True)
                result_dir = run_experiment(args, root, config_path, config,
                                            budget, method)
                values = final_recovery_accuracy(result_dir)
                if len(values) != args.runs:
                    raise RuntimeError(
                        f'Expected {args.runs} recovery results in {result_dir}; '
                        f'found {len(values)}'
                    )
                writer.writerow([
                    args.dataset, budget, method, len(values),
                    statistics.fmean(values),
                    statistics.stdev(values) if len(values) > 1 else 0,
                    str(result_dir.relative_to(root)),
                ])
                stream.flush()
    print(f'Figure 12 summary: {summary_path}', flush=True)


if __name__ == '__main__':
    main()
