"""Run the Figure 7 combinations and collect final recovery accuracy."""

import argparse
import csv
import statistics
from datetime import datetime
from pathlib import Path

import yaml

from run_fig5 import BUDGET_ARGS, run_experiment


METHODS = ('CN', 'SN', 'IPLN', 'DIPLN')


def final_recovery_accuracy(result_dir):
    """Return each run's last recovery MA from its per-round CSV."""
    last = {}
    with (result_dir / 'per_run_accuracy.csv').open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['stage'] == 'recovery':
                run = int(row['run'])
                step = int(row['round'])
                if run not in last or step > last[run][0]:
                    last[run] = (step, float(row['main_accuracy']))
    if not last:
        raise RuntimeError(f'No recovery MA found in {result_dir}')
    return [value for _, value in (last[run] for run in sorted(last))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['mnist', 'fmnist'],
                        default=['mnist', 'fmnist'])
    parser.add_argument('--budgets', nargs='+', choices=list(BUDGET_ARGS),
                        default=list(BUDGET_ARGS))
    parser.add_argument('--methods', nargs='+', choices=METHODS,
                        default=list(METHODS))
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--output-dir', default='results/fig7')
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be at least 1')

    root = Path(__file__).resolve().parents[1]
    output_root = (root / args.output_dir / f'batch_{datetime.now():%Y%m%d_%H%M%S_%f}').resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    args.output_dir = str(output_root)
    summary_path = output_root / 'figure7_summary.csv'
    # Flush after each combination so an interrupted batch retains completed data.
    with summary_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['dataset', 'budget_distribution', 'noise_method', 'runs',
                         'final_mean_main_accuracy_percent',
                         'final_std_main_accuracy_percent', 'result_directory'])
        stream.flush()
        total = len(args.datasets) * len(args.budgets) * len(args.methods)
        completed = 0
        for dataset in args.datasets:
            config_path = root / 'config/test' / f'{dataset}.yaml'
            with config_path.open(encoding='utf-8') as config_stream:
                config = yaml.safe_load(config_stream)
            for budget in args.budgets:
                for method in args.methods:
                    completed += 1
                    print(f'Combination {completed}/{total}: '
                          f'{dataset} {budget} {method}', flush=True)
                    result_dir = run_experiment(args, root, config_path, config,
                                                budget, method)
                    values = final_recovery_accuracy(result_dir)
                    if len(values) != args.runs:
                        raise RuntimeError(
                            f'Expected {args.runs} recovery results in {result_dir}; '
                            f'found {len(values)}'
                        )
                    writer.writerow([
                        dataset, budget, method, len(values),
                        statistics.fmean(values),
                        statistics.stdev(values) if len(values) > 1 else 0,
                        str(result_dir.relative_to(root)),
                    ])
                    stream.flush()
    print(f'Figure 7 summary: {summary_path}', flush=True)


if __name__ == '__main__':
    main()
