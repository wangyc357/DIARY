"""Compare exact group retraining with 1, 2, and 3 groups on MNIST.

One trial shares the same initialization across all configurations. Each
completed run is saved before starting the next configuration.
"""

import argparse
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

from run_approx_unlearning_grouping_comparison import read_accuracy, write_csv


GROUPED_METHODS = ('random', 'spectral', 'noise_aware')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('mnist', 'fmnist'), default='mnist')
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--group-counts', nargs='+', type=int, default=[1, 2, 3])
    parser.add_argument('--methods', nargs='+', choices=GROUPED_METHODS,
                        default=GROUPED_METHODS)
    parser.add_argument('--noise-weight', type=float, default=0.3)
    parser.add_argument('--output-dir', default='results/exact_grouping_comparison')
    args = parser.parse_args()
    if args.runs < 1 or not 0 <= args.noise_weight <= 1:
        parser.error('--runs must be positive and --noise-weight must be in [0, 1]')
    if not args.group_counts or any(k < 1 for k in args.group_counts):
        parser.error('--group-counts must contain positive integers')
    if len(set(args.group_counts)) != len(args.group_counts):
        parser.error('--group-counts must not contain duplicates')
    if len(set(args.methods)) != len(args.methods):
        parser.error('--methods must not contain duplicates')

    root = Path(__file__).resolve().parents[1]
    config_path = root / 'config' / 'test' / f'{args.dataset}.yaml'
    with config_path.open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    if config['FL']['name'] != 'GroupedFedAvg':
        parser.error(f'{config_path} must use FL.name: GroupedFedAvg')
    if not (config['FL']['with_attack'] and config['FL']['with_recover']):
        parser.error(f'{config_path} must enable attack and recovery')
    if max(args.group_counts) > config['FL']['num_clients']:
        parser.error('group count cannot exceed the number of clients')

    batch_name = f'batch_{datetime.now():%Y%m%d_%H%M%S_%f}'
    output_root = (root / args.output_dir / batch_name).resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    state_root = root / 'experiment_states' / 'exact_grouping_comparison' / batch_name
    state_root.mkdir(parents=True, exist_ok=False)
    summary_path = output_root / 'per_run_summary.csv'
    combinations = [(1, 'none') if k == 1 else (k, method)
                    for k in args.group_counts
                    for method in (('none',) if k == 1 else args.methods)]

    with summary_path.open('w', newline='', encoding='utf-8') as summary_stream:
        summary = csv.writer(summary_stream)
        summary.writerow(['dataset', 'run', 'num_groups', 'method', 'status',
                          'training_ma_percent', 'training_ba_percent',
                          'recovery_ma_percent', 'recovery_ba_percent',
                          'accuracy_csv', 'run_log', 'console_log', 'error'])
        summary_stream.flush()
        failures = 0

        for run_number in range(1, args.runs + 1):
            state_path = state_root / f'{args.dataset}_run_{run_number}.pt'
            for index, (group_count, method) in enumerate(combinations, start=1):
                run_dir = output_root / args.dataset / f'run_{run_number}' / f'groups_{group_count}_{method}'
                run_dir.mkdir(parents=True, exist_ok=False)
                log_path = run_dir / 'run.log'
                console_path = run_dir / 'console.log'
                accuracy_path = run_dir / 'accuracy.csv'
                state_mode = 'reuse' if state_path.exists() else 'create'
                command = [
                    sys.executable, 'main.py', '--config', str(config_path),
                    '--log-file', str(log_path),
                    '--experiment-state', str(state_path), '--state-mode', state_mode,
                    '--set', f'seed={config["seed"] + run_number - 1}',
                    '--set', f'FL.num_groups={group_count}',
                    '--set', f'FL.grouping_method={method}',
                    '--set', f'FL.group_noise_weight={args.noise_weight}',
                ]
                print(f'[{run_number}/{args.runs}] Combination {index}/{len(combinations)}: '
                      f'{args.dataset}, {group_count} group(s), {method}', flush=True)
                with console_path.open('w', encoding='utf-8') as console_stream:
                    process = subprocess.run(command, cwd=root, stdout=console_stream,
                                             stderr=subprocess.STDOUT, check=False)

                error = ''
                final = None
                if process.returncode:
                    error = f'main.py exited with code {process.returncode}'
                elif not log_path.is_file():
                    error = 'main.py did not create run.log'
                else:
                    try:
                        rows, final = read_accuracy(log_path.read_text(encoding='utf-8'))
                        write_csv(accuracy_path,
                                  ['stage', 'scope', 'group_id', 'round',
                                   'main_accuracy_percent', 'backdoor_accuracy_percent'], rows)
                    except (OSError, ValueError, RuntimeError) as exc:
                        error = str(exc)

                summary.writerow([
                    args.dataset, run_number, group_count, method,
                    'failed' if error else 'complete',
                    *(final['training'] if final and not error else ('', '')),
                    *(final['recovery'] if final and not error else ('', '')),
                    str(accuracy_path.relative_to(root)) if not error else '',
                    str(log_path.relative_to(root)) if log_path.is_file() else '',
                    str(console_path.relative_to(root)), error,
                ])
                summary_stream.flush()
                if error:
                    failures += 1
                    print(f'Failed: {error}; see {console_path}', flush=True)
                else:
                    print(f'Saved: {accuracy_path}', flush=True)

    print(f'Summary: {summary_path}', flush=True)
    if failures:
        raise SystemExit(f'{failures} run(s) failed; completed runs remain saved')


if __name__ == '__main__':
    main()
