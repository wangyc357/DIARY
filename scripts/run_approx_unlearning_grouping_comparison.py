"""Compare four grouping methods on MNIST and Fashion-MNIST.

Each trial shares one saved initialization across methods. Every completed run
is written to disk before the next run starts.
"""

import argparse
import csv
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml


METHODS = ('none', 'random', 'spectral', 'noise_aware')
ACCURACY = r'([0-9]+(?:\.[0-9]+)?)%'


def read_accuracy(log_text):
    """Return group curves and final global MA/BA from a grouped run log."""
    rows = []
    final = {}
    stage = 'training'
    group_id = None
    round_number = None
    pending_ma = None
    pending_global_stage = None

    for line in log_text.splitlines():
        match = re.search(r'----- Group\s+(\d+) Round\s+(\d+) -----', line)
        if match:
            stage, group_id, round_number = 'training', int(match[1]), int(match[2]) + 1
            pending_ma = None
            continue

        match = re.search(r'Begin Recover Group (\d+)', line)
        if match:
            stage, group_id, round_number = 'recovery', int(match[1]), None
            pending_ma = None
            continue

        match = re.search(r'DIARY Recover Round\s+(\d+)', line)
        if match:
            round_number = int(match[1]) + 1
            pending_ma = None
            continue

        match = re.search(r'Recovered grouped global model testing accuracy:\s*' + ACCURACY, line)
        if match:
            final['recovery'] = [float(match[1]), None]
            pending_global_stage = 'recovery'
            pending_ma = None
            continue

        match = re.search(r'Grouped global model testing accuracy:\s*' + ACCURACY, line)
        if match:
            final['training'] = [float(match[1]), None]
            pending_global_stage = 'training'
            pending_ma = None
            continue

        match = re.search(r'Grouped global model attack accuracy:\s*' + ACCURACY, line)
        if match:
            final['training'][1] = float(match[1])
            pending_global_stage = None
            continue

        match = re.search(r'Group (\d+) testing accuracy:\s*' + ACCURACY, line)
        if match:
            pending_ma = float(match[2])
            continue

        match = re.search(r'Group (\d+) attack accuracy:\s*' + ACCURACY, line)
        if match and pending_ma is not None:
            rows.append((stage, 'group', int(match[1]), round_number,
                         pending_ma, float(match[2])))
            pending_ma = None
            continue

        match = re.search(r'Testing accuracy:\s*' + ACCURACY, line)
        if match and stage == 'recovery':
            pending_ma = float(match[1])
            continue

        match = re.search(r'Attack accuracy:\s*' + ACCURACY, line)
        if match:
            if pending_global_stage == 'recovery':
                final['recovery'][1] = float(match[1])
                pending_global_stage = None
            elif stage == 'recovery' and pending_ma is not None:
                rows.append((stage, 'group', group_id, round_number,
                             pending_ma, float(match[1])))
                pending_ma = None

    for required_stage in ('training', 'recovery'):
        if required_stage not in final or None in final[required_stage]:
            raise RuntimeError(f'Missing final global MA/BA for {required_stage}')
    if not any(row[0] == 'training' for row in rows):
        raise RuntimeError('Missing per-round training MA/BA')

    rows.extend((stage, 'global', '', '', *final[stage])
                for stage in ('training', 'recovery'))
    return rows, final


def write_csv(path, header, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=5, help='independent trials per dataset')
    parser.add_argument('--num-groups', type=int, default=2)
    parser.add_argument('--noise-weight', type=float, default=0.3)
    parser.add_argument('--datasets', nargs='+', choices=('mnist', 'fmnist'),
                        default=('mnist', 'fmnist'))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--output-dir', default='results/grouping_comparison')
    args = parser.parse_args()
    if args.runs < 1 or args.num_groups < 2 or not 0 <= args.noise_weight <= 1:
        parser.error('--runs >= 1, --num-groups >= 2, and 0 <= --noise-weight <= 1 are required')
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.methods)) != len(args.methods):
        parser.error('datasets and methods must not contain duplicates')

    root = Path(__file__).resolve().parents[1]
    batch_name = f'batch_{datetime.now():%Y%m%d_%H%M%S_%f}'
    output_root = (root / args.output_dir / batch_name).resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    state_root = root / 'experiment_states' / 'grouping_comparison' / batch_name
    state_root.mkdir(parents=True, exist_ok=False)
    summary_path = output_root / 'per_run_summary.csv'

    with summary_path.open('w', newline='', encoding='utf-8') as summary_stream:
        summary = csv.writer(summary_stream)
        summary.writerow(['dataset', 'run', 'method', 'num_groups',
                          'training_ma_percent', 'training_ba_percent',
                          'recovery_ma_percent', 'recovery_ba_percent',
                          'accuracy_csv', 'run_log'])
        summary_stream.flush()

        for dataset in args.datasets:
            config_path = root / 'config' / 'test' / f'{dataset}.yaml'
            with config_path.open(encoding='utf-8') as stream:
                config = yaml.safe_load(stream)
            if config['FL']['name'] != 'GroupedFedAvg':
                parser.error(f'{config_path} must use FL.name: GroupedFedAvg')
            if not (config['FL']['with_attack'] and config['FL']['with_recover']):
                parser.error(f'{config_path} must enable attack and recovery to collect MA/BA')
            if args.num_groups > config['FL']['num_clients']:
                parser.error('--num-groups cannot exceed the number of clients')

            for run_number in range(1, args.runs + 1):
                state_path = state_root / f'{dataset}_run_{run_number}.pt'
                for method_index, method in enumerate(args.methods):
                    run_dir = output_root / dataset / f'run_{run_number}' / method
                    run_dir.mkdir(parents=True, exist_ok=False)
                    log_path = run_dir / 'run.log'
                    console_path = run_dir / 'console.log'
                    group_count = 1 if method == 'none' else args.num_groups
                    mode = 'create' if method_index == 0 else 'reuse'
                    command = [
                        sys.executable, 'main.py', '--config', str(config_path),
                        '--log-file', str(log_path),
                        '--experiment-state', str(state_path), '--state-mode', mode,
                        '--set', f'seed={config["seed"] + run_number - 1}',
                        '--set', f'FL.num_groups={group_count}',
                        '--set', f'FL.grouping_method={method}',
                        '--set', f'FL.group_noise_weight={args.noise_weight}',
                    ]
                    print(f'{dataset} trial {run_number}/{args.runs}: {method} '
                          f'({group_count} group(s))', flush=True)
                    with console_path.open('w', encoding='utf-8') as console_stream:
                        process = subprocess.run(command, cwd=root, stdout=console_stream,
                                                 stderr=subprocess.STDOUT, check=False)
                    if process.returncode:
                        raise RuntimeError(f'Run failed (exit {process.returncode}); see {console_path}')

                    rows, final = read_accuracy(log_path.read_text(encoding='utf-8'))
                    accuracy_path = run_dir / 'accuracy.csv'
                    write_csv(accuracy_path,
                              ['stage', 'scope', 'group_id', 'round',
                               'main_accuracy_percent', 'backdoor_accuracy_percent'], rows)
                    summary.writerow([dataset, run_number, method, group_count,
                                      *final['training'], *final['recovery'],
                                      str(accuracy_path.relative_to(root)),
                                      str(log_path.relative_to(root))])
                    summary_stream.flush()
                    print(f'Saved {accuracy_path}', flush=True)

    print(f'Finished. Summary: {summary_path}', flush=True)


if __name__ == '__main__':
    main()
