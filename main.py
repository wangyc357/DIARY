import os
import argparse
import warnings
import yaml
import random
from pathlib import Path
import numpy as np
import torch
warnings.filterwarnings("ignore", category=FutureWarning)

from src import model, baseloader, sampler, selector, flalgo
from src.utils import parse_yaml, setup_logger

# get the config file path
parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default='config/test/fmnist.yaml', help='the path of config file')
parser.add_argument('--log-file', type=str, help='write this run log to the given path')
parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                    help='override a merged config value, e.g. Fed_dp.noise_config.type=CN')
parser.add_argument('--experiment-state', type=Path,
                    help='shared initial conditions file for comparing methods')
parser.add_argument('--state-mode', choices=['create', 'reuse'],
                    help='create or reuse --experiment-state')
args = parser.parse_args()
if bool(args.experiment_state) != bool(args.state_mode):
    parser.error('--experiment-state and --state-mode must be specified together')

# load the config file
config = parse_yaml(args.config)
for override in args.set:
    if '=' not in override:
        parser.error(f'expected KEY=VALUE for --set, got {override!r}')
    key, value = override.split('=', 1)
    parts = key.split('.')
    target = config
    for part in parts[:-1]:
        if not isinstance(target, dict) or part not in target:
            parser.error(f'unknown config key: {key}')
        target = target[part]
    if not isinstance(target, dict) or parts[-1] not in target:
        parser.error(f'unknown config key: {key}')
    target[parts[-1]] = yaml.safe_load(value)
if args.experiment_state and args.state_mode == 'create':
    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
log_file = args.log_file or os.path.join('./logs', config['Dataset']['name'],
                                         f'{config["Recover"]["name"]}.log')
os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
logger = setup_logger(log_file)

# get the dataset
train_dataset, test_dataset = getattr(baseloader, config['Dataset']['name'])(**config['Dataset']['args'])

# get the model
global_model = getattr(model, config['Model']['name'])(**config['Model']['args'])
global_model.to(config['Trainer']['device'])

# get the sampler
sampler_config = config['Sampler']
fl_sampler = getattr(sampler, config['Sampler']['name'])(train_dataset,
                                                         **config['Sampler']['args'],
                                                         num_clients=config['FL']['num_clients'])
client_data_dict = fl_sampler.sample()

if args.experiment_state:
    state_path = args.experiment_state.resolve()
    signature = {
        'dataset': config['Dataset']['name'],
        'train_size': len(train_dataset),
        'num_clients': config['FL']['num_clients'],
        'model': config['Model'],
        'budget_setting': config['Fed_dp']['budgets_setting'] if config['FL']['with_DP'] else None,
    }
    if args.state_mode == 'create':
        if state_path.exists():
            parser.error(f'experiment state already exists: {state_path}')
        if config['FL']['with_DP']:
            from opacus.accountants.utils import GENERATE_EPSILONS_FUNC
            setting = config['Fed_dp']['budgets_setting']
            values = GENERATE_EPSILONS_FUNC[setting['name']](
                config['FL']['num_clients'], setting['args'])
            config['_comparison_budgets'] = [
                min(max(x, setting['min_epsilon']), setting['max_epsilon'])
                for x in values
            ]
        shared_state = {
            'signature': signature,
            'client_data_dict': client_data_dict,
            'initial_model': {k: v.detach().cpu().clone()
                              for k, v in global_model.state_dict().items()},
            'budgets': config.get('_comparison_budgets'),
            'python_rng': random.getstate(),
            'numpy_rng': np.random.get_state(),
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        state_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(shared_state, state_path)
    else:
        if not state_path.is_file():
            parser.error(f'experiment state not found: {state_path}')
        # Only load a state file created locally by this program; torch.load uses pickle.
        shared_state = torch.load(state_path, map_location='cpu', weights_only=False)
        if shared_state['signature'] != signature:
            parser.error('experiment state does not match dataset, model, clients, or budget setting')
        client_data_dict = shared_state['client_data_dict']
        global_model.load_state_dict(shared_state['initial_model'])
        if config['FL']['with_DP']:
            config['_comparison_budgets'] = shared_state['budgets']
        random.setstate(shared_state['python_rng'])
        np.random.set_state(shared_state['numpy_rng'])
        torch.set_rng_state(shared_state['torch_rng'])
        if shared_state['cuda_rng'] is not None:
            if not torch.cuda.is_available() or len(shared_state['cuda_rng']) != torch.cuda.device_count():
                parser.error('experiment state CUDA device count does not match this machine')
            torch.cuda.set_rng_state_all(shared_state['cuda_rng'])
    logger.info(f'Experiment initial conditions: {args.state_mode} {state_path}')

# get the selector
selector = getattr(selector, config['Selector']['name'])(**config['Selector']['args'])

# start the federated learning training
server = getattr(flalgo, config['FL']['name'])(global_model, selector, train_dataset,
                                               test_dataset, client_data_dict, config)
server.fl_train()
server.fl_recover()
