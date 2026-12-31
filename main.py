import os
import argparse
import re
import warnings
import random
import numpy as np
import torch
from datetime import datetime
warnings.filterwarnings("ignore", category=FutureWarning)

from src import model, baseloader, sampler, selector, flalgo
from src.utils import parse_yaml, setup_logger

# get the config file path
parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default='config/test/fmnist.yaml', help='the path of config file')
parser.add_argument('--log-name', help='Optional unique .log filename under the dataset log directory')
args = parser.parse_args()
if args.log_name is not None and not re.fullmatch(r'[A-Za-z0-9_-]+\.log', args.log_name):
    parser.error('--log-name must be a simple .log filename')

# load the config file
config = parse_yaml(args.config)
if config['FL']['name'] == 'GroupedFedAvg' and config.get('seed') is not None:
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])
log_file_path = os.path.join('./logs', config['Dataset']['name'])
os.makedirs(log_file_path, exist_ok=True)
recover_name = config['Recover']['name'] if config['FL']['with_recover'] else 'NoRecovery'
if config['FL']['with_DP']:
    noise_name = config['Fed_dp']['noise_config']['type']
    budget_setting = config['Fed_dp']['budgets_setting']
    budget_name = budget_setting['name']
    if config['FL']['with_recover'] and config['Recover']['args'].get('recalculate_noise', False):
        new_noise_name = config['Fed_dp']['new_noise_config']['type']
        noise_name = 'DIPLN' if noise_name == new_noise_name == 'IPLN' else f'{noise_name}_{new_noise_name}'
else:
    noise_name = 'NoDP'
    budget_setting = None
    budget_name = 'NoBudget'
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
safe_budget_name = re.sub(r'[^A-Za-z0-9_-]+', '_', str(budget_name)).strip('_') or 'UnknownBudget'
if config['FL']['name'] == 'GroupedFedAvg':
    noise_name += (f"_{config['FL']['grouping_method']}"
                   f"_K{config['FL']['num_groups']}")
log_name = args.log_name or f'{recover_name}_{noise_name}_{safe_budget_name}_{timestamp}.log'
log_path = os.path.join(log_file_path, log_name)
if args.log_name and os.path.exists(log_path):
    parser.error(f'Log already exists: {log_path}')
logger = setup_logger(log_path)
if config['FL']['name'] == 'GroupedFedAvg' and config['FL']['with_attack']:
    logger.info('DBA poison_label_swap=%d, seed=%s',
                config['Attack']['args']['poison_label_swap'], config.get('seed'))
if budget_setting is not None:
    logger.info('Privacy budget distribution: %s; args: %s; min_epsilon: %s; max_epsilon: %s',
                budget_name, budget_setting['args'], budget_setting['min_epsilon'],
                budget_setting['max_epsilon'])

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

# get the selector
selector = getattr(selector, config['Selector']['name'])(**config['Selector']['args'])

# start the federated learning training
server = getattr(flalgo, config['FL']['name'])(global_model, selector, train_dataset,
                                               test_dataset, client_data_dict, config)
server.fl_train()
server.fl_recover()
