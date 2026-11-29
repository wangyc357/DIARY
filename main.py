import os
import argparse
import warnings
import yaml
warnings.filterwarnings("ignore", category=FutureWarning)

from src import model, baseloader, sampler, selector, flalgo
from src.utils import parse_yaml, setup_logger

# get the config file path
parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default='config/test/fmnist.yaml', help='the path of config file')
parser.add_argument('--log-file', type=str, help='write this run log to the given path')
parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                    help='override a merged config value, e.g. Fed_dp.noise_config.type=CN')
args = parser.parse_args()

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

# get the selector
selector = getattr(selector, config['Selector']['name'])(**config['Selector']['args'])

# start the federated learning training
server = getattr(flalgo, config['FL']['name'])(global_model, selector, train_dataset,
                                               test_dataset, client_data_dict, config)
server.fl_train()
server.fl_recover()
