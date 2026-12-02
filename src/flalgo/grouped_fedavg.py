import copy
import random
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import torch
from sklearn.cluster import SpectralClustering

import src.client as attacker
from src import defense
from src.aggregator import average_weights
from src.client import Client
from src.utils import setup_logger
from src.utils.helper import evaluate_model

from .fedavg import FedAvg


logger = setup_logger()


@dataclass
class GroupState:
    """All training and recovery state owned by one isolated client group."""

    group_id: int
    client_ids: List[int]
    global_model: torch.nn.Module
    old_global_models: List[dict] = field(default_factory=list)
    old_client_models: List[List[dict]] = field(default_factory=list)
    privacy_costs: List[float] = field(default_factory=list)
    remaining_budgets: List[float] = field(default_factory=list)
    remaining_budgets_per_client: List[List[float]] = field(default_factory=list)
    select_info: List[List[int]] = field(default_factory=list)
    train_losses: List[float] = field(default_factory=list)
    aggr_clients: List[List[int]] = field(default_factory=list)
    rollback_checkpoint: dict = None


class GroupedFedAvg(FedAvg):
    """Isolated group training with rollback-and-retrain unlearning."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.grouping_method = self.config['FL'].get('grouping_method', 'spectral')
        if self.grouping_method not in ('none', 'random', 'spectral', 'noise_aware'):
            raise ValueError(
                'FL.grouping_method must be none, random, spectral, or noise_aware'
            )
        self.num_groups = (1 if self.grouping_method == 'none'
                           else self.config['FL'].get('num_groups', 1))
        self.group_noise_weight = self.config['FL'].get('group_noise_weight', 0.3)
        if not 0 <= self.group_noise_weight <= 1:
            raise ValueError('FL.group_noise_weight must be between 0 and 1')
        num_clients = self.config['FL']['num_clients']

        if not 1 <= self.num_groups <= num_clients:
            raise ValueError(
                f"FL.num_groups must be between 1 and {num_clients}, got {self.num_groups}"
            )
        if self.config['FL']['with_defense'] and num_clients // self.num_groups < 2:
            raise ValueError(
                "Each group needs at least two clients when defense is enabled. "
                "Reduce FL.num_groups or increase FL.num_clients."
            )
        if (self.grouping_method == 'noise_aware' and self.num_groups > 1
                and self.privacy_engine is None):
            raise ValueError('noise_aware grouping requires FL.with_DP: true')

        self.initial_global_model = copy.deepcopy(self.global_model)
        self.client_groups: List[List[int]] = []
        self.group_states: List[GroupState] = []

    def _make_pretrain_client(self, client_id: int) -> Client:
        """Create a temporary, non-private client used only to obtain a grouping feature."""
        list_dps, num_dps = self.client_data_dict[client_id]
        model = copy.deepcopy(self.initial_global_model)

        if client_id in self.adversary_list:
            return getattr(attacker, self.config['Attack']['name'])(
                client_id,
                model,
                self.train_dataset,
                list_dps,
                num_dps,
                adversary_list=self.adversary_list,
                **self.config['Attack']['args'],
            )

        return Client(
            client_id,
            model,
            self.train_dataset,
            list_dps,
            num_dps,
            **self.config['Trainer'],
        )

    @staticmethod
    def _model_update_vector(local_model, initial_model) -> torch.Tensor:
        updates = []
        for local_param, initial_param in zip(local_model.parameters(), initial_model.parameters()):
            updates.append(
                (local_param.detach().cpu() - initial_param.detach().cpu()).reshape(-1)
            )
        return torch.cat(updates)

    def _pretrain_updates(self) -> torch.Tensor:
        """Run one temporary local epoch sequence for every client and return update vectors."""
        update_vectors = []
        logger.info("_____ Grouping pretraining round _____")

        for client_id in range(self.config['FL']['num_clients']):
            client = self._make_pretrain_client(client_id)
            client.receive_global_model(self.initial_global_model)
            result = client.local_train()
            local_model = client.model if result is None else result[0]
            update_vectors.append(
                self._model_update_vector(local_model, self.initial_global_model)
            )
            del client

        return torch.stack(update_vectors)

    @staticmethod
    def _balance_groups(labels: np.ndarray, affinity: np.ndarray, num_groups: int) -> List[List[int]]:
        """Balance spectral clusters while moving the least-affiliated clients first."""
        num_clients = len(labels)
        target_sizes = [num_clients // num_groups] * num_groups
        for group_id in range(num_clients % num_groups):
            target_sizes[group_id] += 1

        groups = [np.where(labels == group_id)[0].tolist() for group_id in range(num_groups)]

        while any(len(groups[group_id]) > target_sizes[group_id] for group_id in range(num_groups)):
            source = max(
                (group_id for group_id in range(num_groups)
                 if len(groups[group_id]) > target_sizes[group_id]),
                key=lambda group_id: len(groups[group_id]) - target_sizes[group_id],
            )
            targets = [
                group_id for group_id in range(num_groups)
                if len(groups[group_id]) < target_sizes[group_id]
            ]

            best_move = None
            best_score = -float("inf")
            for client_id in groups[source]:
                source_peers = [peer for peer in groups[source] if peer != client_id]
                source_similarity = (
                    float(np.mean(affinity[client_id, source_peers])) if source_peers else 0.0
                )
                for target in targets:
                    target_similarity = (
                        float(np.mean(affinity[client_id, groups[target]]))
                        if groups[target] else 0.0
                    )
                    score = target_similarity - source_similarity
                    if score > best_score:
                        best_score = score
                        best_move = (client_id, target)

            client_id, target = best_move
            groups[source].remove(client_id)
            groups[target].append(client_id)

        return [sorted(group) for group in groups]

    def _make_groups(self) -> List[List[int]]:
        if self.num_groups == 1:
            groups = [list(range(self.config['FL']['num_clients']))]
            logger.info(f'Grouping method: {self.grouping_method}')
            logger.info(f'Client groups: {groups}')
            return groups

        if self.grouping_method == 'random':
            shuffled = np.random.permutation(self.config['FL']['num_clients'])
            groups = [sorted(group.tolist()) for group in
                      np.array_split(shuffled, self.num_groups)]
            logger.info('Grouping method: random')
            logger.info(f'Client groups: {groups}')
            return groups

        update_vectors = self._pretrain_updates()
        norms = torch.linalg.vector_norm(update_vectors, dim=1, keepdim=True).clamp_min(1e-12)
        normalized_updates = update_vectors / norms
        cosine_similarity = (normalized_updates @ normalized_updates.T).numpy()

        # SpectralClustering requires a non-negative affinity matrix.
        affinity = np.clip((cosine_similarity + 1.0) / 2.0, 0.0, 1.0)
        if self.grouping_method == 'noise_aware':
            noise = np.asarray(self.initial_noise_multipliers, dtype=float)
            if not np.all(np.isfinite(noise)) or np.any(noise <= 0):
                raise ValueError('noise_aware grouping requires positive finite noise multipliers')
            log_noise = np.log(noise)
            noise_similarity = np.exp(-np.abs(log_noise[:, None] - log_noise[None, :]))
            weight = self.group_noise_weight
            affinity = (1 - weight) * affinity + weight * noise_similarity
        np.fill_diagonal(affinity, 1.0)

        labels = SpectralClustering(
            n_clusters=self.num_groups,
            affinity='precomputed',
            assign_labels='kmeans',
            random_state=self.config.get('seed', 0),
        ).fit_predict(affinity)

        groups = self._balance_groups(labels, affinity, self.num_groups)
        logger.info(f'Grouping method: {self.grouping_method}')
        logger.info(f'Client groups: {groups}')
        return groups

    def _new_group_state(self, group_id: int, client_ids: List[int]) -> GroupState:
        state = GroupState(
            group_id=group_id,
            client_ids=client_ids,
            global_model=copy.deepcopy(self.initial_global_model),
        )
        state.remaining_budgets.append(
            sum(self.clients_pool[client_id].remaining_budget for client_id in client_ids)
        )
        return state

    def _select_group_clients(self, client_ids: List[int]) -> List[int]:
        select_num = int(self.selector.client_rate * len(client_ids))
        if select_num < 1:
            raise ValueError('Client selection produced an empty group round')
        return np.random.choice(client_ids, select_num, replace=False).tolist()

    @staticmethod
    def _snapshot_client(client: Client) -> dict:
        """Save mutable local training state before replay begins."""
        return {
            'model': copy.deepcopy(client.model.state_dict()),
            'optimizer': copy.deepcopy(client.optimizer.state_dict()),
            'accountant': copy.deepcopy(client.acct.__dict__) if client.acct is not None else None,
            'step': client.step,
            'remaining_budget': client.remaining_budget,
            'privacy_cost_this_round': client.privacy_cost_this_round,
            'noise_multiplier': getattr(client.optimizer, 'noise_multiplier', None),
        }

    @staticmethod
    def _restore_client(client: Client, snapshot: dict):
        client.model.load_state_dict(snapshot['model'])
        client.optimizer.load_state_dict(snapshot['optimizer'])
        if snapshot['accountant'] is not None:
            # Keep the accountant object: the DP optimizer's step hook refers to it.
            client.acct.__dict__.clear()
            client.acct.__dict__.update(copy.deepcopy(snapshot['accountant']))
        client.step = snapshot['step']
        client.remaining_budget = snapshot['remaining_budget']
        client.privacy_cost_this_round = snapshot['privacy_cost_this_round']
        if snapshot['noise_multiplier'] is not None:
            client.optimizer.noise_multiplier = snapshot['noise_multiplier']

    def _train_group(self, state: GroupState):
        main_accuracies = []
        attack_accuracies = []

        for rd in range(self.config['FL']['rounds']):
            state.old_global_models.append(copy.deepcopy(state.global_model.state_dict()))
            local_models = []
            local_losses = []
            privacy_cost = 0

            logger.info(
                "----- Group {:2d} Round {:3d} -----".format(state.group_id, rd)
            )
            if state.rollback_checkpoint is None:
                rng_before_selection = {
                    'python': random.getstate(),
                    'numpy': np.random.get_state(),
                    'torch': torch.get_rng_state(),
                    'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                }
            selected_clients = self._select_group_clients(state.client_ids)
            if (state.rollback_checkpoint is None
                    and set(selected_clients).intersection(self.adversary_list)):
                state.rollback_checkpoint = {
                    'round': rd,
                    'model': copy.deepcopy(state.global_model.state_dict()),
                    'clients': {
                        client_id: self._snapshot_client(self.clients_pool[client_id])
                        for client_id in state.client_ids
                        if client_id not in self.adversary_list
                    },
                    'rng': rng_before_selection,
                }
                logger.info(f'Group {state.group_id} rollback checkpoint: round {rd}')
            logger.info(f'group {state.group_id} selected clients:{selected_clients}')
            state.select_info.append(selected_clients)

            old_client_models = []
            remaining_budgets = []
            for client_id in selected_clients:
                client = self.clients_pool[client_id]
                client.receive_global_model(state.global_model)
                local_model, local_loss = client.local_train()
                local_models.append(local_model)
                local_losses.append(local_loss)
                privacy_cost += client.privacy_cost_this_round
                old_client_models.append(copy.deepcopy(local_model.state_dict()))
                remaining_budgets.append(client.remaining_budget)

            state.old_client_models.append(old_client_models)
            state.privacy_costs.append(privacy_cost)
            state.remaining_budgets.append(
                state.remaining_budgets[0] - sum(state.privacy_costs)
            )
            state.remaining_budgets_per_client.append(remaining_budgets)

            if self.config['FL']['with_DP']:
                logger.info(f'group {state.group_id} remaining_budget: {remaining_budgets}')

            if self.config['FL']['with_defense']:
                defender = getattr(defense, self.config['Defense']['name'])(
                    **self.config['Defense']['args'],
                    adversary_list=self.adversary_list,
                )
                state.global_model = defender.exec(
                    state.global_model,
                    local_models,
                    selected_clients,
                )
                state.aggr_clients.append(defender.benign_clients)
            else:
                state.global_model = average_weights(state.global_model, local_models)
                state.aggr_clients.append(selected_clients)

            if rd == self.config['FL']['rounds'] - 1:
                state.old_global_models.append(copy.deepcopy(state.global_model.state_dict()))

            round_loss = sum(local_losses) / len(local_losses)
            state.train_losses.append(round_loss)
            logger.info(f'Group {state.group_id} training average loss: {round_loss:.3f}')

            test_accuracy, test_loss = evaluate_model(
                dataset=self.test_dataset,
                model=state.global_model,
                loss_function=self.config['Trainer']['loss_function'],
                device=self.config['Trainer']['device'],
            )
            logger.info(
                f'Group {state.group_id} testing accuracy: '
                f'{test_accuracy:.2f}%, loss: {test_loss:.3f}'
            )
            main_accuracies.append(round(test_accuracy.item(), 2))

            if self.config['FL']['with_attack']:
                old_global_model = self.global_model
                self.global_model = state.global_model
                attack_accuracy = self.eval_attack()
                self.global_model = old_global_model
                logger.info(
                    f'Group {state.group_id} attack accuracy: {attack_accuracy:.2f}%'
                )
                attack_accuracies.append(round(attack_accuracy.item(), 2))

        logger.debug(f'Group {state.group_id} Main Accuracy:{main_accuracies}')
        logger.debug(f'Group {state.group_id} Attacker Accuracy:{attack_accuracies}')
        logger.debug(f'Group {state.group_id} Privacy Cost:{state.privacy_costs}')
        logger.debug(f'Group {state.group_id} Remaining Budget:{state.remaining_budgets}')

    @torch.no_grad()
    def _aggregate_group_models(self):
        """One-shot weighted aggregation of the independently trained group models."""
        total_clients = sum(len(state.client_ids) for state in self.group_states)
        if total_clients == 0:
            raise ValueError('No clients remain after unlearning')
        result = copy.deepcopy(self.initial_global_model)
        result_params = list(result.parameters())
        for result_param in result_params:
            result_param.zero_()

        for state in self.group_states:
            if not state.client_ids:
                continue
            weight = len(state.client_ids) / total_clients
            for result_param, group_param in zip(result_params, state.global_model.parameters()):
                result_param.add_(group_param.detach(), alpha=weight)

        self.global_model = result

    def fl_train(self):
        self.client_groups = self._make_groups()
        self.group_states = [
            self._new_group_state(group_id, client_ids)
            for group_id, client_ids in enumerate(self.client_groups)
        ]

        for state in self.group_states:
            self._train_group(state)

        self._aggregate_group_models()
        test_accuracy, test_loss = evaluate_model(
            dataset=self.test_dataset,
            model=self.global_model,
            loss_function=self.config['Trainer']['loss_function'],
            device=self.config['Trainer']['device'],
        )
        logger.info(
            f'Grouped global model testing accuracy: {test_accuracy:.2f}%, '
            f'loss: {test_loss:.3f}'
        )
        if self.config['FL']['with_attack']:
            attack_accuracy = self.eval_attack()
            logger.info(f'Grouped global model attack accuracy: {attack_accuracy:.2f}%')

    def _recover_group(self, state: GroupState):
        group_malicious_clients = [
            client_id for client_id in self.malicious_clients
            if client_id in state.client_ids
        ]
        if not group_malicious_clients or state.rollback_checkpoint is None:
            logger.info(
                f'Group {state.group_id} has no selected malicious client; recovery is skipped.'
            )
            return

        checkpoint = state.rollback_checkpoint
        retained_clients = [cid for cid in state.client_ids
                            if cid not in group_malicious_clients]
        logger.info(f'________Begin Exact Retrain Group {state.group_id} '
                    f'from Round {checkpoint["round"]}________')
        state.global_model.load_state_dict(checkpoint['model'])
        for client_id in retained_clients:
            self._restore_client(self.clients_pool[client_id], checkpoint['clients'][client_id])

        # Replay the affected suffix; no saved local updates or DIARY calibration are used.
        rng = checkpoint['rng']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'])
        if rng['cuda'] is not None:
            torch.cuda.set_rng_state_all(rng['cuda'])

        state.client_ids = retained_clients
        if not retained_clients:
            logger.info(f'Group {state.group_id} is empty after removal; omit it from aggregation.')
            return
        if self.config['FL']['with_defense'] and len(retained_clients) < 2:
            logger.info(f'Group {state.group_id} has one retained client; '
                        'FIND clustering is skipped during retraining.')

        rollback_round = checkpoint['round']
        state.old_global_models = state.old_global_models[:rollback_round]
        state.old_client_models = state.old_client_models[:rollback_round]
        state.privacy_costs = state.privacy_costs[:rollback_round]
        state.remaining_budgets = state.remaining_budgets[:rollback_round + 1]
        state.remaining_budgets_per_client = state.remaining_budgets_per_client[:rollback_round]
        state.select_info = state.select_info[:rollback_round]
        state.train_losses = state.train_losses[:rollback_round]
        state.aggr_clients = state.aggr_clients[:rollback_round]
        if self.privacy_engine is not None:
            removed_budget = sum(
                self.clients_pool[cid].acct.budget for cid in group_malicious_clients
            )
            state.remaining_budgets = [
                budget - removed_budget for budget in state.remaining_budgets
            ]

        for rd in range(checkpoint['round'], self.config['FL']['rounds']):
            state.old_global_models.append(copy.deepcopy(state.global_model.state_dict()))
            selected_clients = self._select_group_clients(retained_clients)
            logger.info(f'----- Exact Retrain Group {state.group_id} Round {rd} -----')
            logger.info(f'Group {state.group_id} retained clients: {selected_clients}')
            state.select_info.append(selected_clients)
            local_models = []
            local_losses = []
            old_client_models = []
            privacy_cost = 0
            for client_id in selected_clients:
                client = self.clients_pool[client_id]
                client.receive_global_model(state.global_model)
                local_model, local_loss = client.local_train()
                local_models.append(local_model)
                local_losses.append(local_loss)
                old_client_models.append(copy.deepcopy(local_model.state_dict()))
                privacy_cost += client.privacy_cost_this_round

            state.old_client_models.append(old_client_models)
            state.train_losses.append(sum(local_losses) / len(local_losses))
            state.privacy_costs.append(privacy_cost)
            state.remaining_budgets_per_client.append(
                [self.clients_pool[cid].remaining_budget for cid in selected_clients]
            )
            state.remaining_budgets.append(
                sum(self.clients_pool[cid].remaining_budget for cid in retained_clients)
            )

            if self.config['FL']['with_defense'] and len(selected_clients) >= 2:
                defender = getattr(defense, self.config['Defense']['name'])(
                    **self.config['Defense']['args'], adversary_list=[]
                )
                state.global_model = defender.exec(
                    state.global_model, local_models, selected_clients
                )
                state.aggr_clients.append(defender.benign_clients)
            else:
                state.global_model = average_weights(state.global_model, local_models)
                state.aggr_clients.append(selected_clients)

        state.old_global_models.append(copy.deepcopy(state.global_model.state_dict()))
        logger.info(f'----- Exact retrain group {state.group_id} end -----')

    def fl_recover(self):
        if not self.config['FL']['with_recover']:
            return

        for state in self.group_states:
            self._recover_group(state)

        self._aggregate_group_models()
        test_accuracy, test_loss = evaluate_model(
            dataset=self.test_dataset,
            model=self.global_model,
            loss_function=self.config['Trainer']['loss_function'],
            device=self.config['Trainer']['device'],
        )
        logger.info(
            f'Recovered grouped global model testing accuracy: {test_accuracy:.2f}%, '
            f'loss: {test_loss:.3f}'
        )

        if self.config['FL']['with_attack']:
            attack_accuracy = self.eval_attack()
            logger.info(f'Attack accuracy: {attack_accuracy:.2f}%')
