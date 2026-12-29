import copy
import json
import random
import time
from dataclasses import dataclass, field
from functools import partial
from typing import List

import numpy as np
import torch
from sklearn.cluster import SpectralClustering
from opacus import PrivacyEngine
from opacus.accountants.utils import get_noise_multiplier_with_fed_dp_recover

import src.client as attacker
from src import defense, recover
from src.aggregator import average_weights
from src.client import Client
from src.utils import setup_logger
from src.utils.helper import evaluate_dba, evaluate_model

from .fedavg import FedAvg
from .fusion_diagnostics import log_fusion_diagnostics


logger = setup_logger()


class GroupDIARY(recover.DIARY):
    """Keep DIARY recovery usable when FIND leaves a small group no benign candidates."""

    evaluate_each_round = False

    def select_client_in_round(self, rd, GM, CM_list, privacy_budgets):
        original = self.aggr_clients[rd]
        benign = [client_id for client_id in original
                  if client_id not in self.malicious_clients]
        if not benign:
            benign = [client_id for client_id in self.select_info[rd]
                      if client_id not in self.malicious_clients]
            logger.warning('Recovery round %d: FIND left no confirmed benign client; '
                           'using confirmed benign participants from that round.', rd)
        if not benign:
            raise RuntimeError(f'Recovery round {rd} has no benign participating client')
        # DIARY's int(n * lambda_prime) would select zero when n is one.
        ratio = self.X_clients
        self.aggr_clients[rd] = benign
        self.X_clients = max(ratio, 1 / len(benign))
        try:
            return super().select_client_in_round(rd, GM, CM_list, privacy_budgets)
        finally:
            self.aggr_clients[rd] = original
            self.X_clients = ratio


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
    active: bool = True
    quarantined: bool = False


class GroupedFedAvg(FedAvg):
    """DIARY with selectable client grouping and isolated group training."""

    evaluate_each_round = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.grouping_method = self.config['FL'].get('grouping_method', 'fedcio')
        if self.grouping_method not in ('random', 'fedcio', 'noise_aware'):
            raise ValueError('FL.grouping_method must be random, fedcio, or noise_aware')
        self.num_groups = self.config['FL'].get('num_groups', 2)
        use_pilot = self.num_groups > 1 and self.grouping_method != 'random'
        self.pretrain_rounds = self.config['FL'].get('grouping_pretrain_rounds', 1) if use_pilot else 0
        self.prefilter_find = (self.num_groups > 1 and self.grouping_method == 'noise_aware'
                               and self.config['FL'].get('grouping_prefilter_find', True))
        self.group_noise_weight = self.config['FL'].get('group_noise_weight', 0.3)
        if not 0 <= self.group_noise_weight <= 1:
            raise ValueError('FL.group_noise_weight must be between 0 and 1')
        num_clients = self.config['FL']['num_clients']

        if use_pilot and self.pretrain_rounds < 1:
            raise ValueError('Spectral grouping requires at least one pilot round')
        if not 1 <= self.num_groups <= num_clients:
            raise ValueError(
                f"FL.num_groups must be between 1 and {num_clients}, got {self.num_groups}"
            )
        if self.config['FL']['with_defense'] and num_clients // self.num_groups < 3:
            raise ValueError(
                "Each group needs at least three clients for FIND and DIARY selection. "
                "Reduce FL.num_groups or increase FL.num_clients."
            )
        if (self.grouping_method == 'noise_aware' and self.num_groups > 1
                and self.privacy_engine is None):
            raise ValueError('noise_aware grouping requires FL.with_DP: true')

        self.initial_global_model = copy.deepcopy(self.global_model)
        self.client_groups: List[List[int]] = []
        self.group_states: List[GroupState] = []
        self.provisional_suspects: List[int] = []
        self.quarantined_ids: List[int] = []
        self.pilot_seconds = 0.0
        self.training_seconds = 0.0
        self.recovery_seconds = 0.0

    @staticmethod
    def _model_update_vector(local_model, initial_model) -> torch.Tensor:
        updates = []
        for local_param, initial_param in zip(local_model.parameters(), initial_model.parameters()):
            updates.append(
                (local_param.detach().cpu() - initial_param.detach().cpu()).reshape(-1)
            )
        return torch.cat(updates)

    def _pretrain_updates(self) -> torch.Tensor:
        """Collect pilot updates with separate accounting for FIND pretraining."""
        pilot_model = copy.deepcopy(self.initial_global_model)
        pilot_clients = []
        for client_id in range(self.config['FL']['num_clients']):
            list_dps, num_dps = self.client_data_dict[client_id]
            local_model = copy.deepcopy(self.initial_global_model)
            if client_id in self.adversary_list:
                attack_args = copy.deepcopy(self.config['Attack']['args'])
                attack_args['with_dp'] = False
                pilot_client = getattr(attacker, self.config['Attack']['name'])(
                    client_id, local_model, self.train_dataset, list_dps, num_dps,
                    adversary_list=self.adversary_list, **attack_args,
                )
            else:
                pilot_client = Client(
                    client_id, local_model, self.train_dataset, list_dps, num_dps,
                    **self.config['Trainer'],
                )
            pilot_clients.append(pilot_client)

        pilot_epsilon = 1.0
        pilot_delta = float(self.config['Fed_dp']['delta'])
        private_pilots = {}
        if self.prefilter_find:
            for client in pilot_clients:
                if client.id in self.adversary_list:
                    continue
                engine = PrivacyEngine(accountant="rdp")
                model, optimizer, loader = engine.make_private_with_epsilon(
                    module=client.model,
                    optimizer=client.optimizer,
                    data_loader=client.train_dl,
                    target_epsilon=pilot_epsilon,
                    target_delta=pilot_delta,
                    epochs=self.pretrain_rounds * client.local_epochs,
                    max_grad_norm=self.config['Fed_dp']['max_grad_norm'],
                )
                private_pilots[client.id] = (model, optimizer, loader, engine)
            logger.info('FIND pilot target per normal client: epsilon=%g, delta=%g over %d rounds',
                        pilot_epsilon, pilot_delta, self.pretrain_rounds)

        vectors = [[] for _ in pilot_clients]
        for rd in range(self.pretrain_rounds):
            logger.info('_____ Grouping pretraining round %d/%d _____',
                        rd + 1, self.pretrain_rounds)
            local_models = []
            for client_id, client in enumerate(pilot_clients):
                client.receive_global_model(pilot_model)
                if client_id in private_pilots:
                    model, optimizer, loader, _ = private_pilots[client_id]
                    model.train()
                    for _ in range(client.local_epochs):
                        for data, target in loader:
                            optimizer.zero_grad()
                            data, target = data.to(client.device), target.to(client.device)
                            if data.size(0):
                                loss = client.loss_function(model(data), target)
                            else:
                                # An empty Poisson draw still takes a noise-only step.
                                dummy = data.new_zeros((1, *data.shape[1:]))
                                loss = model(dummy).sum() * 0
                            loss.backward()
                            optimizer.step()
                    local_model = client.model
                else:
                    local_model, _ = client.local_train()
                vectors[client_id].append(self._model_update_vector(local_model, pilot_model))
                local_models.append(local_model)
            pilot_model = average_weights(copy.deepcopy(pilot_model), local_models)
        for client_id, (_, _, _, engine) in private_pilots.items():
            logger.info('FIND pilot client %d spent epsilon=%.6f at delta=%g',
                        client_id, engine.get_epsilon(pilot_delta), pilot_delta)
        logger.info('Grouping pretraining used isolated clients; '
                    'formal privacy accountants and noise steps are unchanged.')
        return torch.stack([torch.stack(items).mean(dim=0) for items in vectors])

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
        self.quarantined_ids = []
        all_ids = list(range(len(self.clients_pool)))
        if self.num_groups == 1:
            return [all_ids]
        if self.grouping_method == 'random':
            shuffled = np.random.default_rng(self.config.get('seed', 0)).permutation(all_ids)
            groups = [sorted(group.tolist()) for group in np.array_split(shuffled, self.num_groups)]
        else:
            groups = self._spectral_groups(all_ids)

        if len(groups) != self.num_groups or sorted(sum(groups, [])) != all_ids:
            raise RuntimeError(f'Invalid grouping result: {groups}')
        logger.info('Grouping method: %s; group count: %d',
                    self.grouping_method, self.num_groups)
        logger.info('Client groups: %s', groups)
        logger.info('Confirmed malicious clients per group (audit only): %s',
                    [[client_id for client_id in group if client_id in self.malicious_clients]
                     for group in groups])
        return groups

    @staticmethod
    def _fedcio_affinity(update_vectors: torch.Tensor) -> np.ndarray:
        norms = torch.linalg.vector_norm(update_vectors, dim=1, keepdim=True).clamp_min(1e-12)
        normalized = update_vectors / norms
        cosine = (normalized @ normalized.T).numpy()
        return np.clip((cosine + 1.0) / 2.0, 0.0, 1.0)

    def _spectral_suspects(self, update_vectors: torch.Tensor, all_ids: List[int]) -> List[int]:
        affinity = self._fedcio_affinity(update_vectors)
        np.fill_diagonal(affinity, 1.0)
        labels = SpectralClustering(
            n_clusters=2, affinity='precomputed',
            assign_labels='kmeans', random_state=self.config.get('seed', 0),
        ).fit_predict(affinity)
        groups = [[client_id for client_id, label in zip(all_ids, labels)
                   if label == group_id] for group_id in range(2)]
        if not all(groups):
            raise RuntimeError('Spectral screening did not produce two nonempty groups')
        # Use the smallest client ID to break a tie between equally sized clusters.
        return min(groups, key=lambda group: (len(group), min(group)))

    def _spectral_groups(self, all_ids: List[int]) -> List[List[int]]:
        update_vectors = self._pretrain_updates()

        isolated = []
        if self.prefilter_find:
            isolated = self._spectral_suspects(update_vectors, all_ids)
            self.provisional_suspects = sorted(isolated)
            self.quarantined_ids = self.provisional_suspects.copy()
            logger.info('FIND provisional suspects: %s', self.provisional_suspects)
            logger.info('Provisional suspect group: %s', self.quarantined_ids)
            false_positives = sorted(set(isolated) - set(self.malicious_clients))
            logger.info('Provisional suspect group false positives (audit only): %d/%d, clients=%s',
                        len(false_positives), len(isolated), false_positives)

        available = [client_id for client_id in all_ids if client_id not in isolated]
        remaining_groups = self.num_groups - bool(isolated)
        if self.prefilter_find and remaining_groups == 1:
            return [sorted(isolated), available]
        if len(available) < 3 * remaining_groups:
            raise ValueError('Not enough clients to form groups of at least three')
        if not remaining_groups:
            groups = [sorted(isolated)]
        elif remaining_groups == 1:
            groups = ([sorted(isolated)] if isolated else []) + [available]
        else:
            affinity = self._fedcio_affinity(update_vectors)
            if self.grouping_method == 'noise_aware':
                noise = np.asarray(self.initial_noise_multipliers, dtype=float)
                if not np.all(np.isfinite(noise)) or np.any(noise <= 0):
                    raise ValueError('noise_aware grouping requires finite positive noise multipliers')
                noise_similarity = np.exp(-np.abs(np.log(noise[:, None] / noise[None, :])))
                weight = self.group_noise_weight
                similarity = (1 - weight) * affinity + weight * noise_similarity
                # Give dissimilar clients stronger edges in the grouping graph.
                affinity = 1.0 - similarity
                logger.info('Noise-aware spectral grouping uses dissimilarity as affinity.')
            sub_affinity = affinity[np.ix_(available, available)]
            np.fill_diagonal(sub_affinity, 1.0)
            labels = SpectralClustering(
                n_clusters=remaining_groups, affinity='precomputed',
                assign_labels='kmeans', random_state=self.config.get('seed', 0),
            ).fit_predict(sub_affinity)
            local_groups = self._balance_groups(labels, sub_affinity, remaining_groups)
            groups = ([sorted(isolated)] if isolated else []) + [
                [available[position] for position in group] for group in local_groups
            ]

        return groups

    def _new_group_state(self, group_id: int, client_ids: List[int]) -> GroupState:
        quarantined = bool(self.quarantined_ids) and sorted(client_ids) == self.quarantined_ids
        state = GroupState(
            group_id=group_id,
            client_ids=client_ids,
            global_model=copy.deepcopy(self.initial_global_model),
            quarantined=quarantined,
            active=not quarantined,
        )
        state.remaining_budgets.append(
            sum(self.clients_pool[client_id].remaining_budget for client_id in client_ids)
        )
        return state

    def _select_group_clients(self, client_ids: List[int]) -> List[int]:
        select_num = int(self.selector.client_rate * len(client_ids))
        return np.random.choice(client_ids, select_num, replace=False).tolist()

    def _log_convergence(self, phase, group_id, round_number, model, contributors, local_loss):
        if round_number % 5:
            return

        # Noise changes each local epoch. Read the last value used, without stepping it.
        noise = {}
        for client_id in contributors:
            optimizer = self.clients_pool[client_id].optimizer
            sigma = getattr(optimizer, 'noise_multiplier', None)
            noise[int(client_id)] = float(sigma) if sigma is not None else None
        multipliers = [v for v in noise.values() if v is not None]

        # Evaluation must not change model state or subsequent client sampling / DP noise.
        trainer = self.config['Trainer']
        device = torch.device(trainer['device'])
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
                ma, loss = evaluate_model(self.test_dataset, copy.deepcopy(model),
                                          trainer['loss_function'], trainer['device'])
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)

        logger.info('GroupConvergence %s', json.dumps({
            'phase': phase, 'method': self.grouping_method, 'group_id': group_id,
            'round': round_number, 'ma_pct': float(ma), 'test_loss': float(loss),
            'local_train_loss': float(local_loss),
            'noise_multiplier_mean': sum(multipliers) / len(multipliers) if multipliers else None,
            'noise_multiplier_by_client': noise,
        }))

    def _train_group(self, state: GroupState):
        for rd in range(self.config['FL']['rounds']):
            state.old_global_models.append(copy.deepcopy(state.global_model.state_dict()))
            local_models = []
            local_losses = []
            privacy_cost = 0

            logger.info(
                "----- Group {:2d} Round {:3d} -----".format(state.group_id, rd)
            )
            selected_clients = self._select_group_clients(state.client_ids)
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

            if self.grouping_method == 'random' and self.config['FL']['with_defense']:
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
            self._log_convergence('Training', state.group_id, rd + 1, state.global_model,
                                  state.aggr_clients[-1], round_loss)

        logger.debug(f'Group {state.group_id} Privacy Cost:{state.privacy_costs}')
        logger.debug(f'Group {state.group_id} Remaining Budget:{state.remaining_budgets}')

    @torch.no_grad()
    def _aggregate_group_models(self):
        """One-shot weighted aggregation of the independently trained group models."""
        active_states = [state for state in self.group_states if state.active]
        total_clients = sum(len(state.client_ids) for state in active_states)
        if total_clients == 0:
            raise RuntimeError('All groups were discarded; no recovered global model exists')
        result = copy.deepcopy(self.initial_global_model)
        result_params = list(result.parameters())
        for result_param in result_params:
            result_param.zero_()

        for state in active_states:
            weight = len(state.client_ids) / total_clients
            for result_param, group_param in zip(result_params, state.global_model.parameters()):
                result_param.add_(group_param.detach(), alpha=weight)

        self.global_model = result

    @torch.random.fork_rng(devices=[])
    def _log_group_metrics(self, phase: str):
        # Keep test loader seeds and DBA shuffling independent of recovery.
        rng = np.random.get_state()
        trainer = self.config['Trainer']
        try:
            for state in self.group_states:
                if not state.active:
                    continue
                model = state.global_model
                was_training = model.training
                try:
                    ma, loss = evaluate_model(self.test_dataset, model, trainer['loss_function'],
                                              trainer['device'])
                    ba = 'N/A'
                    if self.config['FL']['with_attack'] and self.config['Attack']['name'] == 'DBA':
                        accuracy, _ = evaluate_dba(self.test_dataset, model, **self.config['Attack']['args'])
                        ba = f'{accuracy:.2f}%'
                    logger.info('%s Group %d test: MA=%.2f%%, BA=%s, Loss=%.3f',
                                phase, state.group_id, ma, ba, loss)
                finally:
                    model.train(was_training)
        finally:
            np.random.set_state(rng)

    def fl_train(self):
        if self.num_groups == 1:
            logger.info('One group: using original FedAvg training without grouping pretraining.')
            return super().fl_train(round_logger=partial(self._log_convergence, 'Training', 0))
        started = time.perf_counter()
        self.client_groups = self._make_groups()
        self.pilot_seconds = time.perf_counter() - started
        self.group_states = [
            self._new_group_state(group_id, client_ids)
            for group_id, client_ids in enumerate(self.client_groups)
        ]

        started = time.perf_counter()
        for state in self.group_states:
            if state.quarantined:
                logger.info('Group %d quarantined: skipping training and initial aggregation, clients=%s',
                            state.group_id, state.client_ids)
                continue
            self._train_group(state)
        self.training_seconds = time.perf_counter() - started

        self._aggregate_group_models()
        logger.info('Grouping pilot time: %.3fs; isolated training time: %.3fs',
                    self.pilot_seconds, self.training_seconds)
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

        self._log_group_metrics('Training')
        log_fusion_diagnostics('Training', self.grouping_method, self.group_states,
                               self.global_model, self.test_dataset, self.config['Trainer'])

    def _continue_group_training(self, state: GroupState) -> bool:
        rounds = self.config['FL']['recover_rounds']
        epochs = self.config['Recover']['args']['local_epochs']
        if rounds <= 0 or epochs <= 0:
            return False

        dp = self.config['Fed_dp']
        participants = []
        for client_id in state.client_ids:
            client = self.clients_pool[client_id]
            acct = client.acct
            if acct is not None:
                if client.remaining_budget <= 0:
                    logger.info('Skipping recovery training for client %d: no remaining budget.', client_id)
                    continue
                try:
                    sigma = get_noise_multiplier_with_fed_dp_recover(
                        target_epsilon=acct.budget, recover_rounds=rounds, recover_steps=epochs,
                        sample_rate=dp['sample_rate'], delta=dp['delta'], delta_g=dp['delta_g'],
                        eta=dp['eta'], noise_config=dp['new_noise_config'],
                        history_privacy_costs=acct.privacy_costs, history_deltas=acct.deltas,
                    )
                except ValueError as exc:
                    if str(exc) != 'The privacy budget is too low.':
                        raise
                    logger.info('Skipping recovery training for client %d: %s', client_id, exc)
                    continue
                client.prepare_recover(sigma, dp['new_noise_config'])
            participants.append(client_id)

        if not participants:
            return False
        logger.info('Group %d recovery training without rollback: clients=%s, rounds=%d, local_epochs=%d',
                    state.group_id, participants, rounds, epochs)
        for rd in range(rounds):
            models = []
            local_losses = []
            for client_id in participants:
                client = self.clients_pool[client_id]
                original_epochs = client.local_epochs
                client.local_epochs = epochs
                try:
                    client.receive_global_model(state.global_model)
                    model, local_loss = client.local_train()
                    models.append(model)
                    local_losses.append(local_loss)
                finally:
                    client.local_epochs = original_epochs
            state.global_model = average_weights(state.global_model, models)
            self._log_convergence('Recovery', state.group_id, rd + 1, state.global_model,
                                  participants, sum(local_losses) / len(local_losses))
        logger.info('Group %d remaining budgets after recovery training: %s', state.group_id,
                    {i: self.clients_pool[i].remaining_budget for i in participants})
        if state.quarantined:
            state.client_ids = participants
            state.active = True
        return True

    def _recover_group(self, state: GroupState, all_malicious_isolated: bool = False) -> bool:
        if state.quarantined:
            state.active = False
            if self.grouping_method == 'noise_aware':
                benign_ids = [i for i in state.client_ids if i not in self.malicious_clients]
                if benign_ids:
                    state.client_ids = benign_ids
                    # Reuse a trained global model only when every attacker was isolated.
                    if all_malicious_isolated:
                        state.global_model = copy.deepcopy(self.global_model)
                    return self._continue_group_training(state)
            logger.info('Group %d remains quarantined: skipping recovery and final aggregation.',
                        state.group_id)
            return False
        group_malicious_clients = [
            client_id for client_id in self.malicious_clients
            if client_id in state.client_ids
        ]
        if not group_malicious_clients:
            if all_malicious_isolated:
                return self._continue_group_training(state)
            logger.info(
                f'Group {state.group_id} has no malicious client; recovery is skipped.'
            )
            return False

        if len(group_malicious_clients) == len(state.client_ids):
            state.active = False
            logger.info('Group %d contains only confirmed malicious clients; '
                        'discarding its model without retraining.', state.group_id)
            return False

        logger.info(f'________Begin Recover Group {state.group_id}________')
        recover_server = GroupDIARY(
            test_dataset=self.test_dataset,
            global_model=state.global_model,
            clients_pool=self.clients_pool,
            old_global_models=state.old_global_models,
            old_client_models=state.old_client_models,
            old_rounds=self.config['FL']['rounds'],
            select_info=state.select_info,
            malicious_clients=group_malicious_clients,
            recover_config=self.config['Recover']['args'],
            loss_function=self.config['Trainer']['loss_function'],
            train_losses=state.train_losses,
            privacy_costs=state.privacy_costs,
            remaining_budgets=state.remaining_budgets,
            remaining_budgets_per_client=state.remaining_budgets_per_client,
            aggr_clients=state.aggr_clients,
            dp_config=self.config['Fed_dp'],
            attack_config=self.config['Attack'],
        )
        recover_server.round_logger = partial(self._log_convergence, 'Recovery', state.group_id)
        state.global_model = recover_server.recover()
        return True

    def fl_recover(self):
        if self.num_groups == 1:
            logger.info('One group: using original DIARY recovery.')
            return super().fl_recover(round_logger=partial(self._log_convergence, 'Recovery', 0))
        if not self.config['FL']['with_recover']:
            return

        started = time.perf_counter()
        all_malicious_isolated = (
            self.grouping_method == 'noise_aware' and bool(self.malicious_clients)
            and set(self.malicious_clients).issubset(self.quarantined_ids)
        )
        trained_groups = []
        for state in self.group_states:
            if self._recover_group(state, all_malicious_isolated):
                trained_groups.append(state.group_id)

        self._aggregate_group_models()
        self.recovery_seconds = time.perf_counter() - started
        logger.info('Active groups after recovery: %s',
                    [state.group_id for state in self.group_states if state.active])
        logger.info('Retrained groups: %s; discarded groups: %s; untouched groups: %s',
                    trained_groups,
                    [state.group_id for state in self.group_states if not state.active],
                    [state.group_id for state in self.group_states
                     if state.active and state.group_id not in trained_groups])
        logger.info('Grouped recovery time: %.3fs', self.recovery_seconds)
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

        self._log_group_metrics('Recovery')
        log_fusion_diagnostics('Recovery', self.grouping_method, self.group_states,
                               self.global_model, self.test_dataset, self.config['Trainer'])
