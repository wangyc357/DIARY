import copy
import time
from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch
from opacus.accountants.utils import get_noise_multiplier_with_fed_dp_recover
from sklearn.cluster import SpectralClustering

import src.client as attacker
from src import defense, recover
from src.aggregator import average_weights
from src.client import Client
from src.utils import setup_logger
from src.utils.helper import evaluate_model

from .fedavg import FedAvg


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
        """Collect unnoised pilot features without touching formal clients or budgets."""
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

        vectors = [[] for _ in pilot_clients]
        last_models = []
        for rd in range(self.pretrain_rounds):
            logger.info('_____ Unnoised grouping pretraining round %d/%d _____',
                        rd + 1, self.pretrain_rounds)
            local_models = []
            for client_id, client in enumerate(pilot_clients):
                client.receive_global_model(pilot_model)
                local_model, _ = client.local_train()
                vectors[client_id].append(self._model_update_vector(local_model, pilot_model))
                local_models.append(local_model)
            last_models = local_models
            pilot_model = average_weights(copy.deepcopy(pilot_model), local_models)

        if self.prefilter_find:
            finder = defense.FIND(adversary_list=self.adversary_list)
            all_ids = list(range(len(pilot_clients)))
            finder.exec(copy.deepcopy(pilot_model), last_models, all_ids)
            self.provisional_suspects = sorted(set(all_ids) - set(finder.benign_clients))
            logger.info(f'FIND provisional suspects: {self.provisional_suspects}')
        logger.info('Grouping pretraining used isolated non-DP clients; '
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

    def _spectral_groups(self, all_ids: List[int]) -> List[List[int]]:
        update_vectors = self._pretrain_updates()

        # FIND is only a preliminary screen. Do not use the known attack IDs to
        # construct groups; they become available to the recovery decision later.
        suspects = self.provisional_suspects if self.prefilter_find else []
        isolated = []
        if suspects:
            maximum = len(all_ids) - 3 * (self.num_groups - 1)
            isolated = suspects[:maximum]
            if len(isolated) < 3:
                fillers = [client_id for client_id in all_ids if client_id not in suspects]
                isolated += fillers[:3 - len(isolated)]
            self.quarantined_ids = sorted(isolated)
            logger.info('Provisional suspect group: %s', self.quarantined_ids)
            if len(suspects) > maximum:
                logger.warning('Only %d/%d provisional suspects fit in one group.',
                               maximum, len(suspects))

        available = [client_id for client_id in all_ids if client_id not in isolated]
        remaining_groups = self.num_groups - bool(isolated)
        if len(available) < 3 * remaining_groups:
            raise ValueError('Not enough clients to form groups of at least three')
        if not remaining_groups:
            groups = [sorted(isolated)]
        elif remaining_groups == 1:
            groups = ([sorted(isolated)] if isolated else []) + [available]
        else:
            norms = torch.linalg.vector_norm(update_vectors, dim=1, keepdim=True).clamp_min(1e-12)
            normalized = update_vectors / norms
            cosine = (normalized @ normalized.T).numpy()
            affinity = np.clip((cosine + 1.0) / 2.0, 0.0, 1.0)
            if self.grouping_method == 'noise_aware':
                noise = np.asarray(self.initial_noise_multipliers, dtype=float)
                if not np.all(np.isfinite(noise)) or np.any(noise <= 0):
                    raise ValueError('noise_aware grouping requires finite positive noise multipliers')
                noise_similarity = np.exp(-np.abs(np.log(noise[:, None] / noise[None, :])))
                weight = self.group_noise_weight
                affinity = (1 - weight) * affinity + weight * noise_similarity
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

            if self.grouping_method != 'fedcio' and self.config['FL']['with_defense']:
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

    def fl_train(self):
        if self.num_groups == 1:
            logger.info('One group: using original FedAvg training without grouping pretraining.')
            return super().fl_train()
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

    def _train_quarantined_group(self, state: GroupState):
        """Train cleared clients from the initial model. No group history exists for DIARY."""
        cleared = [i for i in state.client_ids if i not in self.malicious_clients]
        if not cleared:
            logger.info('Quarantined group %d discarded: no benign clients.', state.group_id)
            return

        logger.info('Training quarantined group %d during recovery, cleared clients=%s',
                    state.group_id, cleared)
        rounds = self.config['FL']['rounds']
        dp = self.config['Fed_dp']
        # This group trains from scratch. Budget only the epochs it will execute,
        # with the training decay schedule and no additional recovery reserve.
        for client_id in cleared:
            client = self.clients_pool[client_id]
            acct = client.acct
            # Composition already includes past costs, so use the original cap.
            sigma = get_noise_multiplier_with_fed_dp_recover(
                target_epsilon=acct.budget,
                recover_rounds=rounds,
                recover_steps=client.local_epochs,
                sample_rate=dp['sample_rate'],
                delta=dp['delta'],
                delta_g=dp['delta_g'],
                eta=dp['eta'],
                noise_config=dp['noise_config'],
                history_privacy_costs=acct.privacy_costs,
                history_deltas=acct.deltas,
                eps_tolerance=0.01,
                noise_tolerance=0.0001,
            )
            client.prepare_recover(sigma, dp['noise_config'])
            logger.info('Quarantined group %d client %d: remaining_budget=%s, '
                        'retraining steps=%d, initial noise_multiplier=%s',
                        state.group_id, client_id, client.remaining_budget,
                        rounds * client.local_epochs, sigma)

        for rd in range(rounds):
            models = []
            for client_id in cleared:
                client = self.clients_pool[client_id]
                client.receive_global_model(state.global_model)
                local_model, _ = client.local_train()
                models.append(local_model)
            state.global_model = average_weights(state.global_model, models)
            logger.info('Quarantined group %d training round %d, remaining_budget: %s',
                        state.group_id, rd + 1, [self.clients_pool[i].remaining_budget for i in cleared])

        # Count only participating benign clients in the final aggregation weight.
        state.client_ids = cleared
        state.active = True

    def _recover_group(self, state: GroupState):
        if state.quarantined:
            self._train_quarantined_group(state)
            return
        group_malicious_clients = [
            client_id for client_id in self.malicious_clients
            if client_id in state.client_ids
        ]
        if not group_malicious_clients:
            logger.info(
                f'Group {state.group_id} has no malicious client; recovery is skipped.'
            )
            return

        if len(group_malicious_clients) == len(state.client_ids):
            state.active = False
            logger.info('Group %d contains only confirmed malicious clients; '
                        'discarding its model without retraining.', state.group_id)
            return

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
        state.global_model = recover_server.recover()

    def fl_recover(self):
        if self.num_groups == 1:
            logger.info('One group: using original DIARY recovery.')
            return super().fl_recover()
        if not self.config['FL']['with_recover']:
            return

        started = time.perf_counter()
        for state in self.group_states:
            self._recover_group(state)

        self._aggregate_group_models()
        self.recovery_seconds = time.perf_counter() - started
        logger.info('Active groups after recovery: %s',
                    [state.group_id for state in self.group_states if state.active])
        logger.info('Retrained groups: %s; discarded groups: %s; untouched groups: %s',
                    [state.group_id for state in self.group_states
                     if state.active and (state.quarantined or any(
                         c in self.malicious_clients for c in state.client_ids))],
                    [state.group_id for state in self.group_states if not state.active],
                    [state.group_id for state in self.group_states
                     if not state.quarantined and not any(
                         c in self.malicious_clients for c in state.client_ids)])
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
