"""Read-only diagnostics for the final group models and their actual weighted fusion."""

import copy
import json
import random
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.utils import setup_logger


logger = setup_logger()


def _matching(matrix):
    """Rows belong to the first group, columns to the second. Never reorder weights."""
    values = matrix.cpu().double().numpy()
    rows, cols = linear_sum_assignment(-values)
    diagonal = values.diagonal().mean()
    matched = values[rows, cols].mean()
    return dict(diagonal_mean=float(diagonal), matched_mean=float(matched),
                gain=float(matched - diagonal), moved=int((rows != cols).sum()),
                assignment=cols.tolist())


def _evaluate(model, batches, loss_fn):
    correct = loss = total = 0
    for inputs, labels in batches:
        output = model(inputs)
        correct += (output.argmax(1) == labels).sum()
        loss += loss_fn(output, labels, reduction='sum')
        total += len(labels)
    return dict(ma_pct=100 * correct.item() / total, loss=loss.item() / total)


def _interpolate(left, right, batches, loss_fn, endpoints):
    # Only the scratch model is modified. alpha is the weight of the second group.
    scratch = copy.deepcopy(left)
    curve = [dict(alpha=0.0, **endpoints[0])]
    for step in range(1, 10):
        alpha = step / 10
        for dst, a, b in zip(scratch.parameters(), left.parameters(), right.parameters()):
            torch.lerp(a, b, alpha, out=dst)
        curve.append(dict(alpha=alpha, **_evaluate(scratch, batches, loss_fn)))
    curve.append(dict(alpha=1.0, **endpoints[1]))
    return curve


def _measure(models, pairs, batches, loss_fn):
    """Pool channel statistics over N,H,W (N for linear layers) on identical inputs."""
    moments = defaultdict(dict)
    products = defaultdict(dict)
    features = {key: {} for key in models}
    metrics = {}
    handles = []

    def capture(key, name, is_conv):
        def hook(module, args, output):
            # Raw layer outputs before any following nonlinearity or normalization.
            x = output.detach().float().movedim(1, 0).flatten(1)
            var, mean = torch.var_mean(x, dim=1, unbiased=False)
            n = x.shape[1]
            count, sums, squares = moments[key].get(name, (0, 0, 0))
            moments[key][name] = (count + n, sums + n * mean.double(),
                                  squares + n * (var.double() + mean.double().square()))
            if is_conv and key != 'fused':
                features[key][name] = x
        return hook

    try:
        for key, model in models.items():
            for name, layer in model.named_modules():
                if isinstance(layer, (nn.Conv2d, nn.GroupNorm, nn.Linear)):
                    handles.append(layer.register_forward_hook(
                        capture(key, name, isinstance(layer, nn.Conv2d))))

        # Record cross-products batch by batch instead of retaining all feature maps.
        for inputs, labels in batches:
            for key, model in models.items():
                output = model(inputs)
                correct, loss, total = metrics.get(key, (0, 0, 0))
                metrics[key] = (correct + (output.argmax(1) == labels).sum(),
                                loss + loss_fn(output, labels, reduction='sum'),
                                total + len(labels))
            for a, b in pairs:
                for name, x in features[a].items():
                    cross = x @ features[b][name].T
                    products[a, b][name] = products[a, b].get(name, 0) + cross.double()
            for maps in features.values():
                maps.clear()
    finally:
        for handle in handles:
            handle.remove()

    stats = {}
    for key, layers in moments.items():
        stats[key] = {}
        for name, (n, sums, squares) in layers.items():
            mean = sums / n
            stats[key][name] = (mean, (squares / n - mean.square()).clamp_min(0))
    for (a, b), layers in products.items():
        for name, cross in layers.items():
            mean_a, var_a = stats[a][name]
            mean_b, var_b = stats[b][name]
            cov = cross / moments[a][name][0] - torch.outer(mean_a, mean_b)
            scale = torch.outer(var_a.sqrt(), var_b.sqrt())
            # Constant channels carry no correlation evidence.
            layers[name] = torch.where(scale > 0, cov / scale, 0).clamp(-1, 1)
    scores = {key: dict(ma_pct=100 * correct.item() / n, loss=loss.item() / n)
              for key, (correct, loss, n) in metrics.items()}
    return scores, stats, products


@torch.no_grad()
def _diagnose(phase, method, active, fused, dataset, trainer):
    def record(kind, **data):
        payload = dict(phase=phase, method=method, kind=kind, **data)
        logger.debug('FusionDiagnostic %s', json.dumps(payload, allow_nan=False))

    device = trainer['device']
    loss_fn = getattr(F, trainer['loss_function'])
    counts = {s.group_id: len(s.client_ids) for s in active}
    total_clients = sum(counts.values())
    weights = {i: n / total_clients for i, n in counts.items()}
    pairs = list(combinations(counts, 2))
    models = {s.group_id: copy.deepcopy(s.global_model).to(device).eval() for s in active}
    models['fused'] = copy.deepcopy(fused).to(device).eval()
    # Cache the clean MNIST/FMNIST test set once for all interpolation points.
    batches = [(x.to(device), y.to(device)) for x, y in DataLoader(dataset, batch_size=256)]
    scores, stats, correlations = _measure(models, pairs, batches, loss_fn)
    reference = sum(w * scores[i]['ma_pct'] for i, w in weights.items())
    drop = reference - scores['fused']['ma_pct']
    record('summary', clients=counts, weights=weights, samples=len(dataset), scores=scores,
           weighted_group_ma_pct=reference, ma_drop_pp=drop)
    logger.info('%s fusion diagnostics: active=%s, weighted group MA=%.2f%%, '
                'fused MA=%.2f%%, drop=%.2f pp, pairs=%d',
                phase, list(counts), reference, scores['fused']['ma_pct'], drop, len(pairs))

    for name in stats['fused']:
        variances = {}
        norms = {}
        for key in models:
            mean, var = stats[key][name]
            variances[key] = var.mean().item()
            weight = models[key].get_submodule(name).weight
            if weight is not None:
                norms[key] = weight.norm().item()
            record('activation', model=key, layer=name, channel_mean=mean.tolist(),
                   channel_variance=var.tolist())
        baseline = sum(w * variances[i] for i, w in weights.items())
        record('variance', layer=name, weight_norms=norms, mean_variance=variances,
               weighted_group_variance=baseline,
               retained_ratio=variances['fused'] / baseline if baseline else None)

    for a, b in pairs:
        left, right = models[a], models[b]
        for name, corr in correlations[a, b].items():
            x = left.get_submodule(name).weight.flatten(1)
            y = right.get_submodule(name).weight.flatten(1)
            cosine = F.normalize(x) @ F.normalize(y).T
            # The original 'alignment' record implies full matrices to existing plotters.
            record('alignment_summary', pair=[a, b], layer=name, kernel_l2=(x - y).norm().item(),
                   kernel_cosine=_matching(cosine),
                   activation_correlation=_matching(corr))
        curve = _interpolate(left, right, batches, loss_fn, (scores[a], scores[b]))
        record('interpolation', pair=[a, b], curve=curve)
    record('complete', pairs=len(pairs))


def log_fusion_diagnostics(phase, method, states, fused, dataset, trainer):
    """Keep diagnostic evaluation independent of training, recovery and their RNGs."""
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        device = torch.device(trainer['device'])
        devices = [device] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            _diagnose(phase, method, [s for s in states if s.active], fused, dataset, trainer)
    except Exception:
        logger.exception('%s fusion diagnostics failed for %s', phase, method)
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
