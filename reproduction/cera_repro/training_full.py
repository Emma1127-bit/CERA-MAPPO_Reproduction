"""Resumable full-budget training for the independent CERA reconstruction.

The defaults implement 500 epochs with 128 draws per epoch. Configuration
records the optimizer, entropy schedule and graph sampling. Evaluation uses
the study's routing units.
"""
from __future__ import annotations

import copy
import datetime as dt
from hashlib import sha256
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch.distributions import Categorical

from .model import CERAReconstruction, gae
from .routing import RoutingEnv, evaluate
from .repair_full import repair_exact_cached as repair


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 500
    batch_size: int = 128
    d: int = 128
    heads: int = 8
    layers: int = 4
    ff: int = 512
    learning_rate: float = 3e-4
    gamma: float = .99
    gae_lambda: float = .95
    ppo_clip: float = .2
    ppo_passes: int = 2
    value_coef: float = .5
    gradient_clip: float = .5
    entropy_start: float = .015
    entropy_end: float = .002
    entropy_warm_fraction: float = 1 / 3
    reward_scale: float = 1.0
    decoder_chunk_size: int = 512
    training_repair_moves: Mapping[str, int] = field(default_factory=lambda: {
        'solomon': 400, 'homberger': 800, 'cvrplib': 500})
    validation_repair_moves: Mapping[str, int] = field(default_factory=lambda: {
        'solomon': 400, 'homberger': 800, 'cvrplib': 500})
    curriculum_min: float = .05
    curriculum_max: float = .18
    curriculum_warm_epochs: int = 180
    device: str = 'cpu'
    threads: int = 2
    deterministic: bool = True

    def __post_init__(self):
        if min(self.epochs, self.batch_size, self.ppo_passes, self.decoder_chunk_size, self.threads) < 1:
            raise ValueError('Epoch, batch, PPO, decoder-chunk and thread budgets must be positive')
        if self.d % self.heads:
            raise ValueError('Hidden dimension must be divisible by attention heads')
        if self.reward_scale <= 0 or not math.isfinite(self.reward_scale):
            raise ValueError('reward_scale must be finite and positive, and must be disclosed')
        if not 0 <= self.entropy_warm_fraction < 1:
            raise ValueError('entropy_warm_fraction must lie in [0, 1)')
        if not 0 <= self.curriculum_min <= self.curriculum_max <= 1 or self.curriculum_warm_epochs < 1:
            raise ValueError('Invalid curriculum schedule')
        if any(int(v) != v or v < 0 for budgets in (self.training_repair_moves, self.validation_repair_moves)
               for v in budgets.values()):
            raise ValueError('Repair budgets must be nonnegative integers')

    def model_config(self, variant: 'VariantConfig') -> dict:
        return dict(d=self.d, heads=self.heads, layers=self.layers, ff=self.ff, edge_bias=variant.edge_bias)


@dataclass(frozen=True)
class VariantConfig:
    name: str = 'full'
    edge_bias: bool = True
    workload: bool = True
    curriculum: bool = True
    repair: bool = True
    feasibility_projection: bool = True

    def __post_init__(self):
        if not self.name or self.name in {'.', '..'} or any(c in self.name for c in '/\\:'):
            raise ValueError('Variant name must be a single directory name')


def entropy_coefficient(epoch: int, config: TrainingConfig) -> float:
    """Hold exploration for the first third, then linearly anneal, as the text specifies."""
    warm = int(config.epochs * config.entropy_warm_fraction)
    progress = max(0., min(1., (epoch - max(warm, 1)) / max(config.epochs - max(warm, 1), 1)))
    return config.entropy_start + (config.entropy_end - config.entropy_start) * progress


def curriculum_coverage(epoch: int, config: TrainingConfig, variant: VariantConfig) -> float:
    if not variant.curriculum:
        return config.curriculum_max
    return config.curriculum_min + (config.curriculum_max - config.curriculum_min) * min(1., epoch / config.curriculum_warm_epochs)


def repair_budget(g, budgets: Mapping[str, int], enabled: bool = True) -> int:
    if not enabled:
        return 0
    family = g.inst.get('family', '')
    if family in budgets:
        return int(budgets[family])
    if family.startswith('homberger') and 'homberger' in budgets:
        return int(budgets['homberger'])
    if 'default' in budgets:
        return int(budgets['default'])
    raise ValueError(f'No declared repair budget for family {family!r}')


def _decoder_cache(model, g, h, e):
    # A new decoder must own its batch equations.  The optimized original
    # equations must never silently bypass a model's overridden decide().
    if callable(getattr(model, 'decide_batch', None)) or getattr(model.decide, '__func__', None) is not CERAReconstruction.decide:
        return None
    cs = h[g.m:g.m + g.n]
    adj = torch.as_tensor(g.adjacency[:g.m], device=h.device, dtype=h.dtype)
    return dict(cs=cs, keys=model.key(cs), station_context=adj @ h / adj.sum(1, keepdim=True).clamp_min(1),
                global_mean=h.mean(0), station_mean=h[:g.m].mean(0), h=h, e=e)


def decide_batched(model, g, h, e, observations: Sequence[dict], cache=None):
    """Exact CERAReconstruction decoder equations evaluated for many recorded states.

    This batches states of one graph, not environment steps.  It splits the
    linear edge-pointer into edge and dynamic contributions to avoid a dense
    T x n x 11 descriptor allocation, with only floating-point order changes.
    """
    if not observations:
        raise ValueError('A decision batch cannot be empty')
    if callable(getattr(model, 'decide_batch', None)):
        return model.decide_batch(g, h, e, observations)
    if getattr(model.decide, '__func__', None) is not CERAReconstruction.decide:
        decisions = [model.decide(g, h, e, obs) for obs in observations]
        return Categorical(logits=torch.stack([dist.logits for dist, _ in decisions])), torch.stack([v for _, v in decisions])
    cache = cache or _decoder_cache(model, g, h, e)
    device = h.device
    unserved = torch.as_tensor(np.stack([o['unserved'] for o in observations]), device=device, dtype=h.dtype)
    mean = unserved @ cache['cs'] / unserved.sum(1, keepdim=True).clamp_min(1)
    dynamic = torch.as_tensor(np.stack([o['dynamic'] for o in observations]), device=device, dtype=h.dtype)
    global_state = torch.as_tensor(np.stack([o['global_state'] for o in observations]), device=device, dtype=h.dtype)
    current = torch.as_tensor([o['current'] for o in observations], device=device, dtype=torch.long)
    station = torch.as_tensor([o['station'] for o in observations], device=device, dtype=torch.long)
    query = model.query(torch.cat([h[current], cache['station_context'][station], mean, dynamic], -1))
    logits = query @ cache['keys'].T / math.sqrt(model.d)
    edge = e[current, g.m:g.m + g.n]
    weight = model.edge_pointer.weight[0]
    logits = logits + edge @ weight[:5] + (dynamic @ weight[5:])[:, None]
    if model.edge_pointer.bias is not None:
        logits = logits + model.edge_pointer.bias
    mask = torch.as_tensor(np.stack([o['mask'] for o in observations]), device=device, dtype=torch.bool)
    if not all(np.any(o['mask']) for o in observations):
        raise ValueError('Recorded decision contains an empty feasibility mask')
    logits = logits.masked_fill(~mask, -torch.inf)
    count = len(observations)
    value_input = torch.cat([cache['global_mean'].expand(count, -1), cache['station_mean'].expand(count, -1),
                             mean, global_state], -1)
    return Categorical(logits=logits), model.critic(value_input).squeeze(-1)


@torch.no_grad()
def rollout_variant(model, g, greedy=False, repair_budget=0, repair_seed=0,
                    workload=True, torch_generator=None, environment_factory=RoutingEnv):
    """Same return interface and rewards as model.rollout, with declared ablations.

    Disabling workload removes its terminal reward and zeros the critic's
    three workload summaries.  Routing objective/metrics remain unchanged.
    Independent torch generators prevent action sampling consuming global RNG.
    """
    env = environment_factory(g)
    h, e = model.encode(g)
    cache = _decoder_cache(model, g, h, e)
    records, old_logps, old_values = [], [], []
    while (item := env.next()) is not None:
        k, mask = item
        obs = env.observation(k, mask)
        if not workload:
            obs['global_state'][:3] = 0.
        dist, value = decide_batched(model, g, h, e, [obs], cache)
        action = dist.logits.argmax(-1) if greedy else torch.multinomial(dist.probs, 1, generator=torch_generator).squeeze(-1)
        chosen = int(action.item())
        reward = env.step(k, chosen)
        records.append(dict(obs=obs, action=chosen, reward=float(reward)))
        old_logps.append(dist.log_prob(action).squeeze(0))
        old_values.append(value.squeeze(0))
    # CUDA synchronization for old-policy scalars occurs once per episode.
    if records:
        lp = torch.stack(old_logps).cpu().numpy()
        values = torch.stack(old_values).cpu().numpy()
        for record, logp, value in zip(records, lp, values):
            record.update(old_logp=float(logp), old_value=float(value))
    before = evaluate(g, env.routes)
    routes, diag = env.routes, None
    if repair_budget:
        routes, diag = repair(g, routes, budget=repair_budget, seed=repair_seed)
    after = evaluate(g, routes)
    environment_diagnostics = env.diagnostics() if callable(getattr(env, 'diagnostics', None)) else None
    if environment_diagnostics is not None:
        if diag is None:
            diag = dict(proposed=0, feasible=0, accepted=0, counts={}, seconds=0., moves=[])
        diag['environment_diagnostics'] = environment_diagnostics
    terminal = (env.extra_reward - (.30 if workload else 0.) * after['station_cv']
                - after['violation_penalty'] + 2.5 * after['served_fraction'] + before['cost'] - after['cost'])
    if records:
        records[-1]['reward'] += terminal
    return records, routes, after, diag


def ppo_update_batched(model, optimizer, episodes, *, entropy_coef=.015, passes=2,
                       gamma=.99, lam=.95, clip=.2, value_coef=.5,
                       gradient_clip=.5, decoder_chunk_size=512):
    """Full-batch PPO, normalized over all transitions, grouped by identical graph.

    One encoder evaluation per distinct graph per PPO pass replaces repeated
    per-episode encodings.  Chunked decoder backward bounds state-batch memory.
    The optimizer still takes exactly one full-batch step per pass.
    """
    groups = {}
    all_adv, all_ret, all_old_values = [], [], []
    for g, records in episodes:
        if not records:
            continue
        adv, returns = gae(records, gamma=gamma, lam=lam)
        group = groups.setdefault(id(g), dict(g=g, records=[], adv=[], returns=[]))
        group['records'].extend(records)
        group['adv'].append(adv)
        group['returns'].append(returns)
        all_adv.append(adv)
        all_ret.append(returns)
        all_old_values.extend(r['old_value'] for r in records)
    if not all_adv:
        return dict(loss=0., transitions=0, optimizer_updates=0, encoder_evaluations=0,
                    policy_loss=0., value_loss=0., entropy=0., approx_kl=0., clip_fraction=0.,
                    advantage_mean=0., advantage_sd=0., gradient_norm=0., explained_variance=None)
    advantages = np.concatenate(all_adv)
    mu, sd = float(advantages.mean()), float(advantages.std())
    total = len(advantages)
    device = next(model.parameters()).device
    for group in groups.values():
        group['adv'] = np.concatenate(group['adv'])
        group['returns'] = np.concatenate(group['returns'])
    statistics = {key: [] for key in ('loss', 'policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_fraction', 'gradient_norm')}
    for _ in range(passes):
        optimizer.zero_grad(set_to_none=True)
        accum = {key: 0. for key in statistics if key != 'gradient_norm'}
        for group in groups.values():
            g, records = group['g'], group['records']
            h, e = model.encode(g)
            cache = _decoder_cache(model, g, h, e)
            for start in range(0, len(records), decoder_chunk_size):
                end = min(start + decoder_chunk_size, len(records))
                chunk = records[start:end]
                dist, values = decide_batched(model, g, h, e, [r['obs'] for r in chunk], cache)
                actions = torch.as_tensor([r['action'] for r in chunk], device=device, dtype=torch.long)
                lp = dist.log_prob(actions)
                old = torch.as_tensor([r['old_logp'] for r in chunk], device=device, dtype=h.dtype)
                adv = torch.as_tensor((group['adv'][start:end] - mu) / (sd + 1e-8), device=device)
                ret = torch.as_tensor(group['returns'][start:end], device=device)
                logratio = lp - old
                ratio = logratio.exp()
                policy = -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
                value_loss = (values - ret).square().mean()
                entropy = dist.entropy().mean()
                loss = policy + value_coef * value_loss - entropy_coef * entropy
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite PPO loss; reward units are not rescaled automatically')
                weight = len(chunk) / total
                (loss * weight).backward(retain_graph=end < len(records))
                values_to_log = dict(loss=loss, policy_loss=policy, value_loss=value_loss, entropy=entropy,
                                     approx_kl=((ratio - 1) - logratio).mean(),
                                     clip_fraction=((ratio - 1).abs() > clip).float().mean())
                for key, value in values_to_log.items():
                    accum[key] += float(value.detach()) * weight
            del cache, h, e
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        if not torch.isfinite(grad):
            raise RuntimeError('Non-finite PPO gradient')
        optimizer.step()
        for key, value in accum.items():
            statistics[key].append(value)
        statistics['gradient_norm'].append(float(grad))
    returns = np.concatenate(all_ret)
    var = float(returns.var())
    return dict(**{key: float(np.mean(values)) for key, values in statistics.items()}, transitions=total,
                optimizer_updates=passes, encoder_evaluations=passes * len(groups),
                advantage_mean=mu, advantage_sd=sd,
                explained_variance=1 - float(np.var(returns - np.asarray(all_old_values))) / var if var > 1e-12 else None)


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def instance_manifest(instance: Mapping[str, Any]) -> dict:
    return dict(id=instance['id'], family=instance.get('family'), base_name=instance.get('base_name'),
                customers=instance['n'], stations=instance['m'],
                coverage=float(instance.get('coverage', instance['config'].get('coverage', 0.))))


def graph_manifest(graph) -> dict:
    return instance_manifest(graph.inst)


def _split_instances(graphs):
    read_instances = getattr(graphs, 'record_instances', None)
    instances = list(read_instances()) if callable(read_instances) else [graph.inst for graph in graphs]
    if len(instances) != len(graphs):
        raise ValueError('Dataset records do not match the graph sequence length')
    return instances


def _operating_record(instance):
    return _canonical({key: value for key, value in instance.items() if key not in {'id', 'seed', 'provenance'}})


def _cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def capture_rng(rng, action_generator) -> dict:
    np_state = np.random.get_state()
    return dict(python=random.getstate(), numpy_global=dict(name=np_state[0], keys=np_state[1].tolist(),
                position=np_state[2], has_gauss=np_state[3], cached_gauss=np_state[4]),
                numpy_generator=copy.deepcopy(rng.bit_generator.state), torch_cpu=torch.get_rng_state().cpu(),
                torch_cuda=[s.cpu() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else [],
                action_generator=action_generator.get_state().cpu())


def restore_rng(state, rng, action_generator):
    random.setstate(state['python'])
    n = state['numpy_global']
    np.random.set_state((n['name'], np.array(n['keys'], dtype=np.uint32), n['position'], n['has_gauss'], n['cached_gauss']))
    rng.bit_generator.state = state['numpy_generator']
    torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda']:
        if not torch.cuda.is_available() or len(state['torch_cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA RNG state cannot be restored on different hardware')
        torch.cuda.set_rng_state_all(state['torch_cuda'])
    action_generator.set_state(state['action_generator'])


def _atomic_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def _atomic_checkpoint(path: Path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as stream:
        torch.save(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _sync_log(path: Path, epoch: int, epoch_record: dict):
    """Latest checkpoint is authoritative after an interruption during file writes."""
    lines = []
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                break  # A interrupted final JSONL append may be partial.
            if record['epoch'] <= epoch:
                lines.append(record)
    if lines and [r['epoch'] for r in lines] != list(range(1, lines[-1]['epoch'] + 1)):
        raise ValueError('Training JSONL has missing or duplicate epochs')
    if epoch and (not lines or lines[-1]['epoch'] < epoch):
        if len(lines) != epoch - 1:
            raise ValueError('More than the interrupted final epoch is absent from the log')
        recovered = dict(epoch_record, recovered_from_checkpoint=True)
        lines.append(recovered)
    path.write_text(''.join(_canonical(record) + '\n' for record in lines), encoding='utf-8')


def _metric_summary(metrics):
    keys = ('cost', 'served_fraction', 'station_cv', 'distance_km', 'energy_model_units',
            'delay_min', 'risk', 'missing', 'violation_penalty')
    result = {key + '_mean': float(np.mean([m[key] for m in metrics])) for key in keys}
    result['instance_feasible_fraction'] = float(np.mean([m['instance_feasible'] for m in metrics]))
    return result


def train_seed(train_graphs: Sequence, validation_graphs: Sequence, run_dir, seed: int, *,
               config: TrainingConfig | None = None, variant: VariantConfig | None = None,
               manifest: Mapping[str, Any] | None = None,
               epoch_graph_factory: Callable[[int, int, np.random.Generator, float], Sequence] | None = None,
               model_factory: Callable[..., torch.nn.Module] | None = None,
               environment_factory: Callable[..., Any] | None = None,
               allow_base_case_overlap: bool = False,
               resume: bool = True, stop_after_epoch: int | None = None,
               progress_callback: Callable[[dict], None] | None = None) -> dict:
    """Train one independent seed, selecting exclusively by mean validation cost.

    ``epoch_graph_factory(epoch, batch_size, rng, coverage_max)`` must return
    exactly one sampled training batch.  All randomness must use ``rng`` or
    captured global RNGs; its immutable description belongs in
    ``manifest['epoch_graph_factory']``.  Test graphs never enter this API.
    A fixed pool instead samples with replacement from coverage-eligible graphs.
    ``stop_after_epoch`` is an explicit engineering interruption for smoke tests
    and scheduling; it does not change the declared target budget.
    """
    config, variant = config or TrainingConfig(), variant or VariantConfig()
    if stop_after_epoch is not None and stop_after_epoch < 1:
        raise ValueError('stop_after_epoch must be positive')
    if not train_graphs or not validation_graphs:
        raise ValueError('Nonempty training and validation splits are required')
    train_instances = _split_instances(train_graphs)
    val_instances = _split_instances(validation_graphs)
    train_info = [instance_manifest(instance) for instance in train_instances]
    val_info = [instance_manifest(instance) for instance in val_instances]
    val_ids = {entry['id'] for entry in val_info}
    if {entry['id'] for entry in train_info} & val_ids:
        raise ValueError('Training and validation instance IDs overlap')
    train_sources = {(g['family'], g['base_name']) for g in train_info if g['base_name'] is not None}
    val_sources = {(g['family'], g['base_name']) for g in val_info if g['base_name'] is not None}
    supplied_manifest = copy.deepcopy(dict(manifest or {}))
    allow_base_case_overlap = bool(supplied_manifest.get('allow_base_case_overlap', allow_base_case_overlap))
    supplied_manifest['allow_base_case_overlap'] = allow_base_case_overlap
    shared_sources = train_sources & val_sources
    if shared_sources and not allow_base_case_overlap:
        raise ValueError('Training and validation base cases overlap')
    val_operating_records = {_operating_record(instance) for instance in val_instances}
    if any(_operating_record(instance) in val_operating_records for instance in train_instances):
        raise ValueError('Training and validation operating configurations overlap, including renamed duplicates')
    if epoch_graph_factory is not None and not supplied_manifest.get('epoch_graph_factory'):
        raise ValueError('A reproducible graph factory requires manifest["epoch_graph_factory"]')
    if model_factory is not None and model_factory is not CERAReconstruction and not supplied_manifest.get('model_factory'):
        raise ValueError('A custom model factory requires manifest["model_factory"] to label the architecture')
    if not variant.feasibility_projection and (environment_factory is None or environment_factory is RoutingEnv):
        raise ValueError('A soft-feasibility ablation requires an explicitly supplied environment_factory')
    if environment_factory is not None and environment_factory is not RoutingEnv and not supplied_manifest.get('environment_factory'):
        raise ValueError('A custom environment factory requires manifest["environment_factory"]')
    environment_factory = environment_factory or RoutingEnv
    full_manifest = dict(caller=supplied_manifest, training=train_info, validation=val_info,
                         base_case_overlap=dict(allowed=allow_base_case_overlap,
                           shared_base_cases=[list(source) for source in sorted(shared_sources)],
                           shared_base_case_count=len(shared_sources),
                           training_instances_on_shared_bases=sum((g['family'], g['base_name']) in shared_sources for g in train_info),
                           validation_instances_on_shared_bases=sum((g['family'], g['base_name']) in shared_sources for g in val_info),
                           interpretation='operating-instance split; not unseen-geography or OOD generalization' if allow_base_case_overlap else 'disjoint public base cases'),
                         selection='minimum mean validation cost; strict improvement; no test selection',
                         objective_units='original routing.evaluate units',
                         workload_ablation='remove terminal CV reward and zero first three critic global summaries',
                         provenance='new_independent_reimplementation_full_budget_not_original_observations')
    config_data, variant_data = asdict(config), asdict(variant)
    run_configuration = dict(config=config_data, variant=variant_data, seed=int(seed))
    run_inputs = dict(configuration=run_configuration, manifest=full_manifest,
                      training_records=train_instances, validation_records=val_instances)
    folder = Path(run_dir).resolve() / variant.name / f'seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    latest, best_path, log_path = folder / 'latest.pt', folder / 'validation_best.pt', folder / 'epochs.jsonl'
    inputs_path = folder / 'training_inputs.json'
    existing_entries = {path.name for path in folder.iterdir()} - {'training_inputs.json.tmp'}
    if existing_entries:
        if not resume:
            raise FileExistsError('Existing seed run; enable resume or use a fresh directory')
        if not inputs_path.is_file():
            raise ValueError('Existing run lacks the exact training input record; start in a fresh directory')
        recorded = json.loads(inputs_path.read_text(encoding='utf-8'))
        if _canonical(recorded) != _canonical(run_inputs):
            raise ValueError('Resume configuration, seed, variant or dataset changed')
        if not latest.exists():
            harmless = {'training_inputs.json', 'configuration.json', 'configuration.json.tmp',
                        'manifest.json', 'manifest.json.tmp', 'status.json', 'latest.pt.tmp'}
            if existing_entries - harmless:
                raise FileExistsError('Seed directory contains data but no recoverable latest checkpoint')
    if config.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable in this Python environment')
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(config.deterministic)
    if config.device.startswith('cuda') and config.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if config.device.startswith('cuda'):
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    action_generator = torch.Generator(device=config.device).manual_seed(seed)
    model = (model_factory or CERAReconstruction)(**config.model_config(variant)).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    cumulative = dict(epochs=0, sampled_instances=0, environment_transitions=0, optimizer_updates=0,
                      ppo_transition_evaluations=0, encoder_evaluations_update=0, validation_instances=0,
                      training_repair_proposals=0, validation_repair_proposals=0,
                      graph_factory_seconds=0., rollout_seconds=0., ppo_seconds=0., validation_seconds=0.,
                      measured_compute_seconds=0.)
    last_epoch, best_epoch, best_cost = 0, 0, math.inf
    if latest.exists():
        checkpoint = torch.load(latest, map_location='cpu', weights_only=True)
        checkpoint_inputs = dict(config=checkpoint['configuration'], variant=checkpoint['variant'],
                                 seed=checkpoint['seed'])
        if (checkpoint.get('format_version') != 1 or _canonical(checkpoint_inputs) != _canonical(run_configuration)
                or _canonical(checkpoint['manifest']) != _canonical(full_manifest)):
            raise ValueError('Checkpoint configuration does not match the recorded training inputs')
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(config.device)
        cumulative = checkpoint['cumulative_budgets']
        last_epoch, best_epoch, best_cost = checkpoint['epoch'], checkpoint['best_epoch'], checkpoint['best_validation_cost']
        restore_rng(checkpoint['rng_state'], rng, action_generator)
        _sync_log(log_path, last_epoch, checkpoint['epoch_record'])
        if best_epoch == last_epoch:
            best_valid = best_path.exists() and torch.load(best_path, map_location='cpu', weights_only=True)['epoch'] == best_epoch
            if not best_valid:
                _atomic_checkpoint(best_path, dict(checkpoint, checkpoint_kind='validation_best'))
        elif not best_path.exists():
            raise FileNotFoundError('Historical validation-best checkpoint is missing')
    else:
        if not inputs_path.exists():
            _atomic_json(inputs_path, run_inputs)
        _atomic_json(folder / 'manifest.json', full_manifest)
        _atomic_json(folder / 'configuration.json',
                     dict(**run_configuration, torch_version=str(torch.__version__),
                          started_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
    final_epoch = min(config.epochs, stop_after_epoch if stop_after_epoch is not None else config.epochs)
    for epoch in range(last_epoch + 1, final_epoch + 1):
        epoch_start = time.perf_counter()
        if config.device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(config.device)
        coverage_max = curriculum_coverage(epoch, config, variant)
        factory_start = time.perf_counter()
        if epoch_graph_factory is not None:
            sampled = list(epoch_graph_factory(epoch, config.batch_size, rng, coverage_max))
            if len(sampled) != config.batch_size:
                raise ValueError('Graph factory returned a batch different from the declared batch_size')
            sample_info = [graph_manifest(g) for g in sampled]
            if any(info['id'] in val_ids or _operating_record(graph.inst) in val_operating_records or
                   (not allow_base_case_overlap and (info['family'], info['base_name']) in val_sources)
                   for graph, info in zip(sampled, sample_info)):
                raise ValueError('Graph factory introduced validation instances into training')
            if any(info['coverage'] > coverage_max + 1e-8 for info in sample_info):
                raise ValueError('Graph factory exceeded the declared coverage schedule')
        else:
            eligible = [i for i, info in enumerate(train_info) if info['coverage'] <= coverage_max + 1e-8]
            if not eligible:
                raise ValueError('No fixed training graphs satisfy the curriculum; supply an epoch graph factory')
            indexes = rng.choice(eligible, config.batch_size, replace=True)
            sampled = [train_graphs[int(i)] for i in indexes]
            sample_info = [train_info[int(i)] for i in indexes]
        factory_seconds = time.perf_counter() - factory_start
        model.train()
        rollout_start = time.perf_counter()
        episodes, training_metrics, train_repair, environment_diagnostics = [], [], 0, []
        for graph in sampled:
            records, _, metrics, diagnostic = rollout_variant(model, graph,
                repair_budget=repair_budget(graph, config.training_repair_moves, variant.repair),
                repair_seed=int(rng.integers(0, 2**31)), workload=variant.workload, torch_generator=action_generator,
                environment_factory=environment_factory)
            if config.reward_scale != 1.:
                for record in records:
                    record['reward'] *= config.reward_scale
            episodes.append((graph, records))
            training_metrics.append(metrics)
            train_repair += diagnostic['proposed'] if diagnostic else 0
            if diagnostic and 'environment_diagnostics' in diagnostic:
                environment_diagnostics.append(dict(instance=graph.inst['id'],
                    diagnostic={key:value for key,value in diagnostic['environment_diagnostics'].items()
                                if key not in ('step_violation_log', 'return_violation_log')}))
        rollout_seconds = time.perf_counter() - rollout_start
        update_start = time.perf_counter()
        entropy = entropy_coefficient(epoch, config)
        update = ppo_update_batched(model, optimizer, episodes, entropy_coef=entropy, passes=config.ppo_passes,
                    gamma=config.gamma, lam=config.gae_lambda, clip=config.ppo_clip, value_coef=config.value_coef,
                    gradient_clip=config.gradient_clip, decoder_chunk_size=config.decoder_chunk_size)
        ppo_seconds = time.perf_counter() - update_start
        del episodes
        validation_start = time.perf_counter()
        model.eval()
        validation_metrics, val_repair, validation_rows = [], 0, []
        for graph in validation_graphs:
            # Fixed per-seed/per-instance repair randomness removes selection noise.
            seed_input = f'{seed}:{graph.inst["id"]}:validation'.encode()
            val_seed = int.from_bytes(sha256(seed_input).digest()[:4], 'big')
            _, _, metrics, diagnostic = rollout_variant(model, graph, greedy=True, workload=variant.workload,
                repair_budget=repair_budget(graph, config.validation_repair_moves, variant.repair), repair_seed=val_seed,
                environment_factory=environment_factory)
            validation_metrics.append(metrics)
            val_repair += diagnostic['proposed'] if diagnostic else 0
            validation_rows.append(dict(instance=graph.inst['id'], cost=metrics['cost'], served_fraction=metrics['served_fraction'],
                                         instance_feasible=metrics['instance_feasible'], repair_seed=val_seed))
        validation_seconds = time.perf_counter() - validation_start
        val_cost = float(np.mean([metric['cost'] for metric in validation_metrics]))
        if not math.isfinite(val_cost):
            raise RuntimeError('Non-finite validation cost')
        improved = val_cost < best_cost
        if improved:
            best_epoch, best_cost = epoch, val_cost
        core_seconds = time.perf_counter() - epoch_start
        additions = dict(epochs=1, sampled_instances=len(sampled), environment_transitions=update['transitions'],
            optimizer_updates=update['optimizer_updates'], ppo_transition_evaluations=update['transitions'] * update['optimizer_updates'],
            encoder_evaluations_update=update['encoder_evaluations'], validation_instances=len(validation_graphs),
            training_repair_proposals=train_repair, validation_repair_proposals=val_repair, graph_factory_seconds=factory_seconds,
            rollout_seconds=rollout_seconds, ppo_seconds=ppo_seconds, validation_seconds=validation_seconds, measured_compute_seconds=core_seconds)
        cumulative = {key: cumulative[key] + value for key, value in additions.items()}
        record = dict(seed=seed, variant=variant.name, epoch=epoch, target_epochs=config.epochs, batch_size=config.batch_size,
            entropy_coefficient=entropy, reward_scale=config.reward_scale, curriculum_coverage_max=coverage_max,
            sampled_graphs=sample_info, training=_metric_summary(training_metrics), validation=_metric_summary(validation_metrics),
            validation_instances=validation_rows, validation_cost=val_cost, best_epoch=best_epoch, best_validation_cost=best_cost,
            environment_diagnostics=environment_diagnostics,
            selected_by_validation=improved, ppo=update, graph_factory_seconds=factory_seconds, rollout_seconds=rollout_seconds,
            ppo_seconds=ppo_seconds, validation_seconds=validation_seconds, epoch_compute_seconds=core_seconds,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(config.device) if config.device.startswith('cuda') else 0,
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(config.device) if config.device.startswith('cuda') else 0,
            cumulative_budgets=copy.deepcopy(cumulative), completed_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        payload = dict(format_version=1, checkpoint_kind='latest', seed=seed, epoch=epoch,
            state_dict=_cpu_tree(model.state_dict()), optimizer_state_dict=_cpu_tree(optimizer.state_dict()),
            model_config=copy.deepcopy(getattr(model, 'model_config', config.model_config(variant))),
            model_kind=getattr(model, 'model_kind', 'cera_legacy_reconstruction'), configuration=config_data, variant=variant_data, manifest=full_manifest,
            best_epoch=best_epoch, best_validation_cost=best_cost, validation_cost=val_cost, rng_state=capture_rng(rng, action_generator),
            cumulative_budgets=copy.deepcopy(cumulative), epoch_record=record)
        checkpoint_start = time.perf_counter()
        _atomic_checkpoint(latest, payload)
        if improved:
            _atomic_checkpoint(best_path, dict(payload, checkpoint_kind='validation_best'))
        record['checkpoint_seconds'] = time.perf_counter() - checkpoint_start
        record['epoch_total_seconds'] = time.perf_counter() - epoch_start
        with log_path.open('a', encoding='utf-8') as stream:
            stream.write(_canonical(record) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        if progress_callback is not None:
            progress_callback(record)
        last_epoch = epoch
    summary = dict(seed=seed, variant=variant.name, completed=last_epoch == config.epochs, completed_epochs=last_epoch,
                   target_epochs=config.epochs, batch_size=config.batch_size, best_epoch=best_epoch,
                   best_validation_cost=best_cost if math.isfinite(best_cost) else None,
                   latest_checkpoint=latest.name, validation_best_checkpoint=best_path.name,
                   epochs_jsonl=log_path.name, cumulative_budgets=cumulative)
    _atomic_json(folder / 'status.json', summary)
    return summary


def estimate_full_budget(epoch_records: Sequence[dict], *, target_epochs=500, batch_size=128, seeds=5) -> dict:
    """Measured engineering extrapolation, never a claim of completed training."""
    if not epoch_records:
        raise ValueError('Measured epoch records are required')
    seconds = np.array([r.get('epoch_total_seconds', r['epoch_compute_seconds']) for r in epoch_records])
    batches = np.array([r['batch_size'] for r in epoch_records])
    seconds_per_instance = float(np.median(seconds / batches))
    return dict(status='measured_extrapolation_not_completed_experiment', measured_epochs=len(epoch_records),
                measured_batch_sizes=sorted(set(int(v) for v in batches)), target_epochs=target_epochs,
                target_batch_size=batch_size, target_seeds=seeds, seconds_per_instance=seconds_per_instance,
                estimated_seconds_per_seed=seconds_per_instance * batch_size * target_epochs,
                estimated_seconds_all_seeds=seconds_per_instance * batch_size * target_epochs * seeds,
                limitation='Serial runtime estimate; changing graph sizes, repair, validation or batching changes throughput')
