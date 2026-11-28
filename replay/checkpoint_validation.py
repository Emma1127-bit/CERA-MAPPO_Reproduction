"""Check all declared training runs and their validation-selected checkpoints."""

from dataclasses import asdict, dataclass
import json
import math
import platform

import torch
from cera_repro.models_full import (AMMARLAdaptation, CERAFullModel,
                                   HeterogeneousFleetAttentionAdaptation)
from cera_repro.training_full import TrainingConfig, VariantConfig

from scientific_validation import SEEDS, require

FAMILY_ORDER = ("solomon", "homberger", "cvrplib")
DEVICES = {"solomon": "cpu", "homberger": "cuda", "cvrplib": "cpu"}
COVERAGE = {"solomon": (.05, .14), "homberger": (.08, .18), "cvrplib": (.05, .16)}
REPAIR_MOVES = {"solomon": 400, "homberger": 800, "cvrplib": 500}
MAIN_VARIANTS = ("cera_full", "am_marl", "hcv_attention")
MAIN_MODEL_KINDS = {"cera_full": "cera_full", "am_marl": "am_marl_adaptation",
                    "hcv_attention": "heterogeneous_fleet_attention_adaptation"}
ABLATION_VARIANTS = ("no_edge_bias", "no_workload", "no_curriculum", "no_repair",
                     "no_feasibility_projection")
MODEL_FACTORIES = {"cera_full": CERAFullModel, "am_marl_adaptation": AMMARLAdaptation,
                   "heterogeneous_fleet_attention_adaptation": HeterogeneousFleetAttentionAdaptation}


@dataclass(frozen=True)
class Job:
    family: str
    variant: str
    seed: int
    group: str

    @property
    def key(self):
        return f'{self.family}/{self.variant}/seed_{self.seed}'

    @property
    def model_kind(self):
        return MAIN_MODEL_KINDS.get(self.variant, 'cera_full')

    @property
    def repair_moves(self):
        return REPAIR_MOVES[self.family] if self.model_kind == 'cera_full' and self.variant != 'no_repair' else 0

    def variant_config(self):
        return VariantConfig(name=self.variant, edge_bias=self.model_kind == 'cera_full' and self.variant != 'no_edge_bias',
            workload=self.variant != 'no_workload', curriculum=self.variant != 'no_curriculum',
            repair=self.repair_moves > 0, feasibility_projection=self.variant != 'no_feasibility_projection')


def matrix_jobs():
    """Prioritize one full CERA seed per family, followed by other mains and ablations."""
    first = [Job(family, 'cera_full', SEEDS[0], 'main') for family in FAMILY_ORDER]
    remaining = [Job(family, variant, seed, 'main') for family in FAMILY_ORDER
                 for variant in MAIN_VARIANTS for seed in SEEDS
                 if not (variant == 'cera_full' and seed == SEEDS[0])]
    ablations = [Job(family, variant, seed, 'ablation') for family in ('solomon', 'homberger')
                 for variant in ABLATION_VARIANTS for seed in SEEDS]
    return first + remaining + ablations


def build_training_config(job, threads=2):
    low, high = COVERAGE[job.family]
    return TrainingConfig(epochs=500, batch_size=128, d=128, heads=8, layers=4, ff=512,
        reward_scale=.01, device=DEVICES[job.family], threads=threads,
        training_repair_moves={job.family: job.repair_moves}, validation_repair_moves={job.family: job.repair_moves},
        curriculum_min=low, curriculum_max=high, curriculum_warm_epochs=180)


def caller_manifest(job, protocol, metadata, config, engineering):
    low, high = COVERAGE[job.family]
    return dict(matrix_protocol=protocol['protocol'],
        model_factory=job.model_kind, allow_base_case_overlap=True, family=job.family, matrix_group=job.group,
        engineering_only=engineering, runtime=dict(python=platform.python_version(), torch=str(torch.__version__)),
        epoch_graph_factory=dict(kind='immutable_operating_pool_coverage_threshold_sample_with_replacement',
            version=2, batch_object_reuse=True,
            coverage_low=low, coverage_high=high, warm_epochs=180, regenerate_graphs=False,
            curriculum_enabled=job.variant_config().curriculum),
        native_training_repair_moves=job.repair_moves, native_validation_repair_moves=job.repair_moves,
        no_repair_scope='both training and native validation' if job.variant == 'no_repair' else None,
        validation=dict(all_instances_every_epoch=True, count=len(metadata[job.family]['validation']),
            selection='strictly lower mean routing.evaluate cost', violation_penalty=20., test_selection=False),
        budget=dict(epochs=config.epochs, batch_size=config.batch_size, ppo_passes=config.ppo_passes),
        reward_scale=config.reward_scale, objective_units='unchanged routing.evaluate units',
        environment_factory='cera_repro.environment_full.SoftConstraintRoutingEnv; new soft ablation; fixed action safeguard 8.0'
            if job.variant == 'no_feasibility_projection' else 'cera_repro.routing.RoutingEnv; hard feasibility projection',
        method_provenance='independent reconstruction or explicitly named adaptation, not original author code')


def read_checkpoint(job, folder, config, caller, metadata, *, validate_model=True):
    latest = folder / 'latest.pt'
    if not latest.exists():
        if (folder / 'validation_best.pt').exists():
            raise ValueError(f'Orphan validation-best checkpoint without latest: {job.key}')
        return None
    payload = torch.load(latest, map_location='cpu', weights_only=True)
    if payload.get('format_version') != 1 or payload.get('checkpoint_kind') != 'latest':
        raise ValueError(f'Unsupported or non-latest checkpoint: {job.key}')
    if payload['seed'] != job.seed or payload['configuration'] != asdict(config) or payload['variant'] != asdict(job.variant_config()):
        raise ValueError(f'Checkpoint budget, seed, device or variant differs: {job.key}')
    if payload.get('model_kind') != job.model_kind:
        raise ValueError(f'Checkpoint architecture differs: {job.key}')
    saved_manifest = payload['manifest']
    stored_caller = saved_manifest.get('caller')
    require(isinstance(stored_caller, dict), f'Checkpoint caller metadata is missing: {job.key}')
    require(all(stored_caller.get(key) == value for key, value in caller.items() if key not in ('runtime', 'epoch_graph_factory')),
            f'Checkpoint caller configuration differs: {job.key}')
    factory = stored_caller.get('epoch_graph_factory', {})
    require(all(factory.get(key) == value for key, value in caller['epoch_graph_factory'].items()),
            f'Checkpoint sampling protocol differs: {job.key}')
    runtime = stored_caller.get('runtime', {})
    require(runtime.get('python') == '3.12.14' and runtime.get('torch') == '2.5.1+cu118',
            f'Checkpoint declared training runtime differs: {job.key}')
    for split in ('training', 'validation'):
        expected = metadata[job.family][split]
        actual = [{key: row[key] for key in expected[0]} for row in saved_manifest[split]]
        require(actual == expected, f'Checkpoint operating split differs: {job.key}/{split}')
    epoch = payload['epoch']
    if not isinstance(epoch, int) or not 1 <= epoch <= config.epochs:
        raise ValueError(f'Checkpoint epoch exceeds its declared budget: {job.key}')
    budgets = payload['cumulative_budgets']
    expected_budgets = dict(epochs=epoch, sampled_instances=epoch * config.batch_size,
        validation_instances=epoch * len(metadata[job.family]['validation']),
        training_repair_proposals=epoch * config.batch_size * job.repair_moves,
        validation_repair_proposals=epoch * len(metadata[job.family]['validation']) * job.repair_moves)
    if any(budgets.get(key) != value for key, value in expected_budgets.items()):
        raise ValueError(f'Checkpoint cumulative budget differs: {job.key}')
    if not payload.get('state_dict') or 'optimizer_state_dict' not in payload or 'rng_state' not in payload:
        raise ValueError(f'Checkpoint omits model, optimizer or RNG: {job.key}')
    if payload['epoch_record']['epoch'] != epoch or payload['epoch_record']['cumulative_budgets'] != budgets:
        raise ValueError(f'Checkpoint final epoch record differs: {job.key}')
    best_epoch, best_cost = payload['best_epoch'], payload['best_validation_cost']
    if not 1 <= best_epoch <= epoch or not math.isfinite(best_cost):
        raise ValueError(f'Invalid validation selection metadata: {job.key}')
    best_path = folder / 'validation_best.pt'
    best = None
    needs_recovery = False
    if not best_path.exists():
        # train_seed can recover an interrupted latest-then-best write only
        # when the latest epoch itself is the new best.
        if best_epoch != epoch:
            raise ValueError(f'Validation-best checkpoint is missing: {job.key}')
        needs_recovery = True
    else:
        best = torch.load(best_path, map_location='cpu', weights_only=True)
        if (best.get('checkpoint_kind') != 'validation_best' or best.get('epoch') != best_epoch
                or best.get('validation_cost') != best_cost):
            if best_epoch != epoch:
                raise ValueError(f'Validation-best checkpoint does not match latest selection: {job.key}')
            needs_recovery = True
        elif (not best.get('state_dict') or 'optimizer_state_dict' not in best or 'rng_state' not in best
                or best.get('configuration') != asdict(config) or best.get('variant') != asdict(job.variant_config())
                or best.get('manifest') != saved_manifest or best.get('seed') != job.seed
                or best.get('model_kind') != job.model_kind
                or best.get('epoch_record', {}).get('epoch') != best_epoch):
            raise ValueError(f'Validation-best checkpoint is incomplete or has a different identity: {job.key}')
    log_path = folder / 'epochs.jsonl'
    rows = []
    if log_path.exists():
        for line in log_path.read_text(encoding='utf-8').splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                needs_recovery = True
                break
            if row.get('epoch', 0) > epoch:
                needs_recovery = True
                break
            rows.append(row)
    if [row.get('epoch') for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f'Checkpoint epoch log has a gap or duplicate: {job.key}')
    if len(rows) < epoch - 1:
        raise ValueError(f'Checkpoint epoch log is missing historical epochs: {job.key}')
    if len(rows) != epoch:
        needs_recovery = True
    if rows and len(rows) == epoch and rows[-1]['cumulative_budgets'] != budgets:
        raise ValueError(f'Final JSONL epoch budgets differ from checkpoint: {job.key}')
    running_best, selected_epoch = math.inf, 0
    validation_ids = [record['id'] for record in metadata[job.family]['validation']]
    training_ids = {record['id'] for record in metadata[job.family]['training']}
    for row in rows:
        if (row.get('seed') != job.seed or row.get('variant') != job.variant
                or row.get('batch_size') != config.batch_size
                or len(row.get('validation_instances', [])) != len(metadata[job.family]['validation'])):
            raise ValueError(f'JSONL epoch seed, variant, sampled or validation budget differs: {job.key}')
        if ([value['instance'] for value in row['validation_instances']] != validation_ids
                or len(row.get('sampled_graphs', [])) != config.batch_size
                or any(graph['id'] not in training_ids for graph in row['sampled_graphs'])):
            raise ValueError(f'JSONL epoch operating split differs from frozen training/validation: {job.key}')
        value = row['validation_cost']
        if not math.isfinite(value):
            raise ValueError(f'JSONL validation value is not finite: {job.key}')
        if value < running_best:
            running_best, selected_epoch = value, row['epoch']
        if row['best_epoch'] != selected_epoch or row['best_validation_cost'] != running_best:
            raise ValueError(f'JSONL checkpoint selection differs from strict validation minima: {job.key}')
    if len(rows) == epoch and (selected_epoch != best_epoch or running_best != best_cost):
        raise ValueError(f'Final JSONL validation selection differs from checkpoint: {job.key}')
    if validate_model:
        model = MODEL_FACTORIES[job.model_kind](**config.model_config(job.variant_config()))
        model.load_state_dict(payload['state_dict'], strict=True)
        if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
            raise ValueError(f'Checkpoint contains non-finite model weights: {job.key}')
        if best_path.exists() and not needs_recovery:
            model.load_state_dict(best['state_dict'], strict=True)
            if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
                raise ValueError(f'Validation-best contains non-finite model weights: {job.key}')
    require(epoch == 500 and not needs_recovery, f'Checkpoint requires recovery or is incomplete: {job.key}')
    require(best is not None, f'Validation selection is missing: {job.key}')
    return best, budgets


def validate_training(run, protocol, operating, spec, read):
    jobs = [job for job in matrix_jobs() if job.key in spec["jobs70"]]
    require(len(jobs) == 70 and {job.key for job in jobs} == spec["jobs70"], "Training job scope differs")
    main, ablations = {}, {}
    for job in jobs:
        folder = run / "training" / job.key
        for member in ("latest.pt", "validation_best.pt", "status.json", "epochs.jsonl",
                       "configuration.json", "manifest.json"):
            path = folder / member
            require(path.is_file() and not path.is_symlink(), f"Missing training artifact: {job.key}/{member}")
        config = build_training_config(job, 2)
        caller = caller_manifest(job, protocol, operating, config, False)
        best, budgets = read_checkpoint(job, folder, config, caller, operating)
        status = read(folder / "status.json")
        require(status.get("completed") is True and status.get("completed_epochs") == 500
                and status.get("target_epochs") == 500 and status.get("batch_size") == 128
                and status.get("seed") == job.seed and status.get("variant") == job.variant
                and status.get("cumulative_budgets") == budgets and budgets["sampled_instances"] == 64000
                and status.get("best_epoch") == best["epoch"]
                and status.get("best_validation_cost") == best["validation_cost"],
                f"Completed training status differs: {job.key}")
        require(all(best["model_config"].get(name) == value for name, value in
                    dict(d=128, heads=8, layers=4, ff=512, model_kind=job.model_kind).items()),
                f"Validation selection architecture differs: {job.key}")
        provenance = dict(path=(folder / "validation_best.pt").relative_to(run).as_posix(),
                          seed=job.seed, selected_epoch=best["epoch"],
                          selected_validation_cost=best["validation_cost"])
        if job.key in spec["main_jobs"]:
            main[job.family, job.variant, job.seed] = dict(
                provenance, training_completed_epochs=500, training_batch_size=128,
                variant=job.variant, model_kind=job.model_kind, workload=bool(best["variant"]["workload"]))
        if job.key in spec["sol_jobs"]:
            ablations[job.variant, job.seed] = dict(
                provenance, variant=best["variant"], completed_epochs=500, batch_size=128,
                reward_scale=best["configuration"]["reward_scale"])
    require(len(main) == 45 and len(ablations) == 30, "Checkpoint selection scope differs")
    return main, ablations
