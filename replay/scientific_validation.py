"""Scientific record validation for the release inventory."""

from collections import Counter
from contextlib import contextmanager
import json
import math
import re
import threading

import numpy as np
from cera_repro import baselines_full, repair_full, routing
from cera_repro.routing import evaluate

SEEDS = (2026, 2027, 2028, 2029, 2030)
PIPELINES = ("native", "shared")
AM_METHOD = "AM_MARL_adaptation"
CERA_FULL_METHOD = "CERA_full_reimplementation"
HETEROGENEOUS_METHOD = "heterogeneous_fleet_attention_adaptation"
DRL_LS_METHOD = "DRL_LS_adaptation"
ACO_METHOD = "ACO_corridor_adaptation"
ORTOOLS_METHOD = "OR_Tools_corridor_adaptation"
NEURAL_SPECS = {
    CERA_FULL_METHOD: ("cera_full", "cera_full"),
    AM_METHOD: ("am_marl", "am_marl_adaptation"),
    HETEROGENEOUS_METHOD: ("hcv_attention", "heterogeneous_fleet_attention_adaptation"),
    DRL_LS_METHOD: ("am_marl", "am_marl_adaptation"),
}
METHODS = (ORTOOLS_METHOD, ACO_METHOD, "nearest_feasible", "random_feasible", *NEURAL_SPECS)
VARIANTS = ("cera_full", "no_edge_bias", "no_feasibility_projection", "no_workload", "no_curriculum", "no_repair")
FAMILIES = {"solomon": 56, "homberger": 60, "cvrplib": 50}
METRICS = ("cost", "served_fraction", "missing", "duplicates", "violation_penalty", "distance_km", "energy_model_units",
           "delay_min", "risk", "station_cv", "instance_feasible_rate", "pipeline_seconds", "preprocessing_seconds",
           "total_with_preprocessing_seconds")
SHARED_REPAIR = {"solomon": 400, "homberger": 800, "cvrplib": 500}
ORDINARY_REPAIR = {"solomon": 300, "homberger": 700, "cvrplib": 500}
COMPONENTS = ("distance", "energy", "delay", "risk", "station_cv")
BASE_WEIGHTS = (1., .55, .8, .45, .3)
FORMAT_VERSION = 1
_WEIGHT_LOCK = threading.RLock()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def classical_seconds(customers):
    return 60.0 if customers <= 100 else 120.0 if customers <= 400 else 240.0


def scientific_method_config(method, row):
    common = dict(shared_repair_budget=SHARED_REPAIR[row["dataset_family"]],
                  shared_repair=dict(tc=1.0, tr=.1, alpha=.995, initializer="raw_initializer"),
                  common_coverage_recovery=False, objective="routing.evaluate_full_complete_instance_cost")
    if method == ORTOOLS_METHOD:
        return dict(common, native=dict(solver="OR_Tools_RoutingModel_guided_local_search",
                    time_limit_seconds=classical_seconds(row["customers"]), insertion=False,
                    integer_scale=10000, parameter_selection="fixed_not_validation_tuned",
                    dynamic_battery="shared_exact_projection", station_CV="shared_exact_candidate_selection"))
    if method == ACO_METHOD:
        return dict(common, native=dict(time_limit_seconds=classical_seconds(row["customers"]),
                    ants=8, iterations=200, alpha=1.0, beta=2.0, evaporation=.15,
                    exploitation=.1, insertion=False,
                    parameter_selection="fixed_not_validation_tuned_no_test_or_reported_mean_fitting"))
    if method in {"nearest_feasible", "random_feasible"}:
        return dict(common, native=dict(constructor=method, insertion=False))
    variant, kind = NEURAL_SPECS[method]
    native = dict(model_variant=variant, model_kind=kind, decode="greedy_raw_policy",
                  checkpoint_selection="validation_best_after_completed_full_training",
                  initial_routes="learned_policy_only_no_witness_or_insertion")
    if method == CERA_FULL_METHOD:
        native.update(dual_temperature_repair=dict(budget=SHARED_REPAIR[row["dataset_family"]], tc=1., tr=.1, alpha=.995),
                      reuse_shared_from_raw_repair=True, native_pipeline="policy_plus_dual_temperature_repair")
    if method == DRL_LS_METHOD:
        native.update(ordinary_LS=dict(budget=ORDINARY_REPAIR[row["dataset_family"]], tc=.1, tr=.1, alpha=.995),
                      learned_initializer="same_AM_MARL_adaptation_complete_checkpoint",
                      shared_comparison="same_raw_AM_initializer_plus_shared_repair; controlled_duplicate",
                      native_LS_is_not_before_shared_repair=True)
    return dict(common, native=native)


def _assert_metrics(g, routes, saved):
    actual = evaluate(g, routes)
    for key, value in actual.items():
        if key == "route_details":
            continue
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            if not math.isclose(value, saved[key], rel_tol=1e-9, abs_tol=1e-8):
                raise ValueError(f"Saved route metric differs on replay: {key}")
        elif saved[key] != value:
            raise ValueError(f"Saved route metric differs on replay: {key}")
    if actual["duplicates"] or any(not r["feasible"] for r in actual["route_details"]):
        raise ValueError("Saved final constructor/repair route is not feasible under independent replay")


def validate_record(record, identity=None, g=None):
    if record.get("format_version") != FORMAT_VERSION or record.get("record_complete") is not True:
        raise ValueError("Incomplete/unsupported evaluation record")
    if identity is not None and record["identity"] != identity:
        raise ValueError("Existing record has different method/seed/checkpoint/input/execution configuration")
    raw = record["before_routes"]
    shared = record["after_routes"]
    if sorted(c for r in raw for c in r) != sorted(c for r in shared for c in r):
        raise ValueError("Shared repair changed the raw initializer's customer coverage")
    if record["raw_before"] != record["before"] or record["initialRoutes"] != raw:
        raise ValueError("Raw/native initializer aliases disagree")
    if record["shared_from_raw"]["routes"] != shared or record["shared_from_raw"]["metrics"] != record["after"]:
        raise ValueError("Shared-from-raw record aliases disagree")
    method = record["identity"]["method"]
    if method not in {DRL_LS_METHOD, CERA_FULL_METHOD} and (record["native_pipeline"]["routes"] != raw or record["native_pipeline"]["metrics"] != record["before"]):
        raise ValueError("A non-hybrid method has an undeclared native stage")
    expected_budget = record["identity"]["method_config"]["shared_repair_budget"]
    if record["shared_from_raw"]["repair"]["proposed"] != expected_budget:
        raise ValueError("Shared repair did not execute its declared complete budget")
    if record["after"]["cost"] > record["before"]["cost"] + 1e-7:
        raise ValueError("Shared repair worsened the saved best complete-instance objective")
    if method == CERA_FULL_METHOD:
        native = record["native_pipeline"]
        if (native["routes"] != shared or native["metrics"] != record["after"]
                or native.get("repair_reused_from_shared") is not True
                or native.get("dual_temperature_repair") != record["shared_from_raw"]["repair"]):
            raise ValueError("CERA native must reuse the same actually executed full dual-temperature repair")
    if method == DRL_LS_METHOD:
        ordinary = record["native_pipeline"]["ordinary_LS"]
        expected_ordinary = record["identity"]["method_config"]["native"]["ordinary_LS"]["budget"]
        if ordinary is None or ordinary["proposed"] != expected_ordinary:
            raise ValueError("DRL+LS native stage did not execute its ordinary local-search budget")
        if sorted(c for r in raw for c in r) != sorted(c for r in record["native_pipeline"]["routes"] for c in r):
            raise ValueError("DRL+LS ordinary local search changed learned initializer coverage")
    if g is not None:
        _assert_metrics(g, raw, record["before"])
        _assert_metrics(g, record["native_pipeline"]["routes"], record["native_pipeline"]["metrics"])
        _assert_metrics(g, shared, record["after"])
    return True


def validate_ablation(value, identity=None, graph=None):
    if value.get('record_complete') is not True:
        raise ValueError('Incomplete ablation record')
    if identity is not None and value['identity']!=identity:
        raise ValueError('Ablation record has a different frozen identity')
    raw=value['raw_before']['routes']; shared=value['shared_from_raw']['routes']
    if sorted(c for r in raw for c in r)!=sorted(c for r in shared for c in r):
        raise ValueError('Ablation repair changed the served customer set')
    if value['shared_from_raw']['repair']['proposed']!=value['identity']['shared_repair_moves']:
        raise ValueError('Ablation shared repair budget was not completed')
    variant=value['identity']['variant']
    expected=value['raw_before'] if variant=='no_repair' else value['shared_from_raw']
    if value['native_pipeline']['routes']!=expected['routes'] or value['native_pipeline']['metrics']!=expected['metrics']:
        raise ValueError('Ablation native pipeline does not implement the named removal')
    if graph is not None:
        for name in ('raw_before','native_pipeline','shared_from_raw'):
            actual=evaluate(graph,value[name]['routes'])
            saved=value[name]['metrics']
            for key,item in actual.items():
                if key=='route_details': continue
                if isinstance(item,(float,int)) and not isinstance(item,bool):
                    if not math.isclose(item,saved[key],rel_tol=1e-9,abs_tol=1e-8):
                        raise ValueError('Ablation metric replay mismatch: '+key)
                elif item!=saved[key]:
                    raise ValueError('Ablation metric replay mismatch: '+key)
        # A measured infeasible route is an experimental outcome, not a reason
        # to drop a case. All violations remain in the common objective.
    return True


def preference_settings():
    result = [dict(name='base', weights=list(BASE_WEIGHTS), component=None, multiplier=1.)]
    for index, component in enumerate(COMPONENTS):
        for multiplier in (.5, 2.):
            weights = list(BASE_WEIGHTS)
            weights[index] *= multiplier
            result.append(dict(name=f'{component}_x{str(multiplier).replace(".", "p")}',
                               weights=weights, component=component, multiplier=multiplier))
    return result


@contextmanager
def temporary_weights(weights):
    """Mutate the SAME imported array, restore in finally; one worker process.

This context is serialized within this process. Formal execution is a separate
process from main training. Rebinding WEIGHTS would leave imported adapters and
the cached objective with stale preferences, so reference identity is asserted.
"""
    vector = np.asarray(weights, dtype=float)
    if vector.shape != (5,) or not np.isfinite(vector).all() or np.any(vector <= 0):
        raise ValueError('Five positive finite objective weights required')
    with _WEIGHT_LOCK:
        if not (routing.WEIGHTS is repair_full.WEIGHTS is baselines_full.WEIGHTS):
            raise ValueError('Objective helpers no longer share the same WEIGHTS array')
        array = routing.WEIGHTS
        previous = array.copy()
        try:
            array[:] = vector
            yield
        finally:
            array[:] = previous
            if not (routing.WEIGHTS is repair_full.WEIGHTS is baselines_full.WEIGHTS is array):
                raise RuntimeError('A worker rebound an objective array during the isolated context')


def validate_extension_record(record, identity=None, g=None):
    if identity is not None and record['identity'] != identity:
        raise ValueError('Existing extension identity/configuration differs')
    if record.get('format_version') != FORMAT_VERSION or record.get('processed') is not True:
        raise ValueError('Incomplete extension record')
    if record.get('status') == 'error':
        if record.get('record_complete') is not False or not record.get('error',{}).get('message'):
            raise ValueError('Failure is not preserved with an explicit error')
        return True
    if record.get('record_complete') is not True or record.get('status') != 'evaluated':
        raise ValueError('Unsupported extension status')
    identity = record['identity']
    preference = identity['preference'] or preference_settings()[0]
    if record['objective_weights'] != preference['weights'] or record['missing_penalty'] != 20.:
        raise ValueError('Objective preferences/unchanged missing penalty disagree')
    coverage = sorted(c for r in record['before_routes'] for c in r)
    if any(coverage != sorted(c for r in record[key] for c in r) for key in ('native_routes','after_routes')):
        raise ValueError('Postprocessing changed raw customer coverage')
    family, method = identity['dataset_family'], identity['method']
    if record['shared_repair']['proposed'] != SHARED_REPAIR[family]:
        raise ValueError('Weighted shared repair omitted declared proposals')
    if method == DRL_LS_METHOD:
        if record['ordinary_repair']['proposed'] != ORDINARY_REPAIR[family]:
            raise ValueError('Ordinary native repair omitted declared proposals')
    elif record['ordinary_repair'] is not None:
        raise ValueError('Unexpected ordinary repair stage')
    if method == CERA_FULL_METHOD:
        if not record['native_shared_repair_reused'] or record['native_routes'] != record['after_routes'] or record['native'] != record['after']:
            raise ValueError('CERA native did not reuse its actual shared repair')
    elif method != DRL_LS_METHOD and (record['native_routes'] != record['before_routes'] or record['native'] != record['before']):
        raise ValueError('Classical raw initializer gained undeclared native search')
    if record['after']['cost'] > record['before']['cost']+1e-7:
        raise ValueError('Best weighted repair cost worsened')
    if g is not None:
        with temporary_weights(preference['weights']):
            for route_key, metric_key in [('before_routes','before'), ('native_routes','native'), ('after_routes','after')]:
                _assert_metrics(g, record[route_key], record[metric_key])
    return True


def validate_fresh(value,row):
    """Validate published measurement fields, without pretending to remeasure."""
    require(value.get("id") == row["id"]
            and value.get("fake_constructor_fixture") is False,"fresh measurement input/constructor metadata differs")
    require(all(value.get(k) is False for k in ("pickle_loaded","graph_pool_used","graph_cache_written")),"fresh measurements used cache")
    require(set(value.get("stages",{})) == {"json_load","instance_consistency_check","fresh_constructor","post_construction_checks"},"fresh original stage schema differs")
    for item in value["stages"].values():
        require(all(type(item.get(k)) in (int,float) and math.isfinite(item[k]) and item[k] >= 0 for k in ("wall_seconds","process_cpu_seconds")),"fresh timing missing/nonfinite")
    geometry = value["geometry"];n = geometry["customers"]+geometry["stations"]+geometry["obstacle_vertices"]
    require(geometry["customers"] == row["customers"] and geometry["stations"] == row["stations"]
            and geometry["all_graph_nodes"] == n and geometry["dense_ordered_pairs"] == n*n
            and geometry["node_feature_count"] == 11 and geometry["edge_feature_count"] == 5,"fresh S+C+H geometry schema differs")
    require(type(value.get("fresh_native_preprocess_seconds")) in (int,float)
            and math.isfinite(value["fresh_native_preprocess_seconds"]) and value["fresh_native_preprocess_seconds"] >= 0,"fresh internal timer invalid")
    rss = value["rss"]
    require(type(rss.get("samples")) is int and rss["samples"] >= 2 and rss.get("sampling_interval_seconds") == .01
            and all(type(rss.get(k)) is int and rss[k] >= 0 for k in ("sampled_peak_rss_bytes","rss_before_bytes","rss_after_bytes")),"fresh observed RSS schema differs")


def metadata_spec(manifest, extension, panel_index):
    require(extension.get("seeds") == list(SEEDS) and tuple(extension.get("methods", ())) ==
            ("CERA_full_reimplementation", "DRL_LS_adaptation", "OR_Tools_corridor_adaptation", "ACO_corridor_adaptation"),
            "original extension methods/seeds changed")
    require(extension.get("sensitivity_expected_records") == 36520 and extension.get("scalability_expected_records") == 240,
            "original full extension constants differ")
    families = manifest["families"]
    require(set(families) == set(FAMILIES), "families differ")
    cases = {family: [row["id"] for row in families[family]["test"]] for family in FAMILIES}
    require(all(len(ids) == len(set(ids)) == FAMILIES[family] for family, ids in cases.items()), "full case denominator changed")
    corrected = [dict(row,dataset_family=family) for family in FAMILIES for row in families[family]["test"]]
    literal = manifest["strict_diagnostics"]
    require(len(literal) == 166 and len({row["id"] for row in corrected+literal}) == 332, "preflight332 unique inputs differ")
    require(all(re.fullmatch(r"[A-Za-z0-9_.-]+", row["id"]) for row in corrected+literal), "unsafe input ID")
    require({row["id"] for row in extension["sensitivity_rows"]} == {row["id"] for row in corrected}, "original sensitivity166 differs")
    selected = {row["case_id"] for row in panel_index["selected"]}
    panel = [row for row in extension["sensitivity_rows"] if row["id"] in selected]
    require(len(selected) == len(panel) == 18 and Counter(row["dataset_family"] for row in panel) ==
            Counter(solomon=6, homberger=6, cvrplib=6), "fixed panel18 differs")
    stress = extension["scalability_rows"]
    require(len(stress) == len({row["id"] for row in stress}) == 12 and Counter(row["customers"] for row in stress) ==
            Counter({800:6, 1000:6}), "stress12 differs")
    prefs = extension["preference_settings"]
    require(len(prefs) == len({p["name"] for p in prefs}) == 11, "all eleven original preferences required")
    paths = dict(
        main={f"records/{family}/{identifier}/seed_{seed}/{method}.json" for family, ids in cases.items()
              for identifier in ids for seed in SEEDS for method in METHODS},
        solomon={f"records/solomon/{identifier}/seed_{seed}/{variant}.json" for identifier in cases["solomon"]
                 for seed in SEEDS for variant in VARIANTS},
        preflight={f"{track}/{row['id']}.json" for track, rows in (("corrected", corrected), ("literal_mask_diagnostic", literal)) for row in rows},
        panel={f"sensitivity/records/{row['id']}/seed_{seed}/{method}/{pref['name']}.json" for row in panel
               for seed in SEEDS for method in extension["methods"] for pref in prefs},
        stress={f"scalability/records/{row['id']}/seed_{seed}/{method}/base.json" for row in stress
                for seed in SEEDS for method in extension["methods"]})
    require([len(paths[key]) for key in ("main", "solomon", "preflight", "panel", "stress")] == [6640,1680,332,3960,240], "input lattice changed")
    main = {f"{family}/{variant}/seed_{seed}" for family in FAMILIES for variant in ("cera_full","am_marl","hcv_attention") for seed in SEEDS}
    sol = {f"solomon/{variant}/seed_{seed}" for variant in VARIANTS for seed in SEEDS}
    require((len(main),len(sol),len(main|sol)) == (45,30,70), "checkpoint lattice changed")
    specification = {(experiment, family, method, pipeline): tuple(cases[family])
                     for experiment, family_list, methods in (("controls", FAMILIES, METHODS), ("ablations", ("solomon",), VARIANTS))
                     for family in family_list for method in methods for pipeline in PIPELINES}
    require(len(specification) == 60, "seed helper external specification must have60 groups")
    extension_groups={("sensitivity",row["dataset_family"],pref["name"],json.dumps(tuple(pref["weights"])),None,method,pipeline,
                       extension["device_by_family"][row["dataset_family"]] if method in ("CERA_full_reimplementation","DRL_LS_adaptation") else "cpu")
                      for row in panel for pref in prefs for method in extension["methods"] for pipeline in PIPELINES}
    extension_groups|={("scalability",row["dataset_family"],prefs[0]["name"],json.dumps(tuple(prefs[0]["weights"])),row["customers"],method,pipeline,
                        extension["device_by_family"][row["dataset_family"]] if method in ("CERA_full_reimplementation","DRL_LS_adaptation") else "cpu")
                       for row in stress for method in extension["methods"] for pipeline in PIPELINES}
    require(len(extension_groups)==280,"exact extension group identity differs")
    extension_cells={("sensitivity",row["id"],method,seed,pref["name"]) for row in panel
                     for method in extension["methods"] for seed in SEEDS for pref in prefs}
    extension_cells|={("scalability",row["id"],method,seed,"base") for row in stress for method in extension["methods"] for seed in SEEDS}
    require(len(extension_cells)==4200,"extension exact cell lattice differs")
    return dict(cases=cases, paths=paths, main_jobs=main, sol_jobs=sol, jobs70=main|sol,
                specification=specification, corrected=corrected, literal=literal, panel_rows=panel, stress_rows=stress,
                extension_groups=extension_groups,extension_cells=extension_cells)


def expected_measured_keys(spec):
    return {(experiment, family, method, pipeline, instance, seed)
            for (experiment, family, method, pipeline), ids in spec["specification"].items() for instance in ids for seed in SEEDS}


def measured_key(row):
    return tuple(row[name] for name in ("experiment","family","method","pipeline","instance","seed"))


def verify_measured(rows, spec):
    keys = [measured_key(row) for row in rows]
    require(len(keys) == len(set(keys)) == 16640 and set(keys) == expected_measured_keys(spec), "measured exact16640 lattice incomplete or duplicated")
    for row in rows:
        require(type(row["seed"]) is int and all(type(row.get(name)) in (int,float) and math.isfinite(row[name]) for name in METRICS),
                "required numeric metric missing/nonfinite; soft violations cannot be filtered")
    return rows
