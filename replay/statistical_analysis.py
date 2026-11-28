"""Case-paired inference and descriptive summaries for the scoped study."""

from collections import Counter, defaultdict
import hashlib
import json
import math
import statistics

import numpy as np
from scipy import stats

import scientific_validation as controls
from scientific_validation import (SEEDS, METRICS, expected_measured_keys, measured_key, require,
                                   verify_measured)

extensions = controls
METADATA = {"experiment", "family", "method", "pipeline", "instance", "seed"}


def comparison_seed(seed, experiment, family, pipeline, comparator):
    label = f"{seed}:{experiment}:{family}:{pipeline}:{comparator}".encode()
    return int.from_bytes(hashlib.sha256(label).digest()[:8], "big")


class IncompleteExperimentError(RuntimeError):
    """Missing or incomplete actual evidence; no statistics may be published."""


def metric_row(experiment, family, instance, method, seed, pipeline, metric, seconds, preprocessing=0.):
    keys = ("cost", "distance_km", "energy_model_units", "delay_min", "risk", "station_cv",
            "served", "customers", "served_fraction", "missing", "duplicates", "violation_penalty")
    result = {key: float(metric[key]) for key in keys}
    result.update(experiment=experiment, family=family, instance=instance, method=method,
                  seed=int(seed), pipeline=pipeline, instance_feasible_rate=float(metric["instance_feasible"]),
                  route_feasible_fraction=metric["route_feasible_fraction"],
                  pipeline_seconds=float(seconds), preprocessing_seconds=float(preprocessing),
                  total_with_preprocessing_seconds=float(seconds + preprocessing))
    if any(not math.isfinite(result[k]) for k in keys):
        raise ValueError("Non-finite measured metric; failed cases are retained, not omitted")
    return result


def aggregate_seed_records(rows, expected_seeds=controls.SEEDS):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in ("experiment", "family", "pipeline", "method", "instance"))].append(row)
    result = []
    metadata_keys = {"experiment", "family", "pipeline", "method", "instance", "seed"}
    for key, values in sorted(groups.items()):
        if sorted(v["seed"] for v in values) != sorted(expected_seeds):
            raise IncompleteExperimentError("Missing or duplicate seed within an operating-instance pair: " + repr(key))
        combined = dict(zip(("experiment", "family", "pipeline", "method", "instance"), key), seeds_averaged=len(values))
        for metric in values[0]:
            if metric in metadata_keys:
                continue
            present = [v[metric] for v in values if v[metric] is not None]
            combined[metric] = float(np.mean(present)) if present else None
            if len(present) != len(values):
                combined[metric + "_defined_seeds"] = len(present)
        result.append(combined)
    return result


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Holm input must be finite p-values in [0,1]")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    running = 0.
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1., running)
    return adjusted.tolist()


def paired_statistics(cera, comparator, bootstrap=False, statistics_seed=None):
    cera = np.asarray(cera, dtype=float)
    comparator = np.asarray(comparator, dtype=float)
    if cera.ndim != 1 or cera.shape != comparator.shape or np.any(~np.isfinite(cera)) or np.any(~np.isfinite(comparator)):
        raise ValueError("Paired arrays must have matching finite one-dimensional case costs")
    delta = comparator - cera  # Positive means lower CERA cost.
    n = len(delta)
    mean = float(delta.mean()) if n else 0.
    sd = float(delta.std(ddof=1)) if n > 1 else 0.
    nonzero = int(np.count_nonzero(delta))
    if nonzero == 0:
        pvalue = statistic = 0.
        pvalue = 1.
        effect = 0.
        effect_reason = "all_differences_zero"
        ci_low = ci_high = 0.
    else:
        test = stats.wilcoxon(delta, zero_method="wilcox", alternative="two-sided", method="auto", nan_policy="raise")
        pvalue, statistic = float(test.pvalue), float(test.statistic)
        effect = mean / sd if sd > 0 else None
        effect_reason = "defined" if sd > 0 else "undefined_nonzero_difference_with_zero_sample_variance"
        if n < 2:
            ci_low = ci_high = None
        else:
            width = float(stats.t.ppf(.975, n - 1) * sd / math.sqrt(n))
            ci_low, ci_high = mean - width, mean + width
    defined = comparator != 0
    ratios = np.zeros(n)
    ratios[defined] = 100 * delta[defined] / comparator[defined]
    # Equal zero costs have zero reduction; nonzero difference over zero is undefined.
    defined |= delta == 0
    mean_ratio = float(ratios[defined].mean()) if np.any(defined) else None
    baseline_mean = float(comparator.mean()) if n else 0.
    ratio_means = 100 * mean / baseline_mean if baseline_mean != 0 else 0. if nonzero == 0 else None
    result = dict(n_pairs=n, n_nonzero_differences=nonzero, cera_mean_cost=float(cera.mean()) if n else 0.,
                  comparator_mean_cost=baseline_mean, mean_paired_cost_difference=mean,
                  sd_paired_cost_difference=sd, t95_ci_low=ci_low, t95_ci_high=ci_high,
                  effect_d_z=effect, effect_definition=effect_reason,
                  wilcoxon_statistic=statistic, wilcoxon_p=pvalue,
                  mean_case_percent_reduction=mean_ratio,
                  ratio_of_mean_costs_percent_reduction=ratio_means,
                  percent_reduction_defined_pairs=int(defined.sum()), bootstrap_resamples=0,
                  bootstrap95_mean_difference_low=None, bootstrap95_mean_difference_high=None)
    if bootstrap:
        if statistics_seed is None:
            raise ValueError("Selected bootstrap requires a fixed statistics seed")
        if n:
            rng = np.random.default_rng(statistics_seed)
            draws = delta[rng.integers(0, n, size=(10000, n))].mean(axis=1)
            low, high = np.quantile(draws, [.025, .975])
        else:
            low = high = 0.
        result.update(bootstrap_resamples=10000, bootstrap95_mean_difference_low=float(low),
                      bootstrap95_mean_difference_high=float(high))
    return result


def summarize_cases(case_rows, bootstrap=False, statistics_seed=None):
    if bootstrap and statistics_seed is None:
        raise ValueError("Selected bootstrap requires a fixed statistics seed")
    groups = defaultdict(list)
    for row in case_rows:
        groups[tuple(row[k] for k in ("experiment", "family", "pipeline", "method"))].append(row)
    summary = []
    numeric = ("cost", "served_fraction", "missing", "duplicates", "violation_penalty", "distance_km",
               "energy_model_units", "delay_min", "risk", "station_cv", "instance_feasible_rate",
               "pipeline_seconds", "preprocessing_seconds", "total_with_preprocessing_seconds")
    for key, rows in sorted(groups.items()):
        output = dict(zip(("experiment", "family", "pipeline", "method"), key), operating_instances=len(rows), seeds_per_instance=5)
        for metric in numeric:
            values = np.array([r[metric] for r in rows])
            output[metric + "_mean"] = float(values.mean())
            output[metric + "_sd_between_cases"] = float(values.std(ddof=1)) if len(values) > 1 else 0.
        summary.append(output)
    comparisons = []
    case_pairs = []
    for experiment, family, pipeline in sorted({key[:3] for key in groups}):
        full = controls.CERA_FULL_METHOD if experiment == "controls" else "cera_full"
        reference = {r["instance"]: r for r in groups[experiment, family, pipeline, full]}
        comparison_group = []
        for key in sorted(groups):
            if key[:3] != (experiment, family, pipeline) or key[3] == full:
                continue
            other = {r["instance"]: r for r in groups[key]}
            if set(other) != set(reference):
                raise IncompleteExperimentError("Comparators do not have identical operating-instance pairs")
            ids = sorted(reference)
            a = [reference[i]["cost"] for i in ids]
            b = [other[i]["cost"] for i in ids]
            local_seed = None
            if bootstrap:
                local_seed = comparison_seed(statistics_seed, experiment, family, pipeline, key[3])
            stat = paired_statistics(a, b, bootstrap, local_seed)
            stat.update(experiment=experiment, family=family, pipeline=pipeline, cera_method=full,
                        comparator=key[3], pair_unit="five_seed_mean_per_operating_instance")
            comparison_group.append(stat)
            for identifier, first, second in zip(ids, a, b):
                case_pairs.append(dict(experiment=experiment, family=family, pipeline=pipeline,
                    comparator=key[3], instance=identifier, cera_five_seed_mean_cost=first,
                    comparator_five_seed_mean_cost=second, difference=second-first))
        expected = 7 if experiment == "controls" else 5
        if len(comparison_group) != expected:
            raise IncompleteExperimentError(f"Holm group must contain all {expected} declared comparisons")
        for result, adjusted in zip(comparison_group, holm_adjust([r["wilcoxon_p"] for r in comparison_group])):
            result.update(holm_family_size=expected, wilcoxon_p_holm=adjusted, significant_holm_05=adjusted < .05)
            comparisons.append(result)
    return summary, comparisons, case_pairs


def extension_record_rows(record, operating_row):
    """Measured rows only; a reported infeasible outcome remains in the table."""
    extensions.validate_extension_record(record)
    if record["status"] != "evaluated":
        raise IncompleteExperimentError("An extension execution error cannot become a completed statistical row")
    identity = record["identity"]
    phase, method = identity["phase"], identity["method"]
    if (identity["instance"] != operating_row["id"]
            or identity["dataset_family"] != operating_row["dataset_family"]):
        raise ValueError("Extension metric record and declared operating instance differ")
    if phase not in ("sensitivity", "scalability"):
        raise ValueError("Unknown extension reporting phase")
    stages = record["stages"]
    if phase == "sensitivity":
        if not record["no_actor_redecode"] or "decode" in stages or "preprocess" in stages:
            raise ValueError("Sensitivity must retain its fixed raw initializer without actor redecoding")
    elif "decode" not in stages or "preprocess" not in stages:
        raise ValueError("Actual scalability records must contain decode and preprocessing measurements")
    preference = identity["preference"] or extensions.preference_settings()[0]
    weights = tuple(record["objective_weights"])
    required = ["raw_checker", "shared_repair", "shared_checker"]
    native_names = ["raw_checker"]
    if method == controls.CERA_FULL_METHOD:
        native_names += ["shared_repair", "shared_checker"]
    elif method == controls.DRL_LS_METHOD:
        native_names += ["ordinary_repair", "native_checker"]
    if "decode" in stages:
        native_names = ["decode"] + native_names
    shared_names = (["decode"] if "decode" in stages else []) + required
    for name in set(required + native_names):
        if name not in stages:
            raise ValueError("Missing actual extension measurement stage: " + name)

    def seconds(name):
        return float(stages[name]["seconds"]) if name in stages else 0.

    def stage_peak(names, field):
        measured = [float(stages[name][field]) for name in names
                    if stages[name].get(field) is not None]
        return max(measured) if measured else None

    result = []
    for pipeline, metric_key, names in (("native", "native", native_names), ("shared", "after", shared_names)):
        metric = record[metric_key]
        measured_seconds = record[pipeline + "_seconds"]
        if not math.isclose(measured_seconds, sum(seconds(name) for name in names), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Extension pipeline timing differs from its actual measured stages")
        if metric["customers"] != operating_row["customers"]:
            raise ValueError("Extension recorded customer count differs from its input")
        numeric = {key: float(metric[key]) for key in (
            "cost", "distance_km", "energy_model_units", "delay_min", "risk", "station_cv",
            "served", "customers", "served_fraction", "missing", "duplicates", "violation_penalty")}
        components = metric["components_weighted"]
        if len(components) != 5 or not math.isclose(sum(components) + metric["violation_penalty"], metric["cost"],
                                                    rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError("Extension weighted component total differs from its measured objective")
        numeric.update({"weighted_" + name: float(value) for name, value in zip(
            ("distance", "energy", "delay", "risk", "station_cv"), components)})
        numeric.update(instance_feasible_rate=float(metric["instance_feasible"]),
            route_feasible_fraction=metric["route_feasible_fraction"],
            pipeline_seconds=float(measured_seconds), native_pipeline_seconds=float(record["native_seconds"]),
            shared_pipeline_seconds=float(record["shared_seconds"]), preprocessing_seconds=seconds("preprocess"),
            actual_graph_preprocessing_seconds=record.get("actual_graph_preprocessing_seconds"),
            graph_load_seconds=seconds("graph_load"), checkpoint_load_seconds=seconds("checkpoint_load"),
            decode_seconds=seconds("decode"), total_with_preprocessing_seconds=seconds("preprocess") + measured_seconds)
        for field in ("process_rss_peak_observed_bytes", "cuda_allocated_peak_bytes", "cuda_reserved_peak_bytes",
                      "cuda_driver_device_peak_observed_bytes"):
            numeric["pipeline_" + field] = stage_peak(names, field)
            numeric["all_stages_" + field] = stage_peak(list(stages), field)
        if any(value is not None and not math.isfinite(value) for value in numeric.values()):
            raise ValueError("Non-finite extension measurement cannot be silently omitted")
        result.append(dict(phase=phase, family=identity["dataset_family"], preference=preference["name"],
            weights=weights, scale_customers=operating_row["customers"] if phase == "scalability" else None,
            method=method, pipeline=pipeline, instance=identity["instance"], seed=identity["seed"],
            device=identity["device"], numeric=numeric))
    return result


def extension_summary_rows(records_and_operating_rows, expected_seeds=controls.SEEDS):
    """Pure table calculation for actual records, including small engineering fixtures.

    This function makes no declaration of formal experiment completion.
    """
    instances = defaultdict(list)
    for record, row in records_and_operating_rows:
        for measured in extension_record_rows(record, row):
            key = tuple(measured[name] for name in ("phase", "family", "preference", "weights", "scale_customers",
                                                   "method", "pipeline", "device", "instance"))
            instances[key].append(measured)
    groups = defaultdict(list)
    for key, records in instances.items():
        if sorted(r["seed"] for r in records) != sorted(expected_seeds):
            raise IncompleteExperimentError("Missing or duplicate extension seed within an operating instance")
        values = {}
        for name in records[0]["numeric"]:
            present = [r["numeric"][name] for r in records if r["numeric"][name] is not None]
            values[name] = dict(mean=float(np.mean(present)) if present else None,
                defined_seed_records=len(present), max=max(present) if present else None)
        values["cost_within_case_seed_sd"] = dict(
            mean=float(np.std([r["numeric"]["cost"] for r in records], ddof=1)),
            defined_seed_records=len(records), max=None)
        groups[key[:-1]].append(values)
    result = []
    for key, cases in sorted(groups.items(), key=lambda item: repr(item[0])):
        phase, family, preference, weights, size, method, pipeline, device = key
        output = dict(phase=phase, family=family, preference=preference,
            objective_weights=json.dumps(weights), scale_customers=size, method=method, pipeline=pipeline,
            device=device, operating_instances=len(cases), seeds_per_instance=len(expected_seeds),
            evaluated_seed_records=len(cases) * len(expected_seeds), execution_error_records=0)
        for name in cases[0]:
            present = [case[name]["mean"] for case in cases if case[name]["mean"] is not None]
            output[name + "_mean"] = float(np.mean(present)) if present else None
            output[name + "_sd_between_cases"] = float(np.std(present, ddof=1)) if len(present) > 1 else 0. if present else None
            output[name + "_defined_cases"] = len(present)
            output[name + "_defined_seed_records"] = sum(case[name]["defined_seed_records"] for case in cases)
            if "peak" in name:
                peaks = [case[name]["max"] for case in cases if case[name]["max"] is not None]
                output[name + "_max_observed_across_seed_records"] = max(peaks) if peaks else None
        result.append(output)
    return result


def summarize_rows(rows, specification, expected_seeds=SEEDS):
    """Pure description only; this function cannot establish native acceptance."""
    require(expected_seeds == SEEDS, "exact five protocol seeds required")
    require(isinstance(rows, list) and rows, "empty measured matrix")
    grouped = defaultdict(dict)
    nullable_route_fraction = 0
    for row in rows:
        require(isinstance(row, dict) and METADATA.issubset(row), "measured row metadata missing")
        group = tuple(row[name] for name in ("experiment", "family", "method", "pipeline"))
        require(group in specification, "unexpected method/family/pipeline group")
        require(type(row["seed"]) is int and row["seed"] in expected_seeds, "unexpected/noninteger seed")
        require(isinstance(row["instance"], str) and row["instance"] in specification[group], "different or unexpected test case")
        key = (row["seed"], row["instance"])
        require(key not in grouped[group], "duplicate method/seed/case record")
        require(all(name in row for name in METRICS), "a declared metric is missing")
        for name, value in row.items():
            if name in METADATA:
                continue
            if name == "route_feasible_fraction" and value is None:
                # The native checker defines this as null when no route exists.
                # It is not a selected supplement metric, and no case is removed.
                nullable_route_fraction += 1
                continue
            require(type(value) in (int, float) and math.isfinite(value), "nonfinite/nonnumeric measured value: " + name)
        grouped[group][key] = row
    require(set(grouped) == set(specification), "a complete family/method/pipeline group is missing")
    seed_rows, summaries = [], []
    for group in sorted(specification):
        identifiers = sorted(specification[group])
        require(identifiers and len(set(identifiers)) == len(identifiers), "expected case IDs must be unique and nonempty")
        expected = {(seed, identifier) for seed in expected_seeds for identifier in identifiers}
        require(set(grouped[group]) == expected, "missing record or unequal complete case sets across seeds")
        metadata = dict(zip(("experiment", "family", "method", "pipeline"), group))
        metadata.update(test_instances=len(identifiers))
        local = []
        for seed in expected_seeds:
            output = dict(metadata, seed=seed)
            for metric in METRICS:
                value = math.fsum(grouped[group][seed, identifier][metric] for identifier in identifiers) / len(identifiers)
                require(math.isfinite(value), "nonfinite seed-level case mean")
                output[metric + "_case_mean"] = value
            local.append(output)
            seed_rows.append(output)
        summary = dict(metadata, protocol_seeds=len(expected_seeds), seed_sd_ddof=1)
        for metric in METRICS:
            values = [row[metric + "_case_mean"] for row in local]
            summary[metric + "_mean_of_seed_case_means"] = math.fsum(values) / len(values)
            summary[metric + "_sample_sd_between_protocol_seed_means"] = statistics.stdev(values)
            require(math.isfinite(summary[metric + "_sample_sd_between_protocol_seed_means"]), "nonfinite seed SD")
        summaries.append(summary)
    return seed_rows, summaries, {"input_measured_rows": len(rows), "seed_mean_rows": len(seed_rows), "summary_groups": len(summaries),
                                   "undefined_native_route_fraction_rows_retained": nullable_route_fraction,
                                   "cases_dropped": 0, "duplicate_records_deduplicated": 0}


def calculate(measured, extension_records, spec):
    """Original math API wiring; no acceptance declaration or full CLI call."""
    verify_measured(measured, spec)
    cases = aggregate_seed_records(measured, expected_seeds=SEEDS)
    case_keys = {key[:-1] for key in expected_measured_keys(spec)}
    require(len(cases) == 3328 and len({measured_key(dict(row,seed=0))[:-1] for row in cases}) == 3328
            and {measured_key(dict(row,seed=0))[:-1] for row in cases} == case_keys, "original case aggregation lattice differs")
    summary, paired, pairs = summarize_cases(cases, bootstrap=True, statistics_seed=20261003)
    require((len(summary),len(paired),len(pairs)) == (60,52,2884), "scoped summary/paired cardinalities differ")
    expected_groups = {(e,f,p,m) for e,f,m,p in spec["specification"]}
    require({tuple(row[k] for k in ("experiment","family","pipeline","method")) for row in summary} == expected_groups, "summary group identity differs")
    holm = Counter(tuple(row[k] for k in ("experiment","family","pipeline")) for row in paired)
    require(len(holm) == 8 and all(n == (7 if e == "controls" else 5) for (e,_,_),n in holm.items()), "eight original Holm families differ")
    comparisons={(e,f,p,m) for e,f,m,p in spec["specification"] if m != ("CERA_full_reimplementation" if e=="controls" else "cera_full")}
    require({tuple(row[k] for k in ("experiment","family","pipeline","comparator")) for row in paired} == comparisons,
            "exact52 comparator identities differ")
    expected_pairs={(e,f,p,m,instance) for e,f,p,m in comparisons for instance in spec["cases"][f]}
    require({tuple(row[k] for k in ("experiment","family","pipeline","comparator","instance")) for row in pairs} == expected_pairs,
            "exact2884 paired case identities differ")
    seed_rows, seed_summary, diagnostics = summarize_rows(measured,spec["specification"],expected_seeds=SEEDS)
    require((len(seed_rows),len(seed_summary)) == (300,60) and diagnostics.get("cases_dropped") == 0
            and diagnostics.get("duplicate_records_deduplicated") == 0, "seed descriptive cardinality/retention differs")
    require({tuple(row[k] for k in ("experiment","family","method","pipeline","seed")) for row in seed_rows} ==
            {(*group,seed) for group in spec["specification"] for seed in SEEDS}
            and {tuple(row[k] for k in ("experiment","family","method","pipeline")) for row in seed_summary} == set(spec["specification"]),
            "exact seed group identities differ")
    extension = extension_summary_rows(extension_records, expected_seeds=SEEDS)
    require(len(extension) == 280 and len({tuple(row[k] for k in ("phase","family","preference","objective_weights","scale_customers","method","pipeline","device")) for row in extension}) == 280,
            "extension summary cardinality/identity differs")
    require({tuple(row[k] for k in ("phase","family","preference","objective_weights","scale_customers","method","pipeline","device")) for row in extension} == spec["extension_groups"],
            "exact280 extension groups differ")
    return dict(measured=measured,case_means=cases,summary=summary,paired=paired,case_pairs=pairs,
                seed_means=seed_rows,seed_summary=seed_summary,seed_diagnostics=diagnostics,extension_summary=extension)
