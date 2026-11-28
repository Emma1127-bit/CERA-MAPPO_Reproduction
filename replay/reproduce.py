
"""Reproduce the eight core statistical tables from the signed release."""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
import math
from pathlib import Path, PurePosixPath
import pickle
import sys


def filesystem_path(path):
    """Use extended paths when a release is extracted below a deep directory."""
    text = str(path)
    prefix = "\\\\?\\"
    if sys.platform != "win32" or text.startswith(prefix):
        return path
    return Path(prefix + ("UNC\\" + text[2:] if text.startswith("\\\\") else text))


RELEASE_ROOT = Path(__file__).resolve().parent.parent
ROOT = filesystem_path(RELEASE_ROOT)
RUN = ROOT / "reproduction/runs/full_20261003"
TABLE_NAMES = {
    "measured": "measured_pipeline_rows.csv",
    "case_means": "five_seed_case_means.csv",
    "summary": "summary.csv",
    "paired": "paired_comparisons.csv",
    "case_pairs": "paired_case_rows.csv",
    "seed_means": "protocol_seed_means.csv",
    "seed_summary": "seed_descriptive_summary.csv",
    "extension_summary": "extension_summary.csv",
}


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError(f"Invalid non-finite JSON number: {value}")

    return json.loads(path.read_text(encoding="utf-8-sig"),
                      object_pairs_hook=unique, parse_constant=nonfinite)


def one(pattern, parent):
    paths = list(parent.glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Expected one release component named {pattern}")
    return paths[0]


def canonical_relative(value):
    return PurePosixPath(value.replace("\\", "/").removeprefix("./"))


def instance_path(row, folder):
    relative = canonical_relative(row["path"])
    if relative.is_absolute() or ".." in relative.parts or ":" in str(relative):
        raise ValueError("Operating instance locator must be within its release scope")
    return folder / relative


def operating_metadata(manifest, require):
    all_ids = set()
    metadata = {}
    counts = {"solomon": (224, 56, 56), "homberger": (300, 60, 60), "cvrplib": (200, 50, 50)}
    coverage_bounds = {"solomon": (.05, .14), "homberger": (.08, .18), "cvrplib": (.05, .16)}
    fields = ("id", "family", "base_name", "customers", "stations", "coverage")
    for family, family_counts in counts.items():
        metadata[family] = {}
        earlier_operating = set()
        for split, size in zip(("training", "validation", "test"), family_counts):
            rows = manifest["families"][family][split]
            require(len(rows) == size, f"Declared operating split differs: {family}/{split}")
            records = []
            split_operating = set()
            for row in rows:
                require(row["id"] not in all_ids, "Operating instance occurs in multiple declared splits")
                all_ids.add(row["id"])
                instance = read(instance_path(row, RUN))
                config = instance["config"]
                record = dict(id=instance["id"], family=instance["family"],
                              base_name=instance["base_name"], customers=instance["n"],
                              stations=instance["m"],
                              coverage=float(instance.get("coverage", config.get("coverage", 0.))))
                require(all(record[key] == row[key] for key in fields[:-1])
                        and abs(record["coverage"] - row["coverage"]) <= 1e-8
                        and float(config["unserved_penalty"]) == 20.,
                        "Operating input does not match its declared identity")
                operating = json.dumps({key: value for key, value in instance.items()
                                        if key not in ("id", "seed", "provenance")},
                                       sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
                require(operating not in earlier_operating, "Operating configuration overlaps study splits")
                split_operating.add(operating)
                records.append(record)
            earlier_operating.update(split_operating)
            metadata[family][split] = records
        low, high = coverage_bounds[family]
        values = [row["coverage"] for row in metadata[family]["training"]]
        require(min(values) >= low - 1e-8 and max(values) <= high + 1e-8 and min(values) <= low + 1e-8,
                "Training split does not support its declared curriculum bounds")
    return metadata


def exact_records(folder, paths, prefixes):
    actual = {p.relative_to(folder).as_posix() for prefix in prefixes
              for p in (folder / prefix).rglob("*") if p.is_file()}
    if actual != paths:
        raise ValueError("Scoped record inventory differs")
    if any((folder / path).is_symlink() for path in actual):
        raise ValueError("Scientific record redirects from its release location")


def graph_reader(stress, spec, require):
    normal_rows = spec["corrected"] + spec["literal"]
    paths = ({RUN / "graph_cache" / f"{row['id']}.pkl" for row in normal_rows}
             | {stress / "graph_cache" / f"{row['id']}.pkl" for row in spec["stress_rows"]})
    require(len(paths) == 344 and all(p.is_file() and not p.is_symlink() for p in paths),
            "All 344 cached input graphs are required")
    require({p for folder in (RUN, stress) for p in (folder / "graph_cache").glob("*.pkl")} == paths,
            "Published cached graph file set differs")
    previous = None
    graph = None

    def get(row, track):
        nonlocal previous, graph
        folder = stress if track == "scalability" else RUN
        path = folder / "graph_cache" / f"{row['id']}.pkl"
        require(path in paths, "Graph requested outside the declared study")
        if path != previous:
            graph = None
            with path.open("rb") as stream:
                graph = pickle.load(stream)
            require(graph.inst == read(instance_path(row, folder)),
                    "Cached graph operating instance differs from the signed input")
            if track in ("corrected", "literal_mask_diagnostic"):
                require(graph.cfg.get("track") == track, "Preflight cache track differs")
            previous = path
        return graph

    return get


def main_path(folder, row, seed, method):
    return folder / "records" / row["dataset_family"] / row["id"] / f"seed_{seed}" / f"{method}.json"


def checkpoint_for(main_checkpoints, family, seed, method, controls):
    if method not in controls.NEURAL_SPECS:
        return None
    variant, _ = controls.NEURAL_SPECS[method]
    return main_checkpoints[family, variant, seed]


def main_record(folder, row, seed, method, main_checkpoints, protocol, graph, controls, record=None):
    value = record if record is not None else read(main_path(folder, row, seed, method))
    family = row["dataset_family"]
    device = protocol["neural_device_by_family"][family] if method in controls.NEURAL_SPECS else "cpu"
    checkpoint = checkpoint_for(main_checkpoints, family, seed, method, controls)
    execution = value["identity"]["execution"]
    controls.require(execution["device"] == device and execution["threads"] == 2
                     and execution["deterministic"] is True, "Main control execution configuration differs")
    expected = dict(instance=row["id"], dataset_family=family, seed=seed, method=method,
                    method_config=controls.scientific_method_config(method, row),
                    checkpoint=checkpoint, execution=execution)
    controls.validate_record(value, expected, graph)
    return value


def core_rows(spec, control_folder, solomon_folder, control_protocol, training_protocol,
              graph, main_checkpoints, ablation_checkpoints, controls, analytics):
    counts = Counter()
    for row in spec["corrected"]:
        family, case = row["dataset_family"], row["id"]
        current_graph = graph(row, "corrected")
        for seed in controls.SEEDS:
            local = {}
            for method in controls.METHODS:
                value = main_record(control_folder, row, seed, method, main_checkpoints,
                                    control_protocol, current_graph, controls)
                counts[method] += 1
                local[method] = value
                for pipeline in controls.PIPELINES:
                    part = value["native_pipeline"] if pipeline == "native" else value["shared_from_raw"]
                    seconds = value["native_pipeline_seconds"] if pipeline == "native" else value["matched_pipeline_seconds"]
                    yield analytics.metric_row("controls", family, case, method, seed, pipeline,
                                               part["metrics"], seconds, value["preprocessing_seconds"])
            am, hybrid = local[controls.AM_METHOD], local[controls.DRL_LS_METHOD]
            controls.require(am["identity"]["checkpoint"] == hybrid["identity"]["checkpoint"]
                             and am["before_routes"] == hybrid["before_routes"]
                             and am["after_routes"] == hybrid["after_routes"] and am["after"] == hybrid["after"],
                             "AM-MARL and DRL+LS initial/shared results differ")
            if family == "solomon":
                same = local[controls.CERA_FULL_METHOD]
                for variant in controls.VARIANTS:
                    identity = dict(instance=case, family=family, seed=seed, variant=variant,
                                    checkpoint=ablation_checkpoints[variant, seed],
                                    device=training_protocol["device_by_family"][family],
                                    shared_repair_moves=training_protocol["repair_moves"][family])
                    value = read(main_path(solomon_folder, row, seed, variant))
                    controls.validate_ablation(value, identity, current_graph)
                    if variant == "cera_full":
                        controls.require(value["raw_before"]["routes"] == same["before_routes"]
                                         and value["shared_from_raw"]["routes"] == same["after_routes"]
                                         and value["native_pipeline"]["metrics"] == same["native_pipeline"]["metrics"],
                                         "Solomon full CERA results disagree across experiments")
                    for pipeline in controls.PIPELINES:
                        part = value["native_pipeline"] if pipeline == "native" else value["shared_from_raw"]
                        yield analytics.metric_row("ablations", family, case, variant, seed, pipeline,
                                                   part["metrics"], part["seconds"], current_graph.preprocess_seconds)
    controls.require(counts == Counter(dict.fromkeys(controls.METHODS, 830)), "Exact 6,640-control scope differs")


def extension_records(spec, protocol, panel, stress, control_folder, control_protocol, main_checkpoints,
                      graph, controls):
    observed = set()
    if protocol["preference_settings"] != controls.preference_settings():
        raise ValueError("All eleven fixed objective weight vectors are required")
    for phase, rows, folder in (("sensitivity", spec["panel_rows"], panel),
                                ("scalability", spec["stress_rows"], stress)):
        for row in rows:
            current_graph = graph(row, phase)
            family, case = row["dataset_family"], row["id"]
            for seed in controls.SEEDS:
                for method in protocol["methods"]:
                    checkpoint = checkpoint_for(main_checkpoints, family, seed, method, controls)
                    device = protocol["device_by_family"][family] if checkpoint is not None else "cpu"
                    if phase == "sensitivity":
                        raw_path = main_path(control_folder, row, seed, method)
                        raw = main_record(control_folder, row, seed, method, main_checkpoints,
                                          control_protocol, current_graph, controls)
                        raw_suffix = raw_path.relative_to(RUN).parts
                    for preference in protocol["preference_settings"] if phase == "sensitivity" else (None,):
                        weight_name = "base" if preference is None else preference["name"]
                        key = (phase, case, method, seed, weight_name)
                        controls.require(key in spec["extension_cells"] and key not in observed,
                                         "Foreign or duplicate extension cell")
                        observed.add(key)
                        value = read(folder / phase / "records" / case / f"seed_{seed}" / method / f"{weight_name}.json")
                        raw_source = None
                        if phase == "sensitivity":
                            raw_source = value["identity"]["raw_source"]
                            locator = canonical_relative(raw_source["path"])
                            controls.require(not locator.is_absolute() and ".." not in locator.parts
                                             and locator.parts[-len(raw_suffix):] == raw_suffix
                                             and raw_source["checkpoint"] == checkpoint
                                             and value["before_routes"] == raw["before_routes"],
                                             "Sensitivity reused a different raw initializer")
                            controls.require(set(raw_source) == {"path", "checkpoint"},
                                             "Unexpected raw initializer source fields")
                        identity = dict(phase=phase, instance=case, dataset_family=family, method=method, seed=seed,
                                        checkpoint=checkpoint, preference=preference, raw_source=raw_source, device=device)
                        controls.require(value["status"] == "evaluated", "Extension observation did not complete")
                        controls.validate_extension_record(value, identity, current_graph)
                        yield value, row
    controls.require(len(observed) == 4200 and observed == spec["extension_cells"], "Exact 4,200-extension scope differs")


def preflight_and_fresh(spec, preflight, fresh, graph, controls):
    expected_status = {"certified_feasible", "analytic_infeasible", "unknown_not_proved", "invalid_instance"}
    for track, rows in (("corrected", spec["corrected"]), ("literal_mask_diagnostic", spec["literal"])):
        for row in rows:
            value = read(preflight / track / f"{row['id']}.json")
            controls.require(value["id"] == row["id"] and value["track"] == track
                             and value["schema_version"] == 1 and value["time_limit_seconds"] == 10
                             and value["status"] in expected_status,
                             "Preflight did not produce a declared final status")
            audit = value.get("audit", {})
            current_graph = graph(row, track)
            if audit.get("witness_routes") is not None:
                routes = audit["witness_routes"]
                controls._assert_metrics(current_graph, routes, audit["witness_metrics"])
                actual = controls.evaluate(current_graph, routes)
                controls.require(audit.get("witness_found") is not True or actual["instance_feasible"] is True,
                                 "Preflight witness no longer meets the declared feasibility checker")
            if track == "corrected":
                measurement = read(fresh / "cases" / f"{row['id']}.json")
                controls.validate_fresh(measurement, row)
                controls.require(canonical_relative(measurement["manifest_path"]) == canonical_relative(row["path"]),
                                 "Fresh measurement refers to a different operating input")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New output directory outside the release")
    parser.add_argument("--release-key", type=Path, help="Verification key distributed with the repository record")
    args = parser.parse_args()
    output_location = args.output.resolve()
    output = filesystem_path(output_location)
    if (output.exists() or output_location.is_relative_to(RELEASE_ROOT)
            or RELEASE_ROOT.is_relative_to(output_location) or not output.parent.is_dir()):
        parser.error("Choose a new output directory outside the release with an existing parent.")

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    from verify_release import verify_release
    verify_release(RELEASE_ROOT, args.release_key)

    sys.path.insert(0, str(ROOT / "reproduction"))
    import checkpoint_validation
    import scientific_validation as controls
    import statistical_analysis as analytics
    import torch
    torch.set_num_threads(2)

    require = controls.require
    protocol = read(RUN / "protocol.json")
    manifest = read(RUN / "data_manifest.json")
    extension_protocol = read(RUN / "extensions/extension_protocol.json")
    panel_index = ROOT / "protocols/sensitivity_panel.json"
    spec = controls.metadata_spec(manifest, extension_protocol, read(panel_index))

    phases = RUN / "study_phases"
    control_folder = RUN / "controls_native_shared"
    control_protocol = read(control_folder / "protocol.json")
    marker = read(control_folder / "complete.json")
    require(marker["completed"] is True and marker["verified_records"] == 6640
            and marker["expected_records"] == 6640 and marker["missing_records"] == 0
            and control_protocol["engineering_only"] is False
            and control_protocol["methods"] == list(controls.METHODS)
            and control_protocol["seeds"] == list(controls.SEEDS),
            "Original completed controls marker and protocol disagree")
    solomon_folder = RUN / "phase_evaluations/solomon_ablations_formal25"
    panel = phases / "sensitivity_panel18"
    stress = phases / "full240_scalability_original_v1"
    preflight = one("*/corrected", RUN / "engineering_resource_stages/preflight332").parent
    fresh = one("*/cases", RUN / "engineering_resource_stages/fresh166").parent
    for label, folder, prefixes in (("main", control_folder, ("records",)),
                                    ("solomon", solomon_folder, ("records",)),
                                    ("panel", panel, ("sensitivity/records",)),
                                    ("stress", stress, ("scalability/records",)),
                                    ("preflight", preflight, ("corrected", "literal_mask_diagnostic"))):
        exact_records(folder, spec["paths"][label], prefixes)
    exact_records(fresh, {f"cases/{row['id']}.json" for row in spec["corrected"]}, ("cases",))

    operating = operating_metadata(manifest, require)
    main_checkpoints, ablation_checkpoints = checkpoint_validation.validate_training(
        RUN, protocol, operating, spec, read)
    print("Validated 70 completed training checkpoints.", flush=True)
    graph = graph_reader(stress, spec, require)
    preflight_and_fresh(spec, preflight, fresh, graph, controls)
    measured = list(core_rows(spec, control_folder, solomon_folder, control_protocol, protocol,
                              graph, main_checkpoints, ablation_checkpoints, controls, analytics))
    print("Replayed 8,320 main and component evaluation records.", flush=True)

    def extensions():
        return extension_records(spec, extension_protocol, panel, stress, control_folder,
                                 control_protocol, main_checkpoints, graph, controls)

    # Validate every extension cell before deriving statistics, then consume all cells again.
    for _ in extensions():
        pass
    output_tables = analytics.calculate(measured, extensions(), spec)
    print("Replayed 4,200 sensitivity and scale records.", flush=True)
    verify_release(RELEASE_ROOT, args.release_key)
    output.mkdir()
    for key, name in TABLE_NAMES.items():
        path = output / name
        write_csv(path, output_tables[key])
        require(path.read_bytes() == (ROOT / "result_bundle/core" / name).read_bytes(),
                f"Reproduced table differs from its release reference: {name}")
    print("All eight statistical tables equal the signed reference tables.")


if __name__ == "__main__":
    main()

