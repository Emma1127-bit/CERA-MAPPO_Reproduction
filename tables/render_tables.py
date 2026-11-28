"""Regenerate the study's LaTeX tables from the signed research release."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path, expected_count):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headings = reader.fieldnames
        if not headings or len(headings) != len(set(headings)):
            raise ValueError(f"Invalid columns in {path.name}")
        columns = set(headings)
        rows = list(reader)
    if len(rows) != expected_count or any(
        set(row) != columns or any(value is None for value in row.values())
        for row in rows
    ):
        raise ValueError(f"Incomplete rows in {path.name}")
    return rows


def check_validation_history(run, rows, lineage):
    indexed = {}
    for row in rows:
        job = (row["family"], row["variant"], int(row["seed"]))
        epoch = int(row["epoch"])
        epochs = indexed.setdefault(job, {})
        if epoch in epochs:
            raise ValueError("Duplicate validation epoch")
        epochs[epoch] = float(row["validation_cost"])
    if len(indexed) != 45:
        raise ValueError("Expected 45 validation histories")
    for (family, architecture, seed), epochs in sorted(indexed.items()):
        job = f"{family}/{architecture}/seed_{seed}"
        declared_instances = lineage[job]["validation_ids"]
        if not declared_instances or len(declared_instances) != len(set(declared_instances)):
            raise ValueError("Invalid validation instance inventory")
        instances = set(declared_instances)
        if set(epochs) != set(range(1, 501)):
            raise ValueError("Incomplete validation epoch sequence")
        with (run / "training" / job / "epochs.jsonl").open(encoding="utf-8-sig") as stream:
            count = 0
            for count, line in enumerate(stream, 1):
                record = json.loads(line)
                observed_instances = [row["instance"] for row in record["validation_instances"]]
                if (
                    record["epoch"] != count
                    or record["variant"] != architecture
                    or record["seed"] != seed
                    or record["validation_cost"] != epochs.get(count)
                    or len(observed_instances) != len(instances)
                    or set(observed_instances) != instances
                ):
                    raise ValueError("Validation projection differs from its training history")
        if count != 500:
            raise ValueError("Incomplete training history")


def check_fresh_profiles(run, profiles):
    projected = {row["id"]: row for row in profiles}
    folders = list((run / "engineering_resource_stages/fresh166").glob("*/cases"))
    if len(folders) != 1 or len(projected) != len(profiles) or len(profiles) != 166:
        raise ValueError("Expected 166 independently measured graph profiles")
    observed = {path.stem: path for path in folders[0].glob("*.json")}
    if set(observed) != set(projected):
        raise ValueError("Graph projection identities differ from the measured cases")
    for case, path in observed.items():
        if load_json(path) != projected[case]:
            raise ValueError("Graph projection differs from its measured profile")


def render(root, output):
    import observation_tables
    import result_tables

    run = root / "reproduction/runs/full_20261003"
    result = root / "result_bundle"
    core = result / "core"
    repairs = result / "raw_repair"
    validation = csv_rows(result / "resources/validation_costs.csv", 22500)
    lineage = load_json(result / "resources/job_lineage.json")
    fresh = load_json(result / "fresh166_metadata.json")
    check_validation_history(run, validation, lineage)
    check_fresh_profiles(run, fresh)

    extension = csv_rows(core / "extension_summary.csv", 280)
    main = result_tables.build_tables(
        csv_rows(core / "summary.csv", 60),
        csv_rows(core / "paired_comparisons.csv", 52),
        extension,
        csv_rows(repairs / "raw_descriptive_summary.csv", 30),
        csv_rows(core / "seed_descriptive_summary.csv", 60),
    )
    extra = observation_tables.build_tables(
        validation,
        lineage,
        [row for row in extension if row["phase"] == "scalability"],
        csv_rows(repairs / "repair_descriptive_summary.csv", 27),
        csv_rows(repairs / "repair_kind_descriptive_summary.csv", 108),
        fresh_records=fresh,
    )["tables"]
    if set(main) & set(extra):
        raise ValueError("Duplicate table filename")
    tables = {**main, **extra}
    reference = result / "tables"
    if len(tables) != 17 or set(tables) != {path.name for path in reference.glob("*.tex")}:
        raise ValueError("Generated table inventory differs from the release")
    encoded = {name: text.encode("utf-8") for name, text in tables.items()}
    for name, content in encoded.items():
        if (reference / name).read_bytes() != content:
            raise ValueError(f"Regenerated table differs from the release: {name}")

    output.mkdir(parents=True, exist_ok=False)
    for name, content in sorted(encoded.items()):
        with (output / name).open("xb") as stream:
            stream.write(content)
    return len(encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--release-key", type=Path, help="Independently obtained release verification key")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output.is_relative_to(root):
        parser.error("Choose an output directory outside the signed research release.")
    if output.exists():
        parser.error("Choose a new output directory.")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    from verify_release import verify_release

    verify_release(root, args.release_key)
    print(f"Verified {render(root, output)} regenerated LaTeX tables.")


if __name__ == "__main__":
    main()
