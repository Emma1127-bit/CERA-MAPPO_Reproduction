"""Read figure inputs from a verified release and write a separate output directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
RELEASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE))

from verify_release import verify_release


PLOT_DATA = Path("result_bundle/figure_data/portable_figure_data.json")
FIXED_GEOMETRY = Path("result_bundle/figures/rendered/Fig10_full_geometry.json")


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def run_figures(description, render):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", required=True, type=Path, help="New directory for the reproduced figures")
    parser.add_argument("--font-file", type=Path, help="Optional Times New Roman font file")
    parser.add_argument("--release-key", type=Path, help="Verification key from the repository record")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(RELEASE) or RELEASE.is_relative_to(output):
        parser.error("The output directory must be outside the signed release")
    if args.output.exists() or args.output.is_symlink():
        parser.error("The output directory already exists")
    if not output.parent.is_dir():
        parser.error("The parent of the output directory must exist")
    verify_release(RELEASE, args.release_key)
    with TemporaryDirectory(dir=output.parent) as temporary:
        area = Path(temporary)
        staging = area / "figures"
        staging.mkdir()
        names = render(RELEASE, staging, area / "font_cache", args.font_file)
        verify_release(RELEASE, args.release_key)
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError("The output directory was created during rendering")
        staging.rename(output)
    print(json.dumps({"figures": names, "release_verified": True}))
