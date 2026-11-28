"""Reproduce Figure 10 from the signed coordinates and saved routes."""

from __future__ import annotations

from figure_inputs import FIXED_GEOMETRY, PLOT_DATA, read_json, run_figures
from figure_rendering import draw_routes, renderer_context, require


def render(root, output, cache, font_file=None):
    geometry = read_json(root / FIXED_GEOMETRY)
    source = read_json(root / PLOT_DATA)
    require(source["fig10"] == geometry, "The two published route geometries differ")
    require(
        geometry["case"] == "solomon_c109_full_934008_corrected"
        and geometry["m"] == 5
        and geometry["n"] == 100
        and geometry["seed"] == 2026
        and geometry["method"] == "CERA_full_reimplementation"
        and geometry["view_order"] == ["raw", "shared"]
        and geometry["native_equals_shared"] is True
        and geometry["simulation"] is False,
        "Unexpected Figure 10 input selection",
    )
    context = renderer_context(cache, font_file)
    return [draw_routes(geometry, output, context)]


if __name__ == "__main__":
    run_figures(__doc__, render)
