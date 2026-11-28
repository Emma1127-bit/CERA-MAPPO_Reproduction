"""Reproduce Figures 6 through 9 from the signed experimental plot data."""

from __future__ import annotations

from figure_inputs import PLOT_DATA, read_json, run_figures
from figure_rendering import (
    COMPONENTS, METHODS, PIPELINES, ablation_figure, draw_validation,
    renderer_context, require, sensitivity_figure, stage_breakdown, stress_figures,
)


def render(root, output, cache, font_file=None):
    data = read_json(root / PLOT_DATA)
    rows = {"fig6": 4500, "fig7": 16, "fig7_stages": 64, "fig8": 10, "fig9": 1320}
    require(all(len(data[key]) == count for key, count in rows.items()),
            "Figure data counts differ from the declared study")
    context = renderer_context(cache, font_file)
    figures = [draw_validation(data["fig6"], output, context)]
    figures.extend(stress_figures(data["fig7"], output, context))
    figures.append(stage_breakdown(data["fig7_stages"], output, context))
    figures.append(ablation_figure(data["fig8"], output, context))
    preferences = data["fig9"]
    limits = {
        component: max(abs(row["delta_from_base"]) for row in preferences if row["component"] == component)
        for component, _, _ in COMPONENTS
    }
    figures.append(sensitivity_figure(preferences, METHODS[0], "shared", "Fig9_CERA_shared_components",
                                      output, context, limits))
    for index, method in enumerate(METHODS, 1):
        for pipeline in PIPELINES:
            name = f"Fig9_supplement_method{index}_{pipeline}"
            figures.append(sensitivity_figure(preferences, method, pipeline, name, output, context, limits))
    return figures


if __name__ == "__main__":
    run_figures(__doc__, render)
