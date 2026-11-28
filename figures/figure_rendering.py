"""Render experimental figures from the signed data and route geometry."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path


FAMILIES=('solomon','homberger','cvrplib')


VARIANTS=('cera_full','am_marl','hcv_attention')


METHODS=('CERA_full_reimplementation','DRL_LS_adaptation','OR_Tools_corridor_adaptation','ACO_corridor_adaptation')


PIPELINES=('native','shared')

COMPONENTS=(("distance_km","Distance","km"),("energy_model_units","Energy","model units"),("delay_min","Delay","min"),
            ("risk","Risk","risk units"),("station_cv","Station workload CV","CV"))


PREFS=("base","distance_x0p5","distance_x2p0","energy_x0p5","energy_x2p0","delay_x0p5","delay_x2p0",
       "risk_x0p5","risk_x2p0","station_cv_x0p5","station_cv_x2p0")


RESOURCE_FIELDS=("process_rss_peak_observed_bytes","cuda_allocated_peak_bytes","cuda_reserved_peak_bytes","cuda_driver_device_peak_observed_bytes")

METHOD_LABELS={"CERA_full_reimplementation":"CERA","DRL_LS_adaptation":"DRL+LS",
               "OR_Tools_corridor_adaptation":"OR-Tools","ACO_corridor_adaptation":"ACO"}


COLORS=dict(zip(METHODS,("#0072B2","#D55E00","#009E73","#CC79A7")))


FAMILY_LABELS={"solomon":"Solomon","homberger":"Homberger","cvrplib":"CVRPLIB"}


VARIANT_LABELS=("No edge bias","No feasibility projection","No workload","No curriculum","No repair")


PREF_LABELS=("Base","d/2","2d","e/2","2e","l/2","2l","r/2","2r","b/2","2b")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def renderer_context(cache, font_file=None):
    os.environ["MPLCONFIGDIR"] = str(cache)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from fontTools.ttLib import TTFont
    from matplotlib import font_manager
    from matplotlib.text import Text
    from PIL import Image

    if font_file is None:
        family = font_manager.FontProperties(family=["Times New Roman"])
        font_file = Path(font_manager.findfont(family, fallback_to_default=False))
    else:
        font_file = Path(font_file).resolve(strict=True)
        font_manager.fontManager.addfont(str(font_file))
    name = font_manager.FontProperties(fname=str(font_file)).get_name()
    require(name == "Times New Roman", "A Times New Roman font is required")
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })
    return {"plt": plt, "np": np, "font_manager": font_manager,
            "TTFont": TTFont, "Text": Text, "Image": Image}


def decorate(fig, footer):
    fig.text(0.5, 0.055, footer, ha="center", fontsize=8)


def check_figure_text(fig, context):
    """Confirm that every visible label uses the specified font and fits the figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    extent = fig.bbox
    character_maps = {}
    undrawn = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()):
                if not low - 1e-10 <= tick.get_loc() <= high + 1e-10:
                    undrawn.update((id(tick.label1), id(tick.label2)))
    for text in fig.findobj(match=context["Text"]):
        if id(text) in undrawn or not text.get_visible() or not text.get_text():
            continue
        font = context["font_manager"].findfont(text.get_fontproperties(), fallback_to_default=False)
        if font not in character_maps:
            with context["TTFont"](font) as face:
                character_maps[font] = face.getBestCmap()
        require(text.get_fontfamily() == ["Times New Roman"] and 8 <= text.get_fontsize() <= 12,
                "Figure text uses an unexpected font or size")
        require(all(ord(c) in character_maps[font] for c in text.get_text() if not c.isspace()),
                "The specified font does not contain a figure label character")
        bounds = text.get_window_extent(renderer)
        require(bounds.x0 >= extent.x0 - 1 and bounds.y0 >= extent.y0 - 1
                and bounds.x1 <= extent.x1 + 1 and bounds.y1 <= extent.y1 + 1,
                f"Figure label is outside the canvas: {text.get_text()!r}")


def save_figure(fig, stem, output, context):
    check_figure_text(fig, context)
    image = context["Image"].fromarray(context["np"].asarray(fig.canvas.buffer_rgba())).convert("RGB")
    tiff = output / f"{stem}.tiff"
    image.save(tiff, format="TIFF", compression="tiff_lzw", dpi=(300, 300))
    image.save(output / f"{stem}.png", format="PNG", dpi=(300, 300))
    fig.savefig(output / f"{stem}.pdf", format="pdf", dpi=300, metadata={
        "Title": stem, "Creator": None, "Producer": None, "CreationDate": None, "ModDate": None,
    })
    context["plt"].close(fig)
    with context["Image"].open(tiff) as check:
        dpi_x, dpi_y = check.info["dpi"]
        require(check.mode == "RGB" and check.n_frames == 1 and check.tag_v2[259] == 5
                and abs(dpi_x - 300) < 0.1 and abs(dpi_y - 300) < 0.1
                and 6.68 <= check.width / dpi_x * 2.54 <= 19.051
                and check.height / dpi_y * 2.54 <= 22.23
                and tiff.stat().st_size <= 10 * 1024**2,
                "Figure TIFF metadata differs from the required format")
    return stem


def number(value, nullable=False):
    if value in (None, ''):
        require(nullable, 'missing required numeric field')
        return None
    require(not isinstance(value, bool), 'boolean numeric field')
    result = float(value)
    require(math.isfinite(result), 'nonfinite numeric field')
    return result

def integer(value):
    result = number(value)
    require(result == int(result), 'noninteger count')
    return int(result)

def write_csv(path, rows):
    require(rows, 'empty plot-data table')
    with Path(path).open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())

def stress_figures(rows, output, ctx):
    plt = ctx['plt']
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.3), dpi=300)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.16, top=0.88, wspace=0.3, hspace=0.43)
    for col, pipeline in enumerate(PIPELINES):
        for method in METHODS:
            local = [row for row in rows if row['pipeline'] == pipeline and row['method'] == method]
            local.sort(key=lambda r: r['scale_customers'])
            x = [r['scale_customers'] for r in local]
            axes[0, col].errorbar(x, [r['pipeline_seconds_mean'] for r in local], yerr=[r['pipeline_seconds_sd_between_cases'] for r in local], color=COLORS[method], label=METHOD_LABELS[method], marker='o', markersize=3, linewidth=1, capsize=2)
            prefix = 'pipeline_process_rss_peak_observed_bytes'
            present = [r for r in local if r[prefix + '_mean'] is not None]
            axes[1, col].plot([r['scale_customers'] for r in present], [r[prefix + '_mean'] / 2 ** 20 for r in present], color=COLORS[method], marker='o', markersize=3, linewidth=1)
            axes[1, col].scatter([r['scale_customers'] for r in present], [r[prefix + '_max_observed_across_seed_records'] / 2 ** 20 for r in present], marker='D', s=18, facecolors='none', edgecolors=COLORS[method], linewidths=0.8)
        for row in range(2):
            ax = axes[row, col]
            ax.set_title('(' + chr(97 + row * 2 + col) + ') ' + pipeline.capitalize())
            ax.set_xticks([800, 1000])
            ax.set_xlim(770, 1030)
            ax.set_xlabel('Customers')
            ax.grid(axis='y', color='#dddddd', linewidth=0.4)
            ax.spines[['top', 'right']].set_visible(False)
            ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    axes[0, 0].set_ylabel('Pipeline time (s), mean +/- case SD')
    axes[1, 0].set_ylabel('Observed process RSS peak (MiB)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.98), ncol=4, frameon=False)
    decorate(fig, 'RSS circles: mean observed peak; open diamonds: maximum observed')
    results = [save_figure(fig, 'Fig7_stress_runtime_RSS', output, ctx)]
    fig, axes = plt.subplots(3, 2, figsize=(7.5, 7.0), dpi=300)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.12, top=0.92, wspace=0.3, hspace=0.46)
    for row, metric in enumerate(RESOURCE_FIELDS[1:]):
        for col, pipeline in enumerate(PIPELINES):
            ax = axes[row, col]
            prefix = 'pipeline_' + metric
            measured = False
            for method in METHODS:
                local = sorted([r for r in rows if r['pipeline'] == pipeline and r['method'] == method and (r[prefix + '_mean'] is not None)], key=lambda r: r['scale_customers'])
                if local:
                    measured = True
                ax.plot([r['scale_customers'] for r in local], [r[prefix + '_mean'] / 2 ** 20 for r in local], color=COLORS[method], marker='o', markersize=3, linewidth=1, label=METHOD_LABELS[method])
                ax.scatter([r['scale_customers'] for r in local], [r[prefix + '_max_observed_across_seed_records'] / 2 ** 20 for r in local], marker='D', s=18, facecolors='none', edgecolors=COLORS[method], linewidths=0.8)
            if not measured:
                ax.text(0.5, 0.5, 'Not measured', transform=ax.transAxes, ha='center', fontsize=9)
            ax.set_title(pipeline.capitalize())
            ax.set_xticks([800, 1000])
            ax.set_xlim(770, 1030)
            ax.set_xlabel('Customers')
            if col == 0:
                ax.set_ylabel(('CUDA allocated', 'CUDA reserved', 'CUDA driver device')[row] + ' (MiB)')
            ax.grid(axis='y', color='#dddddd', linewidth=0.4)
            ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False)
    decorate(fig, 'Missing CUDA values are not zero; device-driver readings may include other processes')
    results.append(save_figure(fig, 'Fig7_CUDA_observations_supplement', output, ctx))
    return results

def stage_breakdown(rows, output, ctx):
    """Descriptive means of actual stage invocations, with reused views explicit."""
    plt = ctx['plt']
    summary = {(integer(r['customers']), r['method'], r['stage']): r for r in rows}
    stages = ('decode', 'raw_checker', 'ordinary_repair', 'native_checker', 'shared_repair', 'shared_checker')
    colors = ('#56B4E9', '#999999', '#E69F00', '#CC79A7', '#009E73', '#0072B2')
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.6), dpi=300)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.18, top=0.84, wspace=0.26, hspace=0.44)
    plotdata = []
    for ri, size in enumerate((800, 1000)):
        for ci, pipeline in enumerate(PIPELINES):
            ax = axes[ri, ci]
            bottom = [0.0] * 4
            for stage, color in zip(stages, colors):
                values = []
                for mi, method in enumerate(METHODS):
                    relevant = stage in (('decode', 'raw_checker', 'shared_repair', 'shared_checker') if pipeline == 'shared' or mi == 0 else ('decode', 'raw_checker', 'ordinary_repair', 'native_checker') if mi == 1 else ('decode', 'raw_checker'))
                    row = summary[size, method, stage]
                    value = number(row['mean_seconds'], True)
                    require(relevant and value is not None and (integer(row['defined_seed_records']) == 30) or not relevant, 'applicable stage not measured')
                    plotdata.append(dict(customers=size, pipeline=pipeline, method=method, stage=stage, in_procedure=relevant, mean_seconds=value if relevant else None, SD_of_sum_constructed=False, same_record_native_shared_refinement_reused=mi == 0 and stage in ('shared_repair', 'shared_checker'), DRL_distinct_shared_invocations_retained=True))
                    values.append(value if relevant else 0.0)
                ax.bar(range(4), values, bottom=bottom, width=0.65, color=color, label=stage.replace('_', ' '))
                bottom = [a + b for a, b in zip(bottom, values)]
            ax.set_title(str(size) + ' customers / ' + pipeline)
            ax.set_xticks(range(4))
            ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS], rotation=15)
            ax.set_ylabel('Measured pipeline stage mean (s)')
            ax.grid(axis='y', color='#dddddd', linewidth=0.4)
            ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False)
    decorate(fig, 'No stage SDs added; native/shared overlap is not cumulative work')
    write_csv(output / 'Fig7_all192_pipeline_stage_membership_plotdata.csv', plotdata)
    return save_figure(fig, 'Fig7_actual_pipeline_stages_supplement', output, ctx)

def ablation_figure(rows, output, ctx):
    plt = ctx['plt']
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.7), dpi=300)
    fig.subplots_adjust(left=0.245, right=0.98, bottom=0.26, top=0.85, wspace=0.28)
    for ax, pipeline in zip(axes, PIPELINES):
        local = [row for row in rows if row['pipeline'] == pipeline]
        for index, row in enumerate(local):
            mean = row['mean_comparator_minus_full']
            ax.errorbar(mean, index, xerr=[[mean - row['t95_ci_low']], [row['t95_ci_high'] - mean]], fmt='o', color='#0072B2', capsize=3, markersize=4)
            ax.annotate('p=' + format(row['wilcoxon_p_holm'], '.3g'), (row['t95_ci_high'], index), xytext=(5, 0), textcoords='offset points', va='center', fontsize=8)
        lo = min([0, *[r['t95_ci_low'] for r in local]])
        hi = max([0, *[r['t95_ci_high'] for r in local]])
        pad = max((hi - lo) * 0.32, 1e-06)
        ax.set_xlim(lo - pad * 0.35, hi + pad)
        ax.axvline(0, color='#555555', linestyle='--', linewidth=0.6)
        ax.set_yticks(range(5))
        ax.set_yticklabels(VARIANT_LABELS if pipeline == 'native' else [''] * 5)
        ax.invert_yaxis()
        ax.set_title(pipeline.capitalize())
        ax.set_xlabel('Removal minus full mean cost')
        ax.grid(axis='x', color='#dddddd', linewidth=0.4)
        ax.spines[['top', 'right']].set_visible(False)
    decorate(fig, 'Original pointwise paired-mean t95 intervals; p values are already Holm-adjusted')
    return save_figure(fig, 'Fig8_Solomon_paired_component_effects', output, ctx)

def sensitivity_figure(rows, method, pipeline, stem, output, ctx, limits):
    plt = ctx['plt']
    np = ctx['np']
    fig, axes = plt.subplots(5, 3, figsize=(7.5, 7.5), dpi=300)
    fig.subplots_adjust(left=0.16, right=0.87, bottom=0.15, top=0.9, wspace=0.16, hspace=0.25)
    for row, (component, label, unit) in enumerate(COMPONENTS):
        for col, family in enumerate(FAMILIES):
            ax = axes[row, col]
            local = {r['preference']: r for r in rows if r['method'] == method and r['pipeline'] == pipeline and (r['family'] == family) and (r['component'] == component)}
            require(set(local) == set(PREFS), 'heatmap incomplete preference vector')
            values = np.asarray([[local[p]['delta_from_base'] for p in PREFS]])
            magnitude = limits[component] or 1.0
            image = ax.imshow(values, cmap='RdBu_r', vmin=-magnitude, vmax=magnitude, aspect='auto', interpolation='nearest')
            ax.set_yticks([])
            ax.set_xticks(range(11))
            ax.set_xticklabels(PREF_LABELS if row == 4 else [''] * 11, rotation=90, fontsize=8)
            if row == 0:
                ax.set_title(FAMILY_LABELS[family])
            if col == 0:
                ax.set_ylabel(label + '\n(' + unit + ')', fontsize=8)
            if col == 2:
                position = ax.get_position()
                bar = fig.add_axes([0.89, position.y0, 0.016, position.height])
                colorbar = fig.colorbar(image, cax=bar)
                colorbar.ax.tick_params(labelsize=8)
                if limits[component] == 0:
                    colorbar.set_ticks([0])
    fig.suptitle(METHOD_LABELS[method] + ' / ' + pipeline + ': component differences from base', fontsize=10, y=0.97)
    decorate(fig, 'Fixed raw routes; original component units; no inferred delta confidence interval')
    return save_figure(fig, stem, output, ctx)

def draw_validation(rows, output, ctx):
    plt, np = (ctx['plt'], ctx['np'])
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.15), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.23, top=0.76, wspace=0.35)
    labels = {'cera_full': ('CERA (native repair)', '#0072B2'), 'am_marl': ('AM-MARL adaptation', '#D55E00'), 'hcv_attention': ('HCV attention adaptation', '#009E73')}
    for index, (family, ax) in enumerate(zip(FAMILIES, axes)):
        for variant in VARIANTS:
            local = [r for r in rows if r['family'] == family and r['variant'] == variant]
            epochs = [r['epoch'] for r in local]
            mean = np.asarray([r['mean'] for r in local])
            sd = np.asarray([r['sample_sd'] for r in local])
            label, color = labels[variant]
            ax.plot(epochs, mean, color=color, label=label, linewidth=1.05)
            ax.fill_between(epochs, mean - sd, mean + sd, color=color, alpha=0.16, linewidth=0)
        ax.set_title('(' + chr(97 + index) + ') ' + FAMILY_LABELS[family])
        ax.set_xlabel('Epoch')
        ax.set_xlim(1, 500)
        ax.set_xticks([1, 100, 200, 300, 400, 500])
        ax.grid(axis='y', color='#dddddd', linewidth=0.4)
        ax.spines[['top', 'right']].set_visible(False)
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    axes[0].set_ylabel('Native validation cost')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.96), ncol=3, frameon=False, columnspacing=1.3, handlelength=1.5)
    decorate(fig, 'All 500 epochs; five-seed mean +/-1 sample SD')
    return save_figure(fig, 'Fig6_native_validation', output, ctx)

def draw_routes(geometry, output, ctx):
    plt, np = (ctx['plt'], ctx['np'])
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon, Patch
    colors = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#000000', '#882255', '#44AA99', '#999933')
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.2), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.25, wspace=0.22)
    g = geometry
    b = g['bounds_km']
    pad = 0.025 * max(b[1] - b[0], b[3] - b[2])
    for index, (view, ax) in enumerate(zip(g['view_order'], axes)):
        data = g['views'][view]
        for polygon in g['polygons']:
            ax.add_patch(Polygon(polygon, closed=True, facecolor='#dedede', edgecolor='#777777', linewidth=0.6, zorder=1))
        for slot in data['slots']:
            for leg in slot['legs']:
                points = leg['polyline_xy']
                ax.plot([p[0] for p in points], [p[1] for p in points], color=colors[slot['station'] % len(colors)], linewidth=0.65, alpha=0.75, zorder=2)
        customers = g['customer_xy']
        ax.scatter([p[0] for p in customers], [p[1] for p in customers], s=9, c='#333333', marker='o', edgecolors='white', linewidths=0.15, zorder=3)
        for station, p in enumerate(g['station_xy']):
            ax.scatter([p[0]], [p[1]], s=50, c=colors[station % len(colors)], marker='s', edgecolors='black', linewidths=0.5, zorder=5)
            ax.annotate(str(station + 1), p, xytext=(3, 3), textcoords='offset points', fontsize=8, color=colors[station % len(colors)], zorder=6)
        missing = [customers[c] for c in data['unserved_customer_indices']]
        if missing:
            ax.scatter([p[0] for p in missing], [p[1] for p in missing], s=36, c='#b00020', marker='x', linewidths=1, zorder=7)
        ax.set_xlim(b[0] - pad, b[1] + pad)
        ax.set_ylim(b[2] - pad, b[3] + pad)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks(np.linspace(0, g['domain_km'], 6))
        ax.set_yticks(np.linspace(0, g['domain_km'], 6))
        ax.set_xlabel('x (km)')
        ax.set_ylabel('y (km)' if index == 0 else '')
        ax.set_title('(a) Raw initializer' if index == 0 else '(b) Shared repair (native)', pad=9)
        ax.grid(color='#eeeeee', linewidth=0.4, zorder=0)
        ax.text(0.5, -0.23, f"{data['served']}/{g['n']} served; {len(data['unserved_customer_indices'])} unserved; {data['duplicates']} duplicates\n{len(data['route_violations'])} violating routes; {data['empty_slots']} empty slots", ha='center', va='top', transform=ax.transAxes, fontsize=8)
    handles = [Line2D([0], [0], color=colors[s % len(colors)], marker='s', markersize=4, linewidth=0.9, label='Station ' + str(s + 1)) for s in range(g['m'])]
    handles += [Line2D([0], [0], color='#333333', marker='o', linestyle='', markersize=3, label='Customer'), Line2D([0], [0], color='#b00020', marker='x', linestyle='', markersize=4, label='Unserved'), Patch(facecolor='#dedede', edgecolor='#777777', label='No-fly polygon')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.985), ncol=len(handles), frameon=False, columnspacing=1.1, handlelength=1.1)
    return save_figure(fig, 'Fig10_fixed_C109_routes', output, ctx)
