"""Reproduce the five methods figures from the signed release."""

from __future__ import annotations

import math
from pathlib import Path

from figure_inputs import read_json, run_figures
from figure_rendering import check_figure_text, renderer_context, require


GEOMETRY = Path("publication_resources/method_figures/geometry_C101.json")
GEOMETRY_FIELDS = {
    "schema", "case", "node_counts", "geometry", "connection",
    "illustration_scope", "coordinate_units", "quality_results_or_decoded_routes",
}


def method_context(cache, output, font_file=None):
    context = renderer_context(cache, font_file)
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

    plt = context["plt"]
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })
    family = context["font_manager"].FontProperties(family=["Times New Roman"])
    font = font_file or context["font_manager"].findfont(family, fallback_to_default=False)
    context.update(
        FancyArrowPatch=FancyArrowPatch, FancyBboxPatch=FancyBboxPatch,
        Polygon=Polygon, Rectangle=Rectangle, Line2D=Line2D,
        output=output, figures=[], diagram_font=font,
    )
    return context


def save(context, fig, name):
    name = FIGURE_NAMES[name]
    fig.set_dpi(300)
    for item in fig.findobj(match=context["Text"]):
        properties = item.get_fontproperties().copy()
        properties.set_file(context["diagram_font"])
        item.set_fontproperties(properties)
    check_figure_text(fig, context)
    require(all("$" not in item.get_text() for item in fig.findobj(match=context["Text"])
                if item.get_visible()), "Mathtext is unsupported in method diagrams")
    output = context["output"]
    tiff_path = output / (name + ".tif")
    image = context["Image"].fromarray(context["np"].asarray(fig.canvas.buffer_rgba())).convert("RGB")
    image.save(tiff_path, format="TIFF", compression="tiff_lzw", dpi=(300, 300))
    image.save(output / (name + ".png"), dpi=(300, 300))
    fig.savefig(output / (name + ".pdf"), metadata={
        "Title": name + " method schematic", "Creator": None, "Producer": None,
        "CreationDate": None, "ModDate": None,
    })
    context["plt"].close(fig)
    with context["Image"].open(tiff_path) as image:
        require(image.mode == "RGB" and image.n_frames == 1 and image.tag_v2[259] == 5
                and tuple(image.info["dpi"]) == (300.0, 300.0)
                and 6.68 <= image.width / 300 * 2.54 <= 19.05
                and image.height / 300 * 2.54 <= 22.23
                and tiff_path.stat().st_size <= 10_000_000,
                "Method TIFF dimensions or format differ")
    context["figures"].append(name)


FIGURE_NAMES = {'figure1_overview': 'Fig1', 'figure3_policy_architecture': 'Fig3', 'figure7_masked_decoder_schedule': 'Fig4', 'figure8_dual_repair_moves': 'Fig5', 'Fig2': 'Fig2'}
BLUE = '#204b70'
LIGHT = '#f1f5f8'
ORANGE = '#985b19'

def validate_geometry(value):
    require(value.get('schema') == 'PUBLIC_METHOD_FIG2_C101_GEOMETRY_V1' and value.get('case') == 'solomon_c101_full_934000_corrected' and (value.get('quality_results_or_decoded_routes') is False), 'method-only fixed C101 payload required')
    g, c = (value['geometry'], value['connection'])
    require(value['coordinate_units'] == 'km' and value['node_counts'] == dict(S=5, C=100, H=68, N=173) and (g['domain_km'] == 10), 'fixed scientific dimensions/domain changed')
    xy = g['stations'] + g['customers'] + g['vertices']
    require(len(g['stations']) == 5 and len(g['customers']) == 100 and (len(g['vertices']) == 68) and (g['vertices'] == [p for polygon in g['polygons'] for p in polygon]), 'S+C+H geometry differs')
    require(all((len(p) == 2 and all((type(x) in (int, float) and math.isfinite(x) for x in p)) for p in xy)), 'invalid geometry coordinates')
    axis = g['risk_grid_axis']
    grid = g['risk_grid']
    require(len(axis) == len(grid) == 121 and axis[0] == 0 and (axis[-1] == 10) and all((a < b for a, b in zip(axis, axis[1:]))) and all((len(row) == 121 and all((type(x) in (int, float) and math.isfinite(x) and (0 <= x <= 1) for x in row)) for row in grid)), 'original finite risk-grid schema differs')
    ids = c['path_nodes']
    require(ids[0] == c['source'] and ids[-1] == c['target'] and all((type(i) is int and 0 <= i < 173 for i in ids)) and (c['path_xy'] == [xy[i] for i in ids]) and (c['source'] < 5) and (5 <= c['target'] < 105), 'cached detour node-index coordinates differ')
    require(c['blocked_polygon_indices'] and all((type(i) is int and 0 <= i < len(g['polygons']) for i in c['blocked_polygon_indices'])) and (c['segment_interior_clear'] == [True] * (len(ids) - 1)), 'blocked direct/cached legal detour evidence differs')
    length = math.fsum((math.dist(a, b) for a, b in zip(c['path_xy'], c['path_xy'][1:])))
    straight = math.dist(c['path_xy'][0], c['path_xy'][-1])
    require(math.isclose(length, c['cached_length_km'], rel_tol=1e-12) and math.isclose(straight, c['straight_length_km'], rel_tol=1e-12) and (length > straight) and (c['detour_flag'] == 1), 'cached length/blocked segment distinction differs')
    require(len(c['cached_edge_vector']) == 5 and c['cached_edge_vector'][-1] == 1 and (c['reference_speed_mps'] == 12) and (c['reference_payload_kg'] == 2.5), 'reference edge feature semantics changed')
    return value

def canvas(ctx, width, height):
    fig, ax = ctx['plt'].subplots(figsize=(width, height))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    return (fig, ax)

def box(ctx, ax, xy, width, height, title, body='', size=10):
    for old, new in {'$V=S\\cup C\\cup H$': 'Nodes: S, C and H', '$N\\times11$,  $N=|S|+|C|+|H|$': 'N × 11; N = |S| + |C| + |H|', '$N\\times N\\times5$': 'N × N × 5', '$d=128$': 'd = 128', '$T_c^0=1$, $T_r^0=0.1$': 'Initial T_c = 1; T_r = 0.1'}.items():
        body = body.replace(old, new)
    require('$' not in body, 'undeclared mathtext in diagram')
    x, y = xy
    ax.add_patch(ctx['FancyBboxPatch']((x, y), width, height, boxstyle='round,pad=0.008,rounding_size=0.012', facecolor=LIGHT, edgecolor=BLUE, linewidth=1.1))
    ax.text(x + width / 2, y + height * 0.79, title, ha='center', va='center', fontsize=size + 0.5, fontweight='bold', color=BLUE)
    if body:
        ax.text(x + width / 2, y + height * 0.39, body, ha='center', va='center', fontsize=size, linespacing=1.22)

def arrow(ctx, ax, start, end, label=None, dashed=False, rad=0):
    ax.add_patch(ctx['FancyArrowPatch'](start, end, arrowstyle='-|>', mutation_scale=11, linewidth=1.1, color='#333333', linestyle='--' if dashed else '-', connectionstyle=f'arc3,rad={rad}'))
    if label:
        x = (start[0] + end[0]) / 2
        y = (start[1] + end[1]) / 2
        ax.text(x, y + 0.024, label, ha='center', va='bottom', fontsize=9, bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1})

def overview(ctx):
    fig, ax = canvas(ctx, 6.8, 4.4)
    box(ctx, ax, (0.03, 0.64), 0.27, 0.27, 'Operating instance', 'Customers and stations\nUAV fleet and polygons\nPrescribed risk field')
    box(ctx, ax, (0.365, 0.64), 0.27, 0.27, 'Corridor graph', '$V=S\\cup C\\cup H$\nVisibility shortest paths\n11 node / 5 edge inputs')
    box(ctx, ax, (0.7, 0.64), 0.27, 0.27, 'Shared actor', 'Station and UAV context\nCustomer logits + mask\nRound-robin scheduling')
    arrow(ctx, ax, (0.31, 0.775), (0.355, 0.775))
    arrow(ctx, ax, (0.645, 0.775), (0.69, 0.775))
    box(ctx, ax, (0.7, 0.17), 0.27, 0.29, 'Route refinement', 'Four rotating proposals\nFeasibility replay\nBest-so-far routes')
    box(ctx, ax, (0.365, 0.17), 0.27, 0.29, 'Final evaluation', 'Customer coverage\nRoute constraints\nObjective components')
    box(ctx, ax, (0.03, 0.17), 0.27, 0.29, 'PPO training', 'Centralized critic\n128 episodes per epoch\nTwo full-batch passes')
    arrow(ctx, ax, (0.835, 0.63), (0.835, 0.47))
    ax.text(0.855, 0.52, 'decoded\nroutes', ha='left', va='center', fontsize=9)
    arrow(ctx, ax, (0.69, 0.315), (0.645, 0.315))
    arrow(ctx, ax, (0.355, 0.315), (0.31, 0.315), dashed=True)
    arrow(ctx, ax, (0.16, 0.47), (0.16, 0.57), dashed=True)
    arrow(ctx, ax, (0.16, 0.57), (0.83, 0.57), 'parameter update', dashed=True)
    arrow(ctx, ax, (0.83, 0.57), (0.83, 0.63), dashed=True)
    ax.text(0.5, 0.035, 'Solid arrows show planning. Dashed arrows show training.', ha='center', fontsize=9.2)
    save(ctx, fig, 'figure1_overview')

def architecture(ctx):
    fig, ax = canvas(ctx, 6.8, 5.4)
    box(ctx, ax, (0.04, 0.82), 0.4, 0.14, 'Node inputs', '$N\\times11$,  $N=|S|+|C|+|H|$')
    box(ctx, ax, (0.56, 0.82), 0.4, 0.14, 'Edge inputs', '$N\\times N\\times5$ and adjacency mask')
    box(ctx, ax, (0.22, 0.6), 0.56, 0.14, 'Shared edge-aware encoder', '4 layers, 8 heads, $d=128$; dense masked attention')
    arrow(ctx, ax, (0.24, 0.81), (0.4, 0.75))
    arrow(ctx, ax, (0.76, 0.81), (0.6, 0.75))
    box(ctx, ax, (0.035, 0.34), 0.59, 0.18, 'Station-aware actor', 'Current node + station pool + unserved mean\n6 UAV inputs + 6 candidate descriptors', size=9.5)
    box(ctx, ax, (0.69, 0.34), 0.275, 0.18, 'Centralized critic', 'All-node / station means\nUnserved mean\n6 global summaries', size=9.2)
    arrow(ctx, ax, (0.4, 0.59), (0.32, 0.53))
    arrow(ctx, ax, (0.65, 0.59), (0.82, 0.53))
    box(ctx, ax, (0.035, 0.08), 0.59, 0.15, 'Customer action distribution', 'Dynamic keys + edge pointer + hard mask\nSample in training; greedy evaluation', size=9.5)
    box(ctx, ax, (0.69, 0.08), 0.275, 0.15, 'Value estimate', 'GAE and PPO\ntraining signal', size=9.5)
    arrow(ctx, ax, (0.33, 0.33), (0.33, 0.24))
    arrow(ctx, ax, (0.83, 0.33), (0.83, 0.24))
    ax.text(0.5, 0.015, 'The customer action set excludes polygon vertices and station-return actions.', ha='center', fontsize=9)
    save(ctx, fig, 'figure3_policy_architecture')

def schedule(ctx):
    fig, ax = canvas(ctx, 6.8, 4.3)
    box(ctx, ax, (0.36, 0.8), 0.28, 0.16, 'Active UAV', 'Round-robin scheduler\nShared served mask', size=9.4)
    box(ctx, ax, (0.36, 0.58), 0.28, 0.16, 'Feasibility mask', 'Payload and service start\nOutward + return reserve', size=9.4)
    box(ctx, ax, (0.36, 0.36), 0.28, 0.16, 'Any customer?', 'Nonempty mask', size=9.4)
    arrow(ctx, ax, (0.5, 0.79), (0.5, 0.75))
    arrow(ctx, ax, (0.5, 0.57), (0.5, 0.53))
    box(ctx, ax, (0.72, 0.36), 0.25, 0.16, 'Masked pointer', 'Score customer actions\nSample or greedy select', size=9.1)
    arrow(ctx, ax, (0.65, 0.44), (0.71, 0.44), 'yes')
    box(ctx, ax, (0.72, 0.12), 0.25, 0.16, 'Update state', 'Clock, battery and payload\nCustomer coverage', size=9.1)
    arrow(ctx, ax, (0.845, 0.35), (0.845, 0.29))
    box(ctx, ax, (0.03, 0.36), 0.25, 0.16, 'Return and close', 'Empty-mask UAV returns\nOne sortie per UAV', size=9.1)
    arrow(ctx, ax, (0.35, 0.44), (0.29, 0.44), 'no')
    box(ctx, ax, (0.03, 0.12), 0.25, 0.16, 'Next UAV', 'Advance the scheduler\nor terminate', size=9.1)
    arrow(ctx, ax, (0.155, 0.35), (0.155, 0.29))
    arrow(ctx, ax, (0.71, 0.2), (0.29, 0.2))
    ax.plot([0.155, 0.012, 0.012, 0.35], [0.11, 0.11, 0.88, 0.88], color='#333333', linewidth=1.1)
    arrow(ctx, ax, (0.33, 0.88), (0.35, 0.88))
    ax.text(0.5, 0.035, 'Continue until all customers are served or all UAVs are closed.', ha='center', fontsize=9.2)
    save(ctx, fig, 'figure7_masked_decoder_schedule')

def repair(ctx):
    fig, ax = canvas(ctx, 6.8, 4.6)
    ax.text(0.5, 0.955, 'Preserve the served-customer multiset', ha='center', fontsize=12, fontweight='bold', color=BLUE)
    titles = ['Relocate', 'Swap', 'Re-insert', '2-opt']
    bodies = ['Move a customer to a UAV\nat a different station', 'Exchange customers\nbetween different stations', 'Change a customer position\nwithin one route', 'Reverse a subsequence\nwithin one route']
    for i, (title, body) in enumerate(zip(titles, bodies)):
        x = 0.03 + i % 2 * 0.5
        y = 0.68 - i // 2 * 0.24
        box(ctx, ax, (x, y), 0.44, 0.18, title, body, size=9.5)
    ax.text(0.5, 0.64, 'Fixed proposal cycle', ha='center', fontsize=9.5, color=ORANGE)
    box(ctx, ax, (0.03, 0.12), 0.27, 0.19, 'Route replay', 'Check affected routes\nKeep coverage unchanged', size=9.4)
    box(ctx, ax, (0.365, 0.12), 0.27, 0.19, 'Annealing', '$T_c^0=1$, $T_r^0=0.1$\nCommon decay 0.995', size=9.4)
    box(ctx, ax, (0.7, 0.12), 0.27, 0.19, 'Best-so-far', 'Return lowest score\nIndependent final replay', size=9.4)
    arrow(ctx, ax, (0.25, 0.43), (0.16, 0.32))
    arrow(ctx, ax, (0.75, 0.43), (0.16, 0.32), rad=0.08)
    arrow(ctx, ax, (0.31, 0.215), (0.355, 0.215))
    arrow(ctx, ax, (0.645, 0.215), (0.69, 0.215))
    ax.text(0.5, 0.035, 'Station workload is served demand in kg. Every proposal counts toward the budget.', ha='center', fontsize=9.1)
    save(ctx, fig, 'figure8_dual_repair_moves')

def draw_graph(ctx, evidence):
    geom, conn = (evidence['geometry'], evidence['connection'])
    stations, customers, vertices, path = [ctx['np'].array(value) for value in (geom['stations'], geom['customers'], geom['vertices'], conn['path_xy'])]
    figure = ctx['plt'].figure(figsize=(6.8, 6.4), dpi=300)
    overview = figure.add_axes([0.072, 0.477, 0.397, 0.423])
    detail = figure.add_axes([0.574, 0.477, 0.397, 0.423])
    blue, red, brown, orange = ('#145B8F', '#B44335', '#796B58', '#C7771A')
    image = overview.imshow(ctx['np'].array(geom['risk_grid']), origin='lower', extent=(0, 10, 0, 10), cmap='YlOrBr', vmin=0, vmax=1, interpolation='bilinear', zorder=0)
    poly_xy = ctx['np'].vstack([ctx['np'].array(geom['polygons'][index]) for index in conn['blocked_polygon_indices']])
    focus = ctx['np'].vstack([path, poly_xy])
    low, high = (focus.min(axis=0), focus.max(axis=0))
    center = (low + high) / 2
    half = max(high - low) / 2 + 0.47
    limits = ctx['np'].array([center - half, center + half])
    for ax in (overview, detail):
        for polygon in geom['polygons']:
            ax.add_patch(ctx['Polygon'](polygon, facecolor='#DAD5CD', edgecolor='#8C8479', linewidth=0.7, zorder=2))
        ax.scatter(customers[:, 0], customers[:, 1], s=7, color='#2C6F8D', linewidths=0, zorder=3)
        ax.scatter(vertices[:, 0], vertices[:, 1], s=10, marker='s', facecolors='white', edgecolors=brown, linewidths=0.55, zorder=4)
        ax.scatter(stations[:, 0], stations[:, 1], s=37, marker='D', facecolors=orange, edgecolors='white', linewidths=0.55, zorder=5)
        ax.set_aspect('equal')
        ax.set_xlabel('x (km)', labelpad=2)
        ax.set_ylabel('y (km)', labelpad=2)
        ax.tick_params(length=2.5, pad=2)
    overview.set(xlim=(-0.15, 10.15), ylim=(-0.15, 10.15), xticks=[0, 2, 4, 6, 8, 10], yticks=[0, 2, 4, 6, 8, 10])
    overview.plot(path[:, 0], path[:, 1], color=blue, linewidth=1.6, zorder=6)
    overview.add_patch(ctx['Rectangle'](limits[0], *limits[1] - limits[0], facecolor='none', edgecolor='#333333', linewidth=0.8, linestyle=(0, (4, 3)), zorder=7))
    detail.set(xlim=limits[:, 0], ylim=limits[:, 1])
    detail.plot(path[[0, -1], 0], path[[0, -1], 1], color=red, linewidth=1.4, linestyle=(0, (4, 2)), zorder=6)
    detail.plot(path[:, 0], path[:, 1], color=blue, linewidth=2, zorder=7)
    for index, (first, second) in enumerate(zip(path[:-1], path[1:])):
        mid = (first + second) / 2
        vec = (second - first) / ctx['np'].linalg.norm(second - first)
        detail.annotate('', xy=mid + 0.05 * vec, xytext=mid - 0.05 * vec, arrowprops=dict(arrowstyle='-|>', color=blue, lw=1.5, mutation_scale=9), zorder=8)
    labels = ['S' + str(conn['source'] + 1)] + ['H' + str(node - evidence['node_counts']['S'] - evidence['node_counts']['C'] + 1) for node in conn['path_nodes'][1:-1]] + ['C' + str(conn['target'] - evidence['node_counts']['S'] + 1)]
    offsets = [(8, 7)] + [(-26, 6)] * (len(path) - 2) + [(-25, -16)]
    for xy, label, offset in zip(path, labels, offsets):
        detail.annotate(label, xy=xy, xytext=offset, textcoords='offset points', fontsize=9.5, fontweight='bold', color='#242424', bbox=dict(boxstyle='round,pad=.10', facecolor='white', edgecolor='none', alpha=0.9), zorder=10)
    detail.scatter(path[-1, 0], path[-1, 1], s=24, facecolor=blue, edgecolor='white', linewidth=0.6, zorder=9)
    detail.text(0.97, 0.05, f"Straight: {conn['straight_length_km']:.3f} km\nCorridor: {conn['cached_length_km']:.3f} km", transform=detail.transAxes, fontsize=9, ha='right', va='bottom', bbox=dict(facecolor='white', edgecolor='none', pad=2), zorder=11)
    figure.text(0.025, 0.955, 'A', fontsize=12, fontweight='bold')
    figure.text(0.075, 0.955, 'Airspace and all graph nodes', fontsize=10.5, fontweight='bold')
    figure.text(0.525, 0.955, 'B', fontsize=12, fontweight='bold')
    figure.text(0.575, 0.955, 'Blocked segment and cached detour', fontsize=10.5, fontweight='bold')
    figure.text(0.075, 0.923, 'S = 5, C = 100, H = 68; N = 173', fontsize=9)
    figure.text(0.575, 0.923, 'Polygon boundary tangency is allowed', fontsize=9)
    color_ax = figure.add_axes([0.18, 0.405, 0.22, 0.013])
    bar = figure.colorbar(image, cax=color_ax, orientation='horizontal', ticks=[0, 0.5, 1])
    bar.ax.set_xticklabels(['0', '0.5', '1'])
    bar.ax.tick_params(length=2, pad=1.5, labelsize=8)
    figure.text(0.075, 0.407, 'Risk', fontsize=9)
    line_legend = [ctx['Line2D']([0], [0], color=red, lw=1.3, ls='--', label='Blocked direct segment'), ctx['Line2D']([0], [0], color=blue, lw=1.8, label='Cached shortest detour')]
    detail.legend(handles=line_legend, loc='upper left', fontsize=8.4, frameon=True, framealpha=1, facecolor='white', edgecolor='none', handlelength=1.7, borderpad=0.25)
    node_legend = [ctx['Line2D']([0], [0], marker='D', markersize=5, color='none', markerfacecolor=orange, markeredgecolor='white', label='Station S'), ctx['Line2D']([0], [0], marker='o', markersize=3.5, color='none', markerfacecolor='#2C6F8D', label='Customer C'), ctx['Line2D']([0], [0], marker='s', markersize=4, color='none', markerfacecolor='white', markeredgecolor=brown, label='Polygon vertex H'), ctx['Rectangle']((0, 0), 1, 1, facecolor='#DAD5CD', edgecolor='#8C8479', label='No-fly polygon')]
    figure.legend(handles=node_legend, ncol=4, loc='center', bbox_to_anchor=(0.515, 0.352), fontsize=9, frameon=False, handlelength=1.1, handletextpad=0.5, columnspacing=1.3)
    figure.text(0.025, 0.295, 'C', fontsize=12, fontweight='bold')
    figure.text(0.075, 0.295, 'Five cached edge inputs', fontsize=10.5, fontweight='bold')
    ax = figure.add_axes([0.07, 0.187, 0.9, 0.085])
    ax.set(xlim=(0, 5), ylim=(0, 1))
    ax.axis('off')
    for index, text in enumerate(('Corridor\nlength / 10', 'Reference\ntime / 30', 'Reference\nenergy', 'Path-averaged\nsynthetic risk', 'Detour\nindicator')):
        ax.add_patch(ctx['Rectangle']((index, 0), 1, 1, facecolor='#F0F4F7', edgecolor='#9AA8B2', linewidth=0.65))
        ax.text(index + 0.5, 0.5, text, ha='center', va='center', fontsize=9.5, linespacing=1.15)
    figure.text(0.072, 0.153, 'Reference time: 12 m/s. Reference energy: 12 m/s and 2.5 kg payload.', fontsize=9.5)
    figure.text(0.072, 0.119, 'Actual leg energy uses vehicle speed and current nonnegative payload.', fontsize=9.5)
    figure.text(0.072, 0.069, 'All S + C + H nodes enter the encoder and critic. Customer C defines service actions.', fontsize=9.5)
    figure.text(0.072, 0.035, 'Stations provide context and automatic-return endpoints.', fontsize=9.5)
    save(ctx, figure, 'Fig2')

def render(root, output, cache, font_file=None):
    evidence = read_json(root / GEOMETRY)
    require(set(evidence) == GEOMETRY_FIELDS, "Unexpected method geometry fields")
    validate_geometry(evidence)
    context = method_context(cache, output, font_file)
    overview(context)
    architecture(context)
    schedule(context)
    repair(context)
    draw_graph(context, evidence)
    figures = sorted(context["figures"])
    require(figures == ["Fig1", "Fig2", "Fig3", "Fig4", "Fig5"], "Expected five method figures")
    return figures


if __name__ == "__main__":
    run_figures(__doc__, render)
