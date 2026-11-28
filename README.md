# CERA-MAPPO routing study

This release contains the data, source code, trained checkpoints and evaluation records for *Corridor-constrained multi-agent deep reinforcement learning for multi-station cooperative routing of low-altitude logistics UAVs*.

## Study scope

The release covers 45 main training runs and 25 Solomon component-removal runs with 500 epochs per run. It includes all 166 baseline test instances, six 800-customer and six 1,000-customer instances, and an 18-instance sensitivity panel evaluated under eleven preference settings.

| Evidence | Records |
| --- | ---: |
| Baseline route comparisons | 6,640 |
| Solomon component evaluations | 1,680 |
| Sensitivity evaluations | 3,960 |
| Scalability evaluations | 240 |
| Feasibility preflight | 332 |
| Fresh graph-preprocessing measurements | 166 |
| **Total** | **13,018** |

The native and shared processing views are recorded together in each route evaluation. Component comparisons use Solomon operating instances.

## Files

- `protocols/` defines the released study scope and the selected preference panel.
- `reproduction/cera_repro/` contains the instance construction, graph, route checker, baseline, model, repair and training implementations.
- `reproduction/runs/full_20261003/` contains study protocols, operating instances, checkpoint and training histories, saved routes and measurement records.
- `result_bundle/` contains the statistical tables, table projections, plot data and rendered figures. The final route figure is `result_bundle/figures/rendered/Fig10_fixed_C109_routes.tiff`.
- `integrity/` contains the file inventory and release signature.

## Verify the release

Extract the archive into an empty directory. Run the commands from that directory using Python 3.12 with the dependencies listed in `requirements.txt`. Store generated review files outside the extracted release.

```sh
python -B verify_release.py
```

To check the verification key against the copy provided on the repository record, pass its path with `--release-key`. Verification checks the file inventory and exact member bytes. Successful verification reports the number of verified members.

## Reproduce the reported statistics

```sh
python -B replay/reproduce.py --output ../reproduced-results
```

The replay validates the 70 archived runs and the complete test and diagnostic record sets. It checks the saved routes and reconstructs the eight core statistical tables. The command compares each regenerated table with its reference in `result_bundle/core/`. Recorded timing and memory measurements retain the original observations.

The software versions used for the replay are given in `requirements.txt`. The original checkpoint wheel is PyTorch 2.5.1 with the CUDA 11.8 build. Checkpoints are read on the CPU during replay.

## Regenerate the tables and figures

```sh
python -B tables/render_tables.py --output ../reproduced-tables
python -B figures/redraw_method_figures.py --output ../reproduced-method-figures
python -B figures/redraw_statistical_figures.py --output ../reproduced-statistical-figures
python -B figures/redraw_figure10.py --output ../reproduced-route-figure
```

The figure scripts use Times New Roman. They can use a system installation or a font supplied with `--font-file`.

## Source benchmarks

The operating instances derive from the Solomon and Homberger–Gehring vehicle-routing benchmarks available from [SINTEF](https://www.sintef.no/projectweb/top/vrptw/) and from the [CVRPLIB](https://vrp.galgos.inf.puc-rio.br/index.php/en/). The operating-instance manifest records the benchmark family and base identifier. The source benchmarks retain their respective terms. See `THIRD_PARTY_NOTICES.txt` for attribution.
