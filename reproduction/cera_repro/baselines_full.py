"""New, independently written classical adapters for the shared UAV contract.

These are not the paper authors' OR-Tools-LS or ACO-VRPD implementations.
Every returned route uses the existing corridor graph, one sortie per vehicle,
``route_metrics`` feasibility replay, and ``evaluate`` complete-instance cost.
Unserved customers remain in that cost and make the instance infeasible.

OR-Tools RoutingModel supplies integer CVRPTW/local-search proposals. Its static
arc objective approximates payload-dependent energy and omits station CV; its
internal model does not constrain dynamic battery use. This limitation is
reported in diagnostics. Exact replay, feasible insertion and final selection
use the full shared objective. No claim of exact optimization is made.

Reference API documentation (the implementation is independent):
https://developers.google.com/optimization/routing/vrptw
https://developers.google.com/optimization/routing/dimensions
https://developers.google.com/optimization/routing/penalties
"""
from __future__ import annotations

import copy
import math
import operator
import time
from typing import Any

import numpy as np

from .routing import RoutingEnv, WEIGHTS, evaluate, heuristic, repair, route_metrics


ORTOOLS_METHOD = "OR_Tools_corridor_adaptation"
ACO_METHOD = "ACO_corridor_adaptation"
INSERTION_METHOD = "feasible_insertion_new"
PROVENANCE = "new_independent_adaptation_not_original_author_code"


class BaselineDependencyError(ImportError):
    """An explicitly requested adapter dependency is unavailable."""


def _deadline(start: float, seconds: float | None) -> float:
    if seconds is None:
        return math.inf
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("time_limit_seconds must be positive and finite, or None")
    return start + seconds


def _route_cost(metrics: dict[str, Any]) -> float:
    return float(np.array([metrics[k] for k in ("distance", "energy", "delay", "risk")]) @ WEIGHTS[:4])


def _station_work(g, routes) -> np.ndarray:
    work = np.zeros(g.m, dtype=float)
    for vehicle, route in zip(g.inst["vehicles"], routes):
        work[vehicle["station"]] += sum(g.inst["demand"][c] for c in route)
    return work


def _cv(work: np.ndarray) -> float:
    # The same normalization as routing.evaluate, including its epsilon.
    return float(work.std() / (work.mean() + 1e-6))


def _validate_routes(g, routes) -> list[list[int]]:
    try:
        result = [[operator.index(c) for c in route] for route in routes]
    except TypeError as exc:
        raise ValueError("Customer indices must be integers; fractional indices are invalid") from exc
    if len(result) != len(g.inst["vehicles"]):
        raise ValueError("Exactly one route slot per UAV required")
    flat = [c for route in result for c in route]
    if any(c < 0 or c >= g.n for c in flat) or len(flat) != len(set(flat)):
        raise ValueError("Initial routes must contain valid, unique customer indices")
    if any(not route_metrics(g, k, route)["feasible"] for k, route in enumerate(result)):
        raise ValueError("Initial routes must pass the shared feasibility checker")
    return result


def _project_routes(g, routes):
    """Retain feasible prefixes/subsequences; never relabel dropped customers."""
    projected = [[] for _ in g.inst["vehicles"]]
    seen = set()
    dropped = []
    for k, route in enumerate(routes):
        for customer in route:
            c = int(customer)
            if c in seen or not 0 <= c < g.n:
                dropped.append(c)
                continue
            proposal = projected[k] + [c]
            if route_metrics(g, k, proposal)["feasible"]:
                projected[k] = proposal
                seen.add(c)
            else:
                dropped.append(c)
    return projected, dropped


def feasible_insertion(g, seed=0, routes=None, time_limit_seconds=None):
    """Insert omitted customers wherever exact complete-instance cost improves.

    Existing feasible routes are preserved except for insertions. All positions
    and vehicle slots are considered. The cache invalidates only the changed
    vehicle; station-balance deltas are recomputed each round. A deadline can
    stop the scan early, and any omitted customer still receives the shared
    penalty. ``seed`` resolves exact ties, without parameter fitting.
    """
    started = time.perf_counter()
    deadline = _deadline(started, time_limit_seconds)
    rng = np.random.default_rng(seed)
    current = _validate_routes(g, routes if routes is not None else [[] for _ in g.inst["vehicles"]])
    before = evaluate(g, current)
    work = _station_work(g, current)
    remaining = set(range(g.n)) - {c for route in current for c in route}
    customer_order = list(map(int, rng.permutation(g.n)))
    vehicle_order = list(map(int, rng.permutation(len(current))))
    details = [route_metrics(g, k, route) for k, route in enumerate(current)]
    # (vehicle, customer) -> best feasible (position, static objective delta).
    cache = {}
    dirty = set(range(len(current)))
    checks = inserted = scans = 0
    exhausted = False
    while remaining:
        scans += 1
        for k in vehicle_order:
            if k not in dirty:
                continue
            route = current[k]
            baseline = _route_cost(details[k])
            available = g.inst["vehicles"][k]["capacity"] - details[k]["demand"]
            for c in customer_order:
                if c not in remaining:
                    continue
                cache[k, c] = None
                if g.inst["demand"][c] > available + 1e-8:
                    continue
                for position in range(len(route) + 1):
                    if time.perf_counter() >= deadline:
                        exhausted = True
                        break
                    candidate = route[:position] + [c] + route[position:]
                    metric = route_metrics(g, k, candidate)
                    checks += 1
                    if metric["feasible"]:
                        delta = _route_cost(metric) - baseline
                        old = cache[k, c]
                        if old is None or delta < old[1] - 1e-12:
                            cache[k, c] = (position, delta)
                if exhausted:
                    break
            if exhausted:
                break
        if exhausted:
            break
        old_cv = _cv(work)
        best = None
        for c in customer_order:
            if c not in remaining:
                continue
            demand = g.inst["demand"][c]
            balance = {}
            for k in vehicle_order:
                entry = cache.get((k, c))
                if entry is None:
                    continue
                station = g.inst["vehicles"][k]["station"]
                if station not in balance:
                    after_work = work.copy()
                    after_work[station] += demand
                    balance[station] = WEIGHTS[4] * (_cv(after_work) - old_cv)
                # Feasible unique insertion removes exactly one missing penalty.
                delta = entry[1] + balance[station] - g.cfg["unserved_penalty"]
                if delta < -1e-10 and (best is None or delta < best[0] - 1e-12):
                    best = (delta, k, c, entry[0])
        if best is None:
            break
        _, k, c, position = best
        current[k].insert(position, c)
        details[k] = route_metrics(g, k, current[k])
        assert details[k]["feasible"]
        remaining.remove(c)
        work[g.inst["vehicles"][k]["station"]] += g.inst["demand"][c]
        dirty = {k}
        inserted += 1
    after = evaluate(g, current)
    if after["cost"] > before["cost"] + 1e-7:
        raise AssertionError("Insertion delta disagrees with the shared complete objective")
    return current, dict(method=INSERTION_METHOD, provenance=PROVENANCE, seed=int(seed),
                        inserted=inserted, candidate_checks=checks, scans=scans,
                        time_limit_seconds=time_limit_seconds, time_limit_reached=exhausted,
                        seconds=time.perf_counter() - started, before=before, after=after)


def _finish(g, routes, diag, started, repair_budget, repair_seed):
    before = evaluate(g, routes)
    construction_seconds = time.perf_counter() - started
    repair_diag = None
    if repair_budget:
        routes, repair_diag = repair(g, routes, budget=repair_budget, seed=repair_seed)
    after = evaluate(g, routes)
    if any(not d["feasible"] for d in after["route_details"]) or after["duplicates"]:
        raise AssertionError("Adapter returned a route that failed independent replay")
    diag.update(provenance=PROVENANCE, contract="shared_graph_one_sortie_per_UAV",
                selection_objective="routing.evaluate_full_complete_instance_cost",
                feasibility_checker="routing.route_metrics_independent_replay",
                missing_customers_penalized=True, before=before, after=after,
                construction_seconds=construction_seconds,
                repair_seconds=repair_diag["seconds"] if repair_diag else 0.0,
                total_seconds=time.perf_counter() - started,
                repair=repair_diag, repair_budget=int(repair_budget), repair_seed=int(repair_seed))
    return routes, diag


def _remaining_seconds(deadline):
    return None if math.isinf(deadline) else max(1e-9, deadline - time.perf_counter())


def _construct_ant(g, pheromone, rng, alpha, beta, exploitation, deadline):
    env = RoutingEnv(g)
    env.turn = int(rng.integers(len(env.vs)))
    timed_out = False
    while (item := env.next()) is not None:
        if time.perf_counter() >= deadline:
            timed_out = True
            break
        k, mask = item
        v = env.vs[k]
        candidates = np.flatnonzero(mask)
        nodes = g.m + candidates
        cur = env.current[k]
        # Current payload and return reserve are vehicle-specific, not fitted.
        leg_energy = np.array([g.energy(cur, j, v["speed_mps"], env.load[k]) for j in nodes])
        returned_payload = np.zeros(len(candidates)) if g.cfg["return_payload"] == "zero_paper_mask" else np.maximum(0, env.load[k] - np.array(g.inst["demand"])[candidates])
        return_energy = np.array([g.energy(j, v["station"], v["speed_mps"], payload) for j, payload in zip(nodes, returned_payload)])
        edge_score = (WEIGHTS[0] * g.distance[cur, nodes] + WEIGHTS[1] * leg_energy +
                      WEIGHTS[3] * g.risk[cur, nodes])
        return_score = (WEIGHTS[0] * g.distance[nodes, v["station"]] + WEIGHTS[1] * return_energy +
                        WEIGHTS[3] * g.risk[nodes, v["station"]])
        # A fixed quarter-weight lookahead is a NEW heuristic design choice.
        attractiveness = 1.0 / np.maximum(edge_score + 0.25 * return_score, 1e-8)
        scores = np.maximum(pheromone[v["station"], cur, nodes], 1e-12) ** alpha * attractiveness ** beta
        # Independently recheck each sampled prefix before updating cached state.
        while len(candidates):
            if rng.random() < exploitation:
                chosen = int(np.argmax(scores))
            else:
                probability = scores / scores.sum()
                chosen = int(rng.choice(len(candidates), p=probability))
            c = int(candidates[chosen])
            if route_metrics(g, k, env.routes[k] + [c])["feasible"]:
                env.step(k, c)
                break
            candidates = np.delete(candidates, chosen)
            scores = np.delete(scores, chosen)
        else:
            env.close(k)
    return env.routes, timed_out


def _deposit(g, pheromone, routes, value):
    for v, route in zip(g.inst["vehicles"], routes):
        if not route:
            continue
        path = [v["station"]] + [g.m + c for c in route] + [v["station"]]
        for a, b in zip(path, path[1:]):
            pheromone[v["station"], a, b] += value


def aco_adaptation(g, seed=0, ants=8, iterations=20, time_limit_seconds=60.0,
                   repair_budget=0, repair_seed=None, alpha=1.0, beta=2.0,
                   evaporation=0.2, exploitation=0.1, insertion=True):
    """Station-indexed ant-colony construction with exact final cost selection.

    Defaults are fixed NEW choices, not recovered paper parameters. Pheromones
    favor transitions in the iteration-best and global-best complete cost, with
    infeasible/missing outcomes fully penalized by the shared checker. Optional
    ``repair_budget`` invokes the exact same repair as learned policies.
    """
    if ants < 1 or iterations < 1 or repair_budget < 0:
        raise ValueError("ants/iterations must be positive and repair_budget nonnegative")
    if alpha < 0 or beta < 0 or not 0 < evaporation < 1 or not 0 <= exploitation <= 1:
        raise ValueError("Invalid ant-colony hyperparameters")
    started = time.perf_counter()
    deadline = _deadline(started, time_limit_seconds)
    rng = np.random.default_rng(seed)
    repair_seed = seed if repair_seed is None else repair_seed
    pheromone = np.ones((g.m, g.m + g.n, g.m + g.n), dtype=np.float64)
    # Include the all-unserved solution because the target uses finite penalties.
    best = [[] for _ in g.inst["vehicles"]]
    best_metric = evaluate(g, best)
    history = []
    count = completed = 0
    budget_reached = False
    selected_source = "all_unserved_full_objective"
    for iteration in range(iterations):
        iteration_best = None
        iteration_metric = None
        for _ in range(ants):
            if time.perf_counter() >= deadline:
                budget_reached = True
                break
            routes, timed_out = _construct_ant(g, pheromone, rng, alpha, beta, exploitation, deadline)
            metric = evaluate(g, routes)
            count += 1
            if iteration_metric is None or metric["cost"] < iteration_metric["cost"]:
                iteration_best, iteration_metric = routes, metric
            if metric["cost"] < best_metric["cost"] - 1e-12:
                best, best_metric = copy.deepcopy(routes), metric
                selected_source = "ant_colony_construction"
            if timed_out:
                budget_reached = True
                break
        if iteration_metric is not None:
            pheromone *= 1.0 - evaporation
            _deposit(g, pheromone, iteration_best, 1.0 / max(iteration_metric["cost"], 1e-8))
            _deposit(g, pheromone, best, 1.0 / max(best_metric["cost"], 1e-8))
            np.clip(pheromone, 1e-6, 10.0, out=pheromone)
            history.append(dict(iteration=iteration, ants_completed=count,
                                iteration_cost=iteration_metric["cost"], best_cost=best_metric["cost"],
                                served=best_metric["served"], missing=best_metric["missing"]))
        if budget_reached:
            break
        completed += 1
    insertion_diag = None
    if insertion and time.perf_counter() < deadline:
        improved, insertion_diag = feasible_insertion(g, seed, best, _remaining_seconds(deadline))
        if insertion_diag["after"]["cost"] < best_metric["cost"] - 1e-12:
            best = improved
            selected_source += "+exact_feasible_insertion"
    diag = dict(method=ACO_METHOD, seed=int(seed), ants=int(ants), iterations=int(iterations),
                completed_iterations=completed, ants_constructed=count, history=history,
                alpha=float(alpha), beta=float(beta), evaporation=float(evaporation),
                exploitation=float(exploitation), return_lookahead_weight=0.25,
                parameters_source="fixed_a_priori_new_choices_no_reported_mean_fitting",
                time_limit_seconds=time_limit_seconds, time_limit_reached=budget_reached,
                selected_source=selected_source, insertion=insertion_diag)
    return _finish(g, best, diag, started, repair_budget, repair_seed)


def ortools_adaptation(g, seed=0, time_limit_seconds=60.0, repair_budget=0,
                       repair_seed=None, insertion=True, integer_scale=10000):
    """OR-Tools guided local search proposals plus shared exact replay/selection.

    Optional visits use the actual unserved penalty. Capacity and time-window
    dimensions are conservatively quantized. Dynamic battery and full station
    CV are checked/scored externally, explicitly recorded as a solver-model
    limitation. A feasible nearest construction is also retained as a candidate;
    diagnostics identify whether OR-Tools or this fallback produced the result.
    ``time_limit_seconds`` covers model build/search/insertion, excluding an
    explicitly requested common repair and unavoidable final replay.
    """
    try:
        import ortools
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    except ImportError as exc:
        raise BaselineDependencyError("OR-Tools adaptation requires ortools in the active environment; no substitute baseline was run") from exc
    if repair_budget < 0 or integer_scale < 1:
        raise ValueError("repair_budget must be nonnegative and integer_scale positive")
    started = time.perf_counter()
    deadline = _deadline(started, time_limit_seconds)
    if math.isinf(deadline):
        raise ValueError("OR-Tools guided local search needs a finite time_limit_seconds")
    repair_seed = seed if repair_seed is None else repair_seed
    vs = g.inst["vehicles"]
    N = g.m + g.n
    starts = [int(v["station"]) for v in vs]
    manager = pywrapcp.RoutingIndexManager(N, len(vs), starts, starts)
    routing = pywrapcp.RoutingModel(manager)
    scale = int(integer_scale)
    # Keep callbacks alive and cache matrices for heterogeneous vehicle classes.
    callbacks = []
    classes = {}
    service = np.zeros(N)
    service[g.m:] = g.inst["service"]
    time_indices = []
    for k, v in enumerate(vs):
        key = (float(v["speed_mps"]), float(v["capacity"]))
        if key not in classes:
            distance = g.distance[:N, :N]
            risk = g.risk[:N, :N]
            energy = g.energy_matrix(v["speed_mps"], v["capacity"])[:N, :N]
            cost_matrix = np.rint((WEIGHTS[0] * distance + WEIGHTS[1] * energy + WEIGHTS[3] * risk) * scale).astype(np.int64)
            transit_matrix = np.ceil((service[:, None] + distance / (v["speed_mps"] * .06)) * scale - 1e-9).astype(np.int64)
            def cost_callback(a, b, matrix=cost_matrix):
                return int(matrix[manager.IndexToNode(a), manager.IndexToNode(b)])
            def time_callback(a, b, matrix=transit_matrix):
                return int(matrix[manager.IndexToNode(a), manager.IndexToNode(b)])
            callbacks.extend((cost_callback, time_callback))
            classes[key] = (routing.RegisterTransitCallback(cost_callback), routing.RegisterTransitCallback(time_callback))
        cost_index, time_index = classes[key]
        routing.SetArcCostEvaluatorOfVehicle(cost_index, k)
        time_indices.append(time_index)
    demands = np.zeros(N, dtype=np.int64)
    demands[g.m:] = np.ceil(np.array(g.inst["demand"]) * scale - 1e-9).astype(np.int64)
    def demand_callback(a):
        return int(demands[manager.IndexToNode(a)])
    callbacks.append(demand_callback)
    demand_index = routing.RegisterUnaryTransitCallback(demand_callback)
    capacities = [int(math.floor(v["capacity"] * scale + 1e-9)) for v in vs]
    routing.AddDimensionWithVehicleCapacity(demand_index, 0, capacities, True, "DeliveredDemand")
    max_return_time = float(g.distance[:N, :g.m].max()) / (min(v["speed_mps"] for v in vs) * .06)
    horizon = max(1, int(math.ceil((max(g.inst["due"]) + max(g.inst["service"]) + max_return_time + 1) * scale)))
    routing.AddDimensionWithVehicleTransits(time_indices, horizon, horizon, True, "Time")
    time_dimension = routing.GetDimensionOrDie("Time")
    incompatible_windows = []
    penalty = int(round(g.cfg["unserved_penalty"] * scale))
    for c in range(g.n):
        index = manager.NodeToIndex(g.m + c)
        routing.AddDisjunction([index], penalty)
        latest = g.inst["due"][c]
        if g.cfg["time_window"] == "completion":
            latest -= g.inst["service"][c]
        lower = max(0, int(math.ceil(g.inst["ready"][c] * scale - 1e-9)))
        upper = min(horizon, int(math.floor(latest * scale + 1e-9)))
        if upper < lower:
            routing.ActiveVar(index).SetValue(0)
            incompatible_windows.append(c)
        else:
            time_dimension.CumulVar(index).SetRange(lower, upper)
    parameters = pywrapcp.DefaultRoutingSearchParameters()
    parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    parameters.log_search = False
    # Reserve part of the explicit budget for exact replay/insertion.
    solver_budget = max(.001, .85 * max(0.0, deadline - time.perf_counter()))
    parameters.time_limit.FromMilliseconds(max(1, int(solver_budget * 1000)))
    routing.solver().ReSeed(int(seed))
    solution = routing.SolveWithParameters(parameters)
    raw = [[] for _ in vs]
    objective = None
    if solution is not None:
        objective = solution.ObjectiveValue() / scale
        for k in range(len(vs)):
            index = solution.Value(routing.NextVar(routing.Start(k)))
            while not routing.IsEnd(index):
                node = manager.IndexToNode(index)
                if g.m <= node < N:
                    raw[k].append(node - g.m)
                index = solution.Value(routing.NextVar(index))
    raw_metric = evaluate(g, raw)
    projected, dropped = _project_routes(g, raw)
    # The fallback is visible, and chosen only under the actual target objective.
    fallback, fallback_dropped = _project_routes(g, heuristic(g, seed))
    candidates = [("all_unserved_full_objective", [[] for _ in vs]),
                  ("OR_Tools_proposal_exact_projection", projected),
                  ("nearest_feasible_fallback", fallback)]
    source, best = min(candidates, key=lambda item: evaluate(g, item[1])["cost"])
    insertion_diag = None
    if insertion and time.perf_counter() < deadline:
        improved, insertion_diag = feasible_insertion(g, seed, best, _remaining_seconds(deadline))
        if insertion_diag["after"]["cost"] < evaluate(g, best)["cost"] - 1e-12:
            best = improved
            source += "+exact_feasible_insertion"
    diag = dict(method=ORTOOLS_METHOD, seed=int(seed), ortools_version=ortools.__version__,
                solver_status=int(routing.status()), solver_solution_found=solution is not None,
                solver_surrogate_objective=objective, solver_requested_seconds=solver_budget,
                solver_objective="integer_distance+0.55_full_capacity_energy+0.45_risk+missing_penalty",
                solver_constraints="single_sortie_capacity_and_service_start_time_windows_integer_quantized",
                solver_limitations=["static_energy_reference_payload_is_full_vehicle_capacity",
                                    "dynamic_battery_checked_only_by_shared_exact_projection",
                                    "station_CV_scored_only_by_shared_exact_selection_and_insertion",
                                    "conservative_integer_quantization_can_exclude_boundary_solutions"],
                integer_scale=scale, incompatible_windows=incompatible_windows,
                time_limit_seconds=time_limit_seconds, time_limit_reached=time.perf_counter() >= deadline,
                selected_source=source, raw_routes=raw, raw_metrics=raw_metric,
                projection_dropped_customers=dropped, fallback_dropped_customers=fallback_dropped,
                insertion=insertion_diag)
    return _finish(g, best, diag, started, repair_budget, repair_seed)


def run_baseline(g, method, seed=0, repair_budget=0, **kwargs):
    """Named adapter dispatch; original-paper baseline identities are rejected."""
    if method == ACO_METHOD:
        return aco_adaptation(g, seed=seed, repair_budget=repair_budget, **kwargs)
    if method == ORTOOLS_METHOD:
        return ortools_adaptation(g, seed=seed, repair_budget=repair_budget, **kwargs)
    if method == INSERTION_METHOD:
        started = time.perf_counter()
        routes, diag = feasible_insertion(g, seed=seed, **kwargs)
        return _finish(g, routes, diag, started, repair_budget, seed)
    raise ValueError(f"Unknown independently implemented baseline: {method!r}")
