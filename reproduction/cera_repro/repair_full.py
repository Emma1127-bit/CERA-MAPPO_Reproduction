"""Exact cached-route implementation of the existing stochastic repair.

Proposal order, RNG consumption, served-set preservation, feasibility replay,
annealing and ordered floating-point aggregation match routing.repair. Only
unchanged route metrics are reused. No move budget or final checker is skipped.
The original pilot implementation remains untouched.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from .routing import WEIGHTS, evaluate, route_metrics


def _aggregate(g, routes, details):
    """routing.evaluate equations with its exact route order and summation order."""
    if len(routes) != len(g.inst["vehicles"]):
        raise ValueError("Exactly one route slot per UAV required")
    flat = [c for route in routes for c in route]
    unique = set(flat)
    workload = np.zeros(g.m)
    for v, d in zip(g.inst["vehicles"], details):
        workload[v["station"]] += d["demand"]
    cv = float(workload.std() / (workload.mean() + 1e-6))
    values = np.array([sum(d[key] for d in details) for key in ["distance", "energy", "delay", "risk"]] + [cv])
    missing = g.n - len(unique)
    duplicates = len(flat) - len(unique)
    violations = missing + duplicates + sum(not d["feasible"] for d in details)
    cost = float(values @ WEIGHTS + g.cfg["unserved_penalty"] * violations)
    active = [d for d, r in zip(details, routes) if r]
    return dict(cost=cost, distance_km=float(values[0]), energy_model_units=float(values[1]),
                delay_min=float(values[2]), risk=float(values[3]), station_cv=cv,
                served=len(unique), customers=g.n, served_fraction=len(unique) / g.n,
                missing=missing, duplicates=duplicates, instance_feasible=violations == 0,
                route_feasible_fraction=sum(d["feasible"] for d in active) / len(active) if active else None,
                active_routes=len(active), components_weighted=(values * WEIGHTS).tolist(),
                violation_penalty=g.cfg["unserved_penalty"] * violations,
                total_demand_kg=sum(g.inst["demand"]),
                fleet_capacity_kg=sum(v["capacity"] for v in g.inst["vehicles"]), route_details=details)


def repair_exact_cached(g, routes, budget=400, seed=0, tc=1.0, tr=.1, alpha=.995,
                        *, final_trace=False):
    """Drop-in routing.repair API, with optional fully traced final replay.

    Each changed route is independently replayed for every proposal. Feasible
    proposals aggregate cached unchanged details in the SAME ordered sums as
    evaluate, avoiding incremental floating-point drift. Final best routes are
    unconditionally checked by real evaluate; ``final_trace=True`` adds its
    corridor-path events without changing search, RNG or accepted solutions.
    """
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    current = copy.deepcopy(routes)
    best = copy.deepcopy(current)
    cur = evaluate(g, current)
    current_details = cur["route_details"]
    best_metric = cur
    attempts = accepted = feasible = changed_replays = 0
    counts = {}
    moves = []
    expected = sorted(c for route in current for c in route)
    for u in range(budget):
        attempts += 1
        kind = ["relocate", "swap", "reinsert", "two_opt"][u % 4]
        counts[kind] = counts.get(kind, 0) + 1
        proposal = copy.deepcopy(current)
        nonempty = [k for k, r in enumerate(proposal) if r]
        if not nonempty:
            continue
        a = int(rng.choice(nonempty))
        changed = {a}
        cross = kind in ["relocate", "swap"]
        if cross:
            targets = [b for b in range(len(proposal))
                       if g.inst["vehicles"][a]["station"] != g.inst["vehicles"][b]["station"]
                       and (kind != "swap" or proposal[b])]
            if not targets:
                continue
            b = int(rng.choice(targets))
            changed.add(b)
            i = int(rng.integers(len(proposal[a])))
            if kind == "relocate":
                c = proposal[a].pop(i)
                proposal[b].insert(int(rng.integers(len(proposal[b]) + 1)), c)
            else:
                j = int(rng.integers(len(proposal[b])))
                proposal[a][i], proposal[b][j] = proposal[b][j], proposal[a][i]
        else:
            if len(proposal[a]) < 2:
                continue
            i, j = sorted(rng.choice(len(proposal[a]), 2, replace=False))
            if kind == "two_opt":
                proposal[a][i:j + 1] = reversed(proposal[a][i:j + 1])
            else:
                proposal[a].insert(int(j), proposal[a].pop(int(i)))
        candidate_details = current_details.copy()
        invalid = False
        # Preserve the original set iteration and any() short-circuit order.
        for k in changed:
            candidate_details[k] = route_metrics(g, k, proposal[k])
            changed_replays += 1
            if not candidate_details[k]["feasible"]:
                invalid = True
                break
        if invalid:
            continue
        assert sorted(c for route in proposal for c in route) == expected
        cand = _aggregate(g, proposal, candidate_details)
        feasible += 1
        delta = cand["cost"] - cur["cost"]
        temp = (tc if cross else tr) * alpha ** u
        ok = delta <= 0 or rng.random() < np.exp(-delta / max(temp, 1e-12))
        if ok:
            accepted += 1
            current = proposal
            current_details = candidate_details
            cur = cand
            if cur["cost"] < best_metric["cost"]:
                best = copy.deepcopy(current)
                best_metric = cur
        moves.append(dict(iteration=u, kind=kind, delta=float(delta), accepted=bool(ok), temperature=temp))
    final_metrics = evaluate(g, best, trace=final_trace)
    final_cost_delta = final_metrics["cost"] - best_metric["cost"]
    if final_cost_delta != 0.0:
        raise AssertionError(f"Cached aggregate differs from final independent ordered replay: {final_cost_delta}")
    if sorted(c for route in best for c in route) != expected:
        raise AssertionError("Cached repair changed the input served multiset")
    return best, dict(proposed=attempts, feasible=feasible, accepted=accepted, counts=counts,
                      seconds=time.perf_counter() - start, best_cost=final_metrics["cost"], moves=moves,
                      implementation="repair_exact_cached_unchanged_route_metrics",
                      final_replay_cost_delta=final_cost_delta, final_metrics=final_metrics,
                      cache_statistics=dict(initial_route_replays=len(routes), changed_route_replays=changed_replays,
                                            final_route_replays=len(routes),
                                            full_fleet_candidate_replays_avoided=feasible * len(routes),
                                            net_route_replays_saved=feasible * len(routes) - len(routes)),
                      final_trace=bool(final_trace))
