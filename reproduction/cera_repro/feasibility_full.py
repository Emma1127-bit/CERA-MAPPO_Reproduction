"""Independent feasibility diagnostics and coverage-first route witnesses.

A failed construction is not a proof of infeasibility. In particular, under
the current full-capacity departure model a customer can fail its single-
customer route and still be served after other deliveries reduce payload.
Witnesses never alter an instance or use the finite unserved penalty to decide
whether to serve a customer. They are diagnostic evidence, not policy input.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .graph import CorridorGraph
from .routing import evaluate, route_metrics


TOLERANCE = 1e-8
RESERVE_FRACTION = .12  # The reviewed routing.route_metrics contract.


def _vehicle_groups(vehicles):
    """Identical vehicles have identical single-customer feasibility."""
    groups = {}
    for k, vehicle in enumerate(vehicles):
        key = tuple(vehicle[field] for field in
                    ("station", "capacity", "battery", "speed_mps"))
        groups.setdefault(key, []).append(k)
    return list(groups.values())


def _input_errors(g):
    errors = []
    n = g.n
    if n <= 0 or g.m <= 0 or not g.inst["vehicles"]:
        errors.append("positive_customer_station_and_vehicle_counts_required")
    for name in ("demand", "ready", "due", "service"):
        values = np.asarray(g.inst[name], dtype=float)
        if values.shape != (n,) or not np.isfinite(values).all():
            errors.append(f"invalid_{name}_array")
    if errors:
        return errors
    if np.any(np.asarray(g.inst["demand"]) < 0):
        errors.append("negative_demand")
    if np.any(np.asarray(g.inst["service"]) < 0):
        errors.append("negative_service_duration")
    if np.any(np.asarray(g.inst["ready"]) > np.asarray(g.inst["due"])):
        errors.append("ready_after_due")
    for k, vehicle in enumerate(g.inst["vehicles"]):
        station = vehicle["station"]
        if not isinstance(station, (int, np.integer)) or not 0 <= station < g.m:
            errors.append(f"invalid_station_vehicle_{k}")
        for name in ("capacity", "battery", "speed_mps"):
            value = vehicle[name]
            if not math.isfinite(value) or value <= 0:
                errors.append(f"invalid_{name}_vehicle_{k}")
    if g.cfg["time_window"] not in ("start", "completion"):
        errors.append("unknown_time_window_semantics")
    if g.cfg["return_payload"] not in ("remaining", "zero_paper_mask"):
        errors.append("unknown_return_payload_semantics")
    return errors


def _energy_lower_bound_supported(g):
    """Only assert an energy bound for the frozen, reviewed energy function.

The bound ignores nonnegative obstacle energy and assumes minimum outbound
payload q_i and zero return payload. Shortest corridor distance is a lower
bound on any route that visits i. It is deliberately optimistic.
"""
    if type(g).energy is not CorridorGraph.energy:
        return False
    if not np.isfinite(g.obstacle).all() or np.any(g.obstacle < 0):
        return False
    return all(math.isfinite(g.cfg[key]) and g.cfg[key] > 0 for key in
               ("energy_distance_scale_km", "energy_speed_scale_mps",
                "energy_payload_scale_kg"))


def _optimistic_energy(g, vehicle, customer):
    station, node = vehicle["station"], g.m + customer
    v = vehicle["speed_mps"] / g.cfg["energy_speed_scale_mps"]
    w = g.inst["demand"][customer] / g.cfg["energy_payload_scale_kg"]
    base = .18 + .006 * v * v
    scale = g.cfg["energy_distance_scale_km"] * v
    return float((g.distance[station, node] * (base + .035 * w) +
                  g.distance[node, station] * base) / scale)


def _construct_witness(g, deadline):
    """Fixed deadline order and feasible insertion; never require cost gain."""
    routes = [[] for _ in g.inst["vehicles"]]
    details = [route_metrics(g, k, []) for k in range(len(routes))]
    order = sorted(range(g.n), key=lambda c: (g.inst["due"][c],
                                            g.inst["ready"][c], c))
    attempted, skipped = [], []
    checks = 0
    timed_out = False
    for c in order:
        if time.perf_counter() >= deadline:
            timed_out = True
            break
        attempted.append(c)
        best = None
        for k, vehicle in enumerate(g.inst["vehicles"]):
            if details[k]["demand"] + g.inst["demand"][c] > vehicle["capacity"] + TOLERANCE:
                continue
            route = routes[k]
            # Try append first; then all earlier insertion positions.
            for position in [len(route)] + list(range(len(route))):
                if time.perf_counter() >= deadline:
                    timed_out = True
                    break
                proposal = route[:position] + [c] + route[position:]
                metric = route_metrics(g, k, proposal)
                checks += 1
                if not metric["feasible"]:
                    continue
                key = (metric["distance"] - details[k]["distance"],
                       metric["duration"], k, position)
                if best is None or key < best[0]:
                    best = (key, k, proposal, metric)
            if timed_out:
                break
        # Retain a checked insertion even if the scan timed out after finding it.
        if best is not None:
            _, k, routes[k], details[k] = best
        else:
            skipped.append(c)
        if timed_out:
            break
    return routes, dict(customer_order=order, attempted_customers=attempted,
                        skipped_customers=skipped, candidate_checks=checks,
                        time_limit_reached=timed_out,
                        selection="coverage_first_then_minimum_incremental_distance",
                        cost_improvement_required=False)


def audit_feasibility(g, time_limit_seconds=10.0):
    """Return necessary-condition proofs and, if found, a complete witness.

The deadline covers customer diagnostics and heuristic construction. It is
checked between route replays; mandatory final verification can exceed it by
one checker call. A zero budget is valid and returns a bounded diagnostic.
Input arrays, fleet, graph, demand and windows are never modified.
"""
    budget = float(time_limit_seconds)
    if not math.isfinite(budget) or budget < 0:
        raise ValueError("time_limit_seconds must be finite and nonnegative")
    started = time.perf_counter()
    deadline = started + budget
    errors = _input_errors(g)
    result = dict(schema_version=1, instance_id=g.inst.get("id"),
                  time_limit_seconds=budget, input_valid=not errors,
                  input_errors=errors, proved_infeasible=False,
                  proofs=[], witness_found=False, certificate=None,
                  single_customer_routes=[], audit_complete=False)
    if errors:
        result.update(status="invalid_instance", seconds=time.perf_counter()-started,
                      time_limit_reached=time.perf_counter() >= deadline)
        return result
    demand = float(sum(g.inst["demand"]))
    capacity = float(sum(v["capacity"] for v in g.inst["vehicles"]))
    deficit = max(0., demand - capacity)
    result["necessary_conditions"] = dict(
        total_demand_kg=demand, fleet_capacity_kg=capacity,
        demand_capacity_deficit_kg=deficit,
        total_capacity_necessary_condition=deficit <= TOLERANCE,
        one_sortie_per_vehicle=True, reserve_fraction=RESERVE_FRACTION)
    proofs = result["proofs"]
    if deficit > TOLERANCE:
        proofs.append(dict(kind="total_single_sortie_capacity_deficit",
                           demand_kg=demand, capacity_kg=capacity,
                           deficit_kg=deficit))
    groups = _vehicle_groups(g.inst["vehicles"])
    bound_supported = _energy_lower_bound_supported(g)
    result["energy_lower_bound_supported"] = bound_supported
    result["energy_lower_bound_definition"] = (
        "shortest station-customer corridor at payload q_i plus shortest return "
        "at zero payload; omit nonnegative obstacle energy; normalized model units")
    diagnostics_complete = True
    for c in range(g.n):
        if time.perf_counter() >= deadline:
            diagnostics_complete = False
            break
        demand_c = g.inst["demand"][c]
        record = dict(customer=c, demand_kg=float(demand_c),
                      completion_window_width_min=float(g.inst["due"][c]-g.inst["ready"][c]),
                      service_min=float(g.inst["service"][c]),
                      feasible_single_route_vehicle_ids=[], vehicle_groups=[])
        compatible, timely, optimistic_possible = [], [], []
        customer_complete = True
        for vehicle_ids in groups:
            if time.perf_counter() >= deadline:
                customer_complete = False
                diagnostics_complete = False
                break
            k = vehicle_ids[0]
            vehicle = g.inst["vehicles"][k]
            node, station = g.m+c, vehicle["station"]
            start = max(float(g.distance[station, node]/(vehicle["speed_mps"]*.06)),
                        g.inst["ready"][c])
            finish = start + g.inst["service"][c]
            deadline_time = finish if g.cfg["time_window"] == "completion" else start
            capacity_ok = demand_c <= vehicle["capacity"] + TOLERANCE
            time_ok = deadline_time <= g.inst["due"][c] + TOLERANCE
            lower_bound = _optimistic_energy(g, vehicle, c) if bound_supported else None
            usable = vehicle["battery"]*(1-RESERVE_FRACTION)
            battery_bound_ok = lower_bound is None or lower_bound <= usable + TOLERANCE
            metric = route_metrics(g, k, [c])
            record["vehicle_groups"].append(dict(
                representative_vehicle=k, vehicle_ids=vehicle_ids,
                station=int(station), capacity_compatible=bool(capacity_ok),
                earliest_service_start_min=float(start),
                earliest_service_finish_min=float(finish),
                earliest_window_compatible=bool(time_ok),
                usable_battery_model_units=float(usable),
                optimistic_energy_lower_bound=lower_bound,
                optimistic_energy_compatible=bool(battery_bound_ok),
                single_route_feasible=bool(metric["feasible"]),
                single_route_violations=metric["violations"],
                single_route_energy_model_units=float(metric["energy"]),
                single_route_return_reserve_margin_model_units=float(usable-metric["energy"])))
            if metric["feasible"]:
                record["feasible_single_route_vehicle_ids"].extend(vehicle_ids)
            if capacity_ok:
                compatible.extend(vehicle_ids)
                if time_ok:
                    timely.extend(vehicle_ids)
                    if battery_bound_ok:
                        optimistic_possible.extend(vehicle_ids)
        record["all_vehicle_groups_checked"] = customer_complete
        record["single_customer_route_exists"] = bool(record["feasible_single_route_vehicle_ids"])
        record["single_route_failure_alone_is_not_infeasibility_proof"] = True
        result["single_customer_routes"].append(record)
        if customer_complete:
            completion_width_bad = (g.cfg["time_window"] == "completion" and
                                    g.inst["ready"][c]+g.inst["service"][c] >
                                    g.inst["due"][c]+TOLERANCE)
            if completion_width_bad:
                proofs.append(dict(kind="completion_window_shorter_than_service", customer=c,
                                   ready_min=float(g.inst["ready"][c]), due_min=float(g.inst["due"][c]),
                                   service_min=float(g.inst["service"][c])))
            elif not compatible:
                proofs.append(dict(kind="no_vehicle_can_carry_customer", customer=c,
                                   demand_kg=float(demand_c),
                                   max_capacity_kg=float(max(v["capacity"] for v in g.inst["vehicles"]))))
            elif not timely:
                proofs.append(dict(kind="earliest_corridor_arrival_misses_window", customer=c,
                                   time_window=g.cfg["time_window"],
                                   capacity_compatible_vehicle_ids=compatible))
            elif bound_supported and not optimistic_possible:
                proofs.append(dict(kind="optimistic_energy_lower_bound_exceeds_usable_battery",
                                   customer=c, capacity_and_time_compatible_vehicle_ids=timely))
        if not customer_complete:
            break
    result["audit_complete"] = diagnostics_complete
    result["proved_infeasible"] = bool(proofs)
    routes, construction = _construct_witness(g, deadline)
    final = evaluate(g, routes, trace=True)
    found = bool(final["instance_feasible"])
    if found and proofs:
        raise AssertionError("Necessary-condition proof contradicts independently verified witness")
    result.update(witness_found=found, witness_routes=routes,
                  witness_metrics=final, witness_construction=construction,
                  status="certified_feasible" if found else
                         "analytic_infeasible" if proofs else "unknown_not_proved",
                  time_limit_reached=time.perf_counter() >= deadline,
                  seconds=time.perf_counter()-started)
    if found:
        result["certificate"] = dict(
            routes=routes, instance_id=g.inst['id'],
            checker="routing.evaluate independent complete-route replay",
            instance_feasible=True, served=final["served"], customers=g.n,
            missing=final["missing"], duplicates=final["duplicates"],
            method="fixed_deadline_order_feasible_insertion",
            altered_instance=False, policy_training_input=False)
    return result
