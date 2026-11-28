"""New soft-constraint adaptation for the no-projection experiment.

The API matches RoutingEnv and training_full.rollout_variant. It is a virtual
training simulator: negative residual capacity/battery explicitly represents
an infeasible delivery plan. It is not authorization to execute such a plan.
The fixed 8.0 action penalty is a new soft-ablation choice, not a recovered
original soft-ablation configuration. No repair or coverage recovery is added.
"""
from __future__ import annotations

import copy
import operator

from .routing import RoutingEnv


PROVENANCE = "new_soft_constraint_adaptation_not_original_ablation_code"


class SoftConstraintRoutingEnv(RoutingEnv):
    infeasible_action_penalty = 8.0

    def __init__(self, g):
        super().__init__(g)
        self.step_violation_log = []
        self.return_violation_log = []
        self.violation_counts = dict(infeasible_actions=0, capacity=0,
                                     battery=0, return_reserve=0, time_window=0)
        self.violation_amounts = dict(capacity_positive_increments_kg=0.,
                                     battery_positive_increments_model_units=0.,
                                     return_deficit_positive_increments_model_units=0.,
                                     total_lateness_min=0.)

    def mask(self, k):
        # CorridorGraph already provides feasible airspace paths. Exactly-once
        # integrity is retained; payload, energy and time projection is removed.
        return ~self.served.copy()

    def _return_energy(self, k, node, raw_load):
        v = self.vs[k]
        payload = 0. if self.g.cfg['return_payload'] == 'zero_paper_mask' else max(raw_load, 0.)
        return self.g.energy(node, v['station'], v['speed_mps'], payload)

    def step(self, k, c):
        if isinstance(k, bool) or isinstance(c, bool):
            raise ValueError('Vehicle/customer identities must be integer indices')
        try:
            k, c = operator.index(k), operator.index(c)
        except TypeError as exc:
            raise ValueError('Vehicle/customer identities must be integer indices') from exc
        if not 0 <= k < len(self.vs) or not self.active[k]:
            raise ValueError('Vehicle is invalid or already closed')
        if not 0 <= c < self.g.n or self.served[c]:
            raise ValueError('Customer is invalid or already served')
        hard_action_feasible = bool(super().mask(k)[c])
        g, v = self.g, self.vs[k]
        cur, node = int(self.current[k]), g.m+c
        old_load, old_battery = float(self.load[k]), float(self.battery[k])
        reserve = .12*v['battery']
        old_return_deficit = max(0., reserve+self._return_energy(k, cur, old_load)-old_battery)
        physical_payload = max(old_load, 0.)
        energy = float(g.energy(cur, node, v['speed_mps'], physical_payload))
        distance = float(g.distance[cur, node])
        arrival = float(self.time[k]+distance/(v['speed_mps']*.06))
        start = max(arrival, g.inst['ready'][c])
        finish = start+g.inst['service'][c]
        window_time = finish if g.cfg['time_window'] == 'completion' else start
        lateness = max(0., window_time-g.inst['due'][c])
        new_load = old_load-g.inst['demand'][c]
        new_battery = old_battery-energy
        capacity_excess = max(0., -new_load)
        capacity_increment = capacity_excess-max(0., -old_load)
        battery_excess = max(0., reserve-new_battery)
        battery_increment = battery_excess-max(0., reserve-old_battery)
        return_margin = new_battery-self._return_energy(k, node, new_load)-reserve
        return_deficit = max(0., -return_margin)
        return_increment = max(0., return_deficit-old_return_deficit)
        violations = []
        for name, amount in [('capacity', capacity_excess), ('battery', battery_excess),
                             ('return_reserve', return_deficit), ('time_window', lateness)]:
            if amount > 1e-8:
                violations.append(name)
                self.violation_counts[name] += 1
        if not hard_action_feasible:
            self.violation_counts['infeasible_actions'] += 1
        self.violation_amounts['capacity_positive_increments_kg'] += capacity_increment
        self.violation_amounts['battery_positive_increments_model_units'] += battery_increment
        self.violation_amounts['return_deficit_positive_increments_model_units'] += return_increment
        self.violation_amounts['total_lateness_min'] += lateness
        self.time[k], self.load[k], self.battery[k] = finish, new_load, new_battery
        self.current[k] = node
        self.work[v['station']] += g.inst['demand'][c]
        self.served[c] = True
        self.routes[k].append(c)
        safeguard = self.infeasible_action_penalty*(not hard_action_feasible)
        reward = -distance-.55*energy-.45*g.risk[cur, node]-.80*lateness-safeguard
        self.step_violation_log.append(dict(
            vehicle=k, customer=c, hard_action_feasible=hard_action_feasible,
            violations=violations, raw_load_before=old_load, raw_load_after=float(new_load),
            physical_energy_payload=float(physical_payload), energy_model_units=energy,
            battery_before=old_battery, battery_after=float(new_battery),
            service_start_min=float(start), service_finish_min=float(finish),
            lateness_min=float(lateness), capacity_excess_kg=float(capacity_excess),
            capacity_increment_kg=float(capacity_increment),
            battery_excess_model_units=float(battery_excess),
            battery_increment_model_units=float(battery_increment),
            return_reserve_margin_model_units=float(return_margin),
            return_deficit_increment_model_units=float(return_increment),
            action_safeguard_penalty=float(safeguard), step_reward=float(reward)))
        return float(reward)

    def close(self, k):
        if not self.active[k]:
            return
        if self.routes[k]:
            g, v = self.g, self.vs[k]
            cur, station = int(self.current[k]), v['station']
            energy = float(self._return_energy(k, cur, float(self.load[k])))
            distance = float(g.distance[cur, station])
            cost = distance+.55*energy+.45*g.risk[cur, station]
            self.extra_reward -= cost
            self.battery[k] -= energy
            self.time[k] += distance/(v['speed_mps']*.06)
            self.current[k] = station
            self.return_violation_log.append(dict(
                vehicle=int(k), raw_return_load=float(self.load[k]),
                energy_model_units=energy, battery_after=float(self.battery[k]),
                reserve_margin_model_units=float(self.battery[k]-.12*v['battery']),
                return_cost=float(cost)))
        self.active[k] = False

    def terminal_reward(self, before, after, workload=True):
        """Match the current rollout terminal formula; step never adds this."""
        return float(self.extra_reward-(.30 if workload else 0.)*after['station_cv']
                     -after['violation_penalty']+2.5*after['served_fraction']
                     +before['cost']-after['cost'])

    def diagnostics(self):
        return copy.deepcopy(dict(
            provenance=PROVENANCE, infeasible_action_penalty=self.infeasible_action_penalty,
            physical_mask_enabled=False, exactly_once_mask_enabled=True,
            negative_raw_state_preserved=True, energy_payload_clamped_nonnegative=True,
            step_violation_log=self.step_violation_log,
            return_violation_log=self.return_violation_log,
            violation_counts=self.violation_counts, violation_amounts=self.violation_amounts,
            repair_policy='unchanged shared repair; final evaluate determines feasibility'))
