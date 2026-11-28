"""Independent decoder correction and honestly named neural adaptations.

The CERA architecture retains four layers, eight heads, d=128 and ff=512 by
default. The new decoder uses six different descriptors for EACH candidate;
station pooling uses corridor-nearest assigned customers, not the station's
all-customer adjacency row. The two attention adapters are newly written
comparators, not the original authors' AM-MARL/HCVRP-DRL source implementations.
All architectures remain compatible with RoutingEnv observations and the
existing rollout, feasibility replay, repair and training objective.
"""
from __future__ import annotations

import math
from pathlib import Path
import weakref

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .model import CERAReconstruction, EdgeAttention


CERA_FULL_METHOD = "CERA_full_reimplementation"
AM_METHOD = "AM_MARL_adaptation"
HETEROGENEOUS_METHOD = "heterogeneous_fleet_attention_adaptation"
PROVENANCE = "new_independent_model_not_original_author_code"
CANDIDATE_FEATURES = (
    "service_start_div_300",
    "due_slack_div_300",
    "demand_div_vehicle_capacity",
    "load_after_div_vehicle_capacity",
    "outbound_plus_return_energy_div_initial_battery",
    "battery_after_return_minus_reserve_div_initial_battery",
)
VEHICLE_FEATURES = (
    "battery_fraction", "load_fraction", "time_div_300",
    "capacity_div_5kg", "initial_battery_div_2_4", "speed_div_16mps",
)


class PlainAttention(nn.Module):
    """Graph attention using node embeddings and adjacency, without edge terms."""

    def __init__(self, d=128, heads=8, ff=512):
        super().__init__()
        self.h = heads
        self.d = d
        self.dh = d // heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))

    def forward(self, x, adj):
        N = len(x)
        q, k, v = self.qkv(x).reshape(N, 3, self.h, self.dh).permute(1, 2, 0, 3)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        scores = scores.masked_fill(~adj[None], -torch.inf)
        z = (torch.softmax(scores, dim=-1) @ v).transpose(0, 1).reshape(N, self.d)
        x = self.norm1(x + self.out(z))
        return self.norm2(x + self.ff(x))


class _FullAttentionPolicy(nn.Module):
    """Shared node/candidate interface; edge and fleet structures are explicit."""

    model_kind = "abstract"
    method_name = "abstract"
    use_edges = False
    use_fleet_encoder = False

    def __init__(self, d=128, heads=8, layers=4, ff=512, edge_bias=True):
        super().__init__()
        if d < 1 or heads < 1 or d % heads or layers < 1 or ff < 1:
            raise ValueError("Positive architecture dimensions and d divisible by heads required")
        self.d = int(d)
        self.input = nn.Linear(11, d)
        self.edge_bias = bool(edge_bias) if self.use_edges else False
        if self.use_edges:
            self.layers = nn.ModuleList([EdgeAttention(d, heads, ff, self.edge_bias) for _ in range(layers)])
            self.edge_pointer = nn.Linear(5 + len(CANDIDATE_FEATURES), 1)
        else:
            self.layers = nn.ModuleList([PlainAttention(d, heads, ff) for _ in range(layers)])
        self.query = nn.Linear(3 * d + len(VEHICLE_FEATURES), d)
        self.key = nn.Linear(d, d)
        # Candidate-specific information reaches plain attention adapters too;
        # it has no corridor-edge inputs and is not an edge pointer.
        self.dynamic_key = nn.Sequential(nn.Linear(len(CANDIDATE_FEATURES), d),
                                         nn.ReLU(), nn.Linear(d, d))
        self.critic = nn.Sequential(nn.Linear(3 * d + 6, d), nn.Tanh(), nn.Linear(d, 1))
        if self.use_fleet_encoder:
            self.fleet_encoder = nn.Sequential(nn.Linear(3, d), nn.ReLU(), nn.Linear(d, d))
        self.model_config = dict(model_kind=self.model_kind, d=int(d), heads=int(heads),
                                 layers=int(layers), ff=int(ff), edge_bias=self.edge_bias)
        self.provenance = PROVENANCE
        # Static graph tensors have no gradients and are not checkpoint state.
        self._graph_cache = {}

    def encode(self, g):
        parameter = next(self.parameters())
        x = torch.as_tensor(g.nodes, device=parameter.device, dtype=parameter.dtype)
        e = torch.as_tensor(g.edges, device=parameter.device, dtype=parameter.dtype)
        adj = torch.as_tensor(g.adjacency, device=parameter.device, dtype=torch.bool)
        h = self.input(x)
        for layer in self.layers:
            h = layer(h, e, adj) if self.use_edges else layer(h, adj)
        return h, e

    def _static(self, g, h):
        key = (id(g), h.device.type, h.device.index, h.dtype)
        cached = self._graph_cache.get(key)
        if cached is not None and cached[0]() is g:
            return cached[1]
        # Weak references prevent cached tensors from retaining old instances.
        if len(self._graph_cache) > 64:
            self._graph_cache = {k: value for k, value in self._graph_cache.items() if value[0]() is not None}
        def tensor(value):
            return torch.as_tensor(value, device=h.device, dtype=h.dtype)
        physical = g.m + g.n
        assignment = np.argmin(g.distance[:g.m, g.m:physical], axis=0)
        pools = np.zeros((g.m, len(g.nodes)), dtype=np.float32)
        for s in range(g.m):
            pools[s, s] = 1.0
            pools[s, g.m:physical] = assignment == s
        pools /= pools.sum(axis=1, keepdims=True)
        vs = g.inst["vehicles"]
        data = dict(distance=tensor(g.distance[:physical, :physical]),
                    obstacle=tensor(g.obstacle[:physical, :physical]),
                    demand=tensor(g.inst["demand"]), ready=tensor(g.inst["ready"]),
                    due=tensor(g.inst["due"]), service=tensor(g.inst["service"]),
                    capacity=tensor([v["capacity"] for v in vs]),
                    battery=tensor([v["battery"] for v in vs]),
                    speed=tensor([v["speed_mps"] for v in vs]),
                    station_pools=tensor(pools),
                    fleet=tensor([[v["capacity"] / 5.0, v["battery"] / 2.4,
                                   v["speed_mps"] / 16.0] for v in vs]))
        self._graph_cache[key] = (weakref.ref(g), data)
        return data

    def station_contexts(self, g, h):
        """Each station plus only customers assigned by nearest corridor path."""
        return self._static(g, h)["station_pools"] @ h

    def _observation_tensors(self, g, h, observations):
        if not observations:
            raise ValueError("At least one observation is required")
        if not all(np.any(obs["mask"]) for obs in observations):
            raise ValueError("Every decoded observation must have a feasible action")
        device = h.device
        dyn = torch.as_tensor(np.stack([obs["dynamic"] for obs in observations]),
                              device=device, dtype=h.dtype)
        global_state = torch.as_tensor(np.stack([obs["global_state"] for obs in observations]),
                                       device=device, dtype=h.dtype)
        if dyn.shape[1] != 6 or global_state.shape[1] != 6:
            raise ValueError("Expected six RoutingEnv dynamic and global descriptors")
        masks = torch.as_tensor(np.stack([obs["mask"] for obs in observations]),
                                device=device, dtype=torch.bool)
        remaining = torch.as_tensor(np.stack([obs["unserved"] for obs in observations]),
                                    device=device, dtype=torch.bool)
        if masks.shape[1] != g.n or remaining.shape[1] != g.n:
            raise ValueError("Customer mask dimensions do not match the instance")
        vehicles = torch.as_tensor([obs["vehicle"] for obs in observations], device=device, dtype=torch.long)
        current = torch.as_tensor([obs["current"] for obs in observations], device=device, dtype=torch.long)
        stations = torch.as_tensor([obs["station"] for obs in observations], device=device, dtype=torch.long)
        return dyn, global_state, masks, remaining, vehicles, current, stations

    def _candidate_dynamic(self, g, data, dyn, vehicles, current, stations):
        capacity = data["capacity"][vehicles, None]
        initial_battery = data["battery"][vehicles, None]
        speed = data["speed"][vehicles, None]
        load = dyn[:, 1, None] * capacity
        battery = dyn[:, 0, None] * initial_battery
        clock = dyn[:, 2, None] * 300.0
        distance = data["distance"][current, g.m:g.m + g.n]
        obstacle = data["obstacle"][current, g.m:g.m + g.n]
        arrival = clock + distance / (speed * .06)
        service_start = torch.maximum(arrival, data["ready"][None])
        window_time = service_start + data["service"][None] if g.cfg["time_window"] == "completion" else service_start
        demand = data["demand"][None]
        load_after = load - demand
        vnorm = speed / g.cfg["energy_speed_scale_mps"]
        outbound = distance / g.cfg["energy_distance_scale_km"] / vnorm * (
            .18 + .006 * vnorm.square() + .035 * load.clamp_min(0.0) / g.cfg["energy_payload_scale_kg"] + .020 * obstacle)
        returned_payload = torch.zeros_like(load_after) if g.cfg["return_payload"] == "zero_paper_mask" else load_after.clamp_min(0.0)
        # Advanced indexing gives [B,n] routes back to each active vehicle's own station.
        return_distance = data["distance"][g.m:g.m + g.n, stations].transpose(0, 1)
        return_obstacle = data["obstacle"][g.m:g.m + g.n, stations].transpose(0, 1)
        return_energy = return_distance / g.cfg["energy_distance_scale_km"] / vnorm * (
            .18 + .006 * vnorm.square() + .035 * returned_payload / g.cfg["energy_payload_scale_kg"] + .020 * return_obstacle)
        total_energy = outbound + return_energy
        return torch.stack((service_start / 300.0, (data["due"][None] - window_time) / 300.0,
                            demand.expand_as(load_after) / capacity, load_after / capacity,
                            total_energy / initial_battery,
                            (battery - .12 * initial_battery - total_energy) / initial_battery), dim=-1)

    def candidate_dynamic(self, g, h, e, observations):
        """Return [batch, customers, 6] inspectable candidate descriptors."""
        dyn, _, _, _, vehicles, current, stations = self._observation_tensors(g, h, observations)
        return self._candidate_dynamic(g, self._static(g, h), dyn, vehicles, current, stations)

    def decide_batch(self, g, h, e, observations):
        """One graph encoding, batched Categorical [B,n] and values [B]."""
        dyn, global_state, masks, remaining, vehicles, current, stations = self._observation_tensors(g, h, observations)
        data = self._static(g, h)
        cs = h[g.m:g.m + g.n]
        weights = remaining.to(h.dtype)
        mean = weights @ cs / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        station_context = (data["station_pools"] @ h)[stations]
        vehicle_features = torch.stack((dyn[:, 0], dyn[:, 1], dyn[:, 2],
                                        data["capacity"][vehicles] / 5.0,
                                        data["battery"][vehicles] / 2.4,
                                        data["speed"][vehicles] / 16.0), dim=-1)
        q = self.query(torch.cat((h[current], station_context, mean, vehicle_features), dim=-1))
        critic_context = h.mean(dim=0).expand(len(observations), -1)
        if self.use_fleet_encoder:
            fleet_embeddings = self.fleet_encoder(data["fleet"])
            q = q + fleet_embeddings[vehicles]
            critic_context = critic_context + fleet_embeddings.mean(dim=0)
        descriptors = self._candidate_dynamic(g, data, dyn, vehicles, current, stations)
        keys = self.key(cs)[None] + self.dynamic_key(descriptors)
        logits = torch.einsum("bnd,bd->bn", keys, q) / math.sqrt(self.d)
        if self.use_edges:
            edge = e[current, g.m:g.m + g.n]
            logits = logits + self.edge_pointer(torch.cat((edge, descriptors), dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~masks, -torch.inf)
        values = self.critic(torch.cat((critic_context, h[:g.m].mean(dim=0).expand(len(observations), -1),
                                        mean, global_state), dim=-1)).squeeze(-1)
        return Categorical(logits=logits), values

    def decide(self, g, h, e, obs):
        dist, values = self.decide_batch(g, h, e, [obs])
        return Categorical(logits=dist.logits[0]), values[0]


class CERAFullModel(_FullAttentionPolicy):
    """Independent CERA decoder correction, preserving the encoder scale."""
    model_kind = "cera_full"
    method_name = CERA_FULL_METHOD
    use_edges = True


class AMMARLAdaptation(_FullAttentionPolicy):
    """New multi-agent node attention comparator; no edge attention/pointer.

    The common ``edge_bias`` constructor argument is accepted for training API
    compatibility, but this architecture always records edge_bias=False.
    """
    model_kind = "am_marl_adaptation"
    method_name = AM_METHOD


class HeterogeneousFleetAttentionAdaptation(_FullAttentionPolicy):
    """New attention comparator with explicit capacity/battery/speed encoder.

    Uses current-vehicle and fleet-mean embeddings while retaining the common
    feasibility masks and candidate descriptors. There are no edge modules.
    """
    model_kind = "heterogeneous_fleet_attention_adaptation"
    method_name = HETEROGENEOUS_METHOD
    use_fleet_encoder = True


MODEL_REGISTRY = {
    "cera_full": CERAFullModel,
    "am_marl_adaptation": AMMARLAdaptation,
    "heterogeneous_fleet_attention_adaptation": HeterogeneousFleetAttentionAdaptation,
    "cera_legacy_reconstruction": CERAReconstruction,
}


def build_model(model_config=None, **kwargs):
    """Instantiate the recorded architecture; never infer it from weight shapes."""
    config = dict(model_config or {})
    config.update(kwargs)
    kind = config.pop("model_kind", "cera_full")
    if kind not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_kind: {kind!r}")
    model = MODEL_REGISTRY[kind](**config)
    if kind == "cera_legacy_reconstruction":
        model.model_kind = kind
        model.model_config = dict(model_kind=kind, d=config.get("d", 128),
                                  heads=config.get("heads", 8), layers=config.get("layers", 4),
                                  ff=config.get("ff", 512), edge_bias=config.get("edge_bias", True))
    return model


def load_model_checkpoint(checkpoint, device="cpu"):
    """Restore a model from an explicit model_kind-bearing checkpoint.

    Returns (model, payload). Legacy checkpoints without model_kind remain
    ambiguous and require the caller to add the known legacy kind explicitly.
    """
    payload = torch.load(checkpoint, map_location=device, weights_only=True) if isinstance(checkpoint, (str, Path)) else checkpoint
    config = payload.get("model_config")
    if not isinstance(config, dict) or "model_kind" not in config:
        raise ValueError("Checkpoint must explicitly record model_config.model_kind")
    model = build_model(config).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model, payload
