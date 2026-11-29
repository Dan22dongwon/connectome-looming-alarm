"""Input-driven LIF network built from our extracted sub-circuit.

Same parameters as the upstream model (imported, not copied: see
`src/circuit/params.py`), but built from an arbitrary neuron/edge table so a
sub-circuit can be driven by external input and manipulated.

[확실] Deviations from the upstream equations, all deliberate:
  * a per-neuron boolean `clamped` is added so SPIKE_CLAMP can disable spike
    output (`threshold = (v > v_th) and (not clamped)`).
  * the upstream reset `'v = v_rst; w = 0; g = 0 * mV'` keeps `w = 0`, which in
    Brian2 abstract code creates a throwaway auxiliary variable and leaves
    synaptic weights untouched (verified against the pinned commit). The
    adapted reset drops it: `'v = v_rst; g = 0 * mV'`.
Everything else - v_0, v_rst, v_th, t_mbr, tau, t_rfc, t_dly, w_syn, the alpha
synapse `g += w`, `method='linear'` - is the upstream value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from brian2 import (
    Hz,
    Network,
    NeuronGroup,
    PoissonInput,
    SpikeGeneratorGroup,
    SpikeMonitor,
    StateMonitor,
    Synapses,
    defaultclock,
    mV,
    ms,
    seed as brian_seed,
)

from src.circuit import params as cp
from src.circuit.interventions import Intervention, InterventionReport, apply_interventions

DT_DEFAULT = 0.1 * ms
DT_COMPARISON = 0.05 * ms

#: equations: upstream `eqs` plus the clamp flag
ADAPTED_EQS = """
dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
dg/dt = -g / tau               : volt (unless refractory)
rfc                            : second
clamped                        : boolean
"""
ADAPTED_THRESHOLD = "(v > v_th) and (not clamped)"
ADAPTED_RESET = "v = v_rst; g = 0 * mV"

SIGN_TO_FACTOR = {"excitatory": 1.0, "inhibitory": -1.0}


@dataclass
class SpikeDrive:
    """Deterministic external input: explicit spike times into one neuron."""

    neuron_id: str
    times: Sequence[Any]
    weight: Any = None  # defaults to w_syn * f_poi, the upstream Poisson weight
    target_var: str = "v"  # upstream drives v directly, bypassing g


@dataclass
class PoissonDrive:
    """Upstream-style Poisson input (model.py:poi)."""

    neuron_ids: Sequence[str]
    rate: Any = None  # defaults to params['r_poi']
    weight: Any = None  # defaults to w_syn * f_poi
    zero_refractory: bool = True  # upstream sets rfc = 0 for Poisson targets


@dataclass
class SpikeTrainDrive:
    """여러 뉴런에 각자의 스파이크 시각을 넣는 외부 입력 (영상 연동용).

    `SpikeDrive`를 뉴런마다 만들면 SpikeGeneratorGroup이 뉴런 수만큼 생겨
    316뉴런에서는 느리다. 이 드라이브는 생성기 하나와 일대일 시냅스로 묶는다.
    업스트림 Poisson 입력과 같은 자리(`v`)에 같은 기본 가중치로 들어간다.
    """

    neuron_ids: Sequence[str]
    times_ms: Sequence[Sequence[float]]   # 뉴런별 스파이크 시각 (ms)
    weight: Any = None                    # 기본값 w_syn * f_poi
    target_var: str = "v"
    zero_refractory: bool = True          # upstream model.py:poi와 같은 처리


@dataclass
class Simulation:
    """A built network plus the bookkeeping needed to read it back."""

    neurons: NeuronGroup
    synapses: Synapses
    network: Network
    spikes: SpikeMonitor
    index_of: dict[str, int]
    params: dict[str, Any]
    dt: Any
    states: StateMonitor | None = None
    intervention_report: InterventionReport = field(default_factory=InterventionReport)
    build_report: dict[str, Any] = field(default_factory=dict)

    def run(self, duration: Any) -> "Simulation":
        self.network.run(duration)
        return self

    def spike_times_ms(self, neuron_id: str) -> np.ndarray:
        """Spike times of one neuron, in ms, as a plain array."""
        trains = self.spikes.spike_trains()
        return np.asarray(trains[self.index_of[str(neuron_id)]] / ms)

    def spike_counts(self) -> dict[str, int]:
        trains = self.spikes.spike_trains()
        return {nid: int(len(trains[i])) for nid, i in self.index_of.items()}

    def rates_hz(self, duration: Any) -> dict[str, float]:
        seconds = float(duration / (1000 * ms))
        return {k: (v / seconds if seconds > 0 else float("nan")) for k, v in self.spike_counts().items()}


def edge_weights(
    edges: pd.DataFrame,
    params: Mapping[str, Any],
    unknown_sign: str = "zero",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Signed synaptic weights: synapse count * sign * w_syn.

    Mirrors upstream `syn.w = df_con['Excitatory x Connectivity'] * w_syn`,
    with the sign taken from our `sign` column instead of the release's
    `Excitatory` column.

    `unknown_sign` decides what an "unknown" sign does: "zero" (default -
    counted and reported, never silently excitatory), "excitatory", or "error".
    """
    if unknown_sign not in {"zero", "excitatory", "error"}:
        raise ValueError(f"unknown_sign must be zero|excitatory|error, got {unknown_sign!r}")

    signs = edges["sign"] if "sign" in edges.columns else pd.Series(["unknown"] * len(edges))
    factors = []
    n_unknown = 0
    for s in signs:
        key = str(s).lower()
        if key in SIGN_TO_FACTOR:
            factors.append(SIGN_TO_FACTOR[key])
            continue
        n_unknown += 1
        if unknown_sign == "error":
            raise ValueError(f"edge sign {s!r} is unknown and unknown_sign='error'")
        factors.append(1.0 if unknown_sign == "excitatory" else 0.0)

    # 기술문서 2장 열 이름은 synapse_count다. syn_count는 ch.2 정렬 이전의 옛 이름이라
    # 별칭으로만 받는다. 둘 다 없으면 1로 가정하지 않고 멈춘다 (규칙 5: 조용한 기본값 금지).
    if "synapse_count" in edges.columns:
        counts = edges["synapse_count"].to_numpy(dtype=float)
    elif "syn_count" in edges.columns:
        counts = edges["syn_count"].to_numpy(dtype=float)
    else:
        raise KeyError("edges에 synapse_count(또는 옛 이름 syn_count) 열이 없다")
    weights = counts * np.asarray(factors, dtype=float) * float(params["w_syn"] / mV)
    report = {
        "n_edges": int(len(edges)),
        "n_unknown_sign": int(n_unknown),
        "unknown_sign_policy": unknown_sign,
        "n_inhibitory": int(sum(1 for f in factors if f < 0)),
        "n_excitatory": int(sum(1 for f in factors if f > 0)),
        "n_zero_weight": int(sum(1 for f in factors if f == 0)),
        "synapse_count_sum": float(np.sum(counts)),
        "mean_weight_mV": float(np.mean(np.abs(weights))) if len(weights) else 0.0,
    }
    return weights * mV, report


def build_network(
    neuron_ids: Sequence[str],
    edges: pd.DataFrame,
    *,
    params: Mapping[str, Any] | None = None,
    dt: Any = DT_DEFAULT,
    drives: Sequence[SpikeDrive | PoissonDrive | SpikeTrainDrive] = (),
    interventions: Mapping[Intervention | str, Sequence[str]] | None = None,
    unknown_sign: str = "zero",
    record_states: bool = False,
    rng_seed: int | None = None,
) -> Simulation:
    """Build the adapted network. Nothing runs until `Simulation.run`."""
    p = dict(params if params is not None else cp.upstream_params())
    defaultclock.dt = dt
    if rng_seed is not None:
        brian_seed(int(rng_seed))

    ids = [str(n) for n in neuron_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("neuron_ids contains duplicates")
    index_of = {nid: i for i, nid in enumerate(ids)}

    neurons = NeuronGroup(
        N=len(ids),
        model=ADAPTED_EQS,
        method="linear",
        threshold=ADAPTED_THRESHOLD,
        reset=ADAPTED_RESET,
        refractory="rfc",
        name="adapted_neurons",
        namespace=p,
    )
    neurons.v = p["v_0"]
    neurons.g = 0 * mV
    neurons.rfc = p["t_rfc"]
    neurons.clamped = False

    synapses = Synapses(neurons, neurons, "w : volt", on_pre="g += w", delay=p["t_dly"],
                        name="adapted_synapses", namespace=p)
    edges = edges.copy()
    if len(edges):
        referenced = {str(x) for x in edges["pre_id"]} | {str(x) for x in edges["post_id"]}
        unknown_nodes = sorted(referenced - set(ids))
        if unknown_nodes:
            raise ValueError(f"edges reference neurons outside the network: {unknown_nodes[:5]}")
        i_pre = [index_of[str(x)] for x in edges["pre_id"]]
        i_post = [index_of[str(x)] for x in edges["post_id"]]
        synapses.connect(i=i_pre, j=i_post)
        weights, weight_report = edge_weights(edges, p, unknown_sign=unknown_sign)
        synapses.w = weights
    else:
        # Brian2 refuses to run a Synapses object that never called connect()
        synapses.active = False
        weight_report = {"n_edges": 0, "n_unknown_sign": 0, "unknown_sign_policy": unknown_sign}

    spikes = SpikeMonitor(neurons, name="adapted_spikes")
    states = StateMonitor(neurons, ["v", "g"], record=True, name="adapted_states") if record_states else None

    objects: list[Any] = [neurons, synapses, spikes]
    if states is not None:
        objects.append(states)

    default_ext_weight = p["w_syn"] * p["f_poi"]
    drive_report: list[dict[str, Any]] = []
    for drive in drives:
        if isinstance(drive, SpikeDrive):
            idx = index_of[str(drive.neuron_id)]
            times = np.asarray([float(t / ms) for t in drive.times]) * ms
            gen = SpikeGeneratorGroup(1, np.zeros(len(times), dtype=int), times,
                                      name=f"drive_{idx}_{len(drive_report)}")
            weight = drive.weight if drive.weight is not None else default_ext_weight
            link = Synapses(gen, neurons, "w_ext : volt", on_pre=f"{drive.target_var}_post += w_ext",
                            name=f"drive_syn_{idx}_{len(drive_report)}")
            link.connect(i=0, j=idx)
            link.w_ext = weight
            objects.extend([gen, link])
            drive_report.append(
                {"kind": "SpikeDrive", "neuron_id": str(drive.neuron_id), "n_spikes": int(len(times)),
                 "weight_mV": float(weight / mV), "target_var": drive.target_var}
            )
        elif isinstance(drive, PoissonDrive):
            rate = drive.rate if drive.rate is not None else p["r_poi"]
            weight = drive.weight if drive.weight is not None else default_ext_weight
            for neuron_id in drive.neuron_ids:
                idx = index_of[str(neuron_id)]
                objects.append(
                    PoissonInput(target=neurons[idx], target_var="v", N=1, rate=rate, weight=weight)
                )
                if drive.zero_refractory:  # upstream model.py:poi does this
                    neurons.rfc[idx] = 0 * ms
            drive_report.append(
                {"kind": "PoissonDrive", "neuron_ids": [str(n) for n in drive.neuron_ids],
                 "rate_Hz": float(rate / Hz), "weight_mV": float(weight / mV),
                 "zero_refractory": bool(drive.zero_refractory)}
            )
        elif isinstance(drive, SpikeTrainDrive):
            ids_drv = [str(n) for n in drive.neuron_ids]
            if len(ids_drv) != len(drive.times_ms):
                raise ValueError("SpikeTrainDrive: neuron_ids와 times_ms 길이가 다르다")
            weight = drive.weight if drive.weight is not None else default_ext_weight
            src_idx, spike_t = [], []
            for k, train in enumerate(drive.times_ms):
                for t in train:
                    src_idx.append(k)
                    spike_t.append(float(t))
            order = np.argsort(np.asarray(spike_t, dtype=float), kind="stable")
            src_arr = np.asarray(src_idx, dtype=int)[order]
            t_ms = np.asarray(spike_t, dtype=float)[order]
            # Brian2는 한 스텝에 같은 뉴런이 두 번 발화하는 입력을 거부한다.
            # 스텝 격자로 반올림한 뒤 같은 (뉴런, 스텝) 쌍은 하나만 남기고
            # 버린 개수를 보고한다 (CLAUDE.md 규칙 5: 조용히 0으로 만들지 않는다).
            step_ms = float(dt / ms)
            steps = np.round(t_ms / step_ms).astype(np.int64)
            keep_mask = np.ones(len(steps), dtype=bool)
            seen: set[tuple[int, int]] = set()
            for k, (src, step) in enumerate(zip(src_arr, steps)):
                key = (int(src), int(step))
                if key in seen:
                    keep_mask[k] = False
                else:
                    seen.add(key)
            n_dropped = int((~keep_mask).sum())
            src_arr = src_arr[keep_mask]
            t_arr = (steps[keep_mask] * step_ms) * ms
            gen = SpikeGeneratorGroup(len(ids_drv), src_arr, t_arr,
                                      name=f"train_drive_{len(drive_report)}")
            link = Synapses(gen, neurons, "w_ext : volt", on_pre=f"{drive.target_var}_post += w_ext",
                            name=f"train_drive_syn_{len(drive_report)}")
            targets = [index_of[n] for n in ids_drv]
            link.connect(i=list(range(len(ids_drv))), j=targets)
            link.w_ext = weight
            if drive.zero_refractory:
                for idx in targets:
                    neurons.rfc[idx] = 0 * ms
            objects.extend([gen, link])
            drive_report.append(
                {"kind": "SpikeTrainDrive", "n_neurons": len(ids_drv), "n_spikes": int(len(src_arr)),
                 "n_dropped_coincident": n_dropped,
                 "weight_mV": float(weight / mV), "target_var": drive.target_var,
                 "zero_refractory": bool(drive.zero_refractory)}
            )
        else:  # pragma: no cover - guard
            raise TypeError(f"unsupported drive: {drive!r}")

    report = apply_interventions(neurons, synapses, index_of, interventions)
    network = Network(*objects)
    return Simulation(
        neurons=neurons,
        synapses=synapses,
        network=network,
        spikes=spikes,
        index_of=index_of,
        params=p,
        dt=dt,
        states=states,
        intervention_report=report,
        build_report={
            "dt_ms": float(dt / ms),
            "n_neurons": len(ids),
            "weights": weight_report,
            "drives": drive_report,
            "equations": {"model": ADAPTED_EQS.strip(), "threshold": ADAPTED_THRESHOLD, "reset": ADAPTED_RESET},
            "rng_seed": rng_seed,
        },
    )


def network_from_graph(
    neurons: pd.DataFrame,
    edges: pd.DataFrame,
    **kwargs,
) -> Simulation:
    """Build from the ch.2 output tables (`neurons.parquet` / `edges.parquet`)."""
    ids = [str(x) for x in neurons["neuron_id"]]
    keep = edges.loc[edges["pre_id"].astype(str).isin(ids) & edges["post_id"].astype(str).isin(ids)]
    return build_network(ids, keep.reset_index(drop=True), **kwargs)
