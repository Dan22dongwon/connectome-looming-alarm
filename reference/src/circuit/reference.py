"""Reproduce the upstream Shiu model through its own code path.

[확실] This module calls `create_model`, `poi`, `silence` and `run_trial` of
the pinned clone instead of reimplementing them, so a "reference" run is the
original code with the original parameters. The only knob added here is `dt`
(upstream never sets it, so Brian2's default 0.1 ms applies).

Per the guide's note on Step 3, reproduction is limited to one small example;
the whole-brain graph (138,639 neurons / 15,091,983 edges in v783) is not run
from the test suite.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from brian2 import Network, SpikeMonitor, defaultclock, ms

from src import manifest as mf
from src.circuit import params as cp
from src.circuit.interventions import Intervention, InterventionReport, apply_interventions

DT_DEFAULT = 0.1 * ms
DT_COMPARISON = 0.05 * ms


@dataclass
class ReferenceSimulation:
    """Upstream network, untouched except for dt and optional interventions."""

    neurons: Any
    synapses: Any
    spikes: SpikeMonitor
    network: Network
    params: dict[str, Any]
    dt: Any
    intervention_report: InterventionReport

    def run(self, duration: Any | None = None) -> "ReferenceSimulation":
        self.network.run(duration if duration is not None else self.params["t_run"])
        return self

    def spike_counts(self) -> dict[int, int]:
        return {int(i): int(len(t)) for i, t in self.spikes.spike_trains().items()}

    def n_spikes(self) -> int:
        return int(self.spikes.num_spikes)


def build_reference_network(
    path_comp: str | Path,
    path_con: str | Path,
    *,
    params: Mapping[str, Any] | None = None,
    dt: Any = DT_DEFAULT,
    exc: Sequence[int] = (),
    exc2: Sequence[int] = (),
    silence_indices: Sequence[int] = (),
    interventions: Mapping[Intervention | str, Sequence[str]] | None = None,
) -> ReferenceSimulation:
    """Build the upstream network via `model.create_model`.

    `silence_indices` goes through the upstream `silence()` (= OUTPUT_BLOCK).
    `interventions` additionally accepts OUTPUT_BLOCK / NODE_ISOLATE keyed by
    neuron index as a string; SPIKE_CLAMP is not available here because the
    upstream equations have no clamp flag - use `src.circuit.adapted` for that.
    """
    for raw_kind in (interventions or {}):
        if Intervention(raw_kind) is Intervention.SPIKE_CLAMP:
            raise ValueError(
                "SPIKE_CLAMP needs the clamp flag of src.circuit.adapted; the "
                "upstream equations do not have one"
            )

    module = cp.upstream_module()
    p = dict(params if params is not None else module.default_params)
    defaultclock.dt = dt

    neurons, synapses, spikes = module.create_model(str(path_comp), str(path_con), p)
    pois, neurons = module.poi(neurons, list(exc), list(exc2), p)
    if silence_indices:
        synapses = module.silence(list(silence_indices), synapses)

    index_of = {str(i): i for i in range(len(neurons))}
    report = apply_interventions(neurons, synapses, index_of, interventions)

    network = Network(neurons, synapses, spikes, *pois)
    return ReferenceSimulation(
        neurons=neurons,
        synapses=synapses,
        spikes=spikes,
        network=network,
        params=p,
        dt=dt,
        intervention_report=report,
    )


def run_reference_trial(
    path_comp: str | Path,
    path_con: str | Path,
    *,
    exc: Sequence[int] = (),
    exc2: Sequence[int] = (),
    slnc: Sequence[int] = (),
    params: Mapping[str, Any] | None = None,
    dt: Any = DT_DEFAULT,
) -> dict[int, Any]:
    """Call the upstream `run_trial` unchanged and return its spike-time dict."""
    module = cp.upstream_module()
    p = dict(params if params is not None else module.default_params)
    defaultclock.dt = dt
    return module.run_trial(list(exc), list(exc2), list(slnc), str(path_comp), str(path_con), p)


def reference_manifest(path_comp: str | Path | None = None, path_con: str | Path | None = None) -> dict[str, Any]:
    """Which upstream commit, which parameters, which data files were used."""
    inputs: dict[str, str | Path] = {}
    if path_comp:
        inputs["path_comp"] = path_comp
    if path_con:
        inputs["path_con"] = path_con
    return {
        "upstream": mf.third_party_info(),
        "params": cp.param_table(),
        "param_provenance": cp.PARAM_PROVENANCE,
        "inputs": mf.provenance(inputs=inputs)["sha256"],
        "notes": [
            "[확실] parameters are imported from the pinned clone, never copied",
            "[확실] upstream sets no dt, so Brian2's default 0.1 ms applies there",
        ],
    }
