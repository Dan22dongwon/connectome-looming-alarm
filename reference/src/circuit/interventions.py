"""Three ways to take a neuron out of a circuit (guide Step 3 / Step 6).

[확실] They are not equivalent, and the difference matters for the ablation
experiments:

    OUTPUT_BLOCK   outgoing synaptic weights -> 0. The neuron still receives
                   input, still spikes and still resets; only its effect on
                   others is gone. This is what the upstream `silence()` does.
    NODE_ISOLATE   incoming and outgoing weights -> 0. The neuron is cut out of
                   the graph entirely but keeps its own intrinsic dynamics.
    SPIKE_CLAMP    the neuron may never emit a spike (threshold disabled). It
                   keeps integrating input, never resets, and emits nothing.

`config` fixes one of them per experiment; the default for Step 6 is
OUTPUT_BLOCK.

[확실] NODE_ISOLATE only zeroes weights of the internal `Synapses` object. An
external drive (PoissonInput, SpikeGeneratorGroup) is a separate object, so an
externally driven neuron keeps that drive under NODE_ISOLATE; remove the drive
itself if that is what you mean.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

from brian2 import mV


class Intervention(str, Enum):
    OUTPUT_BLOCK = "OUTPUT_BLOCK"
    NODE_ISOLATE = "NODE_ISOLATE"
    SPIKE_CLAMP = "SPIKE_CLAMP"


DEFAULT_INTERVENTION = Intervention.OUTPUT_BLOCK


@dataclass
class InterventionReport:
    """What an intervention actually changed - goes into the manifest."""

    applied: list[dict[str, Any]] = field(default_factory=list)

    def add(self, kind: Intervention, neuron_id: str, index: int, **detail: Any) -> None:
        self.applied.append({"intervention": kind.value, "neuron_id": neuron_id, "index": index, **detail})

    def to_dict(self) -> dict[str, Any]:
        return {"n_applied": len(self.applied), "applied": list(self.applied)}


def apply_interventions(
    neurons,
    synapses,
    index_of: Mapping[str, int],
    plan: Mapping[Intervention | str, Sequence[str]] | None,
) -> InterventionReport:
    """Apply a {intervention: [neuron_id, ...]} plan to a built network."""
    report = InterventionReport()
    for raw_kind, neuron_ids in (plan or {}).items():
        kind = Intervention(raw_kind)
        for neuron_id in neuron_ids or ():
            key = str(neuron_id)
            if key not in index_of:
                raise KeyError(f"{kind.value}: neuron {key!r} is not in this network")
            index = int(index_of[key])
            if kind is Intervention.OUTPUT_BLOCK:
                n = _count(synapses, f"i == {index}")
                synapses.w[f"i == {index}"] = 0 * mV
                report.add(kind, key, index, n_outgoing_zeroed=n)
            elif kind is Intervention.NODE_ISOLATE:
                n_out = _count(synapses, f"i == {index}")
                n_in = _count(synapses, f"j == {index}")
                synapses.w[f"i == {index}"] = 0 * mV
                synapses.w[f"j == {index}"] = 0 * mV
                report.add(kind, key, index, n_outgoing_zeroed=n_out, n_incoming_zeroed=n_in)
            else:  # SPIKE_CLAMP
                neurons.clamped[index] = True
                report.add(kind, key, index, spike_output_disabled=True)
    return report


def _count(synapses, condition: str) -> int:
    try:
        return int(len(synapses.w[condition]))
    except Exception:  # pragma: no cover - no matching synapse
        return 0


def normalise_plan(plan: Mapping[str, Iterable[str]] | None) -> dict[Intervention, list[str]]:
    """Validate a plan coming from a config file."""
    out: dict[Intervention, list[str]] = {}
    for key, ids in (plan or {}).items():
        out[Intervention(key)] = [str(i) for i in (ids or ())]
    return out
