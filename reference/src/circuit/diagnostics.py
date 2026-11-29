"""Path A: does the extracted wiring carry anything to the output neuron?

[확실] This is a wiring diagnostic, nothing else. A constant Poisson drive on
the seed neurons is not a looming stimulus, so a result here must never be
reported as video-detection performance (guide Step 3: "이 결과를 영상 성능으로
부르지 마"). Video-driven evaluation is path B (Step 6, `src/eval/e0.py`).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd
from brian2 import Hz, ms

from src.circuit import params as cp
from src.circuit.adapted import DT_DEFAULT, PoissonDrive, build_network

PATH_A_LABEL = "path A - wiring diagnostic, not a detection measurement"


def path_a_diagnostic(
    neurons: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    seed_roles: Sequence[str] = ("seed",),
    output_roles: Sequence[str] = ("output",),
    rate: Any = None,
    duration: Any = 1000 * ms,
    dt: Any = DT_DEFAULT,
    rng_seed: int = 0,
    params: Mapping[str, Any] | None = None,
    unknown_sign: str = "zero",
) -> dict[str, Any]:
    """Drive the seed neurons with constant Poisson input and count output spikes.

    Returns the per-neuron spike counts and rates, plus whether the output
    neurons spiked at all. `rate` defaults to the upstream `r_poi`.
    """
    p = dict(params if params is not None else cp.upstream_params())
    rate = rate if rate is not None else p["r_poi"]

    ids = [str(x) for x in neurons["neuron_id"]]
    seed_ids = [str(x) for x in neurons.loc[neurons["role"].isin(list(seed_roles)), "neuron_id"]]
    output_ids = [str(x) for x in neurons.loc[neurons["role"].isin(list(output_roles)), "neuron_id"]]
    if not seed_ids:
        raise ValueError("no neuron has a seed role; nothing to drive")
    if not output_ids:
        raise ValueError("no neuron has an output role; nothing to diagnose")

    keep = edges.loc[edges["pre_id"].astype(str).isin(ids) & edges["post_id"].astype(str).isin(ids)]
    sim = build_network(
        ids,
        keep.reset_index(drop=True),
        params=p,
        dt=dt,
        drives=[PoissonDrive(neuron_ids=seed_ids, rate=rate)],
        unknown_sign=unknown_sign,
        rng_seed=rng_seed,
    )
    sim.run(duration)

    counts = sim.spike_counts()
    rates = sim.rates_hz(duration)
    output_counts = {i: counts[i] for i in output_ids}
    return {
        "label": PATH_A_LABEL,
        "interpretation": (
            "[확실] seed neurons are driven by a constant Poisson process; this "
            "says whether the extracted graph conducts to the output neuron, "
            "and nothing about looming detection"
        ),
        "drive": {"rate_Hz": float(rate / Hz), "neuron_ids": seed_ids, "duration_ms": float(duration / ms)},
        "dt_ms": float(dt / ms),
        "rng_seed": rng_seed,
        "n_neurons": len(ids),
        "n_edges": int(len(keep)),
        "spike_counts": counts,
        "rates_hz": rates,
        "output_spike_counts": output_counts,
        "output_spiked": any(v > 0 for v in output_counts.values()),
        "weights": sim.build_report["weights"],
    }


def dt_comparison(
    neurons: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    dts: Sequence[Any] = (0.1 * ms, 0.05 * ms),
    **kwargs,
) -> pd.DataFrame:
    """Run the diagnostic at several dt values and tabulate the difference."""
    rows = []
    for dt in dts:
        result = path_a_diagnostic(neurons, edges, dt=dt, **kwargs)
        rows.append(
            {
                "dt_ms": result["dt_ms"],
                "n_output_spikes": sum(result["output_spike_counts"].values()),
                "output_spiked": result["output_spiked"],
                "total_spikes": sum(result["spike_counts"].values()),
            }
        )
    return pd.DataFrame(rows)
