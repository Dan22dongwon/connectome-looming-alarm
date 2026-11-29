"""[확실] Diagnostic replay of the exact camera crops a live run fed to the detector worker.

Runs under the research repository's `.venv` (brian2, pandas). It builds the **same**
`ClosedLoopSignal` that `scripts/f3_detector_worker.py` builds (`build_signal`, same arm files,
same seed, same first-episode RNG stream) and feeds it the crops recorded during the live
Isaac run, one per policy step. It only *observes* intermediate values that the live worker
does not send over its pipe:

* LC4 / LPLC2 input rates per hemisphere (Hz, summed over cells) - recomputed with the
  research `frame_rates` from the encoder features of that same step;
* instantaneous GF window spike counts per hemisphere (the decoder input), before the
  causal running maximum that the live diagnostics report.

The replay is a diagnostic, not the decision path: decisions shown in the lab are the live
worker's. The replay is accepted only if its alarm score and latch sequences match the live
ones (`agreement` block); otherwise the lab labels the replay as not matching.

    env -u PYTHONPATH <research>/.venv/bin/python -I -B gf_replay.py <in.npz> <setup.json> <out.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    in_npz, setup_json, out_json = (Path(a) for a in argv[1:4])
    setup = json.loads(setup_json.read_text(encoding="utf-8"))
    research = Path(setup["research_root"])
    sys.path.insert(0, str(research))
    sys.path.insert(0, str(research / "scripts"))
    import numpy as np

    from scripts.f3_detector_worker import _FakeEnv, build_signal
    from src.encoder.streaming import frame_rates

    rec = np.load(in_npz)
    crops = rec["crops"]                        # (T, rows, cols) uint8 - what the worker saw
    sig, holder, report = build_signal(setup["worker_setup"])
    captured: dict = {}
    original = sig.detector_values

    def observe():
        values, direction, features = original()
        captured["values"] = np.asarray(values, dtype=float).copy()
        captured["features"] = features
        return values, direction, features

    sig.detector_values = observe               # observation only; return values untouched
    env = _FakeEnv(1)
    # [확실] crops[0] is the reset frame the live worker received before policy step 0; it is fed
    # but not reported, so reported index k = policy step k (same as the live record)
    T = int(crops.shape[0]) - 1
    rows = getattr(sig, "input_rows", []) or []
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        if r.get("cell_type") in ("LC4", "LPLC2") and r.get("side") in ("left", "right"):
            groups.setdefault(f"{r['cell_type']}_{r['side']}", []).append(i)
    sides = list(getattr(sig, "_cell_sides", None) or [])
    out = {"score": [], "latched": [], "side": [], "gf_left": [], "gf_right": [], "inputs": {k: [] for k in sorted(groups)},
           "ttc_rate": [], "detected": [], "size_deg": [], "azimuth_deg": []}
    mapping = sig.context.pilot["mapping"] if getattr(sig, "context", None) is not None else None
    for t in range(-1, T):
        holder["frames"] = np.ascontiguousarray(crops[t + 1][None])
        alarm, direction = sig(env, 0)
        if t < 0:
            continue
        d = sig.last_diagnostics
        out["score"].append(float(d["score"][0]))
        out["latched"].append(bool(d["latched"][0]))
        out["side"].append(float(direction[0][1]))
        out["detected"].append(bool(d["detected"][0]))
        out["size_deg"].append(d["size_deg"][0])
        out["azimuth_deg"].append(d["azimuth_deg"][0])
        v = captured["values"][0]
        if setup["worker_setup"]["detector"] == "circuit_gf" and len(sides) == v.shape[0]:
            out["gf_left"].append(float(sum(v[i] for i, s in enumerate(sides) if s == "left")))
            out["gf_right"].append(float(sum(v[i] for i, s in enumerate(sides) if s == "right")))
        else:
            out["gf_left"].append(None)
            out["gf_right"].append(None)
            out["ttc_rate"].append(float(v.sum()))
        if mapping is not None and groups:
            rates = frame_rates(captured["features"][0], rows, mapping)
            for k, idx in groups.items():
                out["inputs"][k].append(round(float(rates[idx].sum()), 3))
    live_score = rec["score"].astype(float)
    live_alarm = rec["alarm"].astype(float) > 0.5
    rs = np.asarray(out["score"])
    rl = np.asarray(out["latched"])
    out["agreement"] = {
        "steps": T,
        "score_max_abs_diff": float(np.max(np.abs(rs - live_score))) if T else None,
        "latch_steps_differing": int(np.sum(rl != live_alarm)),
        # [확실] the live score is rounded to 5 decimals on the worker side (f3_closed_loop)
        "match": bool(T and np.max(np.abs(rs - live_score)) <= 1e-4 and np.sum(rl != live_alarm) == 0),
    }
    out["cell_sides"] = sides
    out["input_groups"] = {k: len(v) for k, v in groups.items()}
    out["calibration"] = report.get("calibration")
    out["graph_hash"] = report.get("graph_hash")
    out["threshold"] = float(sig.threshold)
    out["min_frames"] = int(sig.min_frames)
    out_json.write_text(json.dumps(out, ensure_ascii=False, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
