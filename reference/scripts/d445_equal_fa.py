"""D445 D - '같은 헛경보율'에서의 GF 대 TTC (보정 캡처 수준, CPU). 폐루프는 공통 예산(FA ≤ 0.10 등록 임계)만 쓰므로
실제로 같은 헛경보에서의 비교는 여기서만 한다. 보정 자료(v5c 합동 캡처)만 쓴다.

    env -u PYTHONPATH CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/d445_equal_fa.py --procs 30
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
G = {}


def _ttc(clip):
    from scripts.f3_detect import window_signal
    from src.baselines import ttc_integrator as ti
    from src.encoder import features as fe
    from src.encoder.features import CameraIntrinsics

    cam = CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0, fy=120.0, cx=79.5, cy=59.5, fps=50.0)
    rep = fe.encode_frames(fe.crop_for_closed_loop(np.load(ROOT / clip["path"])), camera=cam, settings=G["settings"],
                           clip_id=clip["clip_id"])
    times = ti.spike_times_ms(rep, {"half_saturation": 64.0}, seed=int(G["seed"]), edges=G["gf_in_edges"])
    return clip["clip_id"], np.asarray(window_signal({ti.OUTPUT_ID: times}, rep.n_frames, 50.0, 80.0), np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=30)
    a = ap.parse_args()
    from scripts.f3_detect import calibrate, first_crossing
    from src.encoder import features as fe
    from src.encoder.features import DEFAULT_SETTINGS
    from src.eval.compare import load_context

    ctx = load_context("dev", pilot_config=str(ROOT / "configs/F3_connectome.yaml"))
    gf = [str(x) for x in ctx.neurons.loc[(ctx.neurons["role"] == "output") & (ctx.neurons["cell_type"] == "DNp01"), "neuron_id"]]
    settings = dict(DEFAULT_SETTINGS)
    settings.update(fe.CLOSED_LOOP_SETTINGS)
    G.update(settings=settings, seed=ctx.pilot["seed"], gf_in_edges=ctx.edges[ctx.edges["post_id"].astype(str).isin(gf)])
    man = json.loads((ROOT / "data/derived/f3_capture_v5c_pooled/manifest_10ms.json").read_text())
    clips = man["clips"]
    with Pool(a.procs) as pool:
        ttc = dict(pool.map(_ttc, clips, chunksize=8))
    gfx = np.load(ROOT / "reports/d444/capture_gf_features.npz")
    regs = json.loads((ROOT / "reports/f3_alarm_decoders.json").read_text())["models"]
    g1 = json.loads((ROOT / "reports/d443/alarm_decoders_g1sym.json").read_text())["models"]["circuit_gf"]

    def prob(m, X):
        X = np.asarray(X, float)
        X = X[:, None] if X.ndim == 1 else X
        z = ((X - np.asarray(m["mean"])) / np.asarray(m["std"])) @ np.asarray(m["weights"]) + m["bias"]
        return 1 / (1 + np.exp(-np.clip(z, -60, 60)))
    scorers = {"G0": lambda c: prob(regs["circuit_gf"], gfx[c]), "G1sym": lambda c: prob(g1, gfx[c]),
               "TTC": lambda c: prob(regs["ttc_integrator"], ttc[c])}
    null = [c for c in clips if not c["has_ball"]]
    ball = [c for c in clips if c["has_ball"]]
    out = {}
    for name, sf in scorers.items():
        nulls = [sf(c["clip_id"]) for c in null]
        out[name] = {}
        for fa in (0.0, 0.01, 0.02, 0.043, 0.0885, 0.10):
            thr = calibrate(nulls, ceiling=fa, min_frames=2)
            real = sum(first_crossing(s, thr, 2) is not None for s in nulls) / len(nulls)
            L, R, n = [], [], 0
            for c in ball:
                f = first_crossing(sf(c["clip_id"]), thr, 2)
                lead = None if f is None else (c["pre_steps"] + c["flight_steps"] - f) / 50.0
                if lead is not None and lead > 0:
                    n += 1
                    (L if c["bearing_deg"] > 0 else R).append(lead)
            out[name][str(fa)] = {"threshold": float(thr), "realized_fa": real, "alarm_rate": n / len(ball),
                                  "lead_median": float(np.median(L + R)) if L + R else None,
                                  "lead_left": float(np.median(L)) if L else None, "lead_right": float(np.median(R)) if R else None,
                                  "frac_lead_ge_0.43_all_balls": sum(1 for x in L + R if x >= 0.43) / len(ball)}
        print(name, {fa: (round(v["realized_fa"], 3), round(v["alarm_rate"], 3), v["lead_median"]) for fa, v in out[name].items()}, flush=True)
    (ROOT / "reports/d445/equal_fa_capture.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
