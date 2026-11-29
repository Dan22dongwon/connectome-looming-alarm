"""D444 A - 보정 자료(dev 432편 · v5c 합동 캡처 1536편)의 프레임별 GF 좌·우 창 발화를 뽑는다 (CPU, 병렬).

f3_alarm_timing.py · f3_fit_alarm.py와 **같은 경로**(인코더 v3 설정 · circuit_spike_series · per_frame_features · 80 ms).
평가 자료(E1 · D441 · D443)는 읽지 않는다.

    env -u PYTHONPATH .venv/bin/python scripts/d444_features.py --procs 24
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports/d444"
G = {}


def _init():
    from scripts import f3_closed_loop  # noqa: F401
    from src.encoder import features as fe
    from src.encoder.features import DEFAULT_SETTINGS
    from src.eval.compare import load_context

    ctx = load_context("dev", pilot_config=str(ROOT / "configs/F3_connectome.yaml"))
    settings = dict(DEFAULT_SETTINGS)
    settings.update(fe.CLOSED_LOOP_SETTINGS)
    gf = [str(x) for x in ctx.neurons.loc[(ctx.neurons["role"] == "output")
                                          & (ctx.neurons["cell_type"] == "DNp01"), "neuron_id"]]
    G.update(ctx=ctx, settings=settings, gf=gf)


def capture_one(clip):
    from scripts.f3_detect import circuit_spike_series
    from scripts.f3_fit_alarm import per_frame_features
    from src.encoder import features as fe
    from src.encoder.features import CameraIntrinsics

    ctx = G["ctx"]
    cam = CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0, fy=120.0, cx=79.5, cy=59.5, fps=50.0)
    rep = fe.encode_frames(fe.crop_for_closed_loop(np.load(ROOT / clip["path"])), camera=cam,
                           settings=G["settings"], clip_id=clip["clip_id"])
    spikes = circuit_spike_series(ctx, rep, ctx.edges, clip["clip_id"], G["gf"], 50.0)
    return clip["clip_id"], np.asarray(per_frame_features(spikes, G["gf"], rep.n_frames, 50.0, 80.0), np.float32)


def dev_one(cid):
    from scripts.f3_detect import circuit_spike_series
    from scripts.f3_fit_alarm import per_frame_features

    ctx = G["ctx"]
    rep = G["reports"][cid]
    fps = float(ctx.camera.fps)
    spikes = circuit_spike_series(ctx, rep, ctx.edges, cid, G["gf"], fps)
    return cid, np.asarray(per_frame_features(spikes, G["gf"], rep.n_frames, fps, 80.0), np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=24)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    _init()
    from src.eval.compare import encode_all

    ctx = G["ctx"]
    G["reports"] = encode_all(ctx)
    side = dict(zip(ctx.neurons["neuron_id"].astype(str), ctx.neurons["side"]))
    clip_ids = list(ctx.clip_ids)[:432]
    with Pool(a.procs) as pool:
        dev = dict(pool.map(dev_one, clip_ids, chunksize=4))
    fps = float(ctx.camera.fps)
    from scripts.f3_fit_alarm import frame_labels
    dev_meta = []
    for cid in clip_ids:
        o = ctx.oracle[cid]
        dev_meta.append({"clip_id": cid, "group": str(ctx.group_of[cid]),
                         "collision_time_s": o.get("collision_time_s"), "pre_roll_s": o.get("pre_roll_s"),
                         "azimuth_deg": o.get("azimuth_deg", o.get("bearing_deg")),
                         "keys": sorted(k for k in o.keys())[:20],
                         "labels": frame_labels(o, dev[cid].shape[0], fps)})
    np.savez_compressed(OUT / "dev_gf_features.npz", **{c: dev[c] for c in clip_ids})
    (OUT / "dev_meta.json").write_text(json.dumps({"gf_columns": [[g, side.get(g)] for g in G["gf"]],
                                                   "fps": fps, "clips": dev_meta}, ensure_ascii=False))
    print("dev 끝", round(time.monotonic() - t0), "s", flush=True)
    man = json.loads((ROOT / "data/derived/f3_capture_v5c_pooled/manifest_10ms.json").read_text(encoding="utf-8"))
    clips = man["clips"]
    with Pool(a.procs) as pool:
        cap = dict(pool.map(capture_one, clips, chunksize=8))
    np.savez_compressed(OUT / "capture_gf_features.npz", **cap)
    meta = [{k: c.get(k) for k in ("clip_id", "has_ball", "bearing_deg", "pre_steps", "flight_steps", "movement_state",
                                   "source_tag", "distance_m", "aim_dy")} for c in clips]
    (OUT / "capture_meta.json").write_text(json.dumps({"gf_columns": [[g, side.get(g)] for g in G["gf"]],
                                                       "fps": man["fps"], "clips": meta}, ensure_ascii=False))
    print("capture 끝", round(time.monotonic() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
