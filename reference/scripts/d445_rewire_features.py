"""D445 A - 원 GF 회로와 재배선 대조 20개의 GF 두 세포 프레임별 창 발화 (CPU, 병렬). 기존 신경 출력·원시 자료는 읽기만 한다.

회로(간선)는 `f3_closed_loop.ClosedLoopSignal`과 **같은 규칙**으로 만든다:
shuffled = shuffle_edges(seed) · keepw = shuffle_edges(seed, permute_weights=False) ·
hemi = shuffle_edges_within_hemisphere(seed, scope=LC4·LPLC2) · gfio = swap_gf_inputs_across_hemisphere(gf_ids, seed).
자료: dev 432편(적합용) · v5c 합동 캡처 1536편(임계 보정용) · E1 영상 80클립(**평가 전용**, 보정에 쓰지 않는다).

    env -u PYTHONPATH .venv/bin/python scripts/d445_rewire_features.py --procs 30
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
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "reports/d445/features"
CIRCUITS = (["circuit_gf"] + [f"circuit_shuffled_gf_s{i}" for i in range(1, 6)]
            + [f"circuit_keepw_gf_s{i}" for i in range(1, 6)] + [f"circuit_hemi_gf_s{i}" for i in range(1, 6)]
            + [f"circuit_gfio_gf_s{i}" for i in range(1, 6)])
G = {}


def edges_for(name, ctx, gf_ids):
    from src.connectome import shuffle as shuf

    if name == "circuit_gf":
        return ctx.edges
    fam, seed = name.rsplit("_s", 1)
    seed = int(seed)
    if fam == "circuit_shuffled_gf":
        return shuf.shuffle_edges(ctx.edges, seed=seed)[0]
    if fam == "circuit_keepw_gf":
        return shuf.shuffle_edges(ctx.edges, seed=seed, permute_weights=False)[0]
    if fam == "circuit_hemi_gf":
        return shuf.shuffle_edges_within_hemisphere(ctx.edges, seed=seed, scope_pre_types=("LC4", "LPLC2"))[0]
    if fam == "circuit_gfio_gf":
        from src.connectome import shuffle_gfio as sgf
        return sgf.swap_gf_inputs_across_hemisphere(ctx.edges, gf_ids, seed)[0]
    raise KeyError(name)


def job(args):
    name, kind, key = args
    from scripts.f3_detect import circuit_spike_series
    from scripts.f3_fit_alarm import per_frame_features

    ctx, gf = G["ctx"], G["gf"]
    if name not in G["edges"]:
        G["edges"][name] = edges_for(name, ctx, gf)
    rep = G["reports"][kind][key]
    fps = G["fps"][kind]
    spikes = circuit_spike_series(ctx, rep, G["edges"][name], key, gf, fps)
    return name, kind, key, np.asarray(per_frame_features(spikes, gf, rep.n_frames, fps, 80.0), np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=30)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    from src.encoder import features as fe
    from src.encoder.features import DEFAULT_SETTINGS, CameraIntrinsics
    from src.eval.compare import encode_all, load_context
    from d440_gf_replay import to_gray_u8

    ctx = load_context("dev", pilot_config=str(ROOT / "configs/F3_connectome.yaml"))
    gf = [str(x) for x in ctx.neurons.loc[(ctx.neurons["role"] == "output") & (ctx.neurons["cell_type"] == "DNp01"), "neuron_id"]]
    settings = dict(DEFAULT_SETTINGS)
    settings.update(fe.CLOSED_LOOP_SETTINGS)
    cam = CameraIntrinsics(width=160, height=fe.CLOSED_LOOP_ROWS, fx=120.0, fy=120.0, cx=79.5, cy=59.5, fps=50.0)
    dev_ids = list(ctx.clip_ids)[:432]
    allrep = encode_all(ctx)
    reports = {"dev": {c: allrep[c] for c in dev_ids}, "capture": {}, "e1": {}}
    man = json.loads((ROOT / "data/derived/f3_capture_v5c_pooled/manifest_10ms.json").read_text())
    for c in man["clips"]:
        reports["capture"][c["clip_id"]] = fe.encode_frames(fe.crop_for_closed_loop(np.load(ROOT / c["path"])),
                                                            camera=cam, settings=settings, clip_id=c["clip_id"])
    raw = json.loads((ROOT / "reports/d439/e1_raw_main.json").read_text())
    plans = {int(k): v for k, v in raw["plans"].items()}
    ball = np.load(ROOT / raw["frames_dir"] / "ball_rounds.npz")
    e1_meta = []
    for k in range(len(raw["order"])):
        g = fe.crop_for_closed_loop(to_gray_u8(ball[f"k{k}"]))
        for e in range(g.shape[1]):
            cid = f"e1_k{k}_env{e}"
            reports["e1"][cid] = fe.encode_frames(np.ascontiguousarray(g[:, e]), camera=cam, settings=settings, clip_id=cid)
            e1_meta.append({"clip_id": cid, "bearing_deg": plans[k][e]["bearing_deg"], "k": k, "env": e})
    G.update(ctx=ctx, gf=gf, reports=reports, edges={}, fps={"dev": float(ctx.camera.fps), "capture": 50.0, "e1": 50.0})
    print("인코딩 끝", round(time.monotonic() - t0), "s", flush=True)
    jobs = [(n, kind, key) for n in CIRCUITS for kind in ("dev", "capture", "e1") for key in reports[kind]]
    res = {}
    with Pool(a.procs) as pool:
        for i, (n, kind, key, x) in enumerate(pool.imap_unordered(job, jobs, chunksize=4)):
            res.setdefault((n, kind), {})[key] = x
            if i % 5000 == 0:
                print(f"  {i}/{len(jobs)} {time.monotonic() - t0:.0f}s", flush=True)
    for (n, kind), d in res.items():
        np.savez_compressed(OUT / f"{n}__{kind}.npz", **d)
    side = dict(zip(ctx.neurons["neuron_id"].astype(str), ctx.neurons["side"]))
    (OUT / "meta.json").write_text(json.dumps({"circuits": CIRCUITS, "gf_columns": [[g, side.get(g)] for g in gf],
                                               "e1": {"seed": raw["setup"].get("seed"), "clips": e1_meta,
                                                      "launch_off": int(round(raw["setup"]["e1_schedule"]["launch_at_s"] / 0.02)),
                                                      "flight_s": raw["setup"]["e1_schedule"]["flight_s"]},
                                               "runtime_s": time.monotonic() - t0}, ensure_ascii=False))
    print("끝", round(time.monotonic() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
