"""[확실] Render the Robot-dodge runs with the real Unitree G1 appearance (video only; no simulation).

For every precomputed run (data/lab_gallery/index.json) and every condition, read the run's own per-step record
(<arm>.npz: root position/orientation, 37 joint angles, ball position, hit flag) and draw the G1 visual meshes of
the research asset (g1.usd) placed by forward kinematics, with the research CPU renderer used for the D435/D445
videos (`scripts/d434_g1_visual_check.py`, `d435_realbody_video.py`, `d444_gf_video.py`, imported read-only).
No interpolation or smoothing: one frame per recorded 20 ms policy step.

Check before rendering (D435 rule): FK link positions must match the recorded simulator body positions
(`body_pos`) within 1e-3 m for every frame, or the run is not rendered.

    env -u PYTHONPATH CUDA_VISIBLE_DEVICES= ~/miniforge3/envs/isaac_env/bin/python lab/backend/render_gallery_video.py
Output: data/lab_gallery/<run_id>/<arm>.mp4 and render_check.json (the run folders are re-hashed by
scripts/build_gallery.py --rehash).
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import research_link as rl  # noqa: E402

sys.path.insert(0, str(rl.RESEARCH_ROOT / "scripts"))
import d434_g1_visual_check as vc   # noqa: E402
import d435_realbody_video as rb    # noqa: E402
import d444_gf_video as gv          # noqa: E402

ROOT = HERE.parents[1]
GAL = ROOT / "data" / "lab_gallery"
ARMS = ("G0", "G1sym", "TTC_d321")
W, H, FOV = 720, 540, 50.0
TOL_M = 1e-3
_G: dict = {}


def joint_names() -> list[str]:
    eng = json.loads((ROOT / "output" / "lab_runs" / "_engine.json").read_text(encoding="utf-8"))
    return eng["joint_names"]


def _init():
    links, joints, vis, _ = rb.load_assets()
    _G.update(links=links, joints=joints, vis=vis, jn=joint_names())


def pose_at(rec, k):
    x, y, z, w = rec["root_quat"][k]
    root_w = vc.T(vc.quat_wxyz_to_R(w, x, y, z), rec["root_pos"][k].astype(float))
    return vc.fk(_G["links"], _G["joints"], root_w, dict(zip(_G["jn"], rec["joint_pos"][k].astype(float))))


def camera(rec, bearing):
    x, y, z, w = rec["root_quat"][0]
    R = vc.quat_wxyz_to_R(w, x, y, z)
    yaw = math.atan2(R[1, 0], R[0, 0])
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    r0 = rec["root_pos"][0].astype(float)
    side = 1.0 if bearing >= 0 else -1.0          # look over the shoulder away from the ball, so the ball stays in view
    eye = r0 - fwd * 2.6 - left * side * 1.4 + np.array([0, 0, 1.3])
    tgt = r0 + fwd * 0.6 + np.array([0, 0, 0.45])
    return eye, tgt


def check(job):
    run_id, arm, body_names = job
    rec = dict(np.load(GAL / run_id / f"{arm}.npz"))
    worst, worst_name = 0.0, None
    for k in range(rec["root_pos"].shape[0]):
        pose = pose_at(rec, k)
        for i, name in enumerate(body_names):
            if name in pose:
                e = float(np.linalg.norm(pose[name][:3, 3] - rec["body_pos"][k, i]))
                if e > worst:
                    worst, worst_name = e, name
    return run_id, arm, worst, worst_name


def frame(job):
    run_id, arm, k, eye, tgt, hit_after = job
    rec = _G.setdefault((run_id, arm), dict(np.load(GAL / run_id / f"{arm}.npz")))
    V, F, C = vc.world_tris(_G["vis"], pose_at(rec, k))
    bp = rec["ball_pos"][k].astype(float)
    if bp[2] > -1.0 and np.linalg.norm(bp[:2] - rec["root_pos"][k, :2]) < 20:
        col = (0.85, 0.15, 0.12) if hit_after else (0.98, 0.62, 0.05)
        V = np.vstack([V, gv.BV + bp])
        F = np.vstack([F, gv.BF + (len(V) - len(gv.BV))])
        C = np.vstack([C, np.tile(col, (len(gv.BF), 1))])
    return run_id, arm, k, rb.render_frame(V, F, C, np.array(eye), np.array(tgt), W, H, FOV).tobytes()


def main() -> int:
    t0 = time.monotonic()
    index = json.loads((GAL / "index.json").read_text(encoding="utf-8"))
    body_names = json.loads((GAL / index["runs"][0]["run_id"] / "run.json").read_text(encoding="utf-8"))["result"]["engine"]["body_names"]
    jobs = [(e["run_id"], a, body_names) for e in index["runs"] for a in ARMS if a in e["summary"]]
    with mp.get_context("fork").Pool(30, initializer=_init) as pool:
        checks = pool.map(check, jobs)
    bad = [c for c in checks if c[2] > TOL_M]
    report = {"tolerance_m": TOL_M, "max_link_err_m": max(c[2] for c in checks),
              "per_run": [{"run_id": r, "arm": a, "max_link_err_m": e, "link": n} for r, a, e, n in checks]}
    print("FK vs recorded body positions: max", report["max_link_err_m"], flush=True)
    if bad:
        (GAL / "render_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        print("STOP: FK does not reproduce the recorded bodies", bad[:3])
        return 1
    from PIL import Image
    fjobs, meta = [], {}
    for e in index["runs"]:
        for a in [x for x in ARMS if x in e["summary"]]:
            rec = np.load(GAL / e["run_id"] / f"{a}.npz")
            eye, tgt = camera(rec, e["bearing_deg"])
            hit = rec["hit"] > 0.5
            fh = int(np.argmax(hit)) if hit.any() else None
            T = rec["root_pos"].shape[0]
            meta[(e["run_id"], a)] = T
            fjobs += [(e["run_id"], a, k, eye.tolist(), tgt.tolist(), fh is not None and k >= fh) for k in range(T)]
    frames: dict = {}
    with mp.get_context("fork").Pool(30, initializer=_init) as pool:
        for run_id, a, k, raw in pool.imap_unordered(frame, fjobs, chunksize=8):
            frames.setdefault((run_id, a), {})[k] = raw
            fr = frames[(run_id, a)]
            if len(fr) == meta[(run_id, a)]:
                gv.write([Image.frombytes("RGB", (W, H), fr[i]) for i in range(len(fr))], GAL / run_id / f"{a}.mp4")
                del frames[(run_id, a)]
                print("wrote", run_id, a, flush=True)
    report.update(frames=len(fjobs), size=[W, H], fps=50, wall_s=round(time.monotonic() - t0, 1),
                  renderer="research CPU renderer (d434 FK + d435 render_frame + d444 ball/encoder), g1.usd visual meshes")
    (GAL / "render_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("max_link_err_m", "frames", "wall_s")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
