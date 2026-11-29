"""[확실] Build the static Interactive Replay data from the archived D450 episode records.

Input  : data/d4{50,52}_episodes.csv + data/recorded_npz/d4{50,52}_main/*.npz (archived, unchanged)
Output : data/replay/<run>/index.json and one ball_b<block>_e<env>.json per ball (all three arms)

Nothing is simulated. Every number is copied from the archived per-step records (20 ms) and only
quantised for size (positions in mm, yaw in 0.01°, score ×1e4, command in cm/s). Outcomes come
from the registered `hit_record` column. The output is deterministic, so `--check` regenerates it in
memory and compares bytes (used by tests/test_lab.py).

    python3 scripts/build_replay.py            # write
    python3 scripts/build_replay.py --check    # verify committed files
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"d450": {"n_balls": 256, "title": "D450 registered confirmation run (256 balls × G0/G1sym/TTC)",
                 "seed": "20261201 (registered plan)"},
        "d452": {"n_balls": 192, "title": "D452 registered mirror-pair run (96 mirror pairs = 192 balls × G0/G1sym/TTC)",
                 "seed": "fixed by the D452 registered plan"}}
ARMS = ("G0", "G1sym", "TTC_d321")
DT = 0.02
#: [확실] alarm thresholds of each arm, as published in this repository (checked against the research
#: calibration files by tests/test_lab.py when the research checkout is present)
THRESHOLDS = {"G0": {"value": 0.210976, "source": "reference/results/f4/f4_g1sym_cpu_d443.json"},
              "G1sym": {"value": 0.201467, "source": "reference/results/f4/f4_g1sym_cpu_d443.json"},
              "TTC_d321": {"value": 0.388309, "source": "reference/scripts/f4_d446_plan.py"}}
SPEED, DISTANCE, FLIGHT = 10.0, 6.0, 0.6         # f4_v3_plan (D450 fixed launch)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def yaw(q) -> np.ndarray:
    q = np.asarray(q, float)                        # x, y, z, w (Isaac Lab xyzw convention used in the records)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"


def build(run: str = "d450") -> dict[str, str]:
    CSV = ROOT / "data" / f"{run}_episodes.csv"
    rows = list(csv.DictReader(CSV.open(encoding="utf-8")))
    balls: dict[tuple[int, int], dict] = {}
    for r in rows:
        if r["run"] != run or r["has_ball"] != "1" or r["arm"] not in ARMS:
            continue
        key = (int(r["block"]), int(r["env"]))
        b = balls.setdefault(key, {"block": key[0], "env": key[1], "bearing_deg": float(r["bearing_deg"]),
                                   "aim_dy_m": float(r["aim_dy_m"]), "launch_step": int(r["launch_step"]),
                                   "stratum": int(r["stratum"]), "type": r["type"], "side": r["side"],
                                   "pair": r.get("pair") or None, "arms": {}})
        # the same ball must be identical across arms (registered plan); refuse otherwise
        for k, v in (("bearing_deg", float(r["bearing_deg"])), ("aim_dy_m", float(r["aim_dy_m"])),
                     ("launch_step", int(r["launch_step"]))):
            if b[k] != v:
                raise SystemExit(f"ball {key} differs across arms in {k}: {b[k]} vs {v}")
        b["arms"][r["arm"]] = {"ep": int(r["ep"]), "hit": int(r["hit_record"]),
                               "first_alarm_step": None if r["first_alarm_step"] == "" else int(r["first_alarm_step"]),
                               "lead_s": None if r["lead_s"] == "" else float(r["lead_s"]),
                               "npz": f"data/recorded_npz/{run}_main/" + Path(r["npz"]).name}
    want = RUNS[run]["n_balls"]
    if len(balls) != want or any(set(b["arms"]) != set(ARMS) for b in balls.values()):
        raise SystemExit(f"expected {want} balls × 3 arms, got {len(balls)}")
    cache: dict[str, dict] = {}

    def load(rel: str) -> dict:
        if rel not in cache:
            p = ROOT / rel
            with np.load(p) as z:
                cache[rel] = {k: z[k] for k in z.files} | {"_sha256": sha(p)}
        return cache[rel]

    files: dict[str, str] = {}
    index = []
    speeds, dists = [], []
    for (block, env), b in sorted(balls.items()):
        arms_out = {}
        for arm in ARMS:
            a = b["arms"][arm]
            z = load(a["npz"])
            ls = b["launch_step"]
            root = z["root_pos"][:, env].astype(float)
            ref = root[min(ls, len(root) - 1)].copy()
            ball = z["ball_pos"][:, env].astype(float)
            in_scene = np.linalg.norm(ball[:, :2] - ref[:2], axis=1) < 30.0      # parked ball is ~70 m away
            # [확실] measured, not assumed: horizontal speed over the first two flight steps and the
            # start point's distance from the aim point (root at launch + aim offset along the lateral axis)
            if in_scene[ls] and in_scene[ls + 2]:
                v = np.linalg.norm(ball[ls + 2, :2] - ball[ls, :2]) / (2 * DT)
                speeds.append(v)
                yw = float(yaw(z["root_quat"][ls, env]))
                aim = ref[:2] + b["aim_dy_m"] * np.array([-math.sin(yw), math.cos(yw)])
                dists.append(float(np.linalg.norm(ball[ls, :2] - aim)) + v * DT)
            arms_out[arm] = {
                "outcome": "hit" if a["hit"] else "avoid", "first_alarm_step": a["first_alarm_step"], "lead_s": a["lead_s"],
                "source": {"npz": a["npz"], "sha256": z["_sha256"], "env": env, "ep": a["ep"]},
                "ref_z_mm": int(round(ref[2] * 1000)),
                "root_mm": np.rint((root - ref) * 1000).astype(int).tolist(),
                "yaw_cdeg": np.rint(np.degrees(yaw(z["root_quat"][:, env])) * 100).astype(int).tolist(),
                "ball_mm": [None if not s else v for s, v in zip(in_scene.tolist(), np.rint((ball - ref) * 1000).astype(int).tolist())],
                "score_e4": np.rint(z["score"][:, env].astype(float) * 1e4).astype(int).tolist(),
                "alarm": (z["alarm"][:, env] > 0.5).astype(int).tolist(),
                "side": np.sign(z["side"][:, env]).astype(int).tolist(),
                "cmd_cms": np.rint(z["cmd_vy"][:, env].astype(float) * 100).astype(int).tolist(),
                "hit": (z["hit"][:, env] > 0.5).astype(int).tolist(),
                "fell": int(bool((z["fell"][:, env] > 0.5).any())),
            }
        name = f"ball_b{block}_e{env}.json"
        rec = {"kind": f"recorded {run.upper()} episode (registered experiment data), not a new computation", "run": run,
               "dt_s": DT, "speed_m_s": SPEED, "distance_m": DISTANCE, "flight_s": FLIGHT,
               "frame": "world axes, origin = robot root at the launch step; mm",
               **{k: b[k] for k in ("block", "env", "bearing_deg", "aim_dy_m", "launch_step", "stratum", "type", "side", "pair")},
               "arms": arms_out}
        files[name] = dumps(rec)
        index.append({**{k: b[k] for k in ("block", "env", "bearing_deg", "aim_dy_m", "launch_step", "stratum", "type", "side", "pair")},
                      "file": name, "outcomes": {arm: arms_out[arm]["outcome"] for arm in ARMS},
                      "lead_s": {arm: arms_out[arm]["lead_s"] for arm in ARMS}})
    totals = {arm: sum(1 for r in index if r["outcomes"][arm] == "avoid") for arm in ARMS}
    sp, ds = np.asarray(speeds), np.asarray(dists)
    if abs(np.median(sp) - SPEED) > 0.05 or abs(np.median(ds) - DISTANCE) > 0.05:
        raise SystemExit(f"{run}: measured speed {np.median(sp):.3f} / distance {np.median(ds):.3f} differ from 10 m/s / 6 m")
    bear = [abs(r["bearing_deg"]) for r in index]
    files["index.json"] = dumps({
        "kind": f"Interactive Replay index of the {RUNS[run]['title']}", "run": run,
        "supported_conditions": {"speed_m_s": SPEED, "distance_m": DISTANCE, "aim_abs_m": 0.15,
                                 "bearing_abs_deg": [0.25, 26.0] if run == "d450" else [round(min(bear), 4), round(max(bear), 4)],
                                 "launch_s": [1.0, 1.5],
                                 "coupling": ("aim on the approach side; frontal band |bearing| < 5° has both aim signs" if run == "d450"
                                              else "aim on the approach side (no frontal band in D452)"),
                                 "seed": RUNS[run]["seed"] + "; not selectable"},
        "measured_from_records": {"speed_m_s_median": round(float(np.median(sp)), 4), "speed_m_s_range": [round(float(sp.min()), 4), round(float(sp.max()), 4)],
                                  "distance_m_median": round(float(np.median(ds)), 4), "n": int(len(sp))},
        "avoid_totals": totals, "n_balls": len(index), "thresholds": THRESHOLDS,
        "not_recorded": ["camera crops (what the detector saw)", "instantaneous LC4/LPLC2 and GF spike counts",
                         "body link positions (only root pose and joint angles were stored)"],
        "sources": {"csv": f"data/{run}_episodes.csv", "csv_sha256": sha(CSV)},
        "balls": index})
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    ok = True
    for run in RUNS:
        ok &= emit(run, build(run), args.check)
    return 0 if ok else 1


def emit(run: str, files: dict[str, str], check: bool) -> bool:
    OUT = ROOT / "data" / "replay" / run
    if check:
        bad = [n for n, text in files.items() if not (OUT / n).is_file() or (OUT / n).read_text(encoding="utf-8") != text]
        extra = sorted(p.name for p in OUT.glob("*.json") if p.name not in files) if OUT.is_dir() else []
        print(json.dumps({"run": run, "status": "PASS" if not bad and not extra else "FAIL", "files": len(files),
                          "differs": bad[:10], "extra": extra}))
        return not bad and not extra
    OUT.mkdir(parents=True, exist_ok=True)
    for n, text in files.items():
        (OUT / n).write_text(text, encoding="utf-8")
    size = sum(len(t.encode()) for t in files.values())
    print(json.dumps({"run": run, "status": "written", "files": len(files), "bytes": size}))
    return True


if __name__ == "__main__":
    sys.exit(main())
