"""[확실] Publish the precomputed real-computation runs ("Robot dodge gallery") as static files.

Input  : output/lab_runs/_gallery_grid.json and the run folders it names (written by the local lab server,
         lab/backend/lab_server.py, on the machine that has Isaac Lab and the frozen research checkout)
Output : data/lab_gallery/index.json
         data/lab_gallery/<run_id>/run.json        config + per-arm result, body positions, signals (no crops)
         data/lab_gallery/<run_id>/crops.json      head-camera crops fed to the worker (loaded on demand)
         data/lab_gallery/<run_id>/<arm>.npz       raw per-step record of each arm, copied unchanged

Nothing is simulated or edited here. Each run is one real execution of the full loop (RTX camera → LC4/LPLC2 →
GF circuit or TTC integrator → alarm decoder → L4 command → R0clip policy → PhysX contact). Values are only
rounded for size, and absolute local paths are replaced by repository-relative ones. The source run folders are
not public; the index records the SHA-256 of every published file so `--verify` can check them.

    python3 scripts/build_gallery.py             # write (needs output/lab_runs)
    python3 scripts/build_gallery.py --verify    # check published files against the index (no sources needed)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "output" / "lab_runs"
OUT = ROOT / "data" / "lab_gallery"
ARMS = ("G0", "G1sym", "TTC_d321")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"


def scrub(x, research_root: str):
    """Round floats and replace the local research path (never publish /home/... paths)."""
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, str):
        if research_root and x.startswith(research_root):
            return "connectome_pilot" + x[len(research_root):]
        if x.startswith(("/home/", "/tmp/", "/root/")):
            return "<local path omitted>"
        return x
    if isinstance(x, list):
        return [scrub(v, research_root) for v in x]
    if isinstance(x, dict):
        return {k: scrub(v, research_root) for k, v in x.items()}
    return x


def build(grid_file: Path = SRC / "_gallery_grid.json") -> None:
    grid = json.loads(grid_file.read_text(encoding="utf-8"))
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    entries = []
    for g in sorted(grid, key=lambda r: (r["bearing_deg"], r["aim_dy_m"])):
        rid = g["run_id"]
        src = SRC / rid
        config = json.loads((src / "config.json").read_text(encoding="utf-8"))
        result = json.loads((src / "result.json").read_text(encoding="utf-8"))
        status = json.loads((src / "status.json").read_text(encoding="utf-8"))
        assert status["state"] == "engine_done", rid
        root = config["research"]["root"]
        config["research"]["root"] = "connectome_pilot (frozen checkout, not public)"
        config.pop("rerun", None)
        dst = OUT / rid
        dst.mkdir()
        crops, summary = {}, {}
        for a in result["arms"]:
            s = a.get("series")
            if s is None:
                continue
            crops[a["arm"]] = s.pop("crops", None)
            a["series"] = s
            ev = a.get("events") or {}
            summary[a["arm"]] = {"hit": bool(a["hit"]), "fell": bool(a.get("fell")), "t_alarm_s": ev.get("t_alarm_s"),
                                 "lead_s": ev.get("lead_s"), "replay_match": bool((a.get("replay_agreement") or {}).get("match"))}
            shutil.copy2(src / f"{a['arm']}.npz", dst / f"{a['arm']}.npz")
        body = scrub({"run_id": rid, "config": config, "status": {"state": status["state"]}, "result": result}, root)
        (dst / "run.json").write_text(dumps(body), encoding="utf-8")
        (dst / "crops.json").write_text(dumps(crops), encoding="utf-8")
        files = {p.name: sha(p) for p in sorted(dst.iterdir())}
        req = config["request"]
        entries.append({"run_id": rid, "bearing_deg": req["bearing_deg"], "aim_dy_m": req["aim_dy_m"],
                        "distance_m": req["distance_m"], "speed_m_s": req["speed_m_s"], "launch_s": req["launch_s"],
                        "seed": req["seed"], "created_at": config["created_at"], "inside_d450_envelope": config["envelope"]["inside_d450_envelope"],
                        "summary": summary, "files": files})
    index = {"kind": "precomputed real computation (exploratory, not a registered experiment)",
             "computation": "real: Isaac Lab physics + research GF/TTC worker + R0clip policy, run once per setting on the authors' machine",
             "research_head": json.loads((SRC / grid[0]["run_id"] / "config.json").read_text(encoding="utf-8"))["research"]["head"],
             "bearings_deg": sorted({e["bearing_deg"] for e in entries}), "aims_m": sorted({e["aim_dy_m"] for e in entries}),
             "fixed": {"distance_m": 6.0, "speed_m_s": 10.0, "launch_s": 1.2, "seed": 20261130},
             "conditions": sorted({a for e in entries for a in e["summary"]}),
             "reproducibility": "Physics and neural noise repeat for the same seed; RTX camera frames of the moving ball do not, so the alarm can shift by a few steps and an outcome near the threshold can change on a re-run. Each setting here is one run.",
             "runs": entries}
    (OUT / "index.json").write_text(dumps(index), encoding="utf-8")
    print(f"wrote {len(entries)} runs to {OUT.relative_to(ROOT)}")


def rehash() -> None:
    """Refresh the per-file SHA-256 list after videos are added (lab/backend/render_gallery_video.py)."""
    index = json.loads((OUT / "index.json").read_text(encoding="utf-8"))
    for e in index["runs"]:
        e["files"] = {p.name: sha(p) for p in sorted((OUT / e["run_id"]).iterdir())}
    rc = OUT / "render_check.json"
    if rc.is_file():
        index["video"] = {"what": "real G1 appearance rendered from each run's recorded joint angles and root pose (no physics re-run)",
                          "check": "render_check.json", **{k: v for k, v in json.loads(rc.read_text(encoding="utf-8")).items() if k != "per_run"}}
    (OUT / "index.json").write_text(dumps(index), encoding="utf-8")
    print("rehashed", len(index["runs"]), "runs")


def verify() -> int:
    index = json.loads((OUT / "index.json").read_text(encoding="utf-8"))
    bad = []
    for e in index["runs"]:
        for name, h in e["files"].items():
            p = OUT / e["run_id"] / name
            if not p.is_file() or sha(p) != h:
                bad.append(str(p.relative_to(ROOT)))
        text = (OUT / e["run_id"] / "run.json").read_text(encoding="utf-8")
        if "/home/" in text:
            bad.append(e["run_id"] + ": local path")
    print("gallery files OK" if not bad else "MISMATCH: " + ", ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--rehash", action="store_true")
    ap.add_argument("--grid", type=Path, default=SRC / "_gallery_grid.json")
    a = ap.parse_args()
    sys.exit(verify() if a.verify else rehash() if a.rehash else build(a.grid))
