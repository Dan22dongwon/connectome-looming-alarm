"""D453 - 독립 심사용 핵심 데이터: D450 · D452 확인 실험의 에피소드 단위 표를 원시 npz에서 뽑는다 (재계산 아님 - 사건만 옮김).

열: run, block, ep, env, arm, has_ball, side, pair, bearing_deg, aim_dy_m, launch_step, stratum, type,
    hit_raw(누적 피격 배열의 마지막 값), hit_record(실행 기록), first_alarm_step(경보 배열이 처음 1인 인덱스+1), lead_s(도착 − 첫 경보, 발사 전 경보면 빈 칸)
쓰기: python scripts/d453_key_data.py <출력 디렉터리>
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DT = 0.02
RUNS = {"d450": "reports/d450/confirm_main.json", "d452": "reports/d452/confirm_main.json"}
COLS = ["run", "block", "ep", "env", "arm", "has_ball", "side", "pair", "bearing_deg", "aim_dy_m", "launch_step", "stratum", "type",
        "hit_raw", "hit_record", "first_alarm_step", "lead_s", "npz"]


def rows_for(run, rel):
    d = json.loads((ROOT / rel).read_text())
    flight = float(d["flight_s"])
    for blk in d["blocks"]:
        if blk.get("kind") != "gf":
            continue
        bi, arm = int(blk["block"]), blk["angle"]
        plan = d["plans"][f"block{bi}"]
        for r in blk["episodes"]:
            z = np.load(ROOT / r["file"])
            hit, alarm = z["hit"][-1] > 0.5, z["alarm"] > 0.5
            rec = r["episode_records"]
            for e, hb in enumerate(rec["has_ball"]):
                p = plan[e] if hb else {}           # 공 없는 에피소드에는 궤적 열을 비운다
                idx = np.flatnonzero(alarm[:, e])
                step = int(idx[0] + 1) if len(idx) else None
                lead = None
                if hb and step is not None and step * DT >= p["launch_step"] * DT - 1e-9:
                    lead = round(p["launch_step"] * DT + flight - step * DT, 4)
                yield {"run": run, "block": bi, "ep": r["ep"], "env": e, "arm": arm, "has_ball": int(bool(hb)), "side": p.get("side"),
                       "pair": p.get("pair", ""), "bearing_deg": p.get("bearing_deg"), "aim_dy_m": p.get("aim_dy_m"),
                       "launch_step": p.get("launch_step"), "stratum": p.get("stratum"), "type": p.get("type"),
                       "hit_raw": int(bool(hit[e])), "hit_record": int(bool(rec["hit"][e])), "first_alarm_step": step,
                       "lead_s": lead, "npz": r["file"]}


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    made = {}
    for run, rel in RUNS.items():
        dst = out / f"{run}_episodes.csv"
        with dst.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            n = 0
            for row in rows_for(run, rel):
                w.writerow(row)
                n += 1
        made[dst.name] = {"rows": n, "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()}
    raw = []
    for run in RUNS:
        for p in sorted((ROOT / f"data/derived/{run}_main").glob("*.npz")):
            raw.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    with (out / "raw_data_index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "bytes", "sha256"])
        w.writeheader()
        w.writerows(raw)
    print(json.dumps({"tables": made, "raw_files": len(raw)}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "dist/d453_key_data")
