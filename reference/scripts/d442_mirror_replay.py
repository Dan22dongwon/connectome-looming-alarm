"""D442 ③ - E1 공 클립을 **원본과 좌우 반전**으로 같은 온라인 GF 경로(⑥ circuit_gf · v5c 보정)에 재생한다 (CPU).

판정 논리 `[확실: 정의]`: 회로·판독이 좌우 대칭이면 반전 클립의 경보 선행 = 원본(장면 쪽 원인 B·C·D).
회로·판독이 비대칭이면 선행은 **화면 쪽을 따라간다**(반전한 오른쪽 공 = 원본 왼쪽 공처럼, 원인 A).
반전은 열 순서만 뒤집는다(cx = 79.5가 정중앙이라 광학 중심이 보존된다).

    env -u PYTHONPATH .venv/bin/python scripts/d442_mirror_replay.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from d440_gf_replay import run_clips, to_gray_u8   # noqa: E402


def main():
    from src.encoder import features as fe

    raw = json.loads((ROOT / "reports/d439/e1_raw_main.json").read_text(encoding="utf-8"))
    sch = raw["setup"]["e1_schedule"]
    launch_off = int(round(sch["launch_at_s"] / 0.02))
    flight = float(sch["flight_s"])
    plans = {int(k): v for k, v in raw["plans"].items()}
    ball = np.load(ROOT / raw["frames_dir"] / "ball_rounds.npz")
    clips, meta = [], []
    for k in range(len(raw["order"])):
        g = fe.crop_for_closed_loop(to_gray_u8(ball[f"k{k}"]))      # (50, 8, 55, 160)
        clips.append(g)
        for e in range(g.shape[1]):
            meta.append({"k": k, "c": raw["order"][k], "env": e, **plans[k][e]})
    X = np.concatenate(clips, axis=1)                               # (50, 80, 55, 160)
    out = {"clips": len(meta), "rows": []}
    res = {}
    for tag, data in (("orig", X), ("mirror", np.ascontiguousarray(X[..., ::-1]))):
        r = run_clips(data)
        res[tag] = r
        out[f"rule_{tag}"] = {"threshold": r["threshold"], "min_frames": r["min_frames"]}
    for j, m in enumerate(meta):
        row = dict(m)
        for tag in ("orig", "mirror"):
            lat = res[tag]["latched"][:, j]
            f = int(np.argmax(lat)) if lat.any() else None
            row[f"{tag}_alarm_frame"] = f
            row[f"{tag}_lead_s"] = (None if f is None or f < launch_off else flight - (f - launch_off + 1) * 0.02)
            row[f"{tag}_side"] = None if f is None else float(res[tag]["side"][f, j])
            sc = res[tag]["score"][:, j]
            row[f"{tag}_score_max"] = float(sc[launch_off:].max())
            # 점수 궤적 (발사 뒤 25프레임) - 왼쪽·오른쪽 평균을 비교하려고 남긴다
            row[f"{tag}_score"] = [round(float(x), 5) for x in sc[launch_off:launch_off + 25]]
        out["rows"].append(row)
    rows = out["rows"]

    def med(v):
        v = [x for x in v if x is not None]
        return (float(np.median(v)), len(v)) if v else (None, 0)
    summ = {}
    for name, sel in (("ball_from_left(b>0)", lambda b: b > 0), ("ball_from_right(b<0)", lambda b: b < 0),
                      ("frontal(b=0)", lambda b: b == 0)):
        rs = [r for r in rows if sel(r["bearing_deg"])]
        summ[name] = {"n": len(rs), "orig_lead": med([r["orig_lead_s"] for r in rs]),
                      "mirror_lead": med([r["mirror_lead_s"] for r in rs]),
                      "paired_mirror_minus_orig": med([(r["mirror_lead_s"] - r["orig_lead_s"])
                                                       if r["orig_lead_s"] is not None and r["mirror_lead_s"] is not None
                                                       else None for r in rs]),
                      "orig_side_correct": sum(1 for r in rs if r["orig_side"] is not None and r["bearing_deg"] != 0
                                               and (r["orig_side"] > 0) == (r["bearing_deg"] > 0)),
                      "mirror_side_follows_screen": sum(1 for r in rs if r["mirror_side"] is not None and r["bearing_deg"] != 0
                                                        and (r["mirror_side"] > 0) == (r["bearing_deg"] < 0))}
        for tag in ("orig", "mirror"):
            S = np.array([r[f"{tag}_score"] for r in rs])
            summ[name][f"{tag}_mean_score_by_frame"] = [round(float(x), 4) for x in S.mean(0)]
    out["summary"] = summ
    p = ROOT / "reports/d442"
    p.mkdir(parents=True, exist_ok=True)
    (p / "mirror_replay.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for k, v in summ.items():
        print(k, {x: v[x] for x in v if not x.endswith("by_frame")})
        print("   orig score", v["orig_mean_score_by_frame"][:14])
        print("   mirr score", v["mirror_mean_score_by_frame"][:14])


if __name__ == "__main__":
    main()
