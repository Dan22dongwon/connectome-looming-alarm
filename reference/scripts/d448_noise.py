"""D448 B - TTC ⑦-d321 · GF-G0 잡음 헛경보의 시간 구간 분석 (CPU, 보정 불변).

입력: D447 폐루프 무공 에피소드 32개의 작업자 입력 크롭(실제 RTX, 서 있는 G1) · 고른 회색 6 s.
같은 작업자 경로(`d446_ttc_audit.run`)에 여러 씨로 넣는다. 씨는 CPU 전용 20261301~ (GPU 씨와 겹치지 않음).
표본 단위 = 환경-에피소드(독립 Poisson 흐름). 한 에피소드 안의 시간 구간은 반복 측정이다.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from scripts.d446_ttc_audit import NEW, run   # noqa: E402

FPS = 50.0
G0_TIMING = "reports/f3_alarm_timing_v5c_pooled_fa010.json"   # GF ⑥ 등록 보정 (D403) - circuit_gf 행
WINDOWS = ((0.0, 1.0), (1.0, 6.0))


def null_crops():
    diag = json.loads((ROOT / "reports/d447/diag_main.json").read_text())
    b = [b for b in diag["blocks"] if b["name"] == "gf_TTC_d321_0.15"][0]
    seqs, ids = [], []
    for r in b["episodes"]:
        c = np.load(ROOT / r["file"].replace(".npz", "_crops.npz"))["crops"]
        for e, hb in enumerate(r["episode_records"]["has_ball"]):
            if not hb:
                seqs.append(c[1:301, e])                  # 루프 0..299가 본 프레임
                ids.append(f"ep{r['ep']}:env{e}")
    return np.stack(seqs, axis=1), ids


def events(res):
    """에피소드마다: 첫 경보 시각(래치) + 래치와 무관한 '확정 교차' 사건 시각 목록(임계 이상 2프레임 연속의 시작)."""
    score, thr, lat = res["score"], res["threshold"], res["lat"]
    T, n = score.shape
    out = []
    for j in range(n):
        above = score[:, j] >= thr
        above[0] = False                                  # 예열 1프레임
        on = [t for t in range(1, T) if above[t] and above[t - 1] and not (t >= 2 and above[t - 2])]
        first = int(np.argmax(lat[:, j])) if lat[:, j].any() else None
        out.append({"first_alarm_s": None if first is None else (first + 1) / FPS,
                    "crossings_s": [(t + 1) / FPS for t in on],
                    "count_ge1_frac": {f"{a}-{b}": float((res["count"][int(a * FPS):int(b * FPS), j] >= 1).mean())
                                       for a, b in WINDOWS} if "count" in res else None,
                    "score_at_first": None if first is None else float(score[first, j])})
    return out


def summarize(eps, dur_s=6.0):
    n = len(eps)
    s = {"n_episodes": n}
    fa = [e["first_alarm_s"] for e in eps if e["first_alarm_s"] is not None]
    s["episodes_with_alarm"] = len(fa)
    s["first_alarm_quantiles_s"] = (np.quantile(fa, [0, .25, .5, .75, 1]).round(3).tolist() if fa else None)
    for a, b in WINDOWS:
        key = f"{a:g}-{b:g}s"
        first_in = sum(1 for t in fa if a < t <= b)
        at_risk_s = sum(max(0.0, min(b, (e["first_alarm_s"] or dur_s)) - a) for e in eps)
        cross = sum(1 for e in eps for t in e["crossings_s"] if a < t <= b)
        s[key] = {"first_alarms": first_in, "env_s_at_risk": round(at_risk_s, 2),
                  "first_alarm_hazard_per_env_s": first_in / at_risk_s if at_risk_s else None,
                  "crossings": cross, "crossing_rate_per_env_s": cross / (n * (b - a)),
                  "episodes_with_crossing": sum(1 for e in eps if any(a < t <= b for t in e["crossings_s"]))}
    s["score_at_first_alarm"] = sorted({round(e["score_at_first"], 6) for e in eps if e["score_at_first"] is not None})
    return s


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20261301, 20261309)))
    ap.add_argument("--g0_seeds", type=int, nargs="*", default=[20261301, 20261302])
    ap.add_argument("--blank_seeds", type=int, nargs="*", default=[20261301])
    ap.add_argument("--out", default="reports/d448/noise.json")
    a = ap.parse_args(argv)
    clips, ids = null_crops()
    blank = np.full((300, 256, clips.shape[2], clips.shape[3]), 200, np.uint8)
    res = {"null_ids": ids, "ttc_real": {}, "g0_real": {}, "ttc_blank": {}, "g0_blank": {}}
    jobs = [("ttc_real", s, clips, "ttc_integrator", NEW) for s in a.seeds] + \
           [("g0_real", s, clips, "circuit_gf", G0_TIMING) for s in a.g0_seeds] + \
           [("ttc_blank", s, blank, "ttc_integrator", NEW) for s in a.blank_seeds] + \
           [("g0_blank", s, blank, "circuit_gf", G0_TIMING) for s in a.blank_seeds]
    for key, seed, c, det, timing in jobs:
        t0 = time.time()
        r = run(c, timing, detector=det, seed=seed)
        ev = events(r)
        res[key][str(seed)] = {"threshold": r["threshold"], "episodes": ev, "summary": summarize(ev),
                               "detected_share": float(r["detected"].mean()), "wall_s": time.time() - t0}
        sm = res[key][str(seed)]["summary"]
        print(key, seed, f"{time.time() - t0:.0f}s", "alarm", sm["episodes_with_alarm"], "/", sm["n_episodes"],
              "0-1", sm["0-1s"]["first_alarms"], sm["0-1s"]["crossings"], "1-6", sm["1-6s"]["first_alarms"], sm["1-6s"]["crossings"],
              flush=True)
        (ROOT / a.out).write_text(json.dumps(res, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
