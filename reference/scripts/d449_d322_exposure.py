"""D449 A·B - D322 TTC ⑦-d321 폐루프 기록을 같은 노출(시간) 기준으로 다시 세고, 현재 코드의 CPU 잡음 분포(D448 B)로 기대값을 낸다.

D322 원시 기록(reports/f3_expC_d321_records_main_ttc_*.json, 8칸)은 줄마다 env_id · plan_index · episode_steps를 가진다.
계획은 계수 기반(D263: episode_plan_for(seed, env, plan_index))이라 발사 스텝을 그대로 재구성할 수 있다 - has_ball 일치로 검증.
노출: 무공 줄 = episode_steps · dt (리셋 ~ 종료), 공 줄 = launch_step · dt (리셋 ~ 발사, '발사 전 경보' 구간).
기대값: D448 CPU 재생 1024편의 첫 경보 시각 경험분포 F(t)로 Σ F(T_i) (현재 코드 · ⑦-d321 · 영상 검출 0 조건).
"""
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import f3_logic as f3   # noqa: E402

DT = f3.POLICY_DT_S


def main():
    noise = json.loads((ROOT / "reports/d448/noise.json").read_text())
    fa = np.array(sorted(e["first_alarm_s"] if e["first_alarm_s"] is not None else np.inf
                         for s in noise["ttc_real"].values() for e in s["episodes"]))
    F = lambda t: float(np.searchsorted(fa, t, side="right")) / len(fa)   # noqa: E731
    out = {"cells": {}, "cpu_reference": "reports/d448/noise.json ttc_real (1024편, 씨 20261301~332, 현재 코드)"}
    tot = {"null": [0, 0, 0.0, 0.0], "pre": [0, 0, 0.0, 0.0]}     # 줄 수, 경보 수, 노출 s, 기대 경보
    mism = 0
    for f in sorted(glob.glob(str(ROOT / "reports/f3_expC_d321_records_main_ttc_*.json"))):
        cell = f.split("_ttc_")[1].removesuffix(".json")
        run = json.loads(Path(f.replace("_records_", "_")).read_text())
        seed = int(run["seed"])
        rows = json.loads(Path(f).read_text())["rows"]
        c = {"null": [0, 0, 0.0, 0.0], "pre": [0, 0, 0.0, 0.0], "null_steps": [], "seed": seed}
        for r in rows:
            p = f3.episode_plan_for(seed, int(r["env_id"]), int(r["plan_index"]))
            if bool(p["has_ball"]) != bool(r["has_ball"]):
                mism += 1
                continue
            if not r["has_ball"]:
                T = int(r["episode_steps"]) * DT
                k = c["null"]
                c["null_steps"].append(int(r["episode_steps"]))
                alarmed = bool(r["alarmed"])
            else:
                T = int(p["launch_step"]) * DT
                k = c["pre"]
                alarmed = bool(r["alarmed"] and r.get("pre_launch"))
            k[0] += 1
            k[1] += int(alarmed)
            k[2] += T
            k[3] += F(T)
        for key in ("null", "pre"):
            for i in range(4):
                tot[key][i] += c[key][i]
        c["null_steps_set"] = sorted(set(c.pop("null_steps")))
        c["flight_steps"] = int(run["setup"]["f3"].get("flight_steps", 0) or 0) or None
        out["cells"][cell] = c
    res = {}
    for key, (n, a, expo, exp) in tot.items():
        res[key] = {"rows": n, "alarms": a, "rate_per_episode": a / n, "exposure_s": round(expo, 1),
                    "mean_exposure_s": expo / n, "alarms_per_env_s": a / expo,
                    "expected_from_current_cpu": round(exp, 2),
                    "poisson_p_two_sided": float(min(1.0, 2 * min(poisson.cdf(a, exp), poisson.sf(a - 1, exp))))}
    n, a, expo, exp = [tot["null"][i] + tot["pre"][i] for i in range(4)]
    res["combined"] = {"alarms": a, "exposure_s": round(expo, 1), "alarms_per_env_s": a / expo,
                       "expected_from_current_cpu": round(exp, 2),
                       "poisson_p_two_sided": float(min(1.0, 2 * min(poisson.cdf(a, exp), poisson.sf(a - 1, exp))))}
    res["plan_mismatch_rows"] = mism
    res["current_6s_rate"] = F(6.0)
    res["current_rate_at_d322_null_mean_exposure"] = F(res["null"]["mean_exposure_s"])
    out["totals"] = res
    (ROOT / "reports/d449").mkdir(exist_ok=True)
    (ROOT / "reports/d449/d322_exposure.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    for cell, c in out["cells"].items():
        print(cell, "null", c["null"][:2], round(c["null"][2] / c["null"][0], 3), "s", c["null_steps_set"], "pre", c["pre"][:2])


if __name__ == "__main__":
    main()
