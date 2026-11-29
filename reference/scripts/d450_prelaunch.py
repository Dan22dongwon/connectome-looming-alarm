"""D450 B - 2차 실험 C 폐루프 기록에서 '공이 화면에 없는 구간'의 경보율을 감지기별로 같은 시간 단위로 다시 낸다.

공 없음이 확실한 구간 `[확실: scripts/f3_env.py]`:
  (가) 무공 에피소드 전체: 리셋 ~ 종료(비행 + 1스텝, 0.46~0.76 s). 리셋 때 공을 (50, 50, 1)로 치운다(_park_ball).
  (나) 공 에피소드의 발사 전 구간: 리셋 ~ 발사 스텝. 발사 스텝은 50 + U{0..50}(settle 1.0 + window 1.0, 감지기와 무관).
  두 구간 모두 **환경 15는 뺀다**. 32환경 격자에서 대기 위치 (50, 50)가 그 환경의 원점이라 대기 공이 화면에 있다(D444).
노출: 무공 = episode_steps · dt(정확). 발사 전 = 짝 모드 재실행(④ · ⑦, D322)은 계획 재구성으로 정확하고,
원 실행(⑥ · ② · ③)은 계획이 순차 난수라 재구성할 수 없어 기대값 1.50 s를 쓴다(발사 스텝 분포가 알려져 있고 경보와 독립).
경보: 에피소드당 첫 경보 1번(래치). '발사 전 경보' = 공 에피소드에서 발사 전에 켜진 첫 경보.
율: 첫 경보 위험률 h = 경보 에피소드 수 / 위험 노출(첫 경보 이후 노출은 빼야 하나 h·T ≪ 1이라 차이 < 1 %), Garwood 정확 95 % 구간.
관측시간 t의 경보 확률 = 1 − exp(−h t) (일정 위험 가정 - 가정 자체는 무공 대 발사 전 위험률 비교로 점검).
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2, poisson

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import f3_logic as f3   # noqa: E402

DT = f3.POLICY_DT_S
PARK_ENV = 15
MEAN_LAUNCH_S = (50 + 25) * DT          # 50 + U{0..50}의 평균 75스텝


def garwood(k, T):
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2 / T
    hi = chi2.ppf(0.975, 2 * k + 2) / 2 / T
    return [lo, hi]


SOURCES = {   # 감지기 → (기록 파일 꼴, 판 표시, 계획 재구성 가능?)
    "circuit_gf": ("reports/f3_expC_records_{cell}.json", "원 실행 (D330 계열)", False),
    "circuit_pattern": ("reports/f3_expC_records_{cell}.json", "원 실행", False),
    "circuit_shuffled": ("reports/f3_expC_records_{cell}.json", "원 실행", False),
    "engineered": ("reports/f3_expC_d321_records_main_eng_{cell}.json", "D322 재실행 (고친 ④)", True),
    "ttc_integrator": ("reports/f3_expC_d321_records_main_ttc_{cell}.json", "D322 재실행 (⑦-d321)", True),
}
CELLS = [f"d{d}p4_off0p{o}" for d in (4, 5, 6, 7) for o in ("00", "15")]


def main():
    out = {"rule": __doc__, "detectors": {}}
    for det, (pattern, label, exact) in SOURCES.items():
        acc = {k: {"episodes": 0, "alarmed": 0, "exposure_s": 0.0, "env15_episodes": 0, "env15_alarmed": 0}
               for k in ("null", "pre")}
        for cell in CELLS:
            path = ROOT / pattern.format(cell=cell)
            rows = [r for r in json.loads(path.read_text())["rows"] if r["detector"] == det]
            seed = json.loads(Path(str(path).replace("_records", "")).read_text())["seed"] if exact else None
            for r in rows:
                key = "pre" if r["has_ball"] else "null"
                if key == "null":
                    T, alarmed = int(r["episode_steps"]) * DT, bool(r["alarmed"])
                else:
                    if exact:
                        T = f3.episode_plan_for(seed, int(r["env_id"]), int(r["plan_index"]))["launch_step"] * DT
                    else:
                        T = MEAN_LAUNCH_S
                    alarmed = bool(r["alarmed"] and r.get("pre_launch"))
                if int(r["env_id"]) == PARK_ENV:
                    acc[key]["env15_episodes"] += 1
                    acc[key]["env15_alarmed"] += int(alarmed)
                    continue
                acc[key]["episodes"] += 1
                acc[key]["alarmed"] += int(alarmed)
                acc[key]["exposure_s"] += T
        res = {"source": label, "pre_launch_exposure": "정확(계획 재구성)" if exact else "기대값 1.50 s × 에피소드"}
        for key, a in acc.items():
            h = a["alarmed"] / a["exposure_s"]
            ci = garwood(a["alarmed"], a["exposure_s"])
            res[key] = {**a, "mean_exposure_s": a["exposure_s"] / a["episodes"], "hazard_per_s": h, "hazard_ci95": ci,
                        "p_alarm_by_t": {f"{t:g}s": [1 - np.exp(-h * t), 1 - np.exp(-ci[0] * t), 1 - np.exp(-ci[1] * t)]
                                         for t in (0.62, 1.5, 6.0)}}
        # 일정 위험 점검: 무공(0~0.62 s) 대 발사 전(0~1.5 s) 위험률 - 조건부 이항 정확 검정
        kn, Tn, kp, Tp = res["null"]["alarmed"], res["null"]["exposure_s"], res["pre"]["alarmed"], res["pre"]["exposure_s"]
        from scipy.stats import binomtest
        res["null_vs_pre"] = {"rate_ratio_pre_over_null": (kp / Tp) / (kn / Tn) if kn else None,
                              "p_two_sided": float(binomtest(kp, kn + kp, Tp / (Tn + Tp)).pvalue) if kn + kp else None}
        tot_k, tot_T = kn + kp, Tn + Tp
        res["pooled"] = {"alarmed": tot_k, "exposure_s": tot_T, "hazard_per_s": tot_k / tot_T, "hazard_ci95": garwood(tot_k, tot_T)}
        out["detectors"][det] = res
        print(det, "null", kn, "/", res["null"]["episodes"], f"{Tn:.0f}s h={kn/Tn:.4f}", "| pre", kp, "/", res["pre"]["episodes"],
              f"{Tp:.0f}s h={kp/Tp:.4f}", "| ratio", None if not kn else round((kp/Tp)/(kn/Tn), 2),
              "p", None if not (kn + kp) else round(res["null_vs_pre"]["p_two_sided"], 4),
              "| env15 null", res["null"]["env15_alarmed"], "/", res["null"]["env15_episodes"],
              "pre", res["pre"]["env15_alarmed"], "/", res["pre"]["env15_episodes"])
    (ROOT / "reports/d450/prelaunch.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
