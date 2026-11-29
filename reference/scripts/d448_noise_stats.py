"""D448 B - 잡음 헛경보 통계 (reports/d448/noise.json → reports/d448/noise_stats.json).

표본 단위 = 환경-에피소드. 래치 경보는 에피소드당 최대 1번이라, 구간별 '첫 경보'는 에피소드를 두 번 세지 않는다.
구간 비교: 위험 노출(env·s)로 나눈 첫 경보 위험률 h(0-1 s) 대 h(1-6 s), 조건부 이항 정확 검정(일정 위험 귀무).
래치와 무관한 잡음 발화: 에피소드마다 구간별 '창 발화 ≥ 1 프레임 비율'을 짝(같은 에피소드)으로 비교 - 부호 검정.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest, poisson

ROOT = Path(__file__).resolve().parent.parent


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return [round(float(lo), 4), round(float(hi), 4)]


def one_sided_upper(k, n, a=0.05):
    return 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))


def pool(group):
    eps = [e for s in group.values() for e in s["episodes"]]
    n = len(eps)
    fa = [e["first_alarm_s"] for e in eps if e["first_alarm_s"] is not None]
    out = {"n_episodes": n, "alarmed": len(fa), "rate_6s": len(fa) / n if n else None, "cp95": cp(len(fa), n),
           "one_sided_upper95": round(one_sided_upper(len(fa), n), 4),
           "first_alarm_quantiles_s": np.quantile(fa, [0, .25, .5, .75, 1]).round(3).tolist() if fa else None,
           "per_second_bins": []}
    for a in range(6):
        k = sum(1 for t in fa if a < t <= a + 1)
        risk = sum(max(0.0, min(a + 1.0, e["first_alarm_s"] or 6.0) - a) for e in eps)
        out["per_second_bins"].append({"bin_s": [a, a + 1], "first_alarms": k, "env_s_at_risk": round(risk, 2),
                                       "hazard_per_env_s": round(k / risk, 5) if risk else None})
    k0 = out["per_second_bins"][0]["first_alarms"]
    e0 = out["per_second_bins"][0]["env_s_at_risk"]
    k1 = sum(b["first_alarms"] for b in out["per_second_bins"][1:])
    e1 = sum(b["env_s_at_risk"] for b in out["per_second_bins"][1:])
    out["window_0_1"] = {"first_alarms": k0, "env_s": e0, "hazard": k0 / e0 if e0 else None}
    out["window_1_6"] = {"first_alarms": k1, "env_s": e1, "hazard": k1 / e1 if e1 else None}
    if k0 + k1:
        p0 = e0 / (e0 + e1)
        out["reset_increase_test"] = {
            "null": "일정 위험 (0-1 s와 1-6 s 위험률 같음)",
            "p_one_sided_greater": float(binomtest(k0, k0 + k1, p0, alternative="greater").pvalue),
            "p_two_sided": float(binomtest(k0, k0 + k1, p0).pvalue),
            "hazard_ratio_0_1_over_1_6": (k0 / e0) / (k1 / e1) if k1 else None}
    fr = [(e["count_ge1_frac"]["0.0-1.0"], e["count_ge1_frac"]["1.0-6.0"]) for e in eps if e.get("count_ge1_frac")]
    if fr:
        f = np.array(fr)
        pos, neg = int((f[:, 0] > f[:, 1]).sum()), int((f[:, 0] < f[:, 1]).sum())
        out["unlatched_count_ge1_frac"] = {
            "mean_0_1": float(f[:, 0].mean()), "mean_1_6": float(f[:, 1].mean()),
            "mean_0_1_excluding_first_5_frames_note": "0-1 s 구간에는 예열 1프레임 + 80 ms 창이 아직 차지 않은 앞 프레임이 들어 있다",
            "sign_test_0_1_gt": pos, "sign_test_0_1_lt": neg,
            "sign_test_p_two_sided": float(binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else None}
    out["score_at_first_alarm"] = sorted({round(e["score_at_first"], 6) for e in eps if e["score_at_first"] is not None})
    out["seeds"] = sorted(group)
    return out


def main():
    d = json.loads((ROOT / "reports/d448/noise.json").read_text())
    res = {k: pool(d[k]) for k in ("ttc_real", "g0_real", "ttc_blank", "g0_blank") if d.get(k)}
    # 폐루프 예측 (D447 · D448 진단 설계): 노출 env·s에서 기대 경보 수와 95 % 예측 상한
    h0 = res["ttc_real"]["window_0_1"]["hazard"]
    p6 = res["ttc_real"]["rate_6s"]
    res["predictions_ttc"] = {
        "reset_check_32env_1s": {"expected": 32 * h0, "p_ge1": 1 - math.exp(-32 * h0),
                                 "upper95_count": int(poisson.ppf(0.95, 32 * h0))},
        "reset_window_64env_s": {"expected": 64 * h0, "upper95_count": int(poisson.ppf(0.95, 64 * h0))},
        "null_32x6s": {"expected": 32 * p6, "p_le3": float(sum(math.comb(32, k) * p6 ** k * (1 - p6) ** (32 - k) for k in range(4)))},
        "D447_observed": {"reset_check": "1/32", "null_6s": "3/32"}}
    # 10 % 이하 '입증'에 필요한 표본: 참 비율 p에서 정확 단측 95 % 상한이 0.10 아래로 갈 n (기대값 기준)
    need = {}
    for p in (0.03, 0.055, 0.07, 0.09):
        n = 10
        while one_sided_upper(round(p * n), n) >= 0.10 and n < 20000:
            n += 2
        need[str(p)] = n
    res["n_needed_upper95_below_0.10"] = need
    (ROOT / "reports/d448/noise_stats.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    for k in ("ttc_real", "g0_real", "ttc_blank", "g0_blank"):
        if k in res:
            r = res[k]
            print(k, r["alarmed"], "/", r["n_episodes"], r["cp95"], "h0", round(r["window_0_1"]["hazard"], 4),
                  "h1", round(r["window_1_6"]["hazard"], 4), r.get("reset_increase_test", {}).get("p_one_sided_greater"))
    print(json.dumps(res["predictions_ttc"], ensure_ascii=False)); print(need)


if __name__ == "__main__":
    main()
