"""D456 - 독립 감사 지적에 따른 통계 표현 보완 (원시 결과 · 사전등록 · 등록 분석 값은 바꾸지 않는다).

1. D452 몬테카를로(MC) 스튜던트화 부호 뒤집기 p의 표현:
   MC 추정값 p̂ = (b + 1)/(N + 1) (등록 코드 그대로), 해상도 1/(N + 1),
   b = 0일 때 참 p의 단측 95 % 상한(Clopper-Pearson, 1 − 0.05^(1/N)), Holm(×2)을 p̂ · 상한 각각에 적용.
   별도 검정인 정확 합 부호 뒤집기 p(교환가능성 모형 아래 S = Σ s·d의 정확 분포)는 따로 적는다.
2. D452 블록 단위 민감도: 6블록 정확 부호 p(최솟값 1/32)에 Holm(H1 · H2)을 적용 → 0.0625.
3. D452 G0 경보 선행 차(왼 − 오, 짝 95개)의 t 구간: 등록 코드는 t 분위수 표에 자유도 94가 없어 1.96(정규)을 썼다 →
   정확한 t(0.975, 94)로 다시 계산. 다른 등록 t 구간(H1 · H2 · 비대칭 A, 자유도 95 · 블록 5)도 정확 분위수로 대조.
4. S9(D450)의 '선행 ≥ 0.40 s' 집계: 부동소수점 비교 대신 정책 스텝 정수(선행 스텝 = 발사 스텝 + 비행 30스텝 − 경보 스텝)로 다시 세고
   기존 방식과의 차이를 적는다.
반올림 규칙: 원고는 소수 셋째 자리(구간은 셋째 자리)로, Python의 형식 지정(가장 가까운 값, 이진 표현 기준)으로 반올림한다.
쓰기: python3 -I scripts/d456_stats.py   (scipy 필요 - 시스템 python3 1.11.4) → results/f4/f4_d456_stats.json + MANIFEST 1줄
"""
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import f4_v3_plan as vp  # noqa: E402

DT = 0.02
FLIGHT_STEPS = 30           # 0.6 s / 0.02 s (두 실험 모두 flight_s = 0.6)


def exact_t_ci(x):
    x = np.asarray(x, float)
    q = float(tdist.ppf(0.975, len(x) - 1))
    h = q * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean() - h), float(x.mean() + h)], q


def episode_rows(rec_rel):
    d = json.loads((ROOT / rec_rel).read_text())
    assert abs(float(d["flight_s"]) - FLIGHT_STEPS * DT) < 1e-12
    for blk in d["blocks"]:
        if blk.get("kind") != "gf" or abs(float(blk.get("aim_m", 0.15)) - 0.15) > 1e-9:
            continue
        plan = d["plans"][f"block{int(blk['block'])}"]
        for r in blk["episodes"]:
            z = np.load(ROOT / r["file"])
            hit, alarm = z["hit"][-1] > 0.5, z["alarm"] > 0.5
            for e, hb in enumerate(r["episode_records"]["has_ball"]):
                if not hb:
                    continue
                p = plan[e]
                idx = np.flatnonzero(alarm[:, e])
                a_step = int(idx[0] + 1) if len(idx) else None           # 경보 시각 = a_step · dt
                pre = a_step is not None and a_step < p["launch_step"]
                lead_steps = None if (a_step is None or pre) else p["launch_step"] + FLIGHT_STEPS - a_step
                # 기존(D451) 방식과 같은 부동소수점 선행: (발사 · dt + 0.6) − (i + 1) · dt
                lead_float = None if (a_step is None or pre) else p["launch_step"] * DT + float(d["flight_s"]) - a_step * DT
                yield {"arm": blk["angle"], "block": int(blk["block"]), "env": e, "pair": p.get("pair"), "side": p["side"],
                       "bearing": p["bearing_deg"], "avoid": not bool(hit[e]), "lead_steps": lead_steps, "lead_float": lead_float}


def main():
    conf = json.loads((ROOT / "results/f4/f4_d452_confirm.json").read_text())
    a = conf["analysis"]
    N = 200_000
    out = {"d452_mc": {}, "d452_block": {}, "d452_t_intervals": {}, "s9_lead_040": {}}
    # 1. MC p 표현
    for h in ("H1", "H2"):
        p_hat = a[h]["p_studentized_signflip"]
        b = round(p_hat * (N + 1) - 1)
        upper = 1 - 0.05 ** (1 / N) if b == 0 else None
        out["d452_mc"][h] = {"mc_draws": N, "exceedances": b, "p_hat": p_hat, "resolution": 1 / (N + 1),
                             "upper95_true_p": upper, "holm_p_hat": min(1.0, 2 * p_hat), "holm_upper95": min(1.0, 2 * upper),
                             "exact_sum_signflip_p": a[h]["p_exact_signflip_sum"],
                             "note": "MC 추정은 스튜던트화 통계량, 정확 검정은 합 통계량 - 서로 다른 검정이다. 둘 다 짝 안 좌우 교환가능성 모형을 가정한다"}
    # 2. 블록 단위 Holm
    pb = {h: a[h]["block_signflip_exact_p"] for h in ("H1", "H2")}
    order = sorted(pb, key=pb.get)
    holm, run = {}, 0.0
    for i, h in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pb[h]))
        holm[h] = run
    out["d452_block"] = {h: {"blocks": 6, "block_exact_p": pb[h], "block_holm_p": holm[h], "all_blocks_positive":
                             all(v > 0 for v in a[h]["by_block"].values())} for h in ("H1", "H2")}
    # 3. t 구간 (정확 분위수)
    rows = list(episode_rows("reports/d452/confirm_main.json"))
    A = {(r["arm"], r["pair"], r["side"]): r for r in rows}
    pairs = sorted({r["pair"] for r in rows})
    dl = [(A[("G0", m, "left")]["lead_steps"] - A[("G0", m, "right")]["lead_steps"]) * DT for m in pairs
          if A[("G0", m, "left")]["lead_steps"] is not None and A[("G0", m, "right")]["lead_steps"] is not None]
    ci, q = exact_t_ci(dl)
    reg = a["mechanism"]["G0|lead_left_minus_right"]
    out["d452_t_intervals"]["g0_lead_left_minus_right"] = {
        "pairs": len(dl), "mean_s": float(np.mean(dl)), "registered_mean_s": reg["mean_s"], "t975_df": len(dl) - 1, "t975": q,
        "ci95_exact_t": ci, "registered_ci95": reg["t_ci95"], "registered_quantile_used": 1.96,
        "note": "등록 코드의 분위수 표(T975)에 자유도 94가 없어 1.96(정규 근사)을 썼다. 평균은 같고 구간 폭만 1.3 % 좁았다"}
    for h, s in (("H1", "TTC_d321"), ("H2", "G1sym")):
        d = [(A[(s, m, "right")]["avoid"] - A[("G0", m, "right")]["avoid"]) - (A[(s, m, "left")]["avoid"] - A[("G0", m, "left")]["avoid"])
             for m in pairs]
        ci, q = exact_t_ci(d)
        out["d452_t_intervals"][h] = {"t975_df": len(d) - 1, "t975": q, "ci95_exact_t": ci, "registered_ci95": a[h]["t_ci95"],
                                      "same_at_3dp": [round(x, 3) for x in ci] == [round(x, 3) for x in a[h]["t_ci95"]]}
    for arm in ("G0", "G1sym", "TTC_d321"):
        x = [A[(arm, m, "left")]["avoid"] - A[(arm, m, "right")]["avoid"] for m in pairs]
        ci, q = exact_t_ci(x)
        out["d452_t_intervals"][f"A_{arm}"] = {"ci95_exact_t": ci, "registered_ci95": a["asymmetry"][arm]["t_ci95"],
                                               "same_at_3dp": [round(v, 3) for v in ci] == [round(v, 3) for v in a["asymmetry"][arm]["t_ci95"]]}
    # 4. S9 선행 ≥ 0.40 s (D450, 정면 밖, 발사 전 경보 제외)
    r450 = [r for r in episode_rows("reports/d450/confirm_main.json") if abs(r["bearing"]) >= vp.FRONTAL_DEG]
    for arm in ("G0", "G1sym", "TTC_d321"):
        S = [r for r in r450 if r["arm"] == arm and r["lead_steps"] is not None]
        hi_int = [r for r in S if r["lead_steps"] >= 20]
        hi_flt = [r for r in S if r["lead_float"] >= 0.40]
        boundary = [r for r in S if r["lead_steps"] == 20]
        out["s9_lead_040"][arm] = {"n_with_alarm_after_launch": len(S),
                                   "integer_steps_ge20": [sum(r["avoid"] for r in hi_int), len(hi_int)],
                                   "float_ge_0.40": [sum(r["avoid"] for r in hi_flt), len(hi_flt)],
                                   "exactly_20_steps": len(boundary),
                                   "float_misclassified_at_boundary": len(hi_int) - len(hi_flt)}
    bins = [(None, 15), (15, 18), (18, 20), (20, None)]
    S = [r for r in r450 if r["lead_steps"] is not None]
    out["s9_lead_bins_all_arms"] = []
    for lo, hi in bins:
        m = [r for r in S if (lo is None or r["lead_steps"] >= lo) and (hi is None or r["lead_steps"] < hi)]
        out["s9_lead_bins_all_arms"].append({"steps": f"[{lo}, {hi})", "seconds": f"[{'-inf' if lo is None else round(lo * DT, 2)}, {'inf' if hi is None else round(hi * DT, 2)})",
                                             "n": len(m), "avoid_rate": (float(np.mean([r["avoid"] for r in m])) if m else None)})
    # 4b. S9의 '선행 → 회피' 곡선 기대 회피(D451 lead_mediation과 같은 절차, 0.02 s 칸 = 정책 1스텝)를 정수 스텝으로 다시
    off = [r for r in r450 if r["lead_steps"] is not None]
    def curve(rows_, integer):
        lo_steps = list(range(5, 28))                       # 0.10 s ~ 0.54 s 칸 시작 (D451: np.arange(0.10, 0.56, 0.02)[:-1])
        rates = []
        for lo in lo_steps:
            if integer:
                m = [r["avoid"] for r in rows_ if r["lead_steps"] == lo]
            else:
                m = [r["avoid"] for r in rows_ if lo * DT <= r["lead_float"] < lo * DT + 0.02]
            rates.append(np.mean(m) if m else np.nan)
        r = np.array(rates, float); xs = np.array(lo_steps) * DT + 0.01; ok = ~np.isnan(r)
        return xs, np.maximum.accumulate(np.interp(xs, xs[ok], r[ok]))
    g0 = [r for r in off if r["arm"] == "G0"]; g1 = [r for r in off if r["arm"] == "G1sym"]
    med = {}
    for integer in (False, True):
        xs, c0 = curve(g0, integer)
        key = "lead_steps" if integer else "lead_float"
        lead = (lambda r: r["lead_steps"] * DT) if integer else (lambda r: r["lead_float"])
        exp_g1 = float(np.mean([np.interp(lead(r), xs, c0) for r in g1]))
        med["integer_steps" if integer else "float_as_D451"] = {"expected_g1_from_g0_curve": exp_g1,
                                                                "obs_g0": float(np.mean([r["avoid"] for r in g0])),
                                                                "obs_g1": float(np.mean([r["avoid"] for r in g1]))}
    out["s9_lead_curve"] = med
    # 기존 D451 부동소수점 칸 값 (비교용으로 옮김 - reports/d451/mechanism.json lead_bins.all)
    old_bins = json.loads((ROOT / "reports/d451/mechanism.json").read_text())["lead_bins"]["all"]
    out["s9_lead_bins_float_D451"] = old_bins
    head = subprocess.check_output(["git", "rev-parse", "--short=8", "HEAD"], cwd=ROOT, text=True).strip()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload = {"_provenance": {"source": "results/f4/f4_d452_confirm.json · data/derived/d450_main · d452_main (npz) · reports/d45x/confirm_main.json (계획)",
                               "script": "scripts/d456_stats.py", "run_id": "d456_stats", "generating_commit_inferred": head,
                               "collected_at_commit": head, "collected_at": now}, **out}
    dst = ROOT / "results/f4/f4_d456_stats.json"
    text = json.dumps(payload, ensure_ascii=False, indent=1)
    dst.write_text(text)
    man = ROOT / "results/MANIFEST.csv"
    rows_m = [r for r in man.read_text(encoding="utf-8").splitlines() if not r.startswith("results/f4/f4_d456_stats.json,")]
    src = hashlib.sha256((ROOT / "results/f4/f4_d452_confirm.json").read_bytes()).hexdigest()[:12]
    rows_m.append(",".join(["results/f4/f4_d456_stats.json", "f4", "results/f4/f4_d452_confirm.json · npz d450/d452", "scripts/d456_stats.py",
                            "d456_stats", head, head, now, src, str(len(text.encode())), "", "D456 감사 정정 통계 (MC 표현 · 블록 Holm · 정확 t · 정수 스텝)"]))
    man.write_text("\n".join(rows_m) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
