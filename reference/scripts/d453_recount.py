"""D453 - D452 주요 통계의 원자료 독립 재검산.

등록 분석 코드(d452_analysis)를 거치지 않는다. 원시 npz의 누적 피격 배열(hit[-1])과 경보 배열(alarm),
실행 기록의 계획(pair · side · launch_step)만으로 다시 센다.
- 좌우 회피 수, 상호작용 Δ(H1 · H2), 비대칭 A, 짝 t 구간 (scipy t 분위수 - 등록 코드는 표를 씀)
- 정확 부호 뒤집기 합 p: 짝 차가 정수(−2..2)라는 점을 써서 다항식 곱으로 계산 (등록 코드는 DP)
- G0 짝 안 경보 선행 차(왼 − 오): 경보 배열의 첫 1 스텝에서 직접
결과를 등록 분석 값과 비교해 reports/d453/recount.json에 쓴다. 다르면 종료 코드 1.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DT = 0.02
ARMS = ("G0", "G1sym", "TTC_d321")


def t975(df):
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, df))
    except ImportError:                       # 표준 정규 근사 경고 - 재검산은 scipy 있는 파이썬에서 돌린다
        return None


def tci(x):
    x = np.asarray(x, float)
    q = t975(len(x) - 1)
    se = x.std(ddof=1) / np.sqrt(len(x))
    return None if q is None else [float(x.mean() - q * se), float(x.mean() + q * se)]


def exact_sum_p(d):
    """정수 짝 차 d의 부호 뒤집기 합 분포를 다항식 곱으로 - 양측 p = P(|S| >= |s_obs|)."""
    d = np.abs(np.asarray(d, int))
    off = int(d.sum())
    dist = np.zeros(2 * off + 1, dtype=object)
    dist[off] = 1
    for v in d:
        if v == 0:
            continue
        new = np.zeros_like(dist)
        new[v:] += dist[:-v] if v else dist
        new[:-v] += dist[v:]
        dist = new
    total = sum(dist)
    s_obs = abs(int(np.sum(np.asarray(d))))
    return None, dist, off, total


def two_sided_p(d):
    d = np.asarray(d, int)
    _, dist, off, total = exact_sum_p(d)
    s = abs(int(d.sum()))
    tail = sum(dist[k] for k in range(len(dist)) if abs(k - off) >= s)
    return float(tail / total)


def main():
    d = json.loads((ROOT / "reports/d452/confirm_main.json").read_text())
    flight = float(d["flight_s"])
    avoid, lead, side_of, pair_of = {a: {} for a in ARMS}, {a: {} for a in ARMS}, {}, {}
    disagree = 0
    for blk in d["blocks"]:
        if blk.get("kind") != "gf":
            continue
        arm, bi = blk["angle"], int(blk["block"])
        plan = d["plans"][f"block{bi}"]
        for r in blk["episodes"]:
            z = np.load(ROOT / r["file"])
            hit = z["hit"][-1] > 0.5
            alarm = z["alarm"] > 0.5
            for e, hb in enumerate(r["episode_records"]["has_ball"]):
                if not hb:
                    continue
                p = plan[e]
                k = (bi, e)
                side_of[k], pair_of[k] = p["side"], p["pair"]
                disagree += int(bool(hit[e]) != bool(r["episode_records"]["hit"][e]))
                avoid[arm][k] = not bool(hit[e])
                idx = np.flatnonzero(alarm[:, e])
                t_arr = p["launch_step"] * DT + flight
                t_al = None if not len(idx) else (idx[0] + 1) * DT
                pre = t_al is not None and t_al < p["launch_step"] * DT - 1e-9
                lead[arm][k] = None if (t_al is None or pre) else t_arr - t_al
    pairs = {}
    for k, m in pair_of.items():
        pairs.setdefault(m, {})[side_of[k]] = k
    pairs = {m: v for m, v in pairs.items() if set(v) == {"left", "right"}}
    out = {"raw_vs_record_hit_disagreements": disagree, "pairs": len(pairs), "side_avoid": {}, "asymmetry": {}, "interaction": {}}
    for a in ARMS:
        for s in ("left", "right"):
            ks = [k for k in avoid[a] if side_of[k] == s]
            out["side_avoid"][f"{a}|{s}"] = {"avoid": int(sum(avoid[a][k] for k in ks)), "n": len(ks)}
        A = np.array([int(avoid[a][v["left"]]) - int(avoid[a][v["right"]]) for v in pairs.values()])
        out["asymmetry"][a] = {"A_left_minus_right": float(A.mean()), "t_ci95": tci(A)}
    for name, (f, s) in {"H1": ("G0", "TTC_d321"), "H2": ("G0", "G1sym")}.items():
        dd = np.array([(int(avoid[s][v["right"]]) - int(avoid[f][v["right"]])) - (int(avoid[s][v["left"]]) - int(avoid[f][v["left"]]))
                       for v in pairs.values()])
        out["interaction"][name] = {"delta": float(dd.mean()), "t_ci95": tci(dd), "p_exact_signflip_sum": two_sided_p(dd),
                                    "t": float(dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd))))}
    dl = [lead["G0"][v["left"]] - lead["G0"][v["right"]] for v in pairs.values()
          if lead["G0"][v["left"]] is not None and lead["G0"][v["right"]] is not None]
    out["g0_lead_left_minus_right"] = {"pairs": len(dl), "mean_s": float(np.mean(dl)), "t_ci95": tci(dl)}

    ana = json.loads((ROOT / "results/f4/f4_d452_confirm.json").read_text())["analysis"]
    close = lambda x, y, tol=1e-9: abs(x - y) <= tol   # noqa: E731
    chk = {
        "side_avoid": all(out["side_avoid"][k]["avoid"] == ana["side_avoid"][k]["avoid"] for k in out["side_avoid"]),
        "asymmetry_point": all(close(out["asymmetry"][a]["A_left_minus_right"], ana["asymmetry"][a]["A_left_minus_right"]) for a in ARMS),
        "delta": all(close(out["interaction"][h]["delta"], ana[h]["delta_right_minus_left"]) for h in ("H1", "H2")),
        "t_stat": all(close(out["interaction"][h]["t"], ana[h]["t"], 1e-6) for h in ("H1", "H2")),
        "exact_p_rel": all(abs(out["interaction"][h]["p_exact_signflip_sum"] / ana[h]["p_exact_signflip_sum"] - 1) < 1e-6 for h in ("H1", "H2")),
        "t_ci95": all(close(a, b, 1e-3) for h in ("H1", "H2") for a, b in zip(out["interaction"][h]["t_ci95"], ana[h]["t_ci95"])),
        "g0_lead_mean": close(out["g0_lead_left_minus_right"]["mean_s"], ana["mechanism"]["G0|lead_left_minus_right"]["mean_s"], 1e-9),
        "g0_lead_pairs": out["g0_lead_left_minus_right"]["pairs"] == ana["mechanism"]["G0|lead_left_minus_right"]["pairs"],
        "raw_hit_matches_record": disagree == 0,
    }
    out["check_vs_registered_analysis"] = chk
    out["all_match"] = all(chk.values())
    dst = ROOT / "reports/d453/recount.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    import subprocess
    from datetime import datetime, timezone
    head = subprocess.check_output(["git", "rev-parse", "--short=8", "HEAD"], cwd=ROOT, text=True).strip()
    res = {"_provenance": {"source": "data/derived/d452_main/*.npz · reports/d452/confirm_main.json (계획)", "script": "scripts/d453_recount.py",
                           "run_id": "d453_recount", "generating_commit_inferred": head, "collected_at_commit": head,
                           "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}, **out}
    (ROOT / "results/f4/f4_d453_recount.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if out["all_match"] else 1


if __name__ == "__main__":
    sys.exit(main())
