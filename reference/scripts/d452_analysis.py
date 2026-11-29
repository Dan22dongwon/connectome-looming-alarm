"""D452 - 좌우 상호작용 확인 실험 분석 (사전등록 docs/d452_prereg.md, 실행 전 커밋, numpy만).

단위 = 거울 짝 m (블록 b의 환경 e와 e+16). 감지기 쌍 (앞, 뒤)의 짝 차 δ = 회피(뒤) − 회피(앞).
  D_m = δ(오른쪽) − δ(왼쪽) ∈ {−2..2},  Δ = mean(D_m) = 감지기 × 방향 상호작용(오른쪽 − 왼쪽).
H1: (G0, TTC_d321)  H2: (G0, G1sym). 양측, Holm(2) α 0.05.
1차 검정: 짝 안 좌우 라벨 교환 = D_m 부호 뒤집기, **스튜던트화 통계량**(mean/SE), 몬테카를로 200,000회(씨 고정).
  강한 귀무(짝 안 좌우 교환가능)에서 정확(MC 오차 제외), 약한 귀무(평균 같음)에서 점근 유효.
보조: 원 합 S = ΣD_m의 정확 부호 뒤집기(동적계획) · t 구간 · 짝 재표집 붓스트랩 구간.
H2 '감소' 판정 보조 조건: A(det) = 회피(왼) − 회피(오) 에서 |A(G1sym)| < |A(G0)| (구간과 함께 보고).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import f4_d452_plan as mp   # noqa: E402

MC = 200_000
MC_SEED = 20261452
T975 = {5: 2.5706, 95: 1.9853}


def signflip_exact_sum(d: np.ndarray) -> float:
    """S = Σ s_m d_m (s = ±1 같은 확률)의 정확 분포로 양측 p = P(|S| ≥ |obs|). d는 정수."""
    d = np.asarray(d, int)
    off = int(np.abs(d).sum())
    dist = np.zeros(2 * off + 1)
    dist[off] = 1.0
    for v in np.abs(d):
        if v == 0:
            continue
        new = np.zeros_like(dist)
        new[v:] += 0.5 * dist[:-v]          # +v
        new[:-v] += 0.5 * dist[v:]          # −v (부호 뒤집기는 |v|만 중요하다)
        dist = new
    obs = abs(int(d.sum()))
    sums = np.arange(-off, off + 1)
    return float(dist[np.abs(sums) >= obs].sum())


def signflip_studentized(d: np.ndarray, n_mc: int = MC, seed: int = MC_SEED) -> dict:
    d = np.asarray(d, float)
    n = len(d)
    def tstat(x):
        sd = x.std(ddof=1)
        return 0.0 if sd == 0 else x.mean() / (sd / np.sqrt(n))
    obs = abs(tstat(d))
    if obs == 0:
        return {"p": 1.0, "mc_se": 0.0, "t": 0.0}
    rng = np.random.default_rng(seed)
    hits = 0
    done = 0
    while done < n_mc:
        k = min(20_000, n_mc - done)
        s = rng.choice((-1.0, 1.0), size=(k, n))
        x = s * d
        m = x.mean(1)
        sd = x.std(1, ddof=1)
        t = np.where(sd > 0, m / (sd / np.sqrt(n)), 0.0)
        hits += int((np.abs(t) >= obs - 1e-12).sum())
        done += k
    p = (hits + 1) / (n_mc + 1)
    return {"p": float(p), "mc_se": float(np.sqrt(p * (1 - p) / n_mc)), "t": float(tstat(d))}


def t_interval(x: np.ndarray, t975: float | None = None) -> list[float]:
    x = np.asarray(x, float)
    n = len(x)
    q = t975 if t975 is not None else (T975.get(n - 1) or 1.96)
    h = q * x.std(ddof=1) / np.sqrt(n)
    return [float(x.mean() - h), float(x.mean() + h)]


def bootstrap(x: np.ndarray, reps: int = 10_000, seed: int = MC_SEED) -> list[float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (reps, len(x)))].mean(1)
    return np.quantile(b, [0.025, 0.975]).tolist()


def holm(ps: dict) -> dict:
    order = sorted(ps, key=ps.get)
    m = len(order)
    adj, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * ps[k]))
        adj[k] = running
    return adj


def interaction(avoid: dict, first: str, second: str, pairs: dict) -> dict:
    """avoid[arm][(블록, 환경)] = bool. pairs[m] = ((b, eL), (b, eR), 블록, 층)."""
    D, by_block, by_stratum, missing = [], {}, {}, 0
    for m, (kL, kR, b, s) in pairs.items():
        try:
            dl = int(avoid[second][kL]) - int(avoid[first][kL])
            dr = int(avoid[second][kR]) - int(avoid[first][kR])
        except KeyError:
            missing += 1
            continue
        D.append(dr - dl)
        by_block.setdefault(b, []).append(dr - dl)
        by_stratum.setdefault(s, []).append(dr - dl)
    D = np.array(D)
    st = signflip_studentized(D)
    blocks = {str(k): float(np.mean(v)) for k, v in sorted(by_block.items())}
    bsum = [int(np.sum(v)) for _, v in sorted(by_block.items())]
    return {"pairs": int(len(D)), "missing_pairs": missing, "delta_right_minus_left": float(D.mean()),
            "p_studentized_signflip": st["p"], "mc_se": st["mc_se"], "t": st["t"],
            "p_exact_signflip_sum": signflip_exact_sum(D), "t_ci95": t_interval(D), "bootstrap_ci95": bootstrap(D),
            "by_block": blocks, "block_signflip_exact_p": signflip_exact_sum(np.array(bsum)),
            "block_cluster_t_ci95": t_interval(np.array(list(blocks.values()))),
            "by_stratum": {str(k): {"n": len(v), "delta": float(np.mean(v))} for k, v in sorted(by_stratum.items())}}


def asymmetry(avoid: dict, arm: str, pairs: dict) -> dict:
    d = np.array([int(avoid[arm][kL]) - int(avoid[arm][kR]) for kL, kR, _, _ in pairs.values()
                  if kL in avoid[arm] and kR in avoid[arm]])
    return {"A_left_minus_right": float(d.mean()), "t_ci95": t_interval(d), "bootstrap_ci95": bootstrap(d), "pairs": int(len(d))}


def mirror_pairs(plans: dict) -> dict:
    out = {}
    for name, pl in plans.items():
        b = int(name[5:])
        for e in range(mp.HALF):
            out[pl[e]["pair"]] = ((b, e), (b, e + mp.HALF), b, pl[e]["stratum"])
    return out


def load(payload_path: Path) -> dict:
    import f4_v3_plan as vp
    d = json.loads(payload_path.read_text())
    flight = float(d["flight_s"])
    thr = {"G0": 0.210976, "G1sym": 0.201467, "TTC_d321": 0.388309}
    avoid, ev_rows = {a: {} for a in mp.ARMS}, []
    for blk in d["blocks"]:
        if blk.get("kind") != "gf":
            continue
        arm, bi = blk["angle"], int(blk["block"])
        plan = d["plans"][f"block{bi}"]
        for r in blk["episodes"]:
            z = np.load(ROOT / r["file"]) if not Path(r["file"]).is_absolute() else np.load(r["file"])
            for e, hb in enumerate(r["episode_records"]["has_ball"]):
                if not hb:
                    continue
                p = plan[e]
                rec = {k: z[k][:, e] for k in ("alarm", "side", "cmd_vy", "root_pos", "root_quat", "ball_uvz", "hit")}
                ev = vp.episode_events(rec, launch_step=int(p["launch_step"]), flight_s=flight)
                avoid[arm][(bi, e)] = not bool(r["episode_records"]["hit"][e])
                sc = z["score"][:, e] if "score" in z.files else np.zeros(len(rec["alarm"]))
                above = np.flatnonzero(sc >= thr[arm] - 1e-9)
                t_first = None if not len(above) else float((above[0] + 1) * vp.POLICY_DT_S)
                final_lat = None
                if ev["t_alarm_s"] is not None:
                    i_a = int(round(ev["t_alarm_s"] / vp.POLICY_DT_S)) - 1
                    axis = vp.lateral_axis(rec["root_quat"][i_a])
                    pos = np.asarray(rec["root_pos"], float)
                    final_lat = float((pos[-1, :2] - pos[i_a, :2]) @ axis)
                ev_rows.append({"arm": arm, "block": bi, "env": e, "side": p["side"], "pair": p["pair"], "stratum": p["stratum"],
                                "avoid": avoid[arm][(bi, e)], "t_arrive": ev["t_arrive_s"], "t_first_cross": t_first,
                                "t_latch": ev["t_alarm_s"], "t_cmd": ev["t_cmd_effective_s"], "t_move": ev["t_move_start_s"],
                                "lead": ev["lead_s"], "pre": ev["pre_launch_alarm"],
                                "dir_err": (None if ev["cmd_sign"] is None else bool(ev["cmd_sign"] != -np.sign(p["bearing_deg"]))),
                                "lat_arrival": ev.get("lateral_at_arrival_m"), "lat_final": final_lat})
    return {"avoid": avoid, "events": ev_rows, "pairs": mirror_pairs(d["plans"]), "payload": d}


def mechanism(events: list[dict], pairs: dict) -> dict:
    def med(v):
        v = [x for x in v if x is not None]
        return None if not v else float(np.median(v))
    out = {}
    for arm in mp.ARMS:
        for side in ("left", "right"):
            S = [x for x in events if x["arm"] == arm and x["side"] == side]
            rel = lambda k: [(x[k] - x["t_arrive"]) if x[k] is not None else None for x in S]   # noqa: E731
            out[f"{arm}|{side}"] = {"n": len(S), "avoid": sum(x["avoid"] for x in S),
                                    "first_cross_minus_arrival_s": med(rel("t_first_cross")), "latch_minus_arrival_s": med(rel("t_latch")),
                                    "cmd_minus_latch_s": med([(x["t_cmd"] - x["t_latch"]) if x["t_cmd"] is not None and x["t_latch"] is not None else None for x in S]),
                                    "move_minus_latch_s": med([(x["t_move"] - x["t_latch"]) if x["t_move"] is not None and x["t_latch"] is not None else None for x in S]),
                                    "lead_median_s": med([x["lead"] for x in S if not x["pre"]]),
                                    "dir_errors": sum(1 for x in S if x["dir_err"]), "dir_n": sum(1 for x in S if x["dir_err"] is not None),
                                    "lat_at_arrival_median_m": med([abs(x["lat_arrival"]) if x["lat_arrival"] is not None else None for x in S]),
                                    "lat_final_median_m": med([abs(x["lat_final"]) if x["lat_final"] is not None else None for x in S]),
                                    "prelaunch": sum(1 for x in S if x["pre"])}
        # 짝 안 선행 차 (왼 − 오) - G0 오른쪽 지연 재현 점검
        by = {(x["pair"], x["side"]): x["lead"] for x in events if x["arm"] == arm and not x["pre"]}
        dl = np.array([by[(m, "left")] - by[(m, "right")] for m in pairs if by.get((m, "left")) is not None and by.get((m, "right")) is not None])
        out[f"{arm}|lead_left_minus_right"] = {"pairs": int(len(dl)), "mean_s": float(dl.mean()) if len(dl) else None,
                                               "median_s": float(np.median(dl)) if len(dl) else None,
                                               "t_ci95": t_interval(dl) if len(dl) > 2 else None}
    return out


def analyse(L: dict) -> dict:
    A, P = L["avoid"], L["pairs"]
    h1 = interaction(A, *mp.H1, P)
    h2 = interaction(A, *mp.H2, P)
    adj = holm({"H1": h1["p_studentized_signflip"], "H2": h2["p_studentized_signflip"]})
    h1["p_holm"], h2["p_holm"] = adj["H1"], adj["H2"]
    asym = {a: asymmetry(A, a, P) for a in mp.ARMS}
    h2["reduction_condition_abs_A_smaller"] = abs(asym["G1sym"]["A_left_minus_right"]) < abs(asym["G0"]["A_left_minus_right"])
    side = {}
    for a in mp.ARMS:
        for s in ("left", "right"):
            ks = [k for k in A[a] if (k[1] < mp.HALF) == (s == "left")]
            side[f"{a}|{s}"] = {"avoid": int(sum(A[a][k] for k in ks)), "n": len(ks)}
    return {"H1": h1, "H2": h2, "asymmetry": asym, "side_avoid": side, "mechanism": mechanism(L["events"], P)}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", default="reports/d452/confirm_main.json")
    ap.add_argument("--out", default="reports/d452/confirm_analysis.json")
    a = ap.parse_args(argv)
    L = load(ROOT / a.payload)
    res = analyse(L)
    res["blocks_run"] = sorted({(b["block"], b["angle"]) for b in L["payload"]["blocks"] if b.get("kind") == "gf"})
    res["stopped_for_budget"] = L["payload"].get("stopped_for_budget")
    (ROOT / a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("H1", "H2", "asymmetry", "side_avoid")}, ensure_ascii=False, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
