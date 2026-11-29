"""D450 G - 256쌍 확인 실험 분석 (사전등록 docs/d450_prereg.md 그대로, 실행 전 커밋).

단위 = (블록, 환경) 공 에피소드 짝. 1차: G0 대 TTC_d321 회피(피격 없음)의 정확 McNemar 양측 + 반전 조건부 정확 구간(D443 규칙).
보조(등록): G1sym 대 TTC_d321. 탐색: G0 대 G1sym. 민감도: 유형 10종 효과 · 블록 단위 부호 뒤집기 정확 검정(2^8) ·
유형 단위 부호 뒤집기 정확 검정(2^10). 2차(서술): 무공 6 s 헛경보(팔마다 k/n, 정확 구간, 0.10 대비 단측 정확),
경보 선행(명령 작동 기준) · 발사 전 경보 · 방향 오류(정면 밖) · 넘어짐. 실패 · 누락은 분모에 남긴다(빠진 짝은 따로 센다).
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import f4_d450_plan as cp            # noqa: E402
import f4_paired_stats as ps         # noqa: E402


# ------------------------------------------------------------------ 순수 함수 --- #
def pair_table(a: dict, b: dict) -> dict:
    """a, b: {(블록, 환경): 회피(bool) 또는 None(누락)} → 2 × 2 + 누락."""
    keys = sorted(set(a) | set(b))
    both = only_a = only_b = neither = missing = 0
    for k in keys:
        x, y = a.get(k), b.get(k)
        if x is None or y is None:
            missing += 1
            continue
        if x and y:
            both += 1
        elif x:
            only_a += 1
        elif y:
            only_b += 1
        else:
            neither += 1
    return {"both": both, "only_first": only_a, "only_second": only_b, "neither": neither, "missing_pairs": missing}


def compare(a: dict, b: dict, label: tuple[str, str]) -> dict:
    t = pair_table(a, b)
    rep = ps.paired_report(t["both"], t["only_first"], t["only_second"], t["neither"])
    return {"arms": list(label), "table": t, **rep,
            "note": f"diff_2_minus_1 = {label[1]} − {label[0]} 회피율 차 (짝)"}


def sign_flip_exact(nets: list[int]) -> float:
    """군집별 순 불일치(b − c)의 합에 대한 정확 부호 뒤집기 양측 p (2^k 경우 전부)."""
    obs = abs(sum(nets))
    if not nets:
        return 1.0
    cnt = tot = 0
    for signs in itertools.product((1, -1), repeat=len(nets)):
        tot += 1
        cnt += abs(sum(s * v for s, v in zip(signs, nets))) >= obs - 1e-12
    return cnt / tot


def cluster_sensitivity(a: dict, b: dict, types: dict) -> dict:
    """types: {(블록, 환경): 유형}. 블록 단위 · 유형 단위 순 불일치와 정확 부호 뒤집기 검정, 유형별 효과."""
    by_block, by_type = {}, {}
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        if x is None or y is None:
            continue
        net = int(bool(y) and not x) - int(bool(x) and not y)       # 둘째 − 첫째
        by_block.setdefault(k[0], []).append((x, y, net))
        by_type.setdefault(types[k], []).append((x, y, net))
    def summ(groups):
        return {str(g): {"pairs": len(v), "first_avoid": sum(bool(x) for x, _, _ in v),
                         "second_avoid": sum(bool(y) for _, y, _ in v), "net_second_minus_first": sum(n for *_, n in v),
                         **{k2: v2 for k2, v2 in ps.paired_report(
                             sum(1 for x, y, _ in v if x and y), sum(1 for x, y, _ in v if x and not y),
                             sum(1 for x, y, _ in v if y and not x), sum(1 for x, y, _ in v if not x and not y)).items()
                            if k2 in ("diff_2_minus_1", "diff_ci95_conditional_exact", "mcnemar_exact_p")}}
                for g, v in sorted(groups.items())}
    return {"by_block": summ(by_block), "by_type": summ(by_type),
            "block_sign_flip_p": sign_flip_exact([sum(n for *_, n in v) for v in by_block.values()]),
            "type_sign_flip_p": sign_flip_exact([sum(n for *_, n in v) for v in by_type.values()])}


def null_fa(alarms: list[bool | None]) -> dict:
    k = sum(1 for x in alarms if x)
    n = sum(1 for x in alarms if x is not None)
    lo, hi = ps.clopper_pearson(k, n) if n else (0.0, 1.0)
    return {"alarmed": k, "n": n, "missing": sum(1 for x in alarms if x is None), "rate": k / n if n else None,
            "cp95": [lo, hi], "p_one_sided_below_0.10": float(ps._binom_cdf(k, n, 0.10)) if n else None}


# ------------------------------------------------------------------ 기록 읽기 --- #
def load(payload_path: Path) -> dict:
    import f4_v3_plan as vp
    d = json.loads(payload_path.read_text())
    flight = float(d["flight_s"])
    arms = {a: {"avoid": {}, "null_alarm": [], "lead": [], "prelaunch": 0, "ball_eps": 0, "dir_err": 0, "dir_n": 0,
                "fell": 0, "alarm_ball": 0, "first_null_alarm_s": []} for a in cp.ARMS}
    types = {}
    for blk in d["blocks"]:
        if blk.get("kind") != "gf":
            continue
        arm, bi = blk["angle"], int(blk["block"])
        plan = d["plans"][f"block{bi}"]
        for r in blk["episodes"]:
            z = np.load(ROOT / r["file"])
            for e, hb in enumerate(r["episode_records"]["has_ball"]):
                if hb:
                    p = plan[e]
                    types[(bi, e)] = p["type"]
                    rec = {k: z[k][:, e] for k in ("alarm", "side", "cmd_vy", "root_pos", "root_quat", "ball_uvz", "hit")}
                    ev = vp.episode_events(rec, launch_step=int(p["launch_step"]), flight_s=flight)
                    A = arms[arm]
                    A["ball_eps"] += 1
                    A["avoid"][(bi, e)] = not bool(r["episode_records"]["hit"][e])
                    A["fell"] += int(bool(r["episode_records"]["fell"][e]))
                    if ev["t_alarm_s"] is not None:
                        A["alarm_ball"] += 1
                    if ev["pre_launch_alarm"]:
                        A["prelaunch"] += 1
                    elif ev["lead_s"] is not None:
                        A["lead"].append(ev["lead_s"])
                    if not p["frontal"] and ev["cmd_sign"] is not None:
                        A["dir_n"] += 1
                        A["dir_err"] += int(ev["cmd_sign"] != -np.sign(p["bearing_deg"]))
                else:
                    a = z["alarm"][:, e] > 0.5
                    arms[arm]["null_alarm"].append(bool(a.any()))
                    if a.any():
                        arms[arm]["first_null_alarm_s"].append(round((int(np.argmax(a)) + 1) * vp.POLICY_DT_S, 3))
    return {"arms": arms, "types": types, "payload": d}


def analyse(L: dict) -> dict:
    A, types = L["arms"], L["types"]
    out = {"primary": compare(A["G0"]["avoid"], A["TTC_d321"]["avoid"], cp.PRIMARY),
           "secondary": compare(A["G1sym"]["avoid"], A["TTC_d321"]["avoid"], cp.SECONDARY),
           "exploratory": compare(A["G0"]["avoid"], A["G1sym"]["avoid"], cp.EXPLORATORY)}
    out["primary_sensitivity"] = cluster_sensitivity(A["G0"]["avoid"], A["TTC_d321"]["avoid"], types)
    out["secondary_sensitivity"] = cluster_sensitivity(A["G1sym"]["avoid"], A["TTC_d321"]["avoid"], types)
    out["per_arm"] = {}
    for arm, v in A.items():
        n = v["ball_eps"]
        lo, hi = ps.clopper_pearson(sum(v["avoid"].values()), n) if n else (0, 1)
        out["per_arm"][arm] = {"ball_episodes": n, "avoid": sum(v["avoid"].values()), "avoid_rate": (sum(v["avoid"].values()) / n) if n else None,
                               "avoid_cp95": [lo, hi], "alarmed_balls": v["alarm_ball"], "prelaunch_alarms": v["prelaunch"],
                               "lead_s_quantiles": np.quantile(v["lead"], [0, .25, .5, .75, 1]).round(3).tolist() if v["lead"] else None,
                               "lead_ge_0.43": float(np.mean([x >= 0.43 for x in v["lead"]])) if v["lead"] else None,
                               "direction_errors_nonfrontal": v["dir_err"], "direction_n_nonfrontal": v["dir_n"],
                               "fell": v["fell"], "null_fa": null_fa(v["null_alarm"]),
                               "first_null_alarm_s": sorted(v["first_null_alarm_s"])}
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", default="reports/d450/confirm_main.json")
    ap.add_argument("--out", default="reports/d450/confirm_analysis.json")
    a = ap.parse_args(argv)
    L = load(ROOT / a.payload)
    res = analyse(L)
    res["blocks_run"] = sorted({(b["block"], b["angle"]) for b in L["payload"]["blocks"] if b.get("kind") == "gf"})
    res["stopped_for_budget"] = L["payload"].get("stopped_for_budget")
    (ROOT / a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("primary", "secondary", "exploratory")}, ensure_ascii=False, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
