"""실험 C 기록 점검 [탐색] (D314 (가) 조건, 재실행 없음).

1. **균형** - 기록 줄을 짝 계획(`episode_plan_for`)에 맞대어 장면 공변량(공 유무 · 방위 ·
   정면 띠 · 조준 쪽 · 발사 시각)을 되살리고 감지기 사이를 비교한다.
2. **순서 효과** - 감지기마다 첫 에피소드 번호 몇 개와 나머지를 비교한다.
3. **④·⑦ 방향 누적** - 방위 누적합이 에피소드마다 비워지는지 기록으로 본다.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f3_logic as f3  # noqa: E402

ORDER = ("engineered", "circuit_gf", "circuit_pattern", "circuit_shuffled", "ttc_integrator")
MARK = {"circuit_gf": "⑥", "circuit_pattern": "②", "circuit_shuffled": "③",
        "engineered": "④", "ttc_integrator": "⑦"}
FRONTAL = 5.0
SEED = 20291101


def _gammainc_upper_reg(a: float, x: float) -> float:
    """정규화 상부 불완전 감마 Q(a, x) - 카이제곱 p값용 (scipy가 없다)."""
    import math
    if x <= 0:
        return 1.0
    if x < a + 1:
        term = total = 1.0 / a
        n = a
        for _ in range(10_000):
            n += 1
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(-x + a * math.log(x) - math.lgamma(a)))
    b, c, d = x + 1 - a, 1e300, 1.0 / (x + 1 - a)
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_contingency_p(table) -> float:
    """카이제곱 독립성 검정 p값 (연속 보정 없음)."""
    rows = [list(map(float, r)) for r in table]
    total = sum(map(sum, rows))
    col = [sum(r[j] for r in rows) for j in range(len(rows[0]))]
    stat = 0.0
    for r in rows:
        rs = sum(r)
        for j, obs in enumerate(r):
            exp = rs * col[j] / total
            if exp > 0:
                stat += (obs - exp) ** 2 / exp
    dof = (len(rows) - 1) * (sum(1 for c in col if c > 0) - 1)
    return 1.0 if dof <= 0 else _gammainc_upper_reg(dof / 2.0, stat / 2.0)


def ks_2samp_p(a, b) -> float:
    """두 표본 KS 검정 p값 (점근 콜모고로프 분포)."""
    import math
    a, b = sorted(a), sorted(b)
    n, m = len(a), len(b)
    if not n or not m:
        return 1.0
    i = j = 0
    d = 0.0
    while i < n and j < m:
        x = min(a[i], b[j])
        while i < n and a[i] <= x:
            i += 1
        while j < m and b[j] <= x:
            j += 1
        d = max(d, abs(i / n - j / m))
    en = math.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d
    total = sum(2 * (-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return min(1.0, max(0.0, total))


def plan_key(plan) -> tuple:
    return (bool(plan["has_ball"]), round(float(plan["bearing_deg"]), 2) if plan["has_ball"] else 0.0)


def rec_key(row) -> tuple:
    return (bool(row["has_ball"]), round(float(row["bearing_deg"]), 2) if row["has_ball"] else 0.0)


def align(rows, plans, *, max_offset: int = 400):
    """기록 줄(번호 순)이 계획 수열의 어디서 시작하는지 찾는다. 못 찾으면 None."""
    # 방위는 환경 텐서에 float32로 들어가 계획(float64)과 소수 둘째 자리에서 어긋날 수
    # 있다(11.045 → 11.05 대 11.04). 0.02° 안이면 같은 장면으로 본다.
    keys = [rec_key(r) for r in rows]
    pk = [plan_key(p) for p in plans]

    def same(a, b):
        return a[0] == b[0] and abs(a[1] - b[1]) <= 0.02

    for off in range(max_offset):
        window = pk[off:off + len(keys)]
        if len(window) == len(keys) and all(same(a, b) for a, b in zip(window, keys)):
            return off
    return None


def cell_audit(path: Path, distance: float) -> dict:
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["detector"], r["env_id"])].append(r)
    envs = sorted({r["env_id"] for r in rows})
    plans = {e: [f3.episode_plan_for(SEED, e, k, speed_m_s=10.0, distance_m=distance,
                                      settle_s=1.8, window_s=2.0) for k in range(700)]
             for e in envs}
    cov = collections.defaultdict(list)
    aligned = collections.Counter()
    offsets = collections.defaultdict(dict)
    for (det, env), group in by.items():
        group.sort(key=lambda r: r["episode_index"])
        off = align(group, plans[env])
        if off is None:
            aligned[(det, "실패")] += 1
            continue
        aligned[(det, "성공")] += 1
        offsets[det][env] = off
        for i, r in enumerate(group):
            plan = plans[env][off + i]
            cov[det].append({"has_ball": plan["has_ball"],
                             "bearing": float(plan["bearing_deg"]),
                             "launch_step": int(plan["launch_step"]),
                             "episode_index": r["episode_index"],
                             "record": r})
    return {"cov": cov, "aligned": aligned, "offsets": offsets}


def main(argv=None) -> int:
    import argparse

    import numpy as np

    parser = argparse.ArgumentParser(description="실험 C 기록 점검 [탐색]")
    parser.add_argument("--first", type=int, default=2, help="순서 효과: 첫 번호 몇 개")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_expC_audit_main.json"))
    args = parser.parse_args(argv)

    out = {"stage": "f3_expC_audit", "mark": "[탐색]", "cells": {}}
    for aim in ("0p15", "0p00"):
        for dist in ("4p4", "5p4", "6p4", "7p4"):
            tag = f"d{dist}_off{aim}"
            path = PROJECT_ROOT / "reports" / f"f3_expC_records_{tag}.json"
            audit = cell_audit(path, float(dist.replace("p", ".")))
            cov = audit["cov"]
            cell = {"aligned": {f"{MARK[d]}{k}": v for (d, k), v in audit["aligned"].items()},
                    "detectors": {}, "tests": {}}
            balls = {d: [c for c in cov[d] if c["has_ball"]] for d in ORDER}
            for det in ORDER:
                allc, b = cov[det], balls[det]
                bear = np.array([c["bearing"] for c in b])
                launch = np.array([c["launch_step"] for c in b])
                first = [c["record"] for c in b if c["episode_index"] < args.first]
                rest = [c["record"] for c in b if c["episode_index"] >= args.first]
                nf = [c["record"] for c in allc if not c["has_ball"] and c["episode_index"] < args.first]
                nr = [c["record"] for c in allc if not c["has_ball"] and c["episode_index"] >= args.first]
                avoid = lambda rs: round(sum(1 for r in rs if not r["hit"]) / len(rs), 4) if rs else None
                nalarm = lambda rs: round(sum(1 for r in rs if r["alarmed"]) / len(rs), 4) if rs else None
                # 방향 정답률 (정면 띠 제외, 경보 난 공) - 첫 번호 대 나머지
                def dir_acc(rs):
                    judged = [r for r in rs if r["alarmed"] and abs(r["bearing_deg"]) >= FRONTAL]
                    return (round(sum(1 for r in judged if r["direction_correct"]) / len(judged), 4)
                            if judged else None, len(judged))
                cell["detectors"][MARK[det]] = {
                    "n_episode": len(allc), "n_ball": len(b),
                    "ball_share": round(len(b) / len(allc), 4) if allc else None,
                    "frontal_share": round(float(np.mean(np.abs(bear) < FRONTAL)), 4) if b else None,
                    "bearing_mean": round(float(bear.mean()), 3) if b else None,
                    "bearing_abs_median": round(float(np.median(np.abs(bear))), 3) if b else None,
                    "aim_side_left_share": round(float(np.mean(bear > 0)), 4) if b else None,
                    "launch_step_median": float(np.median(launch)) if b else None,
                    "order": {"first_n_ball": len(first), "first_avoid": avoid(first),
                              "rest_avoid": avoid(rest),
                              "first_null_alarm": nalarm(nf), "rest_null_alarm": nalarm(nr),
                              "first_dir_acc": dir_acc(first), "rest_dir_acc": dir_acc(rest)},
                }
            # 검정 [탐색]: 공 유무·정면 띠·조준 쪽은 카이제곱, 방위·발사 시각은 KS(쌍마다 최소 p)
            def chi(fn):
                table = [[sum(1 for c in cov[d] if fn(c)), sum(1 for c in cov[d] if not fn(c))]
                         for d in ORDER]
                table = [row for row in table if sum(row)]
                return round(float(chi2_contingency_p(table)), 4)
            def chi_b(fn):
                table = [[sum(1 for c in balls[d] if fn(c)), sum(1 for c in balls[d] if not fn(c))]
                         for d in ORDER]
                return round(float(chi2_contingency_p(table)), 4)
            def ks_min(key):
                ps = []
                for i, a in enumerate(ORDER):
                    for b2 in ORDER[i + 1:]:
                        ps.append(ks_2samp_p([c[key] for c in balls[a]],
                                             [c[key] for c in balls[b2]]))
                return round(float(min(ps)), 4)
            cell["tests"] = {"has_ball_chi2_p": chi(lambda c: c["has_ball"]),
                             "frontal_chi2_p": chi_b(lambda c: abs(c["bearing"]) < FRONTAL),
                             "aim_side_chi2_p": chi_b(lambda c: c["bearing"] > 0),
                             "bearing_ks_min_p": ks_min("bearing"),
                             "launch_ks_min_p": ks_min("launch_step"),
                             "n_pairs_ks": 10,
                             "note": "[탐색] 다중 비교 보정 없음 - 칸 8 × 검정 5 = 40개"}
            out["cells"][tag] = cell
            fr = [cell["detectors"][MARK[d]]["frontal_share"] for d in ORDER]
            print(f"{tag}: 정렬 {dict(cell['aligned'])} · 정면 띠 {fr} · 검정 {cell['tests']['has_ball_chi2_p']}/"
                  f"{cell['tests']['frontal_chi2_p']}/{cell['tests']['aim_side_chi2_p']}/"
                  f"{cell['tests']['bearing_ks_min_p']}/{cell['tests']['launch_ks_min_p']}", flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
