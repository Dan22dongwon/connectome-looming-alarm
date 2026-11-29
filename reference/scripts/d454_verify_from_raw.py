"""D454 - 심사 패키지 안에서 그대로 돌리는 원자료 재계산 (numpy만 · GPU · scipy 불필요).

패키지에 들어 있는 원시 npz(`raw_data/`)와 실행 기록(`run_records/`, 계획 · 에피소드 기록)만으로
D450 1차 · 보조 McNemar와 D452 H1 · H2 상호작용 · 비대칭 · G0 선행 차를 다시 세고,
패키지의 결과 파일(`data_results/results/f4/`)과 비교한다.

쓰기 (패키지 루트에서):  python3 code_stats/scripts/d454_verify_from_raw.py .
저장소 루트에서도 돈다:   python3 scripts/d454_verify_from_raw.py --repo
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

DT = 0.02


def paths(base: Path, repo: bool):
    if repo:
        return {"rec": {r: base / f"reports/{r}/confirm_main.json" for r in ("d450", "d452")},
                "raw": base, "res": base / "results/f4"}
    return {"rec": {r: base / f"run_records/{r}_confirm_main.json" for r in ("d450", "d452")},
            "raw": base / "raw_data", "res": base / "data_results/results/f4"}


def load_run(rec_path: Path, raw_root: Path, repo: bool):
    d = json.loads(rec_path.read_text())
    flight = float(d["flight_s"])
    rows = []
    for blk in d["blocks"]:
        if blk.get("kind") != "gf":
            continue
        bi, arm = int(blk["block"]), blk["angle"]
        plan = d["plans"][f"block{bi}"]
        for r in blk["episodes"]:
            f = r["file"]
            npz = raw_root / f if repo else raw_root / Path(f).relative_to("data/derived")
            z = np.load(npz)
            hit, alarm = z["hit"][-1] > 0.5, z["alarm"] > 0.5
            for e, hb in enumerate(r["episode_records"]["has_ball"]):
                if not hb:
                    continue
                p = plan[e]
                idx = np.flatnonzero(alarm[:, e])
                step = int(idx[0] + 1) if len(idx) else None
                lead = None
                if step is not None and step * DT >= p["launch_step"] * DT - 1e-9:
                    lead = p["launch_step"] * DT + flight - step * DT
                rows.append({"arm": arm, "block": bi, "env": e, "side": p["side"], "pair": p.get("pair"),
                             "avoid": not bool(hit[e]), "record_hit": bool(r["episode_records"]["hit"][e]), "lead": lead})
    return rows


def mcnemar_exact(n10, n01):
    m = n10 + n01
    k = min(n10, n01)
    p = sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m * 2
    return min(1.0, p)


def signflip_exact(d):
    d = np.abs(np.asarray(d, int))
    off = int(d.sum())
    dist = [0] * (2 * off + 1)
    dist[off] = 1
    for v in d:
        if v == 0:
            continue
        new = [0] * len(dist)
        for i, c in enumerate(dist):
            if c:
                new[i + v] += c
                new[i - v] += c
        dist = new
    return dist, off


def two_sided(dvals):
    dvals = np.asarray(dvals, int)
    dist, off = signflip_exact(dvals)
    s = abs(int(dvals.sum()))
    return sum(c for i, c in enumerate(dist) if abs(i - off) >= s) / sum(dist)


def main(argv):
    repo = "--repo" in argv
    base = Path(__file__).resolve().parent.parent if repo else Path([a for a in argv if not a.startswith("--")][0]).resolve()
    P = paths(base, repo)
    out, ok = {}, {}
    # D450: (block, env) 짝 McNemar
    r450 = load_run(P["rec"]["d450"], P["raw"], repo)
    res450 = json.loads((P["res"] / "f4_d450_confirm.json").read_text())["analysis"]
    av = {(x["arm"], x["block"], x["env"]): x["avoid"] for x in r450}
    keys = sorted({(b, e) for _, b, e in av})
    for name, (a1, a2) in {"primary": ("G0", "TTC_d321"), "secondary": ("G1sym", "TTC_d321")}.items():
        n11 = sum(av[(a1, *k)] and av[(a2, *k)] for k in keys)
        n10 = sum(av[(a1, *k)] and not av[(a2, *k)] for k in keys)
        n01 = sum(av[(a2, *k)] and not av[(a1, *k)] for k in keys)
        n00 = len(keys) - n11 - n10 - n01
        p = mcnemar_exact(n10, n01)
        reg = res450[name]
        out[f"d450_{name}"] = {"pairs": len(keys), "both": n11, "only_first": n10, "only_second": n01, "neither": n00, "mcnemar_exact_p": p}
        ok[f"d450_{name}"] = ((n11, n10, n01, n00) == (reg["both"], reg["only1"], reg["only2"], reg["neither"])
                              and abs(p - reg["mcnemar_exact_p"]) < 1e-9)
    ok["d450_raw_hit_equals_record"] = all(x["avoid"] != x["record_hit"] for x in r450)
    # D452: 거울 짝 상호작용
    r452 = load_run(P["rec"]["d452"], P["raw"], repo)
    res452 = json.loads((P["res"] / "f4_d452_confirm.json").read_text())["analysis"]
    A = {(x["arm"], x["pair"], x["side"]): x for x in r452}
    pairs = sorted({x["pair"] for x in r452})
    for h, s in (("H1", "TTC_d321"), ("H2", "G1sym")):
        d = [(A[(s, m, "right")]["avoid"] - A[("G0", m, "right")]["avoid"]) - (A[(s, m, "left")]["avoid"] - A[("G0", m, "left")]["avoid"])
             for m in pairs]
        delta, p = float(np.mean(d)), two_sided(d)
        out[f"d452_{h}"] = {"pairs": len(pairs), "delta": delta, "p_exact_signflip_sum": p}
        ok[f"d452_{h}"] = (abs(delta - res452[h]["delta_right_minus_left"]) < 1e-12
                           and abs(p / res452[h]["p_exact_signflip_sum"] - 1) < 1e-6)
    for arm in ("G0", "G1sym", "TTC_d321"):
        a = float(np.mean([A[(arm, m, "left")]["avoid"] - A[(arm, m, "right")]["avoid"] for m in pairs]))
        out[f"d452_A_{arm}"] = a
        ok[f"d452_A_{arm}"] = abs(a - res452["asymmetry"][arm]["A_left_minus_right"]) < 1e-12
    dl = [A[("G0", m, "left")]["lead"] - A[("G0", m, "right")]["lead"] for m in pairs
          if A[("G0", m, "left")]["lead"] is not None and A[("G0", m, "right")]["lead"] is not None]
    out["d452_g0_lead_left_minus_right"] = {"pairs": len(dl), "mean_s": float(np.mean(dl))}
    ok["d452_g0_lead"] = abs(float(np.mean(dl)) - res452["mechanism"]["G0|lead_left_minus_right"]["mean_s"]) < 1e-9
    ok["d452_raw_hit_equals_record"] = all(x["avoid"] != x["record_hit"] for x in r452)
    report = {"recomputed": out, "matches_result_files": ok, "all_match": all(ok.values()),
              "scope": "D450 primary/secondary McNemar and D452 H1/H2, asymmetry, G0 lead difference, from the raw npz and run records in this package"}
    print(json.dumps(report, indent=1))
    return 0 if report["all_match"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
