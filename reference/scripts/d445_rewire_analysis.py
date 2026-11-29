"""D445 A - 원 GF 회로 대 재배선 대조 20개: 해독기를 바꿔 '회로' 몫과 '회로 + 해독기' 몫을 가른다 (CPU, 캡처·E1 수준).

판독 세 가지 (모두 같은 GF 두 세포 창 발화를 입력으로 한다):
- ORIG : 각 판독의 **등록 해독기**(D403 그대로, 판독마다 dev에서 따로 적합된 치우친 로지스틱)
- A1a  : **고정 대칭 규칙 · 고정 임계** - ⑥ dev에서 정한 G1sym(두 GF 합) 해독기와 그 임계 0.201467을 **모든 회로에 그대로** 쓴다
- A1b  : 고정 대칭 규칙(GF 합)이고, 임계는 회로마다 **같은 규칙**(v5c 캡처 무공 FA ≤ 0.10에서 가장 낮은 값)으로 정한다
- A2   : 회로마다 **같은 알고리즘**(fit_logistic 씨 20271101 · L2 1e-3)으로 dev에서 대칭 특징 [합, |차|]의 로지스틱을 따로 적합하고,
         임계는 A1b와 같은 규칙이다
A1은 "같은 읽기 규칙에서 회로가 다르면?"(회로 몫), A2는 "회로마다 최선의 대칭 읽기를 주면?"(회로 + 그 회로에 맞춘 대칭 해독기)을 본다.
임계는 보정 자료(v5c 캡처)에서만 정한다. E1(평가 영상)에는 정한 임계를 적용만 한다. **폐루프 회피율은 재지 않는다**.

    env -u PYTHONPATH .venv/bin/python scripts/d445_rewire_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FEAT = ROOT / "reports/d445/features"
DEC_FILES = {"circuit_shuffled_gf": "reports/f3_gf_readouts_v5c.json", "circuit_keepw_gf": "reports/f3_gf_readouts_d388.json",
             "circuit_hemi_gf": "reports/f3_gf_readouts_hemi.json", "circuit_gfio_gf": "reports/p0/f3_readouts_gfio.json"}
#: 논문의 폐루프 비교값 (⑥ − 대조, 주 판독 8칸 평균) - 참고로만 적는다. 다시 재지 않았다
PAPER = {"circuit_keepw_gf": [0.1197, 0.1343, 0.1167, 0.0993, 0.0888],
         "circuit_shuffled_gf": [0.1521, 0.1164, 0.2107, 0.1074, 0.1026]}


def prob(m, X):
    z = ((np.asarray(X, float) - np.asarray(m["mean"])) / np.asarray(m["std"])) @ np.asarray(m["weights"]) + m["bias"]
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def sym_feats(X):
    X = np.asarray(X, float)
    return np.stack([X.sum(1), np.abs(X[:, 0] - X[:, 1])], 1)


def main():
    from scripts.f3_detect import calibrate, first_crossing
    from src.eval import decoder as dec

    meta = json.loads((FEAT / "meta.json").read_text())
    capm = json.loads((ROOT / "reports/d444/capture_meta.json").read_text())["clips"]
    devm = json.loads((ROOT / "reports/d444/dev_meta.json").read_text())["clips"]
    e1m = meta["e1"]
    null = [c for c in capm if not c["has_ball"]]
    ball = [c for c in capm if c["has_ball"]]
    g1 = json.loads((ROOT / "reports/d443/alarm_decoders_g1sym.json").read_text())["models"]["circuit_gf"]
    out = {"definitions": __doc__.split("판독 세 가지")[1].split("    env")[0].strip(), "circuits": {}}

    def orig_model(name):
        if name == "circuit_gf":
            return json.loads((ROOT / "reports/f3_alarm_decoders.json").read_text())["models"]["circuit_gf"]
        fam = name.rsplit("_s", 1)[0]
        ro = json.loads((ROOT / DEC_FILES[fam]).read_text())["readouts"]
        return (ro.get(name) or {}).get("alarm")

    def evaluate(scoref, thr, cap, e1):
        nulls = [scoref(cap[c["clip_id"]]) for c in null]
        fa = sum(first_crossing(s, thr, 2) is not None for s in nulls) / len(nulls)
        L, R, n_al = [], [], 0
        for c in ball:
            f = first_crossing(scoref(cap[c["clip_id"]]), thr, 2)
            lead = None if f is None else (c["pre_steps"] + c["flight_steps"] - f) / 50.0
            if lead is not None and lead > 0:
                n_al += 1
                (L if c["bearing_deg"] > 0 else R).append(lead)
        allL = L + R
        eL, eR, e_al = [], [], 0
        for c in e1m["clips"]:
            s = scoref(e1[c["clip_id"]])
            f = first_crossing(s[1:], thr, 2)
            f = None if f is None else f + 1
            off = e1m["launch_off"]
            lead = None if f is None or f < off else e1m["flight_s"] - (f - off + 1) * 0.02
            if lead is not None and lead > 0:
                e_al += 1
                if c["bearing_deg"] > 0:
                    eL.append(lead)
                elif c["bearing_deg"] < 0:
                    eR.append(lead)
        med = (lambda v: float(np.median(v)) if v else None)
        return {"threshold": float(thr), "capture_fa": fa, "capture_alarm_rate": n_al / len(ball),
                "capture_lead_median": med(allL), "capture_lead_left": med(L), "capture_lead_right": med(R),
                "capture_lr_gap": (med(L) - med(R)) if L and R else None,
                "capture_frac_lead_ge_0.43_all_balls": sum(1 for x in allL if x >= 0.43) / len(ball),
                "e1_alarms": e_al, "e1_lead_left": med(eL), "e1_lead_right": med(eR),
                "e1_lr_gap": (med(eL) - med(eR)) if eL and eR else None}

    for name in meta["circuits"]:
        cap = np.load(FEAT / f"{name}__capture.npz")
        e1 = np.load(FEAT / f"{name}__e1.npz")
        dv = np.load(FEAT / f"{name}__dev.npz")
        row = {}
        om = orig_model(name)
        if om:
            sf = (lambda X, m=om: prob(m, X))
            thr = calibrate([sf(cap[c["clip_id"]]) for c in null], ceiling=0.10, min_frames=2)
            ww = np.abs(np.asarray(om["weights"]))
            row["ORIG"] = {**evaluate(sf, thr, cap, e1), "weights": om["weights"],
                           "laterality_L": float((ww[1] - ww[0]) / (ww.sum() + 1e-12))}
        sf = (lambda X: prob(g1, X))
        row["A1a"] = evaluate(sf, 0.201467, cap, e1)
        thr = calibrate([sf(cap[c["clip_id"]]) for c in null], ceiling=0.10, min_frames=2)
        row["A1b"] = evaluate(sf, thr, cap, e1)
        X = np.concatenate([dv[c["clip_id"]] for c in devm])
        y = np.concatenate([c["labels"] for c in devm])
        m2 = dec.fit_logistic(sym_feats(X), y, seed=20271101)
        sf2 = (lambda X, m=m2: prob(m, sym_feats(X)))
        thr2 = calibrate([sf2(cap[c["clip_id"]]) for c in null], ceiling=0.10, min_frames=2)
        row["A2"] = {**evaluate(sf2, thr2, cap, e1), "weights_[sum,absdiff]": m2["weights"],
                     "dev_fit_accuracy": dec.accuracy(m2, sym_feats(X), y)}
        out["circuits"][name] = row
        print(name, {k: (round(v["capture_alarm_rate"], 3), round(v["capture_fa"], 3), v["capture_lead_median"],
                         v["capture_lr_gap"] and round(v["capture_lr_gap"], 3), v["e1_lr_gap"] and round(v["e1_lr_gap"], 3))
                     for k, v in row.items()}, flush=True)
    # ⑥ − 대조 (가족별 실현 5개)
    base = out["circuits"]["circuit_gf"]
    fam_out = {}
    for fam in ("circuit_shuffled_gf", "circuit_keepw_gf", "circuit_hemi_gf", "circuit_gfio_gf"):
        fam_out[fam] = {}
        for readout in ("ORIG", "A1a", "A1b", "A2"):
            diffs = {k: [] for k in ("capture_alarm_rate", "capture_fa", "capture_lead_median", "capture_frac_lead_ge_0.43_all_balls", "capture_lr_gap")}
            for i in range(1, 6):
                r = out["circuits"][f"{fam}_s{i}"].get(readout)
                if r is None or readout not in base:
                    continue
                for k in diffs:
                    a, b = base[readout][k], r[k]
                    diffs[k].append(None if a is None or b is None else a - b)
            fam_out[fam][readout] = {k: {"per_realization": v, "mean": (float(np.mean([x for x in v if x is not None]))
                                                                        if any(x is not None for x in v) else None)}
                                     for k, v in diffs.items()}
        fam_out[fam]["paper_closed_loop_avoid_diff"] = PAPER.get(fam)
    out["gf_minus_control"] = fam_out
    (ROOT / "reports/d445/rewire_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    for fam, d in fam_out.items():
        print(fam, {ro: {k: (round(v["mean"], 4) if v["mean"] is not None else None) for k, v in d[ro].items()}
                    for ro in ("ORIG", "A1a", "A1b", "A2") if ro in d})


if __name__ == "__main__":
    main()
