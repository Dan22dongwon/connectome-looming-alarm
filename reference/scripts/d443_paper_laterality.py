"""D443 ⑥ - D403 논문 폐루프 기록에서 판독별 좌우 경보 선행 차와 그 판독의 경보 해독기 가중치를 맞댄다 (CPU, 읽기만).

    python3 scripts/d443_paper_laterality.py
"""
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main():
    dec = {}
    for f in sorted(glob.glob(str(ROOT / "reports/f3_gf_readouts*.json"))):
        try:
            ro = json.load(open(f))["readouts"]
        except Exception:      # noqa: BLE001
            continue
        for k, v in ro.items():
            a = (v.get("alarm") or {}).get("weights")
            if a and len(a) == 2:
                dec.setdefault(k, {"weights": a, "file": Path(f).name})
    reg = json.load(open(ROOT / "reports/f3_alarm_decoders.json"))["models"]["circuit_gf"]["weights"]
    dec["circuit_gf"] = {"weights": reg, "file": "f3_alarm_decoders.json"}
    acc = {}
    for f in sorted(glob.glob(str(ROOT / "reports/*records*.json"))):
        try:
            rows = json.load(open(f)).get("rows", [])
        except Exception:      # noqa: BLE001
            continue
        for r in rows:
            if (not isinstance(r, dict) or not r.get("has_ball") or r.get("remaining_s") is None
                    or r.get("bearing_deg") is None or abs(r["bearing_deg"]) < 5):
                continue
            a = acc.setdefault(r.get("detector"), {"L": [], "R": [], "files": set()})
            a["L" if r["bearing_deg"] > 0 else "R"].append(float(r["remaining_s"]))
            a["files"].add(Path(f).name)
    out = []
    for det, v in sorted(acc.items()):
        if len(v["L"]) < 30 or len(v["R"]) < 30:
            continue
        w = dec.get(det, {}).get("weights")
        gap = float(np.median(v["L"]) - np.median(v["R"]))
        # GF 열 순서는 [오른쪽 GF, 왼쪽 GF] (D442, 그래프 side). 치우침 = (|w_L| − |w_R|) / (|w_L| + |w_R|)
        bias = None if not w else (abs(w[1]) - abs(w[0])) / (abs(w[0]) + abs(w[1]))
        out.append({"detector": det, "n": len(v["L"]) + len(v["R"]), "lead_left_minus_right_s": gap,
                    "alarm_weights_[R,L]": w, "weight_laterality_L": bias, "files": sorted(v["files"])[:3]})
    p = ROOT / "reports/d443/paper_laterality.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    xs = [(o["weight_laterality_L"], o["lead_left_minus_right_s"]) for o in out if o["weight_laterality_L"] is not None]
    for o in out:
        print(f"{o['detector']:28s} n={o['n']:5d} 선행 좌−우 {o['lead_left_minus_right_s']:+.3f}  가중치 {o['alarm_weights_[R,L]']}  치우침 {o['weight_laterality_L']}")
    if len(xs) >= 3:
        a = np.array(xs)
        print("상관(치우침, 선행차)", round(float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]), 3), "n", len(xs))


if __name__ == "__main__":
    main()
