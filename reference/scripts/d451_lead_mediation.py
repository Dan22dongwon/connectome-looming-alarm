"""D451 B · H3 예비 - G1sym 개선 중 경보 선행으로 설명되는 몫 (탐색, D450 정면 밖 192씩).
G0의 '선행 → 회피' 곡선(0.02 s 칸, 단조 보간)에 G1sym의 선행 분포를 넣어 기대 회피를 계산한다:
설명 몫 = (기대 − G0 실측) / (G1sym 실측 − G0 실측). 같은 선행에서 G1sym이 더 피하면 나머지는 선행 밖(방향 등)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from d451_mechanism import episodes   # noqa: E402

E = [x for x in episodes() if x["run"] == "D450" and x["dir"] != "frontal" and x["lead"] is not None and not x["pre"]]
g0 = [(x["lead"], x["avoid"]) for x in E if x["arm"] == "G0"]
g1 = [(x["lead"], x["avoid"]) for x in E if x["arm"] == "G1sym"]
edges = np.arange(0.10, 0.56, 0.02)
def curve(data):
    L = np.array([a for a, _ in data]); Y = np.array([b for _, b in data], float)
    rates = []
    for lo in edges[:-1]:
        m = (L >= lo) & (L < lo + 0.02)
        rates.append(Y[m].mean() if m.any() else np.nan)
    r = np.array(rates); xs = edges[:-1] + 0.01; ok = ~np.isnan(r)
    r = np.interp(xs, xs[ok], np.maximum.accumulate(r[ok]) if False else r[ok])
    return xs, np.maximum.accumulate(r)                      # 단조(선행이 길수록 나빠지지 않음)
xs, c0 = curve(g0)
exp_g1 = float(np.mean([np.interp(a, xs, c0) for a, _ in g1]))
obs_g0 = float(np.mean([b for _, b in g0])); obs_g1 = float(np.mean([b for _, b in g1]))
share = (exp_g1 - obs_g0) / (obs_g1 - obs_g0)
# 같은 선행 칸 안 비교 (선행 ≥ 0.40)
hi0 = [b for a, b in g0 if a >= 0.40]; hi1 = [b for a, b in g1 if a >= 0.40]
out = {"n_g0": len(g0), "n_g1": len(g1), "obs_g0": obs_g0, "obs_g1": obs_g1, "expected_g1_from_g0_curve": exp_g1,
       "share_explained_by_lead": share, "avoid_at_lead_ge_0.40": {"G0": [sum(hi0), len(hi0)], "G1sym": [sum(hi1), len(hi1)]},
       "note": "[탐색 · 추정] 관찰 연관이며 인과 매개 분석이 아니다. 같은 공 짝이 아니라 분포를 맞댄 계산이다"}
(ROOT / "reports/d451/lead_mediation.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False))
