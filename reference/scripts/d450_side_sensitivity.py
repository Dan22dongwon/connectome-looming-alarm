"""D450 - 사전등록 §5 민감도 4(좌 · 우 쪽별 효과). 분석 코드(d450_analysis.py)에 빠져 있던 등록 항목을
같은 함수(cluster_sensitivity)로 유형 대신 쪽을 군집으로 넣어 계산한다 - 정의 변경 없음."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import d450_analysis as da   # noqa: E402

L = da.load(ROOT / "reports/d450/confirm_main.json")
side = {k: t.split("-")[0] for k, t in L["types"].items()}
A = L["arms"]
out = {"note": "사전등록 §5 민감도 4 - 분석 코드 누락분을 실행 뒤 같은 함수로 계산(정의 변경 없음)"}
for name, (a, b) in {"primary": ("G0", "TTC_d321"), "secondary": ("G1sym", "TTC_d321"), "exploratory": ("G0", "G1sym")}.items():
    s = da.cluster_sensitivity(A[a]["avoid"], A[b]["avoid"], side)
    out[name] = {"arms": [a, b], "by_side": s["by_type"]}
(ROOT / "reports/d450/side_sensitivity.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
for name in ("primary", "secondary"):
    for sd, v in out[name]["by_side"].items():
        print(name, sd, v["pairs"], "first", v["first_avoid"], "second", v["second_avoid"], "diff", round(v["diff_2_minus_1"], 3),
              [round(x, 3) for x in v["diff_ci95_conditional_exact"]], "p", round(v["mcnemar_exact_p"], 4))
r = json.loads((ROOT / "reports/d450/confirm_analysis.json").read_text())
for name in ("primary_sensitivity", "secondary_sensitivity"):
    print(name)
    for t, v in r[name]["by_type"].items():
        print("  ", t, v["pairs"], v["first_avoid"], v["second_avoid"], round(v["diff_2_minus_1"], 3), [round(x, 3) for x in v["diff_ci95_conditional_exact"]])
    print("   blocks net", {k: v["net_second_minus_first"] for k, v in r[name]["by_block"].items()})
