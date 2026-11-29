"""D450 C - 한국어·영문 원고 동기화 검사: D445~D450에서 더한 번호(N684~N802)가 양쪽에 다 있는지,
그리고 영문에 \\num 없이 쓴 핵심 숫자가 한국어와 같은지."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ko = "".join((ROOT / "paper" / f).read_text(encoding="utf-8") for f in ("02_methods.md", "03_results.md", "04_limitations.md", "05_supplement.md"))
en = "".join(p.read_text(encoding="utf-8") for p in list((ROOT / "paper_en/sections").glob("*.tex")) + [ROOT / "paper_en/supplement.tex"])
ko_n = {int(x) for x in re.findall(r"\[N(\d+)\]", ko)}
en_n = {int(x) for x in re.findall(r"\\num\{N(\d+)\}", en)}
rng = set(range(684, int(__import__("sys").argv[1]) + 1 if len(__import__("sys").argv) > 1 else 803))
out = {"ko_only": sorted((ko_n & rng) - en_n), "en_only": sorted((en_n & rng) - ko_n),
       "ko_count": len(ko_n & rng), "en_count": len(en_n & rng)}
LITERALS = ["0.0024--0.0061", "0.055", "0.46--0.76", "0.0016", "0.155", "0.56", "0.18", "0.003", "0.05", "0.09--0.21",
            "12/200", "5/200", "6/200", "64 of 64", "27 of 6\\,019"]
KO_FORMS = {"0.0024--0.0061": "0.0024~0.0061", "0.46--0.76": "0.46~0.76", "0.09--0.21": "0.09~0.21",
            "64 of 64": "64/64", "27 of 6\\,019": "27/6,019"}
out["literals"] = {lit: {"en": lit in en, "ko": KO_FORMS.get(lit, lit) in ko} for lit in LITERALS}
(ROOT / "reports/d450/ko_en_sync.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False))
