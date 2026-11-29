"""D453 - 보충 S10(한국어 · 영문)를 결과 파일 값으로 채우고 번호표(numbers.csv)를 단다. 같은 키는 같은 번호를 쓴다
(한국어 05_supplement.md와 영문 supplement.tex가 같은 번호 - 번호 행의 문장_파일은 한국어)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V = json.loads((ROOT / "results/f4/f4_d452_paper_numbers.json").read_text())["values"]
IDX = ROOT / "paper/numbers.csv"
rows_existing = IDX.read_text(encoding="utf-8")
start = max(int(m) for m in re.findall(r"^N(\d+),", rows_existing, re.M)) + 1
assigned, new_rows = {}, []


def fmt(key, spec):
    val = V[key]
    if spec == "d":
        return f"{int(val)}"
    if spec.startswith("f"):
        return f"{val:.{int(spec[1:])}f}".rstrip("0").rstrip(".") if spec != "f0" else f"{val:.0f}"
    return str(val)


def tag(key, spec, kind):
    if key not in assigned:
        n = f"N{start + len(assigned)}"
        assigned[key] = (n, fmt(key, spec))
        new_rows.append((n, assigned[key][1], key))
    n, txt = assigned[key]
    return f"**{txt}** [{n}]" if kind == "ko" else rf"\num{{{n}}}"


def fill(template, kind):
    return re.sub(r"\{(\w+):(\w+)\}", lambda m: tag(m.group(1), m.group(2), kind), template)


KO = (ROOT / "docs/d453_s10_ko.tmpl").read_text(encoding="utf-8")
EN = (ROOT / "docs/d453_s10_en.tmpl").read_text(encoding="utf-8")
ko = fill(KO, "ko")
missing = [k for k in re.findall(r"\\num\{N_(\w+)\}", EN) if k not in assigned]
for k in missing:                                   # 영문에만 있는 키 (예: 0으로 끝나는 값) - 같은 규칙으로 번호를 받는다
    tag(k, "f4", "en")
en = re.sub(r"\\num\{N_(\w+)\}", lambda m: "\\num{" + assigned[m.group(1)][0] + "}", EN)
sup = ROOT / "paper/05_supplement.md"
s = sup.read_text(encoding="utf-8")
anchor = "## 재현성 검증 (1차 심사 뒤, 2026-11-16)"
assert s.count(anchor) == 1 and "## S10 " not in s
sup.write_text(s.replace(anchor, ko + "\n" + anchor), encoding="utf-8")
supen = ROOT / "paper_en/supplement.tex"
t = supen.read_text(encoding="utf-8")
assert t.count(r"\end{document}") == 1 and "S10:" not in t
supen.write_text(t.replace(r"\end{document}", en + "\n" + r"\end{document}"), encoding="utf-8")
with IDX.open("a", encoding="utf-8") as f:
    for n, txt, key in new_rows:
        f.write(f"{n},05_supplement.md,{txt},f4/f4_d452_paper_numbers.json,/values/{key},d452_paper_numbers,D453,S10 {key}\n")
print(len(new_rows), new_rows[0][0], new_rows[-1][0])
