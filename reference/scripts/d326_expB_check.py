"""D326 ②: 실험 B 재계산에서 **⑦만 바뀌었는지** 검사한다.

D321은 결함 범위를 "⑦만 닿는다"로 적었다(④는 결정론적이고, ②·③·⑥은 클립 이름을
따로 넘긴다). 그러니 재계산본의 **④·⑥·②·③ 줄은 옛 값과 같아야** 한다 - 다르면
D321의 범위 서술이 틀렸다는 뜻이므로 **멈추고 보고한다**(규칙 10).

맞대어 보는 것: 감지기별 **작동점 줄**(`rows`)과 **임계 쓸기 전체**(`sweeps`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS = PROJECT_ROOT / "reports"
TAGS = ("v5c_s5_d7p4", "v5c_s7_d7p4", "v5c_d7p4", "v5c_s12_d7p4")
UNCHANGED = ("engineered", "circuit_gf", "circuit_pattern", "circuit_shuffled")
CHANGED = "ttc_integrator"
TOL = 1e-9


def diffs(before, after, path: str = "") -> list[str]:
    """두 값을 재귀로 맞댄다. 수는 `TOL`까지 같으면 같다고 본다."""
    if isinstance(before, dict) and isinstance(after, dict):
        out = []
        for key in sorted(set(before) | set(after), key=str):
            if key not in before or key not in after:
                out.append(f"{path}/{key}: 한쪽에만 있다")
                continue
            out += diffs(before[key], after[key], f"{path}/{key}")
        return out
    if isinstance(before, list) and isinstance(after, list):
        if len(before) != len(after):
            return [f"{path}: 길이 {len(before)} → {len(after)}"]
        out = []
        for i, (x, y) in enumerate(zip(before, after)):
            out += diffs(x, y, f"{path}[{i}]")
        return out
    if isinstance(before, bool) or isinstance(after, bool):
        return [] if before is after else [f"{path}: {before} → {after}"]
    if isinstance(before, (int, float)) and isinstance(after, (int, float)):
        return ([] if abs(float(before) - float(after)) <= TOL
                else [f"{path}: {before} → {after}"])
    return [] if before == after else [f"{path}: {before!r} → {after!r}"]


def pick(payload: dict, detector: str) -> dict:
    return {"rows": [r for r in payload.get("rows", [])
                     if r.get("detector") == detector],
            "sweeps": [s for s in payload.get("sweeps", [])
                       if s.get("detector") == detector]}


def main() -> int:
    problems: list[str] = []
    moved: list[str] = []
    for tag in TAGS:
        old = json.loads((REPORTS / f"f3_detect_{tag}.json").read_text(encoding="utf-8"))
        new = json.loads((REPORTS / f"f3_detect_{tag}_d326.json")
                         .read_text(encoding="utf-8"))
        for detector in UNCHANGED:
            problems += [f"{tag} {detector}{line}"
                         for line in diffs(pick(old, detector), pick(new, detector))]
        changed = diffs(pick(old, CHANGED), pick(new, CHANGED))
        if changed:
            moved.append(f"{tag}: 어긋난 칸 {len(changed)}개 (예: {changed[0]})")
    print(f"[검사] 불변이어야 하는 네 감지기 - 어긋남 {len(problems)}건")
    for line in problems[:20]:
        print("  ", line)
    print(f"[검사] ⑦이 바뀐 속도 {len(moved)}/{len(TAGS)}")
    for line in moved:
        print("  ", line)
    if problems:
        print("멈춘다 - D321의 '⑦만 닿는다'가 성립하지 않는다. 값을 쓰지 않는다")
        return 1
    if not moved:
        print("멈춘다 - ⑦이 하나도 바뀌지 않았다 (고침이 적용되지 않았다?)")
        return 1
    print("통과 - ⑦만 바뀌었다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
