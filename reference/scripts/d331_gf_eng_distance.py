"""D331: ⑥(회로 GF) 대 ④(공학식)의 **거리별 분해** — `[탐색]` · 기록만.

왜 분해하는가 `[확실: D323 2 (ㄱ)]`
    D323이 금지를 풀 때 **"쓸 때마다 칸별 방향 차이를 같이 적는다"**를 조건으로 달았다.
    칸 평균(+0.0268 [N191] `[불확실]`)은 **방향이 거리마다 뒤집히는 것을 숨긴다** -
    7.4 m · 오프셋 0.15에서는 ④가, 5.4 m에서는 ⑥이 높다. 이 표는 그 뒤집힘이
    **거리에 따라 어떻게 움직이는지**만 적는다.

무엇이 아닌가 `[확실]`
    **판정이 아니다.** 사전 등록된 짝(D233 표 2)은 칸 평균 하나이고, 거리별 분해는
    **등록되지 않았다**. 그래서 전부 `[탐색]`이고 합격·우월성 판단에 쓰지 않는다
    (D233 (ㄹ)의 원칙 - 되살리려 지표를 바꾸지 않는다). 새 실행도 없다.

출처 `[확실]`
    ⑥ = 실험 C 주 판독 원 실행(`f3_expC_records_*.json`) · ④ = D322의 **고친**
    재측정(`f3_expC_d321_records_main_eng_*.json`). 두 감지기는 **다른 장면 묶음**을
    봤으므로 구간은 독립 표본 부트스트랩이다(D314·D317 3).
    표시: 캡처 실현 헛경보 차 0.0430 > 0.03이라 D292 (2)의 `[불확실]`이 칸 평균과
    칸별 값 **전부**에 붙는다.

    python scripts/d331_gf_eng_distance.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f3_expC_table import CELLS, FLOOR, cell_flags, diff_stats  # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
GF = "circuit_gf"
ENG = "engineered"
#: D292 (2) 표시의 근거 값 (D322·D323에서 이미 쟀다)
CAPTURE_FA_GAP = 0.0430
AIM_LABEL = {"0p15": "오프셋 0.15", "0p00": "중앙 조준"}


def load_rows(name: str):
    path = REPORTS / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def distance_m(cell: str) -> float:
    return float(cell.replace("p", "."))


def collect(load=load_rows) -> tuple[dict, list[str]]:
    """칸마다 ⑥·④의 공별 회피 깃발. 없는 칸은 **0으로 메우지 않고** 적어 둔다(규칙 5)."""
    flags: dict = {}
    missing: list[str] = []
    for dist, aim in CELLS:
        tag = f"d{dist}_off{aim}"
        gf_rows = load(f"f3_expC_records_{tag}.json")
        eng_rows = load(f"f3_expC_d321_records_main_eng_{tag}.json")
        if gf_rows is None or eng_rows is None:
            missing.append(f"{tag}: " + " · ".join(
                part for part, rows in (("⑥ 기록 없음", gf_rows), ("④ 기록 없음", eng_rows))
                if rows is None))
            continue
        gf, eng = cell_flags(gf_rows, GF), cell_flags(eng_rows, ENG)
        if not gf or not eng:
            missing.append(f"{tag}: 공이 없다 (⑥ {len(gf)} · ④ {len(eng)})")
            continue
        flags[((dist, aim), GF)] = gf
        flags[((dist, aim), ENG)] = eng
    return flags, missing


def per_cell(flags: dict, *, iters: int = 10_000) -> dict:
    """칸마다 ⑥ − ④ 와 95 % 구간. `diff_stats`를 **칸 하나**로 부른 것이다."""
    out = {}
    for dist, aim in CELLS:
        key = (dist, aim)
        if (key, GF) not in flags:
            continue
        got = diff_stats(flags, GF, ENG, [key], iters=iters)
        gf, eng = flags[(key, GF)], flags[(key, ENG)]
        out[f"d{dist}_off{aim}"] = {
            "distance_m": distance_m(dist), "aim": AIM_LABEL[aim],
            "floor_cell": (dist, aim) in FLOOR,
            "gf_avoid": round(sum(gf) / len(gf), 4),
            "eng_avoid": round(sum(eng) / len(eng), 4),
            "diff": got["cell_mean"], "diff_ci95": got["cell_mean_ci95"],
            "n_gf": len(gf), "n_eng": len(eng),
            "higher": ("⑥" if got["cell_mean"] > 0 else
                       "④" if got["cell_mean"] < 0 else "같다"),
            "excludes_zero": got["cell_mean_ci95"][0] > 0 or got["cell_mean_ci95"][1] < 0,
            "mark": "[불확실]",
        }
    return out


def by_aim(cells: dict) -> dict:
    """조준마다 **거리 순서**로 늘어놓고 부호가 뒤집히는 자리를 적는다."""
    out = {}
    for aim in ("0p15", "0p00"):
        rows = sorted((v for k, v in cells.items() if k.endswith(f"off{aim}")),
                      key=lambda r: r["distance_m"])
        if not rows:
            continue
        flips = [
            {"from_m": a["distance_m"], "to_m": b["distance_m"],
             "from_higher": a["higher"], "to_higher": b["higher"]}
            for a, b in zip(rows, rows[1:])
            if a["higher"] != b["higher"] and "같다" not in (a["higher"], b["higher"])
        ]
        clear = [r for r in rows if r["excludes_zero"]]
        out[AIM_LABEL[aim]] = {
            "distances_m": [r["distance_m"] for r in rows],
            "diff": [r["diff"] for r in rows],
            "higher": [r["higher"] for r in rows],
            "sign_flips": flips,
            "cells_excluding_zero": [
                {"distance_m": r["distance_m"], "diff": r["diff"],
                 "ci95": r["diff_ci95"], "higher": r["higher"]} for r in clear],
            "n_cells": len(rows),
        }
    return out


def build(*, iters: int = 10_000, load=load_rows) -> dict:
    flags, missing = collect(load)
    cells = per_cell(flags, iters=iters)
    judged = [k for k in cells if not cells[k]["floor_cell"]]
    overall = (diff_stats(flags, GF, ENG,
                          [(k.split("_off")[0][1:], k.split("_off")[1]) for k in judged],
                          iters=iters) if judged else None)
    return {
        "stage": "d331_gf_eng_distance",
        "status": "[탐색] 기록만 - 사전 등록되지 않았고 판정에 쓰지 않는다 (D233 (ㄹ))",
        "registered_pair": "D233 표 2의 ⑥ − ④ (칸 평균 하나). 거리별 분해는 등록 밖이다",
        "source": {"gf": "f3_expC_records_*.json (실험 C 주 판독 원 실행)",
                   "eng": "f3_expC_d321_records_main_eng_*.json (D322 고친 재측정)",
                   "interval": "독립 표본 부트스트랩 (D314·D317 3) - 두 감지기는 "
                               "다른 장면 묶음을 봤다"},
        "mark": {"rule": "D292 (2)", "capture_fa_gap": CAPTURE_FA_GAP,
                 "applies_to": "칸 평균과 칸별 값 전부", "mark": "[불확실]"},
        "cells": cells, "by_aim": by_aim(cells),
        "judged_cells_mean": overall,
        "missing": missing,
        "note": ("[확실] 없는 칸은 0으로 메우지 않고 `missing`에 적었다(규칙 5). "
                 "바닥 칸(4.4 m · 중앙)은 `floor_cell`로 표시하고 칸 평균에서는 "
                 "뺐다 - 판정 7칸과 같은 범위다"),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="D331 ⑥ 대 ④ 거리별 분해 [탐색]")
    parser.add_argument("--iters", type=int, default=10_000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    payload = build(iters=args.iters)
    out = Path(args.out or (REPORTS / "f3_d331_gf_eng_distance.json"))
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    print("[D331] ⑥ 대 ④ 거리별 `[탐색]` - 판정 아님")
    for tag, row in payload["cells"].items():
        flag = " (바닥 칸)" if row["floor_cell"] else ""
        star = "" if row["excludes_zero"] else "  구간이 0을 품는다"
        higher = "같다" if row["higher"] == "같다" else f"{row['higher']} 높다"
        print(f"  {row['distance_m']:>4} m · {row['aim']:<10} ⑥ {row['gf_avoid']:.4f} "
              f"대 ④ {row['eng_avoid']:.4f} → {row['diff']:+.4f} "
              f"{row['diff_ci95']} {higher}{flag}{star}")
    for aim, got in payload["by_aim"].items():
        if got["sign_flips"]:
            for flip in got["sign_flips"]:
                print(f"  [뒤집힘] {aim}: {flip['from_m']} m {flip['from_higher']} → "
                      f"{flip['to_m']} m {flip['to_higher']}")
        else:
            print(f"  [뒤집힘 없음] {aim}: 전부 {got['higher'][0]} 높다")
    if payload["judged_cells_mean"]:
        got = payload["judged_cells_mean"]
        print(f"  판정 7칸 칸 평균 {got['cell_mean']:+.4f} {got['cell_mean_ci95']} "
              f"`[불확실]` (N191과 같은 값이어야 한다)")
    for line in payload["missing"]:
        print("  빠짐:", line)
    print(f"[적었다] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
