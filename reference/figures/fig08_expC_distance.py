"""그림 ⑧ 실험 C: 거리별 회피율 (2차 주 판독, 감지기 다섯).

무엇을 그리는가 `[확실]`(D311 · D316 · D322 · D336): 네 거리 × 두 조준의 8칸을 같은
공 계획으로 돌린 2차 주 판독이다. 패널 둘(오프셋 0.15 · 중앙 조준), 막대는 Wilson
95 % 구간이다.

**출처가 둘이다** `[확실]`: ⑥·②·③은 실험 C 표(`f3_expC_table_main.json`)에서,
**④·⑦은 D322의 고친 재측정**(`f3_d321_tables.json`)에서 온다 - 옛 ④·⑦은 D315·D321
결함이 닿았고 그 값은 이 그림에 **쓰지 않는다**.

읽는 규칙 `[확실]`:
- **바닥 칸(4.4 m · 중앙 조준)**은 두 감지기 모두 회피 0이라 판정에서 빠진다(D311) →
  해칭으로 덮고 "판정에서 뺌"이라 적는다. 값은 지우지 않는다(규칙 5).
- ⑥ 대 ④ 비교에는 `[불확실]`이 붙는다 - 캡처 실현 헛경보 차가 0.043으로 D292 (2)의
  문턱 0.03을 넘는다.

입력: results/f3_v2/f3_expC_table_main.json · results/f3_v2/f3_d321_tables.json
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig08_expC_distance"
DIST = [("d4p4", 4.4), ("d5p4", 5.4), ("d6p4", 6.4), ("d7p4", 7.4)]
AIMS = [("off0p15", "오프셋 0.15"), ("off0p00", "중앙 조준")]
#: (감지기, 이름, 색 열쇠, 고친 재측정에서 오는가)
DETECTORS = [
    ("circuit_gf", "⑥ GF 단독", "circuit_gf", False),
    ("circuit_pattern", "② DN 패턴", "circuit_pattern", False),
    ("circuit_shuffled", "③ 섞은 회로", "circuit_shuffled", False),
    ("engineered", "④ η 함수 감지기", "engineered", True),
    ("ttc_integrator", "⑦ 단순 적분", "ttc_integrator", True),
]
FLOOR = ("d4p4", "off0p00")


def main() -> int:
    common.style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    inputs = common.Inputs()
    table = inputs.json("f3_v2/f3_expC_table_main.json")
    fixed = inputs.json("f3_v2/f3_d321_tables.json")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), sharey=True)

    if table is None:
        for ax, (_, title) in zip(axes, AIMS):
            common.pending_panel(ax, "실험 C 결과 대기")
            ax.set_title(title)
        common.save(fig, NAME, caption="실험 C 자리 — 결과 대기", inputs=inputs)
        return 0

    rows = {(r["cell"], r["detector"]): r for r in table["rows"]}
    main_fixed = (fixed or {}).get("main", {})
    missing: list[str] = []

    for ax, (aim, title) in zip(axes, AIMS):
        for offset, (det, label, key, from_fixed) in enumerate(DETECTORS):
            colour = common.COLOURS.get(key, "#333333")
            xs, ys, los, his = [], [], [], []
            for tag, metres in DIST:
                cell = f"{tag}_{aim}"
                if from_fixed:
                    got = (main_fixed.get(cell) or {}).get(det)
                else:
                    got = rows.get((cell, det))
                if not got or got.get("avoid") is None:
                    missing.append(f"{cell}/{det}")
                    continue
                low, high = got.get("avoid_ci95") or [got["avoid"], got["avoid"]]
                xs.append(metres + (offset - 2) * 0.055)
                ys.append(got["avoid"])
                los.append(got["avoid"] - low)
                his.append(high - got["avoid"])
            if not xs:
                continue
            ax.errorbar(xs, ys, yerr=[los, his], fmt="o-", ms=4.5, lw=1.3,
                        capsize=2.2, color=colour,
                        label=label + (" (D322 재측정)" if from_fixed else ""))
        if aim == FLOOR[1]:
            ax.axvspan(4.4 - 0.22, 4.4 + 0.22, facecolor="none", edgecolor="#b0b0b0",
                       hatch="///", lw=0.0, alpha=0.6, zorder=0)
            ax.text(4.4, 0.30, "바닥 칸\n판정에서 뺌\n(둘 다 0.0000)", fontsize=7,
                    color="#777777", ha="center", va="center")
        ax.set_title(title)
        ax.set_xlabel("발사 거리 (m)")
        ax.set_xticks([m for _, m in DIST])
    axes[0].set_ylabel("회피율 (공 전체 분모)")
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].legend(loc="upper left", fontsize=7.2)
    fig.suptitle("실험 C 주 판독(2차): 거리별 회피율 — 막대는 Wilson 95 %", y=0.99)
    fig.tight_layout()

    common.save(
        fig, NAME,
        caption=("실험 C 주 판독(2차 · 제어기 v5 · 사람 규칙): 네 거리 × 두 조준의 "
                 "회피율. 막대는 Wilson 95 %. ④·⑦은 D322의 고친 재측정이다"),
        inputs=inputs,
        note=("⑥·②·③은 실험 C 표, **④·⑦은 D322 고친 재측정**에서 온다 - 결함 전 "
              "④·⑦은 쓰지 않았다(D315·D321·D326 ①). 바닥 칸(4.4 m 중앙)은 두 "
              "감지기 모두 회피 0이라 판정 7칸에서 빠진다(D311) - 값은 지우지 않고 "
              "해칭으로 표시했다. ⑥ 대 ④ 비교에는 `[불확실]`이 붙는다(캡처 실현 "
              "헛경보 차 0.043 > 0.03, D292 (2))"
              + (f". 빠진 칸: {', '.join(sorted(set(missing)))}" if missing else "")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
