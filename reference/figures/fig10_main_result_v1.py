"""그림 ⑩ **1차(제어기 v1) 학습 폐루프**: 입력별 회피율 (시드 점 + 군집 부트스트랩 구간).

**주 결과가 아니다** `[확실]`(D233 ① · D326 ③ · D336): 주 결과는 2차(그림 ⑦·⑧·⑨)이고
이 그림은 제어기 v1 아래 학습 25회의 값이다 - 논문 3.8.1에 있다. **④·⑦ 막대에는
해칭**을 넣는다: D315·D321 결함이 닿은 측정이고 학습 표는 **다시 재지 않았다**
(판정에 쓰지 않는다, D326 ①).

두 기준을 **한 칸에 겹치지 않게** 그린다 `[확실]`:

- ○ **대리** - 2단계 학습 회가 남긴 평가 (사전 등록 주 분석, D191·D192). 일곱 입력
  전부에 있다.
- ● **폐루프** - 학습된 정책을 실제 카메라+감지기로 돌린 값 (D196). **1차의 주 결과**
  이지만 ①·⑤는 카메라 경로를 쓰지 않으므로 그 칸에는 없다.

둘을 같은 막대에 섞지 않는다 - 같은 정책의 값이라도 **다른 측정**이다. 기준선으로
사람 규칙(폐루프)과 ⑤ 하한을 함께 그린다.

입력: results/f3_stage2/f3_stage2_table.json · results/f3_main/f3_loopc_table.json
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig10_main_result_v1"
#: D315·D321 결함이 닿았고 다시 재지 않은 입력 (D326 ① - 판정에 쓰지 않는다)
DEFECT = {"surrogate_engineered", "surrogate_ttc_integrator"}
#: (신호 이름, 가로축 이름, 색 열쇠) - 원 식별자 순서대로 (규칙 7)
INPUTS = [
    ("oracle", "① 정답", "oracle"),
    ("surrogate_circuit_pattern", "② DN 패턴", "circuit_pattern"),
    ("surrogate_circuit_shuffled", "③ 섞은 회로", "circuit_shuffled"),
    ("surrogate_engineered", "④ η 함수 감지기", "engineered"),
    ("surrogate_circuit_gf", "⑥ GF 단독", "circuit_gf"),
    ("surrogate_ttc_integrator", "⑦ 단순 적분", "ttc_integrator"),
]


def main() -> int:                          # noqa: C901
    common.style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    inputs = common.Inputs()
    rule = inputs.json("f3_design/f3_rule_baseline.json")
    stage2 = inputs.json("f3_stage2/f3_stage2_table.json")
    # 주 결과는 **등록 보정** 표다 (D214·D206). 재촬영 전 보정(f3_loop_table.json)의
    # 같은 25회는 논문 3.8.2 보정 민감도에 숫자로 남긴다 - 한 그림에 겹쳐 그리지 않는다.
    loop = inputs.json("f3_main/f3_loopc_table.json")
    fig, ax = plt.subplots(figsize=(7.4, 3.9))

    if stage2 is None and loop is None:
        common.pending_panel(ax, "본 결과 대기\n(results/f3_stage2/f3_stage2_table.json)")
        ax.set_title("본 결과: 입력별 회피율 — 결과 대기")
        common.save(fig, NAME, caption="본 결과 자리 (입력별 회피율) — 결과 대기",
                    inputs=inputs,
                    note="입력별 값은 2단계 표와 폐루프 표에서 채운다")
        return 0

    s_inputs = (stage2 or {}).get("inputs", {})
    l_inputs = (loop or {}).get("inputs", {})
    labels = []
    for index, (signal, label, key) in enumerate(INPUTS):
        colour = common.COLOURS.get(key, "#333333")
        labels.append(label)
        got = s_inputs.get(signal)
        if got:
            cb = got["cluster_bootstrap"]
            rates = cb.get("per_seed_rates") or []
            ax.plot([index - 0.14] * len(rates), rates, "o", ms=4, mfc="none",
                    alpha=0.8, color=colour)
            if cb.get("ci95"):
                ax.plot([index - 0.14] * 2, cb["ci95"], color=colour, lw=1.2,
                        alpha=0.8)
                ax.plot(index - 0.14, cb["point"], "_", ms=13, color=colour)
        if signal in DEFECT:
            # 결함 해칭: 그 칸의 값은 보존하되 **눈에 보이게** 표시한다 (D336)
            ax.axvspan(index - 0.42, index + 0.42, facecolor="none", edgecolor="#b0b0b0",
                       hatch="///", lw=0.0, alpha=0.55, zorder=0)
        closed = l_inputs.get(signal)
        if closed:
            cb = closed["closed_loop"]["cluster_bootstrap"]
            rates = cb.get("per_seed_rates") or []
            ax.plot([index + 0.14] * len(rates), rates, "o", ms=4, alpha=0.85,
                    color=colour)
            if cb.get("ci95"):
                ax.plot([index + 0.14] * 2, cb["ci95"], color=colour, lw=2.4,
                        solid_capstyle="butt")
                ax.plot(index + 0.14, cb["point"], "_", ms=13, color="#000000")

    # ⑤ 하한 (D99: ⑤a·⑤b 중 높은 쪽) - 띠로 그린다
    floor = (stage2 or {}).get("floor") or {}
    if floor.get("ci95"):
        ax.axhspan(floor["ci95"][0], max(floor["ci95"][1], floor["ci95"][0] + 0.004),
                   color="#cccccc", alpha=0.7)
        ax.text(len(INPUTS) - 0.4, floor["ci95"][1] + 0.02,
                f"⑤ 하한 {floor['rate']}", fontsize=7, color="#666666", ha="right")
    if rule:
        for row in rule.get("rows", []):
            if row.get("policy") == "on_alarm":
                ax.axhline(row["avoid_rate"], color=common.COLOURS["rule"], lw=1.0,
                           ls="--")
                ax.text(-0.35, row["avoid_rate"] + 0.02,
                        f"사람 규칙(정답 신호) {row['avoid_rate']:.3f}", fontsize=7,
                        color=common.COLOURS["rule"], ha="left")

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=12)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylabel("회피율")
    ax.set_ylim(0, 1.05)
    ax.set_title("1차(제어기 v1) 학습 폐루프: 입력별 회피율\n"
                 "(점 = 시드, 막대 = 군집 부트스트랩 95 % · 해칭 = D315·D321 결함)")
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", mfc="none", color="#555555",
               label="대리 (2단계 학습 회, 사전 등록 주 분석)"),
        Line2D([], [], marker="o", ls="", color="#555555",
               label="폐루프 (실제 카메라+감지기, 주 결과)"),
    ], loc="lower left", ncols=1)

    missing = [label for (signal, label, _) in INPUTS if signal not in l_inputs]
    common.save(
        fig, NAME,
        caption=("1차(제어기 v1) 학습 폐루프: 입력별 회피율. 왼쪽 가는 막대 = 대리 "
                 "기준(2단계), 오른쪽 굵은 막대 = 폐루프 기준(학습된 정책). 점은 시드 "
                 "5개. **주 결과가 아니다** - 주 결과는 2차(그림 ⑦·⑧·⑨)다"),
        inputs=inputs,
        note=("해칭한 ④·⑦은 D315·D321 결함이 닿은 측정이고 학습 표는 다시 재지 "
              "않았다 - 판정에 쓰지 않는다(D326 ①). 고친 값은 1차 규칙 표(그림 ⑪)와 "
              "2차(그림 ⑧)에 있다. ①·⑤는 카메라 경로를 쓰지 않아 폐루프 값이 없다"
              + (f" (폐루프 없는 칸: {', '.join(missing)})" if missing else "")
              + ". 두 기준은 같은 정책이라도 **다른 측정**이므로 한 막대로 "
                "합치지 않았다"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
