"""그림 ⑤ 감지기 성격: 경보 시점·0.43 s 이상 비율·방향 정답률·헛경보.

입력은 results/f3_detect/ 만. 네 감지기(② DN 패턴 · ⑥ GF 단독 · ③ 섞은 회로 ·
④ η 함수 감지기)를 같은 축에서 비교한다.

**자료**: 조건을 맞춘 **재촬영 캡처**(일치 결합 · 선행 조준, D121·D170)가 있으면 그것을
쓰고, 없으면 옛 캡처로 떨어진다. 옛 캡처는 학습 조건과 세 군데가 달라(독립 결합 ·
선행 조준 없음 · 조준 노이즈 없음) ④를 실제보다 나쁘게 만든다(0.258 대 0.947) -
그래서 어느 자료를 썼는지 **캡션에 적는다**.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig05_detector"
LABELS = {"circuit_pattern": "② DN 패턴", "circuit_gf": "⑥ GF 단독",
          "circuit_shuffled": "③ 섞은 회로", "engineered": "④ η 함수 감지기"}
ORDER = ["circuit_pattern", "circuit_gf", "circuit_shuffled", "engineered"]
NEEDED_S = 0.43


def main() -> int:
    common.style()
    import matplotlib.pyplot as plt
    import numpy as np

    inputs = common.Inputs()
    # 재촬영 캡처를 먼저 찾는다 (D170: 옛 캡처는 `[탐색]`으로 내려갔다)
    detect = inputs.json("f3_detect/f3_detect_coincide.json")
    source = "재촬영 캡처 (일치 결합 · 선행 조준, D170)"
    if detect is None:
        detect = inputs.json("f3_detect/f3_detect.json")
        source = "옛 캡처 (독립 결합 · 선행 조준 없음) — `[탐색]`"
    decoders = inputs.json("f3_detect/f3_decoders.json")
    applied = (inputs.json("f3_detect/f3_decoder_applied_coincide.json")
               or inputs.json("f3_detect/f3_decoder_applied.json"))
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.8), layout="constrained")
    (ax_time, ax_useful), (ax_dir, ax_fa) = axes
    if detect is None:
        for ax in axes.flat:
            common.pending_panel(ax)
        common.save(fig, NAME, caption="감지기 성격 (결과 대기)", inputs=inputs)
        return 0

    rows = {(row["detector"], row["speed_m_s"]): row for row in detect["rows"]}
    speeds = sorted({row["speed_m_s"] for row in detect["rows"]}, reverse=True)
    main_speed = max(speeds)

    # (1) 경보 시점: 남는 시간 사분위 (주 속도)
    for index, detector in enumerate(ORDER):
        row = rows.get((detector, main_speed))
        if not row:
            continue
        remaining = row["remaining_s"]
        if remaining["median"] is None:
            continue
        ax_time.plot([index, index], [remaining["p25"], remaining["p75"]],
                     color="#444444", lw=4, solid_capstyle="butt", alpha=0.35)
        ax_time.plot(index, remaining["median"], "o", color=common.COLOURS.get(
            detector, "#333333"), ms=7)
        ax_time.text(index + 0.12, remaining["median"], f"{remaining['median']:.2f}",
                     va="center", fontsize=8)
    ax_time.axhline(NEEDED_S, color=common.COLOURS["rule"], lw=1.0, ls="--")
    ax_time.text(len(ORDER) - 0.5, NEEDED_S + 0.01, f"필요 {NEEDED_S} s", fontsize=8,
                 color=common.COLOURS["rule"], ha="right")
    ax_time.set_xticks(range(len(ORDER)))
    ax_time.set_xticklabels([LABELS[d] for d in ORDER], rotation=20, ha="right",
                            fontsize=8)
    ax_time.set_ylabel("경보 후 접촉까지 남는 시간 (s)")
    ax_time.set_title(f"경보 시점 · {main_speed:.0f} m/s (중앙 · 사분위)")

    # (2) 0.43 s 이상 비율: 같은 헛경보 기준에서 (D116)
    levels = [f"{level:.2f}" for level in detect.get("fa_levels", [])]
    sweeps = {(s["detector"], s["speed_m_s"]): s for s in detect.get("sweeps", [])}
    width = 0.8 / max(1, len(ORDER))
    for index, detector in enumerate(ORDER):
        sweep = sweeps.get((detector, main_speed))
        if not sweep:
            continue
        values = []
        for level in levels:
            point = sweep["at_false_alarm"].get(level)
            values.append(point["fraction_ge_needed"] if point else np.nan)
        x = np.arange(len(levels)) + index * width - 0.4 + width / 2
        ax_useful.bar(x, values, width=width, color=common.COLOURS.get(detector, "#333"),
                      label=LABELS[detector])
    ax_useful.set_xticks(np.arange(len(levels)))
    ax_useful.set_xticklabels([f"FA≤{level}" for level in levels])
    ax_useful.set_ylim(0, 1.05)
    ax_useful.set_ylabel(f"{NEEDED_S} s 이상 남긴 비율")
    ax_useful.set_title(f"같은 헛경보 기준 · {main_speed:.0f} m/s")
    ax_useful.legend(ncol=2, loc="upper left")

    # (3) 방향 정답률: 고정 규칙 대 해독기 (dev 교차검증 · 캡처 적용)
    fixed = [rows[(d, main_speed)]["direction_by_bearing"]["accuracy"]
             if (d, main_speed) in rows else np.nan for d in ORDER]
    cv = [((decoders or {}).get("models", {}).get(d, {})
           .get("cross_validation", {}) or {}).get("accuracy", np.nan) for d in ORDER]
    applied_rows = {row["detector"]: row for row in (applied or {}).get("rows", [])}
    transfer = [applied_rows.get(d, {}).get("accuracy", np.nan) for d in ORDER]
    x = np.arange(len(ORDER))
    ax_dir.bar(x - 0.26, fixed, width=0.25, color="#bbbbbb", label="고정 규칙")
    ax_dir.bar(x, cv, width=0.25, color=common.COLOURS["circuit_pattern"],
               label="해독기 (dev 교차검증)")
    ax_dir.bar(x + 0.26, transfer, width=0.25, color=common.COLOURS["engineered"],
               label="해독기 (캡처 적용)")
    ax_dir.axhline(0.5, color="#cccccc", lw=0.8, ls="--")
    ax_dir.set_xticks(x)
    ax_dir.set_xticklabels([LABELS[d] for d in ORDER], rotation=20, ha="right",
                           fontsize=8)
    ax_dir.set_ylim(0, 1.05)
    ax_dir.set_ylabel("방위 방향 정답률")
    ax_dir.set_title("방향 판독 (우연 0.5)")
    ax_dir.legend(loc="lower left", fontsize=7)

    # (4) 헛경보: 이동 상태별
    states = sorted({state for row in detect["rows"]
                     for state in row["false_alarm_by_movement"]})
    width = 0.8 / max(1, len(states))
    for index, state in enumerate(states):
        values = [rows[(d, main_speed)]["false_alarm_by_movement"].get(state, {})
                  .get("rate", np.nan) if (d, main_speed) in rows else np.nan
                  for d in ORDER]
        x = np.arange(len(ORDER)) + index * width - 0.4 + width / 2
        ax_fa.bar(x, values, width=width, label=state)
    ax_fa.set_xticks(np.arange(len(ORDER)))
    ax_fa.set_xticklabels([LABELS[d] for d in ORDER], rotation=20, ha="right",
                          fontsize=8)
    ax_fa.set_ylabel("헛경보율 (공 없는 클립)")
    ax_fa.set_title("이동 상태별 헛경보")
    ax_fa.legend(title="이동 상태", fontsize=7)

    fig.suptitle("감지기 성격 (dev 캡처, 인코더 v3, 그래프 v0.3.0)")
    common.save(fig, NAME,
                caption=("감지기 네 종의 경보 시점·유효 비율·방향 판독·헛경보. "
                         f"자료: {source}. 같은 헛경보 기준에서 비교한 값이고 "
                         "판정은 하지 않는다"),
                inputs=inputs,
                note=("**이 그림은 개방 루프 클립이다** - 폐루프에서는 순위가 바뀐다"
                      "(그림 ⑪, D173). "
                      "**⑦ 단순 적분은 이 그림에 없다** `[확실]`: 1차 캡처 보고에 ⑦ "
                      "줄이 없고, 있던 2차 캡처의 ⑦은 D321 결함(오프라인 Poisson 실현 "
                      "고정)이 닿아 D328에서 다시 냈다 - 고친 ⑦은 2차 실험 B(3.7.3)에 "
                      "있다. 1차 캡처에 없는 값을 2차 값으로 메우지 않았다(규칙 6). "
                      "④의 확정 프레임 수는 D126에서 조정한 값이다(사후 조정, "
                      "경위는 docs/f3_dn_graph.md 8절). 자료가 바뀌면 ④의 유효 "
                      "비율이 크게 달라진다(0.258 → 0.947, D170)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
