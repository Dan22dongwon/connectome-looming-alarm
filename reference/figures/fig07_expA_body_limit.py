"""그림 ⑦ 실험 A: 피격률 대 경보 선행 시간 (몸이 낼 수 있는 한계).

무엇을 그리는가 `[확실]`(D303 · D308 · D336): 감지기를 빼고 **오라클 경보**(충돌 L초
전) + 사람 규칙으로 선행시간을 쓴 결과다. 두 조준(오프셋 0.15 · 중앙)을 한 칸에
그리고 **피격 기준 몸 한계**를 세로선으로 넣는다.

읽는 규칙 `[확실]`:
- 오프셋 0.15의 한계 0.58 s는 **격자의 마지막 점**이라 참값이 (0.56, 0.58]이다 →
  점선이 아니라 **띠**로 그린다. 중앙 0.54 s는 격자 안에서 닫히므로 세로선이다.
- 0.48~0.54의 **고원**(0.0859)은 음영으로 두고 "정면 띠 몫"이라 적는다 (한계 20).
- 바닥 칸(선행 0.6 s, 0.0014)은 가로 기준선이고 **문턱은 바닥 + 0.02**다.
- 세밀 격자(18칸)와 거친 격자를 **같은 자에** 그리되 표식을 달리한다 - 거친 격자에만
  있는 선행(0.30~0.40 · 0.70)도 버리지 않는다(규칙 5).

입력: results/f3_v2/f3_expA_fine.json · f3_expA_fixed.json · f3_expA_t90.json
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig07_expA_body_limit"
#: 조준마다 (이름, 필요 변위, 색, 몸 한계, 격자 끝이라 띠로 그리는가)
AIMS = [
    ("0.15", "오프셋 0.15 (필요 0.22 m)", "#d95f02", 0.58, True),
    ("0.00", "중앙 조준 (필요 0.37 m)", "#1b9e77", 0.54, False),
]
CELL = re.compile(r"lead(?P<lead>[0-9.]+)_off(?P<aim>[0-9.]+)")


def series(payload: dict, aim: str) -> list[tuple[float, float, int]]:
    """(선행, 피격률, 공 수) - 그 조준의 칸만, 선행 순서로."""
    out = []
    for key, cell in (payload or {}).get("cells", {}).items():
        got = CELL.fullmatch(key)
        if not got or got["aim"] != aim or cell.get("hit_rate") is None:
            continue
        out.append((float(got["lead"]), float(cell["hit_rate"]), int(cell["n_balls"])))
    return sorted(out)


def main() -> int:
    common.style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    inputs = common.Inputs()
    fine = inputs.json("f3_v2/f3_expA_fine.json")
    coarse = inputs.json("f3_v2/f3_expA_fixed.json")
    t90 = inputs.json("f3_v2/f3_expA_t90.json")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))

    if fine is None and coarse is None:
        common.pending_panel(ax, "실험 A 결과 대기")
        ax.set_title("실험 A: 피격률 대 경보 선행 — 결과 대기")
        common.save(fig, NAME, caption="실험 A 자리 — 결과 대기", inputs=inputs)
        return 0

    floor = None
    for aim, label, colour, limit, open_grid in AIMS:
        rough = series(coarse, aim)
        tail = series(t90, aim)
        fine_pts = series(fine, aim)
        seen = {lead for lead, _, _ in fine_pts}
        others = [p for p in sorted(rough + tail) if p[0] not in seen]
        if others:
            # **선으로 잇지 않는다** `[확실]`: 다른 격자의 점이라 사이에 측정이 없다 -
            # 이으면 없는 자료를 그린 꼴이 된다(규칙 6)
            ax.plot([p[0] for p in others], [p[1] for p in others], "o", ms=4,
                    mfc="none", color=colour, alpha=0.8)
        if fine_pts:
            ax.plot([p[0] for p in fine_pts], [p[1] for p in fine_pts], "o-", ms=5,
                    lw=1.6, color=colour, label=label)
        # 바닥 칸: 선행 0.6 s 의 피격률 (오프셋 0.15 쪽을 기준선으로 쓴다)
        for lead, rate, _ in sorted(rough + tail):
            if abs(lead - 0.60) < 1e-9 and aim == "0.15":
                floor = rate
        if open_grid:
            ax.axvspan(0.56, limit, color=colour, alpha=0.16, lw=0)
            ax.text(limit, 0.93, f"몸 한계 (0.56, {limit:.2f}]", color=colour,
                    fontsize=7.5, ha="right", va="top", rotation=90)
        else:
            ax.axvline(limit, color=colour, ls="-.", lw=1.2)
            ax.text(limit - 0.004, 0.93, f"몸 한계 {limit:.2f} s", color=colour,
                    fontsize=7.5, ha="right", va="top", rotation=90)

    # 고원 (정면 띠 몫) - 오프셋 0.15 의 0.48~0.54
    plateau = [rate for lead, rate, _ in series(fine, "0.15") if 0.48 <= lead <= 0.54]
    if plateau and len(set(plateau)) == 1:
        ax.axhline(plateau[0], color="#999999", lw=0.8, ls=":")
        ax.text(0.425, plateau[0] + 0.012, f"고원 {plateau[0]:.4f} = 정면 띠 몫 (한계 20)",
                fontsize=7.5, color="#666666")
    if floor is not None:
        ax.axhline(floor, color="#444444", lw=0.8)
        ax.axhline(floor + 0.02, color="#444444", lw=0.8, ls="--")
        ax.text(0.705, floor + 0.026, f"바닥 {floor:.4f} + 0.02 = 문턱", fontsize=7.5,
                color="#444444", ha="right")
    t90_rows = (t90 or {}).get("t90_by_condition") or {}
    if t90_rows:
        ax.text(0.302, 0.30,
                "비움 T90(보수적 동반값)\n"
                + "\n".join(f"  {k} {v} s" for k, v in t90_rows.items()),
                fontsize=7, color="#666666", va="top")

    ax.set_xlabel("경보 선행 시간 (s) — 오라클 경보, 학습 없음")
    ax.set_ylabel("피격률")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("실험 A: 몸이 낼 수 있는 한계 (피격률 대 경보 선행)")
    handles = [Line2D([], [], marker="o", color=c, label=l) for _, l, c, _, _ in AIMS]
    handles.append(Line2D([], [], marker="o", ls="", mfc="none", color="#777777",
                          label="세밀 격자 밖(거친 격자·T90 실행) — 잇지 않는다"))
    ax.legend(handles=handles, loc="center right")

    common.save(
        fig, NAME,
        caption=("실험 A: 피격률 대 경보 선행 시간. 두 조준. 세로 띠·선 = 피격 기준 "
                 "몸 한계((0.56, 0.58] / 0.54 s), 가로 점선 = 바닥 칸 + 0.02 문턱"),
        inputs=inputs,
        note=("감지기를 쓰지 않는다(오라클 경보 + 사람 규칙, 학습 없음). 오프셋 0.15의 "
              "한계는 격자 마지막 점에 걸려 **(0.56, 0.58] 상한**으로만 읽는다. "
              "0.48~0.54의 고원은 정면 띠 몫이다(4장 한계 20). 거친 격자에만 있는 "
              "선행도 버리지 않고 빈 표식으로 함께 그렸다(규칙 5)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
