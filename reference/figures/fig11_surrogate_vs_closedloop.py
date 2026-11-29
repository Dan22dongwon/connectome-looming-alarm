"""그림 ⑪ 대리 신호 대 폐루프 — 사람 규칙과 학습된 정책을 나란히.

**④·⑦의 자료가 칸마다 다르다** `[확실]`(D322 · D326 ① · D336): 왼쪽(사람 규칙) 칸의
④·⑦은 **D322가 고친 재측정**으로 바꿔 그렸고, 가운데(학습된 정책) 칸의 ④·⑦은
**D315·D321 결함이 닿은 값**이며 학습 표는 다시 재지 않았다 - 그 둘에는 **해칭**을
넣고 판정에 쓰지 않는다.

칸 셋:

1. **사람 규칙**(D160 관문): 입력마다 대리 값(▽)과 폐루프 값(●)을 이어 간격을 보인다.
2. **학습된 정책**(D196): 같은 그림을 2단계 뒤의 정책으로. 간격이 D178의 기준값
   0.05를 넘는지가 이 칸의 요점이다 — 넘으면 갱신 재학습이 걸린다.
3. **개방 루프 대 폐루프**: 클립의 "쓸모"(방향 맞고 ≥0.43 s)와 폐루프 회피율의 관계 —
   **개방 루프 순위가 폐루프를 예측하지 못한다**(D173).

입력: results/f3_main/f3_rule_gate.json · results/f3_main/f3_loopc_table.json ·
results/f3_detect/f3_clip_records.json
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig11_surrogate_vs_closedloop"
LABELS = {"circuit_pattern": "② DN 패턴", "circuit_gf": "⑥ GF 단독",
          "circuit_shuffled": "③ 섞은 회로", "engineered": "④ η 함수 감지기",
          "ttc_integrator": "⑦ 단순 적분"}
ORDER = ["circuit_gf", "engineered", "circuit_pattern", "circuit_shuffled",
         "ttc_integrator"]
#: 폐루프 표의 신호 이름 → 감지기 이름
SIGNAL_OF = {detector: f"surrogate_{detector}" for detector in ORDER}


def clip_usefulness(records, detector: str) -> float | None:
    """개방 루프 클립의 '쓸모': 경보가 나고 방향이 맞고 0.43 s 이상 남은 비율."""
    rows = [r for r in records if r.get("detector") == detector and r.get("has_ball")]
    if not rows:
        return None
    good = [r for r in rows
            if r.get("alarmed") and r.get("direction_correct")
            and (r.get("remaining_s") or 0.0) >= 0.43]
    return len(good) / len(rows)


def _gap_panel(ax, pairs, *, title, ylabel, ylim, threshold=None):
    """한 칸에 입력별 (대리, 폐루프) 두 점과 그 간격을 그린다."""
    labels = []
    for index, (detector, closed, surrogate, closed_ci) in enumerate(pairs):
        colour = common.COLOURS.get(detector, "k")
        labels.append(LABELS[detector])
        if closed_ci:
            ax.plot([index, index], closed_ci, color=colour, lw=2.4,
                    solid_capstyle="butt")
        ax.plot([index], [closed], "o", ms=7, color=colour)
        if surrogate is None:
            continue
        ax.plot([index], [surrogate], "v", ms=7, mfc="none", color=colour)
        ax.annotate("", xy=(index, closed), xytext=(index, surrogate),
                    arrowprops=dict(arrowstyle="->", lw=1.0, color="#888888"))
        gap = surrogate - closed
        mark = "" if threshold is None else ("*" if abs(gap) > threshold else "")
        ax.text(index + 0.12, (surrogate + closed) / 2, f"{gap:+.2f}{mark}",
                fontsize=7, color="#555555", va="center")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=7)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.set_title(title)
    return labels


def main() -> int:                          # noqa: C901
    common.style()
    import matplotlib.pyplot as plt

    inputs = common.Inputs()
    gate = inputs.json("f3_main/f3_rule_gate.json")
    # 1차 **규칙** 표의 ④·⑦은 D322가 다시 쟀다 - 그 값으로 바꿔 그린다 (D336)
    fixed_first = (inputs.json("f3_v2/f3_d321_tables.json") or {}).get("first") or {}
    # 대리 ↔ 폐루프 간격도 **등록 보정** 표로 그린다 (D211: 등록 보정에서는 간격이
    # 전부 기준 이내다). 재촬영 전 보정의 간격은 논문 3.8.2에 숫자로 남긴다.
    loop = inputs.json("f3_main/f3_loopc_table.json")
    clips = inputs.json("f3_detect/f3_clip_records.json")
    fig, (ax_rule, ax_policy, ax_rank) = plt.subplots(1, 3, figsize=(13.4, 4.2),
                                                      layout="constrained")

    # ---- (1) 사람 규칙 ----
    gate_rows: dict = {}
    replaced: list[str] = []
    if gate is None:
        common.pending_panel(ax_rule, "사람 규칙 폐루프 결과 대기")
    else:
        gate_rows = {(r.get("detector"), r.get("signal")): r for r in gate["rows"]}
        pairs = []
        for detector in ORDER:
            closed = gate_rows.get((detector, "폐루프 (실제 감지기)"))
            surrogate = (gate_rows.get((detector, "대리 신호"))
                         or gate_rows.get((detector, "대리 신호 (full)")))
            if closed is None:
                continue
            avoid, ci = closed["avoid_rate"], closed.get("ci95")
            got = fixed_first.get(detector)
            if got and got.get("avoid") is not None:
                # 고친 값으로 **교체**한다 (옛 값은 색인·본문에 그대로 남아 있다)
                avoid, ci = got["avoid"], got.get("avoid_ci95")
                replaced.append(detector)
            pairs.append((detector, avoid,
                          None if surrogate is None else surrogate["avoid_rate"], ci))
        labels = _gap_panel(ax_rule, pairs,
                            title=("사람 규칙 (D160): ● 폐루프 · ▽ 대리\n"
                                   + ("④·⑦은 D322 고친 값" if replaced else "")),
                            ylabel="회피율 (사람 규칙)", ylim=(0, 0.72))
        floor = gate.get("floor", {})
        if floor.get("ci95"):
            ax_rule.axhspan(floor["ci95"][0], floor["ci95"][1], color="#cccccc",
                            alpha=0.6)
            ax_rule.text(len(labels) - 0.4, floor["ci95"][1] + 0.01, "하한 ⑤b",
                         fontsize=7, color="#666666", ha="right")

    # ---- (2) 학습된 정책 ----
    if loop is None:
        common.pending_panel(ax_policy, "학습된 정책 폐루프 결과 대기")
        verdict = None
    else:
        pairs = []
        for detector in ORDER:
            got = (loop.get("inputs") or {}).get(SIGNAL_OF[detector])
            if not got:
                continue
            closed = got["closed_loop"]["cluster_bootstrap"]
            surrogate = got["surrogate"]["cluster_bootstrap"]
            if closed.get("point") is None:
                continue
            pairs.append((detector, closed["point"], surrogate.get("point"),
                          closed.get("ci95")))
        for index, (detector, *_rest) in enumerate(pairs):
            if detector in ("engineered", "ttc_integrator"):
                ax_policy.axvspan(index - 0.42, index + 0.42, facecolor="none",
                                  edgecolor="#b0b0b0", hatch="///", lw=0.0,
                                  alpha=0.55, zorder=0)
        verdict = loop.get("gap_verdict") or {}
        threshold = verdict.get("threshold")
        _gap_panel(ax_policy, pairs,
                   title=(f"학습된 정책 (D196): 간격 기준 {threshold} "
                          f"{'초과 있음 *' if verdict.get('triggered') else '이내'}"),
                   ylabel="회피율 (학습된 정책)", ylim=(0, 0.72),
                   threshold=threshold)

    # ---- (3) 개방 루프 대 폐루프 ----
    if clips and gate_rows:
        for detector in ORDER:
            closed = gate_rows.get((detector, "폐루프 (실제 감지기)"))
            useful = clip_usefulness(clips.get("rows", []), detector)
            if closed is None or useful is None:
                continue
            ax_rank.plot([useful], [closed["avoid_rate"]], "o", ms=8,
                         color=common.COLOURS.get(detector, "k"))
            ax_rank.annotate(LABELS[detector], (useful, closed["avoid_rate"]),
                             textcoords="offset points", xytext=(6, -3), fontsize=8)
            if loop:
                got = (loop.get("inputs") or {}).get(SIGNAL_OF[detector])
                point = (got or {}).get("closed_loop", {}).get(
                    "cluster_bootstrap", {}).get("point")
                if point is not None:
                    ax_rank.plot([useful], [point], "s", ms=7, mfc="none",
                                 color=common.COLOURS.get(detector, "k"))
        ax_rank.set_xlabel("개방 루프 클립의 쓸모 (방향 맞고 ≥ 0.43 s)")
        ax_rank.set_ylabel("폐루프 회피율")
        ax_rank.set_xlim(0.35, 0.78)
        ax_rank.set_ylim(0.05, 0.45)
        ax_rank.set_title("개방 루프 순위는 폐루프를 예측하지 못한다\n"
                          "(● 사람 규칙 · □ 학습된 정책)")
    else:
        common.pending_panel(ax_rank, "클립 기록 결과 대기")

    note = ("왼쪽 둘은 **같은 그림을 다른 정책으로** 그린 것이다 - 사람 규칙은 "
            "학습이 없고, 가운데는 2단계가 고른 체크포인트다. 간격이 기준값을 넘는 "
            "입력에는 *를 붙였다. **왼쪽 칸의 ④·⑦은 D322가 고친 재측정**이고"
            + (f"(바꿔 그린 입력: {', '.join(LABELS[d] for d in replaced)})"
               if replaced else "")
            + ", **가운데 칸의 해칭한 ④·⑦은 D315·D321 결함이 닿은 값**이며 학습 표는 "
              "다시 재지 않았다 - 판정에 쓰지 않는다(D326 ①)")
    if verdict:
        note += (f". D178 판정: 발동 {verdict.get('triggered')} · "
                 f"초과 {verdict.get('over')}")
    common.save(fig, NAME,
                caption=("대리 신호와 폐루프의 차이: 사람 규칙(왼쪽)과 학습된 "
                         "정책(가운데), 그리고 개방 루프 순위와의 관계(오른쪽)"),
                inputs=inputs, note=note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
