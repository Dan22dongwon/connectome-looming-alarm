"""그림 ⑧ 한 장면 타임라인: 경보·방향·명령.

대표 장면은 **녹화 전용 난수 흐름**이 고른 칸의 첫 장면이다(D179의 ④). 영상은
**예시이며 통계가 아니다** - 이 그림도 그렇다.

그리는 것 (칸 셋, 위에서 아래로):

1. **경보**: 감지기 점수와 래치(경보가 켜진 순간부터 유지)
2. **방향**: 감지기가 보고한 쪽(±1)과 환경의 실제 방위
3. **명령**: 상위 정책이 낸 좌우 명령

좌우 반구 발화는 **적지 않는다** `[확실]`: 폐루프의 감지기 일꾼은 점수만 돌려주고
반구별 발화를 남기지 않는다 - 없는 값을 그리지 않는다(규칙 6).

입력: results/f3_closed_loop/*_timeline.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig12_timeline"
#: 정책 스텝 간격 (s) - 그림의 가로축을 시간으로 바꾼다
POLICY_DT_S = 0.02


def _series(steps, key):
    return [None if s.get(key) is None else float(s[key]) for s in steps]


def main() -> int:                          # noqa: C901
    common.style()
    import matplotlib.pyplot as plt

    inputs = common.Inputs()
    episodes = inputs.glob("f3_closed_loop/*_timeline.json")
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.1), sharex=True,
                             layout="constrained")
    if not episodes:
        # 없는 입력을 적어 둔다 - `make figures`의 "결과 대기" 목록에 들어가야 한다
        inputs.missing.append("results/f3_closed_loop/*_timeline.json")
        for ax, label in zip(axes, ("경보", "방향", "명령")):
            common.pending_panel(ax, f"{label} — 결과 대기")
        axes[-1].set_xlabel("시간 (s, 에피소드 시작 기준)")
        fig.suptitle("한 장면 타임라인 — 결과 대기", y=0.98)
        common.save(fig, NAME,
                    caption="대표 장면 타임라인 (경보·방향·명령) — 결과 대기",
                    inputs=inputs,
                    note="장면 선택 규칙은 D179의 ④. 예시이며 통계가 아니다")
        return 0

    path = episodes[0]
    payload = json.loads(path.read_text(encoding="utf-8"))
    inputs.used.append({"path": f"results/f3_closed_loop/{path.name}",
                        "run_id": payload.get("video", ""),
                        "script": "scripts/f3_record.py",
                        "generating_commit_inferred": (
                            payload.get("_provenance") or {}
                        ).get("generating_commit_inferred", "")})
    steps = payload.get("steps") or []
    dt = POLICY_DT_S
    time = [i * dt for i in range(len(steps))]
    episode = payload.get("episode") or {}
    detector = payload.get("detector", "")

    # (1) 경보
    score = _series(steps, "score")
    axes[0].plot([t for t, v in zip(time, score) if v is not None],
                 [v for v in score if v is not None], lw=1.4,
                 color=common.COLOURS.get(detector, "#333333"), label="점수")
    latched = [bool(s.get("latched")) for s in steps]
    if any(latched):
        first = latched.index(True)
        axes[0].axvline(time[first], color="#d62728", lw=1.0, ls="--")
        axes[0].text(time[first], axes[0].get_ylim()[1], " 경보 래치",
                     fontsize=7, color="#d62728", va="top")
    axes[0].set_ylabel("경보 점수")
    axes[0].legend(loc="upper left")

    # (2) 방향 (보고된 쪽과 실제 방위)
    side = _series(steps, "direction")
    axes[1].step([t for t, v in zip(time, side) if v is not None],
                 [v for v in side if v is not None], where="post", lw=1.2,
                 color="#1f77b4", label="보고된 쪽 (±1)")
    bearing = _series(steps, "bearing_deg")
    if any(v is not None for v in bearing):
        twin = axes[1].twinx()
        twin.plot([t for t, v in zip(time, bearing) if v is not None],
                  [v for v in bearing if v is not None], lw=1.0, color="#999999")
        twin.set_ylabel("실제 방위 (°)", color="#999999", fontsize=8)
        twin.grid(False)
    axes[1].set_ylabel("방향")
    axes[1].set_yticks([-1, 0, 1])
    axes[1].legend(loc="upper left")

    # (3) 명령
    action = _series(steps, "action")
    axes[2].step([t for t, v in zip(time, action) if v is not None],
                 [v for v in action if v is not None], where="post", lw=1.4,
                 color="#2ca02c")
    axes[2].set_ylabel("좌우 명령")
    axes[2].set_xlabel("시간 (s, 에피소드 시작 기준)")

    outcome = ("맞음" if episode.get("hit") else "피함") if episode.get("has_ball") \
        else ("헛경보" if episode.get("alarmed") else "조용")
    # 칸 이름이 감지기로 시작하므로 겹쳐 적지 않는다
    cell = str(payload.get("cell", ""))
    cell_tail = cell.split("|", 1)[1] if "|" in cell else cell
    fig.suptitle(f"한 장면: {detector} · {cell_tail} · {outcome}", y=0.98)
    common.save(
        fig, NAME,
        caption=(f"**1차(v1) 장면** — 대표 장면 타임라인 ({detector}, {outcome}): "
                 "경보 점수와 래치, "
                 f"보고된 쪽과 실제 방위, 상위 정책의 좌우 명령"),
        inputs=inputs,
        note=("**예시이며 통계가 아니다**(D179). 장면은 녹화 전용 난수 흐름이 고른 "
              f"칸의 첫 장면이고, 고른 칸은 {payload.get('cell', '')}다. 좌우 반구 "
              "발화는 폐루프 기록에 없어 적지 않았다. 다른 장면은 "
              f"results/f3_closed_loop/ 에 {len(episodes)}개 있다"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
