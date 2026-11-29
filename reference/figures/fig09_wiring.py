"""그림 ⑨ 배선 비교: ⑥ 대 전역 섞기 GF · 반구 보존 (두 판독 나란히).

무엇을 그리는가 `[확실]`(D327 등록 · D330 · D333 · D336 · D463 문안 정정): 같은 **두
세포 자리**를 읽는 짝이다 — 판독 **차원**은 같지만 해독기 계수 · 표준화 · 임계는 배선마다
다시 적합된다(2.6). "판독을 고정하고 배선만 바꿨다"는 앞선 설명은 **틀렸다**. 왼쪽은 주 판독(dev 적합 해독기, 판정 7칸), 오른쪽은 보조 판독(로봇 적합
해독기, 4칸)이고 둘은 **다른 해독기로 읽은 같은 과제**다.

표시 `[확실]`:
- **¹ D292 (2)** - ⑥과의 캡처 실현 헛경보 차가 0.03을 넘는 짝.
- **² D296 관문** - 로봇 적합의 떼어 둔 층 방향 정답률이 0.70 미만인 판독.
- 보조 판독 쪽 표시는 **사후 변경**(D334)으로 낸 것이고, 고치기 전 표시는 결과 파일의
  `marks_before_fix`에 남아 있다.

읽는 규칙 `[확실]`: 반구 보존 짝은 섞은 쪽의 **GF 입력 합이 늘어난 교란**이 있어
(진짜 1601 대비 1.1499·1.153배) 부호를 구조 효과로 읽지 않는다(D231 · D234).

입력: results/f3_v2/f3_d327_tables_main.json · results/f3_v2/f3_d327_tables_sec.json
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig09_wiring"
GLOBAL = [f"circuit_shuffled_gf_s{s}" for s in (1, 2, 3, 4, 5)]
HEMI = ["circuit_hemi_gf_s3", "circuit_hemi_gf_s2"]
LABEL = {**{f"circuit_shuffled_gf_s{s}": f"전역 섞기 s{s}" for s in range(1, 6)},
         "circuit_hemi_gf_s3": "반구 보존 s3", "circuit_hemi_gf_s2": "반구 보존 s2"}
PANELS = [("f3_v2/f3_d327_tables_main.json", "주 판독 (dev 적합 · 판정 7칸)"),
          ("f3_v2/f3_d327_tables_sec.json", "보조 판독 (로봇 적합 · 4칸)")]


def marks(payload: dict, name: str) -> str:
    """그 짝에 붙는 표시 기호 (¹ D292 (2) · ² D296 관문)."""
    out = ""
    if name in ((payload.get("capture_fa") or {}).get("flagged") or []):
        out += "¹"
    gate = ((payload.get("quality_gate") or {}).get("rows") or {}).get(name) or {}
    if gate.get("mark"):
        out += "²"
    return out


def main() -> int:
    common.style()
    import matplotlib.pyplot as plt

    inputs = common.Inputs()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True)
    order = GLOBAL + HEMI
    ypos = {name: len(order) - 1 - i for i, name in enumerate(order)}
    missing: list[str] = []

    for ax, (relative, title) in zip(axes, PANELS):
        payload = inputs.json(relative)
        if payload is None:
            common.pending_panel(ax, "배선 비교 결과 대기")
            ax.set_title(title)
            continue
        pairs = payload.get("pairs") or {}
        for name in order:
            got = pairs.get(name)
            if not got:
                missing.append(f"{title}/{LABEL[name]}")
                continue
            low, high = got["cell_mean_ci95"]
            point = got["cell_mean"]
            colour = (common.COLOURS["circuit_shuffled"] if name in GLOBAL
                      else common.COLOURS["lplc2"])
            ax.plot([low, high], [ypos[name]] * 2, color=colour, lw=2.4,
                    solid_capstyle="butt")
            ax.plot(point, ypos[name], "o", ms=6, color=colour)
            ax.text(high + 0.012, ypos[name], f"{point:+.4f}{marks(payload, name)}",
                    fontsize=7.4, va="center", color="#333333")
        ax.axvline(0.0, color="#444444", lw=1.0)
        ax.axhline(len(HEMI) - 0.5, color="#cccccc", lw=0.8, ls=":")
        ax.set_title(title)
        ax.set_xlabel("⑥ − 섞기 (칸 평균 · 95 % 구간)")
        ax.set_xlim(-0.12, 0.52)

    axes[0].set_yticks([ypos[name] for name in order])
    axes[0].set_yticklabels([LABEL[name] for name in order])
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    fig.suptitle("배선 비교: ⑥ 대 섞기 GF — 같은 두 세포, 판독은 배선마다 재적합", y=0.99)
    fig.tight_layout()

    common.save(
        fig, NAME,
        caption=("배선 비교: ⑥ − 섞기 GF의 칸 평균과 95 % 구간. 왼쪽 주 판독(판정 "
                 "7칸) · 오른쪽 보조 판독(4칸). 0 세로선 오른쪽이 '⑥이 높다'다"),
        inputs=inputs,
        note=("¹ D292 (2): ⑥과의 캡처 실현 헛경보 차 > 0.03 · ² D296 관문: 로봇 "
              "적합의 떼어 둔 층 방향 정답률 < 0.70. 보조 판독의 표시는 **사후 "
              "변경**(D334)으로 낸 것이고 고치기 전 표시는 결과 파일의 "
              "`marks_before_fix`에 있다. 반구 보존 짝은 섞은 쪽의 GF 입력 합이 "
              "1.1499·1.153배로 늘어난 교란이 있어 부호를 구조 효과로 읽지 않는다"
              "(D231 · D234). 두 패널은 **다른 해독기**로 읽은 같은 과제다"
              + (f". 빠진 짝: {', '.join(missing)}" if missing else "")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
