"""그림 ⑮ 같은 공을 ⑥ GF 단독과 ④ η 함수 감지기가 받은 장면 - 5.4 m와 7.4 m (D370).

**예시이며 통계가 아니다** `[확실]`. ⑥ 대 ④의 여덟 칸은 **전부 `[불확실]`**이고
(캡처 실현 헛경보 차 0.043 > 0.03, D331) 비율은 그림 ⑧에 있다.

새로 돌리지 않는다 `[확실]`: 프레임은 이미 녹화된 **08 묶음**에서 뽑고, 컷의 시각은
그 장면의 **타임라인 기록**에서만 가져온다. 숫자가 되는 것은 `results/`에서 읽고
(규칙), **픽셀만** `media` 브랜치에서 읽는다 - 그 영상의 md5를 메타데이터에 적는다.

**장면 선택은 D370에 프레임을 보기 전에 등록했다**: 각 거리에서 ④와 ⑥이 같은 공을
받은 짝 가운데 **결과가 다른 짝**의 (환경, 계획) 첫 번째, 없으면 **첫 짝**. 집행 결과와
짝 셈은 `results/f3_v2/f3_d370_engineered_pairs.json`에 있다
(`scripts/d370_engineered_pairs.py`).
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig15_engineered_frames"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRAMES = "f3_v2_frames"
#: 거리 -> (media 폴더, 행 순서). 픽셀만 여기서 온다.
MEDIA = {"5.4": "media/08_second_study/02_near_5p4m",
         "7.4": "media/08_second_study/03_far_7p4m"}
ROW_LABEL = {"circuit_gf": "GF readout", "engineered": "eta detector"}


def media_video(relative: str, target: Path) -> str:
    blob = subprocess.run(["git", "-C", str(PROJECT_ROOT), "show", f"media:{relative}"],
                          capture_output=True, check=True).stdout
    target.write_bytes(blob)
    return hashlib.md5(blob).hexdigest()


def cut_times(timeline: dict) -> list[tuple[str, float, int]]:
    steps = timeline["steps"]
    fps = float(timeline.get("fps") or 50.0)

    def first(key: str):
        for index, step in enumerate(steps):
            value = step.get(key)
            if (value not in (None, 0, 0.0)) if key == "action" else bool(value):
                return index
        return None

    marks = [("episode start", 0)]
    for label, key in (("first detection", "detected"), ("alarm latched", "latched"),
                       ("first dodge command", "action")):
        index = first(key)
        if index is not None:
            marks.append((label, index))
    marks.append(("last frame", len(steps) - 1))
    seen, out = set(), []
    for label, index in marks:
        if index in seen:
            continue
        seen.add(index)
        out.append((label, index / fps, index))
    return out


def grab(video: Path, seconds: float, target: Path) -> bool:
    done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{seconds:.3f}",
                           "-i", str(video), "-frames:v", "1", str(target)],
                          capture_output=True)
    return done.returncode == 0 and target.is_file()


def main() -> int:
    common.style()
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    inputs = common.Inputs()
    chosen = inputs.json("f3_v2/f3_d370_engineered_pairs.json")
    if chosen is None:
        fig, ax = plt.subplots(figsize=(7.2, 2.0))
        common.pending_panel(ax, "짝 셈 없음 — 결과 대기")
        common.save(fig, NAME, caption="④ 대 ⑥ 장면 — 결과 대기", inputs=inputs)
        return 0

    rows = []
    for distance in ("5.4", "7.4"):
        info = chosen["distances"][distance]
        for detector in ("circuit_gf", "engineered"):
            scene = info["chosen"][detector]
            stem = Path(scene["file"]).stem
            timeline = inputs.json(f"{FRAMES}/{stem}_timeline.json")
            if timeline is None:
                inputs.missing.append(f"results/{FRAMES}/{stem}_timeline.json")
                continue
            rows.append({"distance": distance, "detector": detector, "stem": stem,
                         "hit": scene["hit"], "bearing": scene["bearing_deg"],
                         "timeline": timeline, "ball": info["chosen_ball"],
                         "media": f"{MEDIA[distance]}/{scene['file']}"})
    if len(rows) != 4:
        fig, ax = plt.subplots(figsize=(7.2, 2.0))
        common.pending_panel(ax, "장면 기록이 모자란다 — 결과 대기")
        common.save(fig, NAME, caption="④ 대 ⑥ 장면 — 결과 대기", inputs=inputs)
        return 0

    columns = max(len(cut_times(r["timeline"])) for r in rows)
    fig, axes = plt.subplots(4, columns, figsize=(2.05 * columns, 6.1))
    md5s = []
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        for r, row in enumerate(rows):
            video = work / f"{r}_{row['stem']}.mp4"
            md5s.append(f"{row['media']} md5 {media_video(row['media'], video)[:12]}")
            cuts = cut_times(row["timeline"])
            for c in range(columns):
                ax = axes[r][c]
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_linewidth(0.4)
                if c >= len(cuts):
                    ax.axis("off")
                    continue
                label, seconds, _ = cuts[c]
                shot = work / f"{r}_{c}.png"
                if grab(video, seconds, shot):
                    ax.imshow(mpimg.imread(shot))
                else:
                    ax.text(0.5, 0.5, "프레임 없음", ha="center", va="center",
                            transform=ax.transAxes, fontsize=7)
                if r == 0:
                    ax.set_title(f"{label}", fontsize=7, pad=3)
                ax.set_xlabel(f"t = {seconds:.2f} s", fontsize=6.5, labelpad=1)
            outcome = "hit" if row["hit"] else "avoided"
            axes[r][0].set_ylabel(f"{row['distance']} m\n{ROW_LABEL[row['detector']]}\n({outcome})",
                                  fontsize=7)
    near = chosen["distances"]["5.4"]
    far = chosen["distances"]["7.4"]
    fig.suptitle("same ball, two detectors: 5.4 m (top two rows) and 7.4 m (bottom two)",
                 fontsize=8, y=1.0)
    fig.tight_layout()
    common.save(
        fig, NAME,
        caption=("같은 공을 ⑥ GF 단독과 ④ η 함수 감지기가 받은 장면 - 5.4 m(환경 "
                 f"{near['chosen_ball'][0]} · 계획 {near['chosen_ball'][1]})와 7.4 m(환경 "
                 f"{far['chosen_ball'][0]} · 계획 {far['chosen_ball'][1]}). 컷 시각은 "
                 "각 장면의 타임라인 기록에서 나온다"),
        inputs=inputs,
        note=("선택 규칙은 D370(프레임 보기 전 등록) - 결과가 다른 짝의 (환경, 계획) 첫 번째, "
              f"없으면 첫 짝. 5.4 m: {near['chosen_rule']} / 7.4 m: {far['chosen_rule']}. "
              f"같은 공 짝 셈 5.4 m [⑥피함·④맞음 {near['gf_avoided_engineered_hit']} · "
              f"⑥맞음·④피함 {near['gf_hit_engineered_avoided']} · 둘 다 피함 "
              f"{near['both_avoided']} · 둘 다 맞음 {near['both_hit']}], 7.4 m "
              f"[{far['gf_avoided_engineered_hit']} · {far['gf_hit_engineered_avoided']} · "
              f"{far['both_avoided']} · {far['both_hit']}]. **예시이며 통계가 아니다** - "
              "⑥ 대 ④는 전 칸 `[불확실]`이다. 프레임을 꺼낸 영상: " + " · ".join(md5s)))
    for row in rows:
        print(f"  {row['distance']}m {row['detector']:12s} {row['stem']:44s} "
              + " · ".join(f"{l} t={s:.2f}s" for l, s, _ in cut_times(row["timeline"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
