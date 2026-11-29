"""그림 ⑭ 한 짝의 장면 프레임: 진짜 GF 배선이 피하고 섞인 GF(s3)가 맞은 같은 공.

**예시이며 통계가 아니다** `[확실]`(D179·D336·D369). 비율은 그림 ⑧·⑨에 있다.

새로 돌리지 않는다 `[확실]`: 프레임은 **이미 녹화된 장면**에서 뽑고, 컷의 시각은
**그 장면의 타임라인 기록**에서만 가져온다. 손으로 정한 시각은 없다.

**두 규칙이 부딪치는 자리다** `[확실]`(D369): 그림의 **수치 입력은 `results/`뿐**이어야
하고(`inputs`에 적는다), **영상·프레임은 `results/`에 넣지 않는다**. 그래서 숫자가 되는
것(타임라인·짝 셈)은 `results/`에서 읽고, **화면 픽셀만** 버전이 박힌 `media` 브랜치
(`media/08_second_study/01_wiring_6p4m/`)에서 `git show`로 읽는다. 그 영상의 **md5를
메타데이터 `note`에 적어** 어느 파일을 썼는지 남긴다 - 숫자는 하나도 거기서 오지 않는다.

**장면 선택 규칙**(프레임을 보기 **전에** 정했다, D369): 08 묶음의 배선 실행(6.4 m)에서
`circuit_gf`와 `circuit_shuffled_gf_s3`가 **같은 공**(같은 환경·계획 번호)을 실은 짝
가운데 **진짜 배선이 피하고 s3가 맞은** 것을 모으고 **(환경, 계획) 순서로 첫 번째**를
쓴다. 그렇게 고른 짝이 `results/f3_v2_frames/`에 있고, 이 스크립트는 **두 장면의 결과가
규칙과 맞는지 확인한 뒤에** 그린다. 후보 수와 반대 방향 수는
`results/f3_v2/f3_d336_video_pair_counts.json`에 있다(`scripts/d369_pair_counts.py`).

**컷의 시각**(각 행이 자기 타임라인에서 가져온다): ① 에피소드 시작 ② 첫 검출
(`detected`) ③ 경보 래치(`latched`) ④ 첫 회피 명령(`action` ≠ 0) ⑤ 마지막 프레임.
**발사 시각은 기록에 없어 적지 않는다**(규칙 6).
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig14_episode_frames"
FRAMES = "f3_v2_frames"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
#: 픽셀만 여기서 온다 (숫자는 results/에서만 온다)
MEDIA_DIR = "media/08_second_study/01_wiring_6p4m"
#: (행 이름, 영상, 타임라인, 규칙이 요구하는 결과)
ROWS = [
    ("intact GF wiring", "circuit_gf_avoid_bearing_plus_1", False),
    ("shuffled GF (s3)", "circuit_shuffled_gf_s3_hit_bearing_plus_1", True),
]


def cut_times(timeline: dict) -> list[tuple[str, float, int]]:
    """컷의 (이름, 시각 s, 프레임 번호) - 전부 타임라인 기록에서 나온다."""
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


def media_video(name: str, target: Path) -> str:
    """`media` 브랜치의 영상을 꺼내 쓰고 md5를 돌려준다 (어느 파일인지 남기려고)."""
    blob = subprocess.run(["git", "-C", str(PROJECT_ROOT), "show", f"media:{MEDIA_DIR}/{name}"],
                          capture_output=True, check=True).stdout
    target.write_bytes(blob)
    return hashlib.md5(blob).hexdigest()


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
    counts = inputs.json(f"f3_v2/f3_d336_video_pair_counts.json") or {}
    scenes = []
    for label, stem, wants_hit in ROWS:
        timeline = inputs.json(f"{FRAMES}/{stem}_timeline.json")
        if timeline is None:
            continue
        episode = timeline.get("episode", {})
        if bool(episode.get("hit")) is not wants_hit:
            raise SystemExit(f"[fig14] 선택 규칙과 어긋난다: {stem} hit={episode.get('hit')}")
        scenes.append({"label": label, "stem": stem, "timeline": timeline,
                       "hit": episode.get("hit"), "bearing": episode.get("bearing_deg")})

    if len(scenes) != len(ROWS):
        fig, ax = plt.subplots(figsize=(7.2, 2.0))
        common.pending_panel(ax, "장면 파일 없음 — 결과 대기")
        common.save(fig, NAME, caption="한 짝의 장면 프레임 — 결과 대기", inputs=inputs)
        return 0

    columns = max(len(cut_times(s["timeline"])) for s in scenes)
    fig, axes = plt.subplots(2, columns, figsize=(2.05 * columns, 3.2))
    media_md5 = []
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        for r, scene in enumerate(scenes):
            video = work / f"{scene['stem']}.mp4"
            media_md5.append(f"{MEDIA_DIR}/{video.name} md5 "
                             f"{media_video(video.name, video)[:12]}")
            scene["video"] = video
            cuts = cut_times(scene["timeline"])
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
                if grab(scene["video"], seconds, shot):
                    ax.imshow(mpimg.imread(shot))
                else:
                    ax.text(0.5, 0.5, "프레임 없음", ha="center", va="center",
                            transform=ax.transAxes, fontsize=7)
                ax.set_title(f"{label}\nt = {seconds:.2f} s", fontsize=7, pad=2)
            outcome = "hit" if scene["hit"] else "avoided"
            axes[r][0].set_ylabel(f"{scene['label']}\n({outcome})", fontsize=7)
    bearing = scenes[0]["bearing"]
    fig.suptitle("same ball, two wirings read at the same two cells "
                 f"(6.4 m, bearing {bearing:.2f} deg)", fontsize=8, y=1.0)
    fig.tight_layout()
    common.save(
        fig, NAME,
        caption=("같은 공 한 짝 - 진짜 GF 배선은 피하고 섞인 GF(s3)는 맞았다"
                 f"(6.4 m · 방위 {bearing:.2f}°). 컷 시각은 각 장면의 타임라인 기록에서 나온다"),
        inputs=inputs,
        note=("선택 규칙은 D369 - 같은 공을 두 감지기가 실은 짝 중 '진짜 피함 · s3 맞음'의 "
              f"(환경, 계획) 첫 번째. 같은 공 {counts.get('shared_balls', '?')}개에서 그 조합은 "
              f"{counts.get('intact_avoided_shuffled_hit', '?')}번, 반대는 "
              f"{counts.get('intact_hit_shuffled_avoided', '?')}번이다. **예시이며 통계가 아니다**. "
              "프레임을 꺼낸 영상(숫자는 여기서 오지 않는다): " + " · ".join(media_md5)))
    for scene in scenes:
        print(f"  {scene['label']:18s} " + " · ".join(
            f"{label} t={seconds:.2f}s(f{index})" for label, seconds, index in cut_times(scene["timeline"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
