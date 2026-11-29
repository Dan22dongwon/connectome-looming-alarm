"""D336: 2차 영상 묶음의 `INDEX.md`를 **기록에서** 만든다.

왜 손으로 쓰지 않는가 `[확실]`: 칸·방위·같은 공 짝·빈 칸은 전부 녹화 보고
(`reports/f3_d336_video_*.json`)와 폐루프 기록(`..._records_*.json`)에 있다.
손으로 옮기면 영상과 글이 갈라진다(D228의 사고와 같은 꼴).

규칙 5 `[확실]`: **빈 칸은 '없음'과 이유를 적고 다른 영상으로 대신하지 않는다**.
`[확실]` 영상은 **예시이며 통계가 아니다** - 판정값은 D330·D331·D332 표다.

    python scripts/d336_video_index.py            # reports/video/f3_v2/INDEX.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from f3_record import cell_of                                   # noqa: E402

#: 실행 이름 → (제목, 거리, 조준, 등록된 뜻)
RUNS = [
    ("wiring_d6p4", "① 배선 — ⑥ 대 전역 섞기 GF s3·s5", 6.4, 0.15,
     "주 판독 차가 **가장 큰 실현(s3, +0.2107)**과 **가장 작은 실현(s5, +0.1026)**을 "
     "**둘 다** 싣는다(D330) — 한쪽만 싣지 않는다"),
    ("near_d5p4", "② 가까운 칸 — ⑥ 대 ④ (5.4 m)", 5.4, 0.15,
     "⑥이 앞서는 자리다(칸 ⑥−④ **+0.1799** [+0.1332, +0.2278], D331)"),
    ("far_d7p4", "③ 먼 칸 — ⑥ 대 ④ (7.4 m)", 7.4, 0.15,
     "**부호가 뒤집혀 ④가 앞서는** 자리다(칸 ⑥−④ **−0.0758** [−0.1103, −0.0426], D331)"),
]

#: 묶음 — D336(녹화 환경 2)과 D341(정면 띠 재촬영, 녹화 환경 8). 라벨·보고서
#: 이름·영상 폴더만 다르고 **칸 규칙과 난수는 같다**(D341 등록).
BUNDLES = {
    "d336": {"prefix": "f3_d336_video", "video": "reports/video/f3_v2",
             "suffix": "", "registered": "D336 5번", "extra": "",
             "state": "runs/d336_video/state.log", "head": []},
    "d341": {"prefix": "f3_d341_video", "video": "reports/video/f3_v2_env8",
             "suffix": "_env8", "registered": "D336 5번 · D341(녹화 환경만 8로)",
             "extra": " · D341(녹화 환경 8)", "state": "runs/d341_video/state.log",
             "head": [
                 "## 08 묶음과 무엇이 다른가 `[확실]`", "",
                 "**D341 재녹화다.** `media` 브랜치 `08_second_study/`와 **같은 "
                 "조건**이고 **시드와 장면 난수까지 같다**(20291101 · `scene_seed` "
                 "20311101) — 그런데 **새 시뮬레이션이라 같은 공도 결과가 다를 수 "
                 "있다**(GPU 물리의 비결정성 · 로봇 초기 상태 무작위화, 4장 한계 "
                 "21: 같은 칸을 다시 돌리면 공별 결과가 27~36 % 뒤집힌다). 두 "
                 "묶음의 같은 파일 이름이 **같은 장면이라는 뜻이 아니다**.",
                 "**바꾼 것은 `--record-envs` 2 → 8 하나**다 — 환경을 골라 담지 "
                 "않고 **전부 녹화했다**. 기록을 보면 정면 띠가 있는 환경은 "
                 "2·5·6·7이지만 그 번호로 고르면 '결과를 보고 고른 조건'이 되므로 "
                 "그렇게 하지 않았다(D341 등록).", ""]},
}

ENV_WORD = {1: "한", 2: "두", 3: "세", 4: "네", 5: "다섯", 6: "여섯", 7: "일곱",
            8: "여덟"}


def env_range(n: int) -> str:
    """녹화한 환경 번호를 적는 꼴 - 둘이면 `0·1`, 여덟이면 `0~7`."""
    return "·".join(str(i) for i in range(n)) if n <= 3 else f"0~{n - 1}"


def env_phrase(n: int) -> str:
    return f"{ENV_WORD[n]} 환경({env_range(n)})"


def recorded_envs(run: dict) -> int:
    """그 실행이 **실제로** 담은 환경 수 - 보고서에서 읽는다(손으로 적지 않는다)."""
    counts = {int(rec["record_envs"]) for rec in run["recordings"]}
    if len(counts) != 1:
        raise SystemExit(f"실행 안에서 녹화 환경 수가 다르다: {sorted(counts)}")
    return counts.pop()


DET_NAME = {
    "circuit_gf": "⑥ 진짜 GF 배선",
    "circuit_shuffled_gf_s3": "전역 섞기 GF s3",
    "circuit_shuffled_gf_s5": "전역 섞기 GF s5",
    "engineered": "④ 공학식",
}
OUTCOME = {"피함": "피함", "맞음": "**맞음**",
           "틀린방향·맞음": "틀린 방향으로 움직여 **맞음**"}


def as_recorded(row: dict) -> dict:
    """기록 줄을 **녹화 쪽 칸 규약**으로 읽는다 (D342 결함 고침 · D343 승인).

    왜 `[확실]`: 녹화기는 경보가 없었으면 방향을 **모르는** 것으로 보아
    `direction_correct = None`을 넘기고, 그 공은 `틀린방향·맞음` 칸으로 가지
    않는다(D219 · 규칙 5 - 모르면 틀렸다고 꾸미지 않는다). 그런데 폐루프 기록
    (`--dump-closed-loop`)은 같은 공의 `direction_correct`를 **`False`**로 적는다.
    두 규약을 섞어 쓰면 칸 표의 '기록 전체'와 '실린 편수'가 **다른 칸을 세고**,
    실제로 한 칸이 거짓 이유로 적히고 한 편이 표에서 빠졌다(D342).

    여기서 **기록 쪽만** 녹화 규약으로 맞춘다 `[확실]`: dump의
    `direction_correct`는 방향 정답률 같은 다른 통계의 분모로도 쓰이므로
    **그 필드는 고치지 않는다**(D343).
    """
    if not row.get("alarmed"):
        row = dict(row)
        row["direction_correct"] = None
    return row


def human_bytes(n: int) -> str:
    return f"{n / 1024:.0f} KB" if n < 1024 * 1024 else f"{n / 1024 / 1024:.2f} MB"


def alarm_moment(timeline: Path) -> dict:
    """경보(래치) 첫 스텝의 값. 경보가 없으면 빈 칸."""
    if not timeline.is_file():
        return {}
    steps = json.loads(timeline.read_text(encoding="utf-8")).get("steps", [])
    for row in steps:
        if row.get("latched"):
            return row
    return {}


def load_run(label: str, prefix: str = "f3_d336_video") -> dict:
    run = json.loads((PROJECT_ROOT / f"reports/{prefix}_{label}.json")
                     .read_text(encoding="utf-8"))
    rows = json.loads((PROJECT_ROOT / f"reports/{prefix}_records_{label}.json")
                      .read_text(encoding="utf-8"))["rows"]
    return {"run": run, "rows": rows}


def match_record(rows: list[dict], detector: str, env_id: int,
                 bearing_deg: float | None) -> dict | None:
    """녹화한 장면 ↔ 폐루프 기록 줄 (감지기·환경·방위로 맞춘다).

    공 한 개의 신원은 **(환경 번호, 계획 번호)**다 `[확실: 실측]` - 계획 번호는
    환경마다 0부터 다시 세므로 번호만으로는 같은 공이 아니다(기록에서 확인:
    env0 plan2 방위 −21.20° 대 env1 plan2 −24.27°).
    """
    best = None
    for row in rows:
        if row["detector"] != detector or row.get("env_id") != env_id:
            continue
        b = row.get("bearing_deg")
        if b is None or bearing_deg is None:
            continue
        if abs(float(b) - float(bearing_deg)) < 1e-3:
            if best is not None and best["plan_index"] != row["plan_index"]:
                return None                 # 모호하면 비워 둔다 (규칙 5)
            best = row
    return best


def scene_table(label: str, data: dict) -> tuple[list[str], dict]:
    run, rows = data["run"], data["rows"]
    video_dir = None
    scenes = []
    for rec in run["recordings"]:
        det = rec["detector"]
        for w in rec["written"]:
            path = PROJECT_ROOT / w["file"]
            video_dir = path.parent
            tl = alarm_moment(PROJECT_ROOT / w["timeline"])
            ep = json.loads((PROJECT_ROOT / w["timeline"]).read_text(
                encoding="utf-8")).get("episode", {})
            rowrec = match_record(rows, det, w.get("env_id"), ep.get("bearing_deg"))
            scenes.append({
                "file": path.name, "detector": det, "cell": w["cell"],
                "bytes": w["bytes"], "n_frames": w["n_frames"],
                "bearing_deg": ep.get("bearing_deg"), "hit": ep.get("hit"),
                "env_id": w.get("env_id"),
                "plan_index": (rowrec or {}).get("plan_index"),
                "remaining_s": (rowrec or {}).get("remaining_s"),
                "direction_correct": (rowrec or {}).get("direction_correct"),
                "score": tl.get("score"), "size_deg": tl.get("size_deg"),
                "azimuth_deg": tl.get("azimuth_deg"),
                "cell_left": tl.get("cell_left"),
                "cell_right": tl.get("cell_right"), "alarmed": bool(tl),
            })
    #: 같은 공 짝 = 같은 계획 번호를 **두 감지기 이상**이 실었다
    def ball(s: dict):
        return (s["env_id"], s["plan_index"])

    plans = Counter(ball(s) for s in scenes if s["plan_index"] is not None)
    pair_plans = {b for b in plans
                  if len({s["detector"] for s in scenes if ball(s) == b}) > 1}
    lines = ["| 파일 | 결과 | 방위 | 같은 공 짝 | 설명 | 크기 |",
             "|---|---|---|---|---|---|"]
    for s in sorted(scenes, key=lambda x: x["file"]):
        outcome = OUTCOME[s["cell"].split("|")[1]]
        bearing = ("—" if s["bearing_deg"] is None
                   else f"{s['bearing_deg']:+.2f}°")
        paired = "✓" if (s["env_id"], s["plan_index"]) in pair_plans else "—"
        bits = [DET_NAME.get(s["detector"], s["detector"])]
        if not s["alarmed"]:
            bits.append("**경보 없음**")
        else:
            if s["cell_left"] is not None:
                bits.append("경보 순간 좌/우 GF 발화 "
                            f"{s['cell_left']:.0f}/{s['cell_right']:.0f}")
            if s["size_deg"] is not None:
                bits.append(f"경보 때 각크기 {s['size_deg']:.2f}°")
            if s["remaining_s"] is not None:
                bits.append(f"남은 시간 {s['remaining_s']:.2f} s")
        if s["plan_index"] is not None:
            bits.append(f"공 = 환경 {s['env_id']} · 계획 {s['plan_index']}")
        lines.append(f"| `{s['file']}` | {outcome} | {bearing} | {paired} | "
                     f"{' · '.join(bits)} | {human_bytes(s['bytes'])} |")
    balls_taken = {ball(s) for s in scenes if s["plan_index"] is not None}
    wrong = Counter(s["detector"] for s in scenes
                    if s["cell"].split("|")[1] == "틀린방향·맞음")
    right = Counter(s["detector"] for s in scenes
                    if s["cell"].split("|")[1] != "틀린방향·맞음")
    stat = {"scenes": scenes, "dir": video_dir, "pair_plans": pair_plans,
            "balls_taken": balls_taken, "wrong": wrong, "right": right}
    return lines, stat


def pair_report(stat: dict) -> list[str]:
    """같은 공(환경·계획)에 두 감지기 이상이 실린 짝 - **결과를 그대로** 적는다.

    규칙 5 `[확실]`: ⑥이 진 짝도 그대로 싣고 그대로 적는다.
    """
    from collections import defaultdict
    balls: dict[tuple, list[dict]] = defaultdict(list)
    for s in stat["scenes"]:
        if s["plan_index"] is not None:
            balls[(s["env_id"], s["plan_index"])].append(s)
    lines = ["| 공 (환경 · 계획) | 방위 | 감지기별 결과 | 파일 |", "|---|---|---|---|"]
    n_pairs = 0
    for key, group in sorted(balls.items()):
        if len({s["detector"] for s in group}) < 2:
            continue
        n_pairs += 1
        bearing = f"{group[0]['bearing_deg']:+.2f}°"
        res = " · ".join(
            f"**{DET_NAME.get(s['detector'], s['detector'])}** "
            f"{s['cell'].split('|')[1]}"
            for s in sorted(group, key=lambda x: x["file"]))
        files = " · ".join(f"`{s['file']}`" for s in sorted(group,
                                                            key=lambda x: x["file"]))
        lines.append(f"| 환경 {key[0]} · 계획 {key[1]} | {bearing} | {res} | {files} |")
    if n_pairs == 0:
        return ["(짝이 잡힌 공이 없다)"]
    return lines


def cell_report(label: str, data: dict) -> list[str]:
    """칸별 — 기록의 비율 · 녹화 환경 · 실린 편수 · **빈 칸과 이유**."""
    run, rows = data["run"], data["rows"]
    taken: dict[str, int] = {}
    for rec in run["recordings"]:
        taken = dict(rec["selection"]["cells"])         # 마지막 것이 누적분이다
    n_envs = recorded_envs(run)
    envs = set(range(n_envs))
    out = [f"| 칸 | 기록 전체 | 녹화 환경({env_range(n_envs)}) | 실린 편수 | 비고 |",
           "|---|---|---|---|---|"]
    dets = [rec["detector"] for rec in run["recordings"]]
    for det in dets:
        drows = [r for r in rows if r["detector"] == det]
        allc = Counter(cell_of(as_recorded(r), det) for r in drows)
        envc = Counter(cell_of(as_recorded(r), det) for r in drows
                       if r.get("env_id") in envs)
        balls = sum(1 for r in drows if r.get("has_ball"))
        for cell in sorted(k for k in allc if k):
            n_all, n_env, n_take = allc[cell], envc[cell], taken.get(cell, 0)
            if n_take == 0 and n_env == 0:
                note = (f"**없음** — 녹화한 {env_phrase(n_envs)}에 이 칸의 에피소드가 "
                        f"**0개**였다(전체 기록에는 {n_all}개). 다른 영상으로 "
                        "대신하지 않았다")
            elif n_take == 0:
                #: 규약을 맞춘(D343) 뒤에도 남는 경우 - **까닭을 모른다**고 적는다.
                #: 지어내지 않는다(규칙 1·5). D342의 규약 갈림이 이 꼴이었다.
                note = (f"**없음** — 녹화 환경에는 **{n_env}개** 있었는데 담기지 "
                        "않았다. **까닭을 모른다** `[모름]` — 다른 영상으로 "
                        "대신하지 않았다")
            elif n_take < 2:
                note = (f"칸당 두 편을 집는 규칙인데 녹화 환경에 {n_env}개뿐이라 "
                        f"{n_take}편")
            else:
                note = "앞 두 개"
            share = n_all / balls if balls else 0.0
            safe = cell.replace("|", "\\|")
            out.append(f"| `{safe}` | {n_all} / {balls} (**{share:.3f}**) | "
                       f"{n_env} | {n_take} | {note} |")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="2차 영상 묶음의 INDEX.md")
    ap.add_argument("--bundle", default="d336", choices=sorted(BUNDLES),
                    help="d336 = 녹화 환경 2 (D337) · d341 = 정면 띠 재촬영, 환경 8")
    ap.add_argument("--out", default=None,
                    help="기본값은 그 묶음의 영상 폴더 안 INDEX.md")
    args = ap.parse_args(argv)
    bundle = BUNDLES[args.bundle]
    prefix, suffix = bundle["prefix"], bundle["suffix"]
    runs = [(label + suffix, title, dist, aim, meaning)
            for label, title, dist, aim, meaning in RUNS]
    if args.out is None:
        args.out = f"{bundle['video']}/INDEX.md"
    #: 녹화 환경 수는 **보고서에서** 읽는다 - 첫 실행의 값을 쓰고 셋이 같은지 본다
    n_envs = {recorded_envs(load_run(label, prefix)["run"]) for label, *_ in runs}
    if len(n_envs) != 1:
        raise SystemExit(f"실행끼리 녹화 환경 수가 다르다: {sorted(n_envs)}")
    n_envs = n_envs.pop()

    L: list[str] = []
    L += ["# 2차(제어기 v5) 영상 — 배선 비교와 ⑥ 대 ④의 두 거리", "",
          "**예시이며 통계가 아니다** `[확실]`. 판정과 숫자는 `main`의 "
          "`docs/decisions.md`(D330·D331·D332)와 `results/`에 있고, 이 영상들은 "
          "그 숫자를 **설명하는 장면**이다.", "",
          "## 정직한 고백 — 무엇을 결과를 알고 골랐는가 `[확실]`", "",
          "**조건은 결과를 알고 골랐다.** 거리(5.4 · 6.4 · 7.4 m)와 감지기 짝"
          "(⑥·s3·s5 / ⑥·④)은 D330·D331·D332를 **이미 본 상태에서** 골랐다 — "
          "s3는 주 판독 차가 가장 큰 실현, s5는 가장 작은 실현, 7.4 m는 ⑥−④의 "
          "부호가 뒤집히는 칸이다. **고르지 않은 것은 그 조건 안의 장면**이다: "
          "장면은 아래 규칙이 집행했고 사람이 보고 고르지 않았다.", "",
          f"## 선택 규칙 ({bundle['registered']}, **결과 보기 전에 등록**) "
          "`[확실]`", "",
          "- **(ㄱ) 칸** = `감지기 × 결과(피함 / 맞음 / 틀린방향·맞음) × 방위 쪽"
          "(− / 정면 띠 ±5° / +)`, 공 없는 에피소드는 `헛경보(이동 / 정지)`",
          "- **(ㄴ)** 각 칸의 **앞 두 개**를 **녹화 전용 난수**에서 집는다 — "
          "`scene_seed = 20291101 + 20000 = **20311101**`(세 실행 모두 같다). "
          "사람이 보고 고르지 않는다",
          "- **(ㄷ) 같은 공 짝**: `--plan-start`를 주지 않아 한 실행의 감지기들이 "
          "**같은 공 계획**을 본다(D314·D322). 짝이 잡히면 **두(또는 세) 편을 모두 "
          "싣는다** — 한쪽이 시시해도 빼지 않는다. 표의 `같은 공 짝` 열이 ✓이고 "
          "설명에 **계획 번호**를 적었다",
          "- **(ㄹ) 반대 칸도 같은 수로**: '섞기가 방향을 틀린 장면'을 담으면 "
          "'방향을 맞힌 장면'도 **같은 수 이상** 담는다. 어느 쪽이 흔한지는 "
          "영상이 아니라 **기록의 비율**로 아래 칸 표에 적었다",
          "- **(ㅁ) 빈 칸은 '없음'과 이유**를 적고 **다른 영상으로 대신하지 않는다**"
          "(규칙 5)", "",
          "## 공통 조건 `[확실]`", "",
          "- 폐루프 · **사람 규칙 정책** · 제어기 **v5_seed20250615** · 8환경 × "
          f"4에피소드 · 녹화는 앞 **{env_phrase(n_envs)}** · 시드 **20291101** · "
          "50 fps · 960×360",
          "- 보정은 **2차 합동 캡처 FA ≤ 0.10**"
          "(`reports/f3_alarm_timing_v5c_pooled_fa010.json`), 배선 실행은 판독 "
          "보고서 `f3_gf_readouts_v5c.json`을 함께 쓴다",
          "- 각 `.mp4` 옆 `_timeline.json`은 그 장면의 **스텝별 값**이다"
          "(경보 점수·래치·방향·행동·방위·좌우 GF 발화). 그림은 영상이 아니라 "
          "이 파일로 그린다",
          "- `*_0p25x.mp4`는 **0.25배속 판**이다 — 같은 프레임을 1/4 fps로 다시 "
          "묶었을 뿐이고 프레임을 지어내지 않았다(`slowmo.json`)",
          "- `test` 분할은 열지 않았다(규칙 11)", ""]
    L += bundle["head"]

    #: 먼저 빈 칸을 모아 머리에 적는다 - 뒤의 표에도 칸마다 다시 적는다
    missing: list[str] = []
    #: 녹화 환경에 있는데도 담기지 않은 칸 - 칸 규약이 둘이라 생긴다 (D342)
    convention: list[str] = []
    frontal_all = frontal_env = frontal_taken = 0
    envs = set(range(n_envs))
    for label, _t, dist, _a, _m in runs:
        data = load_run(label, prefix)
        taken = dict(data["run"]["recordings"][-1]["selection"]["cells"])
        for rec in data["run"]["recordings"]:
            det = rec["detector"]
            drows = [r for r in data["rows"] if r["detector"] == det]
            cells = Counter(cell_of(as_recorded(r), det) for r in drows)
            envc = Counter(cell_of(as_recorded(r), det) for r in drows
                           if r.get("env_id") in envs)
            for cell, n_all in cells.items():
                if cell and cell.endswith("정면"):
                    frontal_all += n_all
                    frontal_env += envc[cell]
                    frontal_taken += taken.get(cell, 0)
        for rec in data["run"]["recordings"]:
            det = rec["detector"]
            drows = [r for r in data["rows"] if r["detector"] == det]
            cells = Counter(cell_of(as_recorded(r), det) for r in drows)
            envc = Counter(cell_of(as_recorded(r), det) for r in drows
                           if r.get("env_id") in envs)
            for cell in sorted(c for c in cells if c):
                if taken.get(cell, 0) == 0:
                    missing.append(f"{dist} m · `{cell}` (기록 {cells[cell]}개)")
                    if envc[cell]:
                        convention.append(
                            f"{dist} m · `{cell}` (녹화 환경에 {envc[cell]}개)")
    if frontal_taken == 0:
        frontal_line = (
            f"- **정면 띠(±5°) 영상은 한 편도 없다** — 세 실행의 정면 띠 "
            f"에피소드는 기록 전체에 {frontal_all}개 있었지만 녹화한 "
            f"{ENV_WORD[n_envs]} 환경에는 "
            f"**{frontal_env}개**였다. D336 (6)은 '정면 띠 장면은 ①~③의 정면 띠 "
            "칸에서 나오므로 추가 실행이 없다'고 **추정**했는데 그 추정이 "
            "어긋났다 — 정면 띠를 담으려면 녹화 환경을 늘려 **다시 찍어야 한다**")
    else:
        frontal_line = (
            f"- **정면 띠(±5°) 영상 {frontal_taken}편이 담겼다** — 세 실행의 정면 띠 "
            f"에피소드는 기록 전체에 {frontal_all}개이고 녹화한 "
            f"{env_phrase(n_envs)}에 **{frontal_env}개**가 들어 있었다. "
            "D336 (6)의 '추가 실행이 없다'는 추정이 어긋나 정면 띠가 0편이었고"
            "(D337), **녹화 환경만 늘려 다시 찍은 것이 이 묶음**이다(D341) — "
            "거리·조준·감지기·시드·장면 난수는 그대로다")
    L += ["## 없는 것 — 규칙 5 `[확실: 실측]`", "",
          f"- **빈 칸 {len(missing)}개**: 녹화는 앞 **{env_phrase(n_envs)}**만 "
          f"찍으므로, 그 {ENV_WORD[n_envs]} 환경에 그 칸의 에피소드가 없으면 "
          "영상이 없다. **다른 영상으로 대신하지 않았다.**",
          frontal_line]
    if convention:
        L += ["- **그 가운데 "
              f"{len(convention)}개는 녹화 환경에 에피소드가 있는데도 담기지 "
              "않았다** `[모름]`: 칸 규약은 녹화 쪽으로 맞췄는데(D343) 그래도 "
              "남았다 — **까닭을 모른다**. 다른 영상으로 대신하지 않았다: "
              + " · ".join(convention)]
    L += ["- 빈 칸 전부: " + " · ".join(missing), ""]

    total_scenes = total_bytes = 0
    run_lines: list[str] = []          #: 실행 토막 - 정면 띠 절을 앞에 끼우려고 따로 담는다
    frontal: list[tuple[float, dict]] = []
    for label, title, dist, aim, meaning in runs:
        data = load_run(label, prefix)
        run = data["run"]
        table, stat = scene_table(label, data)
        n = len(stat["scenes"])
        b = sum(s["bytes"] for s in stat["scenes"])
        total_scenes += n
        total_bytes += b
        dets = [rec["detector"] for rec in run["recordings"]]
        avoid = " · ".join(
            f"{DET_NAME.get(r['detector'], r['detector'])} **{r['avoid_rate']:.4f}**"
            for r in run["rows"] if "avoid_rate" in r)
        run_lines += [f"## {title}", "",
              f"- **등록**: D336 (5)·(6){bundle['extra']} · 결과 "
              f"D330·D331·D332 · 실행 `reports/{prefix}_{label}.json`",
              f"- **조건**: 거리 **{dist} m** · 조준 오프셋 **{aim}** · 감지기 "
              f"{' · '.join(DET_NAME.get(d, d) for d in dets)} · 폴더 "
              f"`{stat['dir'].name}`",
              f"- **왜 이 조건인가**: {meaning}",
              f"- **이 실행의 회피율**(공 {sum(1 for r in data['rows'] if r.get('has_ball') and r['detector'] == dets[0])}개 "
              f"남짓, **예시용 · 판정 아님**): {avoid}",
              f"- **(ㄷ) 같은 공 짝**: 실린 공 {len(stat['balls_taken'])}개 중 "
              f"**{len(stat['pair_plans'])}개**가 두 감지기 이상에 실렸다 — 짝이 "
              "잡힌 공은 **양쪽을 모두 실었고 한쪽도 빼지 않았다**. 나머지는 "
              "상대 감지기의 그 칸이 이미 두 편으로 찼기 때문이고(규칙이 집행한 "
              "결과다), 사람이 골라 뺀 것이 아니다",
              "- **(ㄹ) 반대 칸 균형**: " + (" · ".join(
                  f"{DET_NAME.get(d, d)} 틀린방향·맞음 **{stat['wrong'][d]}편** 대 "
                  f"그 밖 **{stat['right'][d]}편**"
                  for d in dets) or "틀린방향·맞음 칸 없음"),
              f"- 영상 **{n}편** · {human_bytes(b)} · 실행 시간 "
              f"{run['runtime_s'] / 60:.1f}분", "",
              "### 칸 — 기록의 비율과 빈 칸", ""]
        run_lines += cell_report(label, data)
        run_lines += ["", "### 짝으로 본 장면 — 같은 공, 감지기만 다르다", ""]
        run_lines += pair_report(stat)
        run_lines += ["", "### 장면", ""]
        run_lines += table
        run_lines += [""]
        frontal += [(dist, s) for s in stat["scenes"]
                    if s["cell"].split("|")[2] == "정면"]

    if frontal:
        L += [f"## 정면 띠(±5°) 장면 {len(frontal)}편 — 한곳에 모았다", "",
              "왜 따로 모으나 `[확실]`: 이 띠에서는 **규칙이 어느 쪽으로 비켜야 "
              "하는지 알 수 없다**(방위 정답률 0.455, 4장 한계 20) — 실험 A에서 "
              "오프셋 0.15의 피격 고원 **0.0859**(논문 [N215])가 바로 이 몫이다. "
              "08 묶음에는 이 칸의 영상이 **한 편도 없었고**(D337), 그래서 다시 "
              "찍었다(D341). 아래는 세 실행에 실린 정면 띠 장면 전부다 — "
              "**예시이며 통계가 아니다**.", "",
              "| 파일 | 거리 | 감지기 | 결과 | 방위 | 경보 뒤 남은 시간 |",
              "|---|---|---|---|---|---|"]
        for dist, s in sorted(frontal, key=lambda x: (x[0], x[1]["file"])):
            outcome = OUTCOME[s["cell"].split("|")[1]]
            bearing = ("—" if s["bearing_deg"] is None
                       else f"{s['bearing_deg']:+.2f}°")
            left = ("**경보 없음**" if not s["alarmed"]
                    else "—" if s["remaining_s"] is None
                    else f"{s['remaining_s']:.2f} s")
            L += [f"| `{s['file']}` | {dist} m | "
                  f"{DET_NAME.get(s['detector'], s['detector'])} | {outcome} | "
                  f"{bearing} | {left} |"]
        L += [""]
    L += run_lines
    L += ["## 합", "",
          f"- 영상 **{total_scenes}편**(0.25배속 판 {total_scenes}편 별도) · "
          f"원본 합 **{human_bytes(total_bytes)}**",
          f"- 세 실행 **실패 0건** · `{bundle['state']}`", ""]

    out = PROJECT_ROOT / args.out
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[INDEX] {out} · 장면 {total_scenes}편")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
