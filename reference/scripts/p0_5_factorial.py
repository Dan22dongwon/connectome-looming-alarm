"""P0-5 **경보 × 방향 2 × 2**를 등록된 규칙(D399)대로 센다.

네 칸 `[확실]`:

    경보 \\ 방향 | GF 방향            | 좌우 전용 방향
    GF 경보      | ⑥ circuit_gf       | X2 x2_gf_alarm_side_dir
    좌우 전용    | X3 x3_side_alarm_gf_dir | ⑧ camera_side

**네 팔을 같은 공에서 맞댄다** `[확실]`: 칸마다 네 팔의 기록을 `(env_id,
episode_index)`로 교집합한 뒤 `plan_signature`(has_ball · bearing_deg)가 **네 줄 모두
같은** 공만 남긴다. 그 공 묶음에서 칸 회피율 네 개를 센다.

**등록된 추정값** (D399, 결과 전 고정):

- 주 추정값 = 칸마다의 회피율로 만든 **칸 평균**(판정 7칸 같은 무게, D311)
- 경보 효과 = ((D⑥ + D_X2) − (D_X3 + D⑧)) / 2
- 방향 효과 = ((D⑥ + D_X3) − (D_X2 + D⑧)) / 2
- 상호작용   = (D⑥ − D_X2) − (D_X3 − D⑧)
- 구간 = 칸 안에서 **공을 짝으로 재표집**하는 부트스트랩 95 %
- 구간이 0을 포함하면 **결정적이지 않다**고 적는다 — 효과 없음의 증거가 아니다

공 합산 값도 함께 적되 주 추정값은 칸 평균이다.

    python scripts/p0_5_factorial.py [--apply]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np                                        # noqa: E402

from scripts.f3_expC_table import CELLS, FLOOR            # noqa: E402
from scripts.p0_paired_reanalysis import (                # noqa: E402
    BOOT_ITERS, BOOT_SEED, index_by_episode, plan_signature)

REPORTS = PROJECT_ROOT / "reports"
OUT_JSON = REPORTS / "p0" / "p0_5_factorial.json"
OUT_MD = REPORTS / "p0" / "p0_5_factorial.md"
DOC = PROJECT_ROOT / "revision" / "p0_5_experiment_report.md"
BEGIN = "<!-- GENERATED:p0_5_factorial -->"
END = "<!-- /GENERATED:p0_5_factorial -->"

#: 네 칸 — (이름, 기록 파일 꼴, 기록 안의 감지기 이름, 경보 출처, 방향 출처, 딱지)
ARMS = {
    "gf_gf": ("f3_expC_records_{}.json", "circuit_gf", "GF", "GF", "⑥ 원래 GF 배선"),
    "gf_side": ("f3_p0_5_cross_records_{}.json", "x2_gf_alarm_side_dir", "GF", "좌우",
                "X2 경보 ⑥ · 방향 ⑧"),
    "side_gf": ("f3_p0_5_cross_records_{}.json", "x3_side_alarm_gf_dir", "좌우", "GF",
                "X3 경보 ⑧ · 방향 ⑥"),
    "side_side": ("f3_p0_2_camera_side_records_{}.json", "camera_side", "좌우", "좌우",
                  "⑧ 좌우 전용 기준선"),
}
ORDER = ("gf_gf", "gf_side", "side_gf", "side_side")


def verdict_cells() -> list[str]:
    return [f"d{d}_off{a}" for d, a in CELLS if (d, a) not in FLOOR]


def load_rows(name: str, tag: str) -> list[dict]:
    path = REPORTS / name.format(tag)
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("rows", [])


def four_way_common(tag: str) -> tuple[dict, list, int]:
    """네 팔이 **같은 공**을 본 에피소드만 남긴다. 못 맞춘 수도 돌려준다."""
    indexed = {}
    for key, (pattern, detector, *_rest) in ARMS.items():
        rows = load_rows(pattern, tag)
        if not rows:
            return {}, [], 0
        indexed[key] = index_by_episode(rows, detector)
    common = sorted(set.intersection(*(set(v) for v in indexed.values())))
    signatures = [k for k in common
                  if len({plan_signature(indexed[key][k]) for key in ARMS}) == 1]
    mismatch = len(common) - len(signatures)
    balls = [k for k in signatures if indexed["gf_gf"][k]["has_ball"]]
    return indexed, balls, mismatch


def dodged(row: dict) -> int:
    """회피 = 맞지 않았다 (기록의 `hit`은 충돌 여부)."""
    return 0 if row["hit"] else 1


def arm_metrics(indexed: dict, keys: list, arm: str) -> dict:
    """네 팔 공통 묶음에서 한 팔의 지표 (지시 2.3의 목록)."""
    rows = [indexed[arm][k] for k in keys]
    balls = [r for r in rows if r["has_ball"]]
    alarmed = [r for r in balls if r["alarmed"]]
    leads = sorted(float(r["remaining_s"]) for r in alarmed
                   if r.get("remaining_s") is not None)
    nulls = [indexed[arm][k] for k in indexed[arm]
             if not indexed[arm][k]["has_ball"]]

    def q(values, p):
        if not values:
            return None
        return round(values[min(len(values) - 1,
                                max(0, int(round(p * (len(values) - 1)))))], 4)

    return {
        "n_ball": len(balls),
        "dodge": round(float(np.mean([dodged(r) for r in balls])), 4) if balls else None,
        "alarm_rate": round(len(alarmed) / len(balls), 4) if balls else None,
        "no_alarm_rate": (round(1 - len(alarmed) / len(balls), 4) if balls else None),
        "direction_accuracy": (round(float(np.mean(
            [1 if r["direction_correct"] else 0 for r in alarmed])), 4)
            if alarmed else None),
        "n_direction_judged": len(alarmed),
        "lead_median_s": q(leads, 0.5), "lead_q25_s": q(leads, 0.25),
        "lead_q75_s": q(leads, 0.75), "n_lead": len(leads),
        "false_alarm_rate": (round(float(np.mean([1 if r["alarmed"] else 0
                                                  for r in nulls])), 4)
                             if nulls else None),
        "n_null": len(nulls),
        "side_flips_mean": (round(float(np.mean([float(r.get("side_flips") or 0)
                                                 for r in balls])), 4)
                            if balls else None),
        #: 지시 1 - **경보가 켜진 그 순간**의 방향 정확도와 쪽 유효 여부.
        #: 위 `direction_accuracy`는 발사 전 경보를 분모에 넣은 값이라 함께 둔다.
        "at_alarm": at_alarm_direction(balls),
        "movement_at_alarm": movement_at_alarm(balls),
        "hit_rate": (round(float(np.mean([1 if r["hit"] else 0 for r in balls])), 4)
                     if balls else None),
        "fell_rate": (round(float(np.mean([1 if r.get("fell") else 0 for r in balls])),
                            4) if balls else None),
    }


#: 지연 사슬의 재료 — 실험 A의 **축 수정 뒤** 회차다(D306이 `_fixed`의 변위 칸을
#: 무효로 적었으므로 `_t90`만 쓴다). 그 회차는 **오라클 경보 · 제어기 v5 · 명령
#: 2.0 m/s**이고 2 × 2 팔은 설정 기본값(v1 · 1.0 m/s)으로 돌았다 - 그래서 아래
#: 사슬의 뒤 두 칸은 **다른 제어기 조건의 값**이고 `[추정]`으로만 옮긴다.
EXPA_T90 = REPORTS / "f3_expA_episodes_t90.json"
POLICY_DT_S = 0.02


def at_alarm_direction(rows: list[dict]) -> dict:
    """**경보가 켜진 그 순간**의 방향 지표 (사용자 지시 1).

    분모 `[확실]`: 발사 **뒤** 경보만 센다. 발사 전 경보는 맞댈 공 방위가 없어
    기록이 `direction_correct: False`로 적지만 그것은 "틀렸다"가 아니다 - 분모에서
    빼고 그 비중을 따로 적는다. 쪽이 0인 경보(**유효하지 않은 방향값**)도 따로 센다.
    """
    alarmed = [r for r in rows if r.get("alarmed")]
    judged = [r for r in alarmed if r.get("remaining_s") is not None]
    valid = [r for r in judged if float(r.get("reported_side") or 0.0) != 0.0]

    def share(sub: list[dict], field: str) -> float | None:
        if not sub:
            return None
        return round(float(np.mean([1.0 if r.get(field) else 0.0 for r in sub])), 4)

    return {
        "n_alarmed": len(alarmed), "n_judged": len(judged),
        "accuracy_at_alarm": share(judged, "direction_correct"),
        "accuracy_valid_only": share(valid, "direction_correct"),
        "side_valid_rate": (round(len(valid) / len(judged), 4) if judged else None),
        "n_side_valid": len(valid),
        "pre_launch_alarm_share": (round((len(alarmed) - len(judged)) / len(alarmed), 4)
                                   if alarmed else None),
    }


def movement_at_alarm(rows: list[dict]) -> dict:
    """래치 **그 걸음**의 이동 상태 분포 (지시 2의 간접 증거).

    왜 보는가 `[확실]`: 기록의 `movement_state`는 그 걸음의 `last_action`(= **앞
    걸음**의 명령)으로 매긴다. 래치 걸음에서 `still`이면 그 전까지 회피 명령이
    없었다는 뜻이고, 규칙이 **래치와 같은 걸음에 명령한다**는 구조와 맞는다.
    """
    alarmed = [r for r in rows if r.get("alarmed")]
    states = [str(r.get("movement_state") or "모름") for r in alarmed]
    names = sorted(set(states))
    return {"n": len(alarmed),
            "shares": {name: round(states.count(name) / len(states), 4)
                       for name in names} if states else {}}


def sampling_block(keys: list) -> dict:
    """집계 단위와 독립 군집 (지시 4).

    `[확실]` 집계 단위 = **공 하나**(= 에피소드 하나)이고, 그 공들은 환경 32개에
    나뉘어 있다. 같은 환경의 연속 에피소드는 로봇 상태를 **이어 쓰므로** 공을 서로
    독립으로 보는 것은 가정이다 - 그래서 환경 수를 **군집 수**로 함께 적는다.
    """
    envs: dict[int, int] = {}
    for env_id, _episode in keys:
        envs[int(env_id)] = envs.get(int(env_id), 0) + 1
    counts = sorted(envs.values())
    return {
        "unit": "공(에피소드) 하나 - `(env_id, episode_index)`",
        "n_balls": len(keys), "n_env_clusters": len(envs),
        "balls_per_env_median": (round(float(np.median(counts)), 4) if counts else None),
        "balls_per_env_min": (counts[0] if counts else None),
        "balls_per_env_max": (counts[-1] if counts else None),
        "independence_note": "[확실] 공은 **독립 표본이 아니다** - 한 환경의 "
                             "에피소드는 차례로 돌고 로봇 상태를 이어 받는다. 등록된 "
                             "구간은 공 단위 짝 부트스트랩이고(D399), 환경을 군집으로 "
                             "둔 구간을 **사후 민감도**로 함께 싣는다",
    }


def cluster_draw(rng, keys: list) -> list:
    """환경(군집)을 재표집한다 - 뽑힌 환경의 공은 **전부** 들어온다 (사후 분석)."""
    by_env: dict[int, list] = {}
    for key in keys:
        by_env.setdefault(int(key[0]), []).append(key)
    envs = sorted(by_env)
    picked = [envs[i] for i in rng.integers(0, len(envs), len(envs))]
    out: list = []
    for env in picked:
        out.extend(by_env[env])
    return out


def latency_stages(rows: list[dict], *, dt: float = POLICY_DT_S) -> dict:
    """경보 → 첫 명령 → 첫 2 cm 를 **따로** 잰다 (지시 2).

    자료는 실험 A의 에피소드 기록이다. 2 × 2 팔의 기록에는 이 칸들이 **없다** -
    `f3_rule_gate`가 환경이 내놓은 `first_cmd_step`·`move2cm_step`을 신호 줄에
    합치지 않는다(그 사실도 보고서에 적는다).
    """
    balls = [r for r in rows if r.get("has_ball") and int(r.get("alarm_step", -1)) >= 0]

    def spread(values: list[float]) -> dict:
        if not values:
            return {"n": 0, "median": None, "p90": None, "max": None}
        ordered = sorted(values)
        return {"n": len(ordered),
                "median": round(float(np.median(ordered)), 4),
                "p90": round(float(ordered[min(len(ordered) - 1,
                                               int(0.9 * len(ordered)))]), 4),
                "max": round(float(ordered[-1]), 4)}

    a2c = [(int(r["first_cmd_step"]) - int(r["alarm_step"])) * dt for r in balls
           if int(r.get("first_cmd_step", -1)) >= 0]
    c2m = [(int(r["move2cm_step"]) - int(r["first_cmd_step"])) * dt for r in balls
           if int(r.get("move2cm_step", -1)) >= 0
           and int(r.get("first_cmd_step", -1)) >= 0]
    return {
        "n_ball_alarmed": len(balls),
        "alarm_to_first_command_s": spread(a2c),
        "first_command_to_move2cm_s": spread(c2m),
        "no_move2cm_share": (round(sum(1 for r in balls
                                       if int(r.get("move2cm_step", -1)) < 0)
                                   / len(balls), 4) if balls else None),
    }


def timing_chain_skeleton() -> list[dict]:
    """사슬 네 칸 — 어느 칸을 **이번 2 × 2에서 쟀는지** 줄마다 적는다 (지시 2)."""
    return [
        {"stage": "최초 감지",
         "definition": "판독값이 임계를 처음 넘은 프레임",
         "measured_in_p0_5": False,
         "source": "걸음별로 남기지 않는다 - 기록은 **래치 줄**만 담는다",
         "structural": "[확실: 코드] 래치는 임계를 넘은 프레임이 `min_frames`개 "
                       "이어져야 켜진다. 네 팔의 두 경보 출처 모두 `min_frames = 2`이므로 "
                       "최초 감지는 래치보다 **적어도 한 걸음(0.02 s) 앞**이고, 그 "
                       "하한은 팔마다 같다"},
        {"stage": "경보 래치",
         "definition": "경보가 켜진 걸음 (D129·D164 규칙 2 - 켜지면 끝까지)",
         "measured_in_p0_5": True,
         "source": "네 팔 모두 기록의 `remaining_s`(그 순간 남은 비행 시간) - "
                   "칸마다 중앙값·사분위를 싣는다",
         "structural": ""},
        {"stage": "첫 회피 명령",
         "definition": "규칙이 처음 0이 아닌 횡속도를 낸 걸음",
         "measured_in_p0_5": False,
         "source": "환경은 `first_cmd_step`을 만들지만 `f3_rule_gate`가 그 칸을 "
                   "신호 줄에 합치지 않아 기록에 **없다**",
         "structural": "[확실: 코드] 규칙은 기억이 없다 - `rule_targets(alarm, dir_y)`가 "
                       "**그 걸음의 관측**으로 명령을 낸다. 실험 A에서 경보 → 첫 명령이 "
                       "1,440 에피소드 전부 **0.00 s**였다(같은 규칙·다른 제어기 조건). "
                       "래치 걸음의 이동 상태가 `still`이라는 것도 같은 쪽 증거다"},
        {"stage": "실제 이동 시작",
         "definition": "몸통이 횡으로 2 cm 움직인 걸음",
         "measured_in_p0_5": False,
         "source": "환경의 `move2cm_step`도 같은 이유로 기록에 없다",
         "structural": "[추정] 실험 A(제어기 v5 · 명령 2.0 m/s · 오라클 경보)에서 첫 "
                       "명령 → 첫 2 cm가 중앙값 0.10 s였다. 2 × 2 팔은 설정 기본값"
                       "(v1 · 1.0 m/s)으로 돌았으므로 **그 값을 그대로 옮기지 않는다**"},
    ]


def timing_chain(path: Path | None = None) -> dict:
    """사슬 + 실험 A 실측을 한자리에. 자료가 없으면 측정 칸을 비운다(규칙 5)."""
    source = path or EXPA_T90
    measured = None
    if source.is_file():
        payload = json.loads(source.read_text(encoding="utf-8"))
        measured = latency_stages(payload.get("rows", []))
        measured["source_file"] = str(source.relative_to(PROJECT_ROOT))
        measured["condition"] = ("[확실] 오라클 경보(선행 0.7 s) · 제어기 v5 · 회피 "
                                "명령 2.0 m/s · 시드 20281101 - **2 × 2 팔과 같은 "
                                "조건이 아니다**(팔은 설정 기본값 v1 · 1.0 m/s)")
    return {"stages": timing_chain_skeleton(),
            "downstream_measured_elsewhere": measured,
            "note": "[확실] 이번 2 × 2에서 **팔마다 직접 잰 시각은 래치 하나**다. "
                    "나머지 세 칸은 구조적으로 정해지거나(최초 감지 하한 · 첫 명령 "
                    "같은 걸음) 다른 조건의 실행에서만 측정됐다. 팔 사이의 "
                    "시간 차이를 사슬 전체로 확장하지 않는다"}


CAUSAL_SCOPE = {
    "identified": "[확실] 각 효과는 '이 폐루프에서 그 축의 **신호 출처**를 바꿨을 때 "
                  "생기는 회피율 차이'다 - 같은 공·같은 로봇·같은 규칙·같은 제어기 "
                  "아래에서 **출처를 바꾼 것 전체의 효과**(경로를 가르지 않은 총효과)다",
    "not_identified": [
        "[확실] **기제를 가르지 않는다** - 출처를 바꾸면 경보 시점과 방향 정확도가 "
        "함께 바뀌고, 행동이 바뀌면 그 뒤의 로봇 상태(자세·속도·남은 거리)와 다음 "
        "프레임까지 바뀐다. '시점이 몇, 정확도가 몇'으로 쪼갠 값은 이 설계에서 나오지 않는다",
        "[확실] **두 수준뿐이다** - GF와 좌우 전용 둘 사이의 차이이고, 시점을 "
        "연속으로 미는 실험이 아니다. 효과 크기를 '0.1 s당 얼마'로 환산하지 않는다",
        "[확실] **판독 계수는 팔마다 자기 것**이다(P0-1-A 미해결) - 배선·입력과 "
        "계수 재적합이 묶여 있다",
    ],
    "interaction_rule": "[확실] 상호작용 구간이 0을 제외하면 두 주효과를 **따로 더해** "
                        "읽지 않는다. 그때는 칸 네 개를 그대로 보고한다 (D399)",
}

def effects_from(dodges: dict) -> dict:
    """등록된 세 효과 (D399). 입력은 칸 하나의 회피율 넷이다."""
    gf_gf, gf_side = dodges["gf_gf"], dodges["gf_side"]
    side_gf, side_side = dodges["side_gf"], dodges["side_side"]
    return {
        "alarm_effect": ((gf_gf + gf_side) - (side_gf + side_side)) / 2,
        "direction_effect": ((gf_gf + side_gf) - (gf_side + side_side)) / 2,
        "interaction": (gf_gf - gf_side) - (side_gf - side_side),
        #: 부모 팔 사이의 차이도 같은 묶음에서 적는다 (⑥ − ⑧)
        "gf_minus_side_baseline": gf_gf - side_side,
    }


def cell_dodges(indexed: dict, ball_keys: list) -> dict:
    return {arm: float(np.mean([dodged(indexed[arm][k]) for k in ball_keys]))
            for arm in ARMS}


def build() -> dict:
    cells = verdict_cells()
    rng = np.random.default_rng(BOOT_SEED)
    per_cell, pending = {}, []
    for tag in cells:
        indexed, balls, mismatch = four_way_common(tag)
        if not balls:
            pending.append(tag)
            continue
        dodges = cell_dodges(indexed, balls)
        per_cell[tag] = {
            "n_paired_balls": len(balls), "plan_mismatch": mismatch,
            "sampling": sampling_block(balls),
            "dodge": {arm: round(value, 4) for arm, value in dodges.items()},
            "effects": {k: round(v, 4) for k, v in effects_from(dodges).items()},
            "arms": {arm: arm_metrics(indexed, balls, arm) for arm in ARMS},
            "_keys": balls, "_indexed": True,
        }
    if not per_cell:
        return {"stage": "p0_5_factorial", "status": "PENDING",
                "registered": "D399", "cells_pending": pending,
                "note": "[확실] 교차 팔 기록이 아직 없다 - 숫자를 적지 않는다"}

    #: 칸 평균과 부트스트랩 - 칸 안에서 **공을 짝으로** 재표집한다
    names = list(effects_from({a: 0.0 for a in ARMS}))
    cell_means = {name: float(np.mean([per_cell[t]["effects"][name]
                                       for t in per_cell])) for name in names}
    arm_cell_means = {arm: float(np.mean([per_cell[t]["dodge"][arm]
                                          for t in per_cell])) for arm in ARMS}
    boot = {name: [] for name in names}
    boot_arms = {arm: [] for arm in ARMS}
    indexed_cache = {tag: four_way_common(tag)[0] for tag in per_cell}
    for _ in range(BOOT_ITERS):
        draws, arm_draws = [], {arm: [] for arm in ARMS}
        for tag, cell in per_cell.items():
            keys = cell["_keys"]
            picked = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
            dodges = cell_dodges(indexed_cache[tag], picked)
            draws.append(effects_from(dodges))
            for arm in ARMS:
                arm_draws[arm].append(dodges[arm])
        for name in names:
            boot[name].append(float(np.mean([d[name] for d in draws])))
        for arm in ARMS:
            boot_arms[arm].append(float(np.mean(arm_draws[arm])))

    def ci(samples):
        return [round(float(np.percentile(samples, 2.5)), 4),
                round(float(np.percentile(samples, 97.5)), 4)]

    #: **사후 민감도** (사용자 지시 4, 등록 뒤에 더한 분석): 환경을 군집으로 두고
    #: 재표집한다. 같은 환경의 에피소드가 로봇 상태를 이어 쓰므로 공 단위 구간은
    #: 좁을 수 있다. 판정은 등록된 공 단위 구간으로 하고 이 값은 **함께** 싣는다.
    rng_cluster = np.random.default_rng(BOOT_SEED)
    boot_cluster = {name: [] for name in names}
    boot_cluster_arms = {arm: [] for arm in ARMS}
    for _ in range(BOOT_ITERS):
        draws, arm_draws = [], {arm: [] for arm in ARMS}
        for tag, cell in per_cell.items():
            picked = cluster_draw(rng_cluster, cell["_keys"])
            dodges = cell_dodges(indexed_cache[tag], picked)
            draws.append(effects_from(dodges))
            for arm in ARMS:
                arm_draws[arm].append(dodges[arm])
        for name in names:
            boot_cluster[name].append(float(np.mean([d[name] for d in draws])))
        for arm in ARMS:
            boot_cluster_arms[arm].append(float(np.mean(arm_draws[arm])))

    #: 팔마다의 다른 축을 **칸 평균**으로 결과 파일에 담는다 - 본문 색인
    #: (`check_paper_numbers.py`)이 읽는 자리이고, 표도 이 값을 쓴다.
    AXES = ("direction_accuracy", "lead_median_s", "lead_q25_s", "lead_q75_s",
            "no_alarm_rate", "false_alarm_rate", "side_flips_mean", "hit_rate",
            "fell_rate")
    AT_ALARM = ("accuracy_at_alarm", "accuracy_valid_only", "side_valid_rate",
                "pre_launch_alarm_share")

    def cell_mean_of(arm: str, field: str, block: str | None = None):
        values = []
        for cell in per_cell.values():
            row = cell["arms"][arm]
            value = (row[block][field] if block else row[field])
            if value is not None:
                values.append(float(value))
        return round(float(np.mean(values)), 4) if values else None

    arm_axes = {}
    for arm in ARMS:
        axes = {field: cell_mean_of(arm, field) for field in AXES}
        axes.update({field: cell_mean_of(arm, field, "at_alarm")
                     for field in AT_ALARM})
        axes["n_judged_at_alarm"] = sum(
            cell["arms"][arm]["at_alarm"]["n_judged"] for cell in per_cell.values())
        still = [cell["arms"][arm]["movement_at_alarm"]["shares"].get("still")
                 for cell in per_cell.values()]
        still = [v for v in still if v is not None]
        axes["still_at_alarm_share"] = (round(float(np.mean(still)), 4)
                                        if still else None)
        arm_axes[arm] = axes

    pooled_balls = {arm: [] for arm in ARMS}
    for tag, cell in per_cell.items():
        for arm in ARMS:
            pooled_balls[arm].extend(
                [dodged(indexed_cache[tag][arm][k]) for k in cell["_keys"]])
    pooled = {arm: round(float(np.mean(values)), 4)
              for arm, values in pooled_balls.items()}

    out = {
        "stage": "p0_5_factorial",
        "status": "완료" if not pending else "일부 완료",
        "registered": "D399 (실행 전 등록 · 판정 규칙 포함)",
        "date": "2026-11-17",
        "cells": list(per_cell),
        "cells_pending": pending,
        "arms": {arm: {"label": ARMS[arm][4], "detector": ARMS[arm][1],
                       "alarm_from": ARMS[arm][2], "direction_from": ARMS[arm][3],
                       "cell_mean_dodge": round(arm_cell_means[arm], 4),
                       "cell_mean_ci95": ci(boot_arms[arm]),
                       "cell_mean_ci95_cluster_env": ci(boot_cluster_arms[arm]),
                       "pooled_dodge": pooled[arm],
                       "axes": arm_axes[arm]} for arm in ORDER},
        "effects": {name: {"cell_mean": round(cell_means[name], 4),
                           "ci95": ci(boot[name]),
                           "excludes_zero": bool(ci(boot[name])[0] > 0
                                                 or ci(boot[name])[1] < 0),
                           #: 사후 민감도 (지시 4) - 군집 = 환경
                           "ci95_cluster_env": ci(boot_cluster[name]),
                           "excludes_zero_cluster_env": bool(
                               ci(boot_cluster[name])[0] > 0
                               or ci(boot_cluster[name])[1] < 0)}
                    for name in names},
        "per_cell": {tag: {k: v for k, v in cell.items()
                           if not k.startswith("_")}
                     for tag, cell in per_cell.items()},
        "boot": {"iterations": BOOT_ITERS, "seed": BOOT_SEED,
                 "unit": "칸 안에서 공을 짝으로 재표집 (네 팔이 같은 공을 본 묶음)",
                 "post_hoc_cluster": "환경(env_id) 군집 재표집 - 같은 반복 수·같은 씨, "
                                     "등록 뒤에 더한 **사후 민감도**다"},
        #: 지시 4 - 집계 단위와 독립 군집 (칸을 합친 값)
        "sampling": {**sampling_block([k for cell in per_cell.values()
                                       for k in cell["_keys"]]),
                     "cells": len(per_cell),
                     "episodes_per_env_setting": "칸마다 `--episodes` 20(바닥 칸 7) · "
                                                 "환경 32 - 공 없는 에피소드가 절반이라 "
                                                 "칸마다 공은 그 절반쯤이다",
                     "per_cell": {tag: cell["sampling"]["n_balls"]
                                  for tag, cell in per_cell.items()}},
        #: 지시 2 - 시간 사슬 네 칸
        "timing_chain": timing_chain(),
        #: 지시 3 - 효과의 인과적 해석 범위
        "causal_scope": CAUSAL_SCOPE,
        "reading_rule": "[확실] 구간이 0을 포함하면 **결정적이지 않다**고 적는다 - "
                        "효과가 없다는 증거로 쓰지 않는다 (D399). 상호작용 구간이 0을 "
                        "제외하면 두 주효과를 따로 더해 읽지 않는다",
        "not_measured": ["최초 감지 시각", "경보 후 첫 명령까지의 지연",
                         "최초 회피 이동까지의 지연"],
        "not_measured_note": "[확실] 환경은 `first_cmd_step`·`move2cm_step`을 만들지만 "
                             "`f3_rule_gate`의 `on_step`이 그 칸을 신호 줄에 합치지 "
                             "않아 네 팔의 기록에 **없다**(코드 자리: 끝난 에피소드에서 "
                             "`has_ball·hit·fell·bearing_deg·episode_steps`만 가져온다). "
                             "돌고 있는 회차의 칸들을 같은 방식으로 재려면 그 자리를 "
                             "고친 뒤 **전 팔을 다시** 돌려야 하므로 이번 회차에서는 "
                             "재지 않는다. 사슬의 구조적 칸과 실험 A 실측은 "
                             "`timing_chain`에 적는다",
        "interpretation_guard": "[확실] 신호를 바꾸면 경보 분포뿐 아니라 그 뒤의 로봇 "
                                "상태(자세·속도·남은 거리)까지 달라진다. 칸 차이는 "
                                "'그 축을 바꿨을 때 이 과제에서 생기는 차이'이고 "
                                "'그 축이 회피를 만든다'가 아니다",
    }
    return out


def render(payload: dict) -> str:
    if payload.get("status") == "PENDING":
        return "교차 팔 기록이 아직 없다 — **PENDING**\n"
    lines = ["생성: `scripts/p0_5_factorial.py` · 등록 "
             f"{payload['registered']} · 부트스트랩 "
             f"{payload['boot']['iterations']}회(씨 {payload['boot']['seed']})", "",
             "### 1. 네 칸 (같은 공, 판정 7칸 평균)", "",
             "| 칸 | 경보 | 방향 | 회피 (칸 평균) | 95 % | 회피 (공 합산) |",
             "|---|---|---|---|---|---|"]
    for arm in ORDER:
        row = payload["arms"][arm]
        lines.append(f"| {row['label']} | {row['alarm_from']} | {row['direction_from']} "
                     f"| {row['cell_mean_dodge']} | {row['cell_mean_ci95']} "
                     f"| {row['pooled_dodge']} |")
    lines += ["", "### 2. 등록된 세 효과", "",
              "| 효과 | 칸 평균 | 95 % (등록 · 공 단위) | 0 제외 | "
              "95 % (사후 · 환경 군집) | 0 제외 |",
              "|---|---|---|---|---|---|"]
    label = {"alarm_effect": "경보 축 교체 ((⑥+X2) − (X3+⑧))/2",
             "direction_effect": "방향 축 교체 ((⑥+X3) − (X2+⑧))/2",
             "interaction": "상호작용 (⑥−X2) − (X3−⑧)",
             "gf_minus_side_baseline": "참고: ⑥ − ⑧ (같은 묶음)"}
    for name, row in payload["effects"].items():
        lines.append(f"| {label.get(name, name)} | {row['cell_mean']:+} "
                     f"| {row['ci95']} | {'예' if row['excludes_zero'] else '**아니다**'} "
                     f"| {row['ci95_cluster_env']} "
                     f"| {'예' if row['excludes_zero_cluster_env'] else '**아니다**'} |")
    lines += ["", payload["reading_rule"], "",
              "### 3. 팔마다의 다른 축 (네 팔 공통 묶음)", "",
              "| 팔 | 방향 정확도 (전체 경보 분모) | 선행 중앙 (사분위) | 경보 미발생 | "
              "헛경보 | 쪽 뒤집힘 | 충돌 | 넘어짐 |",
              "|---|---|---|---|---|---|---|---|"]
    for arm in ORDER:
        a = payload["arms"][arm]["axes"]
        lines.append(
            f"| {payload['arms'][arm]['label']} | {a['direction_accuracy']} "
            f"| {a['lead_median_s']} s ({a['lead_q25_s']}~{a['lead_q75_s']}) "
            f"| {a['no_alarm_rate']} | {a['false_alarm_rate']} "
            f"| {a['side_flips_mean']} | {a['hit_rate']} | {a['fell_rate']} |")
    lines += ["", "### 3b. **경보가 켜진 그 순간** (지시 1 · 분모 = 발사 뒤 경보)", "",
              "| 팔 | 경보 순간 방향 정확도 | 쪽 유효 비율 | 유효분만의 정확도 | "
              "판정한 경보 수 | 발사 전 경보 비중 | 래치 걸음 `still` 비중 |",
              "|---|---|---|---|---|---|---|"]
    for arm in ORDER:
        a = payload["arms"][arm]["axes"]
        lines.append(
            f"| {payload['arms'][arm]['label']} | {a['accuracy_at_alarm']} "
            f"| {a['side_valid_rate']} | {a['accuracy_valid_only']} "
            f"| {a['n_judged_at_alarm']} | {a['pre_launch_alarm_share']} "
            f"| {a['still_at_alarm_share']} |")
    lines += ["", "칸 평균이다(판정 7칸 같은 무게). **발사 전 경보는 분모에서 뺐다** — "
              "맞댈 공 방위가 없는 줄을 '틀렸다'로 세지 않는다 `[확실]`.", ""]
    lines += ["", "### 4. 칸마다", "",
              "| 칸 | 짝 공 | 계획 불일치 | ⑥ | X2 | X3 | ⑧ | 경보 효과 | 방향 효과 | 상호작용 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for tag, cell in payload["per_cell"].items():
        d, e = cell["dodge"], cell["effects"]
        lines.append(f"| {tag} | {cell['n_paired_balls']} | {cell['plan_mismatch']} "
                     f"| {d['gf_gf']} | {d['gf_side']} | {d['side_gf']} "
                     f"| {d['side_side']} | {e['alarm_effect']:+} "
                     f"| {e['direction_effect']:+} | {e['interaction']:+} |")
    s = payload["sampling"]
    lines += ["", "### 5. 집계 단위와 독립 표본 수 (지시 4)", "",
              f"- 단위 `[확실]`: {s['unit']}", 
              f"- 네 팔 공통 공 **{s['n_balls']}개** · 환경 군집 "
              f"**{s['n_env_clusters']}개** · 환경당 공 중앙 "
              f"{s['balls_per_env_median']}개(최소 {s['balls_per_env_min']} · 최대 "
              f"{s['balls_per_env_max']}) · 칸 {s['cells']}개",
              f"- 설정 `[확실]`: {s['episodes_per_env_setting']}",
              f"- {s['independence_note']}", ""]
    chain = payload["timing_chain"]
    lines += ["### 6. 시간 사슬 — 무엇을 쟀고 무엇은 못 쟀나 (지시 2)", "",
              "| 칸 | 뜻 | 이번 2 × 2에서 쟀나 | 근거 |", "|---|---|---|---|"]
    for stage in chain["stages"]:
        mark = "**쟀다**" if stage["measured_in_p0_5"] else "못 쟀다"
        why = stage["source"] + (f" · {stage['structural']}" if stage["structural"] else "")
        lines.append(f"| {stage['stage']} | {stage['definition']} | {mark} | {why} |")
    measured = chain.get("downstream_measured_elsewhere")
    if measured:
        a2c = measured["alarm_to_first_command_s"]
        c2m = measured["first_command_to_move2cm_s"]
        lines += ["", f"다른 조건에서 잰 뒤 두 칸 (`{measured['source_file']}`, "
                  f"공 {measured['n_ball_alarmed']}개): 경보 → 첫 명령 중앙값 "
                  f"**{a2c['median']} s**(최대 {a2c['max']}) · 첫 명령 → 첫 2 cm "
                  f"중앙값 **{c2m['median']} s**(p90 {c2m['p90']} · 최대 "
                  f"{c2m['max']}) · 2 cm에 못 간 공 비중 "
                  f"{measured['no_move2cm_share']}. {measured['condition']}", ""]
    lines += ["", chain["note"], "",
              "### 7. 효과의 인과적 해석 범위 (지시 3)", "",
              f"- **밝혀진 것**: {payload['causal_scope']['identified']}"]
    for item in payload["causal_scope"]["not_identified"]:
        lines.append(f"- **밝혀지지 않은 것**: {item}")
    lines += [f"- {payload['causal_scope']['interaction_rule']}", ""]
    lines += ["", f"**재지 않은 지표** `[확실]`: {', '.join(payload['not_measured'])} — "
              f"{payload['not_measured_note']}", "", payload["interpretation_guard"], ""]
    return "\n".join(lines) + "\n"


def apply_to_doc(body: str) -> bool:
    if not DOC.is_file():
        print(f"문서가 없다: {DOC.relative_to(PROJECT_ROOT)}")
        return False
    text = DOC.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        print(f"표식이 없다: {BEGIN} … {END}")
        return False
    head, rest = text.split(BEGIN, 1)
    _old, tail = rest.split(END, 1)
    DOC.write_text(head + BEGIN + "\n" + body + END + tail, encoding="utf-8")
    print(f"→ {DOC.relative_to(PROJECT_ROOT)} 의 표 블록을 갈아 넣었다")
    return True


def main(argv=None) -> int:
    apply = "--apply" in (argv or sys.argv[1:])
    payload = build()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    body = render(payload)
    OUT_MD.write_text(body, encoding="utf-8")
    print(body)
    print(f"→ {OUT_JSON.relative_to(PROJECT_ROOT)}")
    if apply and payload.get("status") != "PENDING":
        return 0 if apply_to_doc(body) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
