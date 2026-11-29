r"""E-3 초기 자세 보정의 **순수 계산부** (D426). 토치 없이 돈다.

D425가 남긴 물음 `[추정]`: R0clip의 초기 정지 실패가 **초기 자세와 정책이 유지하려는
자세의 불일치** 때문인가. 그 답을 보려면 "정책이 유지하는 자세"를 알아야 하는데
**D425 기록에는 관절 상태가 없다** - 발 xy·몸통 집계·기울기만 적었다. 그래서 평균
보폭으로 자세를 **만들지 않고**(지시서 1·2절) 스냅샷을 새로 뜬다.

이 파일이 지키는 것 넷 `[확실]`:

1. **"60초 관측 자세"다.** 60 s 시점에도 발은 아직 움직이고 있으므로(미끄러짐
   0.46 mm/s · 시간상수 ≈144 s) **평형이라고 확정할 수 없다**. 이름에 그 사실을 박았다.
2. **실현된 자세만 쓴다.** 단일 자세는 환경 **하나**를 고르는 것이고(중앙값에 가장
   가까운 환경 = medoid) 환경 평균이 아니다 - 평균은 어느 환경에서도 **실현되지 않은**
   자세다.
3. **CPU 사전검증을 통과하지 못하면 GPU를 쓰지 않는다.** 한계·관통·속도·좌우
   일관성·조건(체크포인트·자르기·에피소드·시드)을 돌리기 전에 본다.
4. **진단과 배치를 가른다.** 환경별 스냅샷 복원(`restore`)은 **진단용 상한**이고
   배치 가능한 결론이 아니다. 배치 가능한 것은 단일 자세(`pose1`) 하나뿐이다.
"""

from __future__ import annotations

import math
import statistics as st
from collections.abc import Mapping, Sequence
from typing import Any

from scripts import f4_stand_e1 as e1
from scripts import f4_stand_metrics as sm

CHECKPOINT = e1.CHECKPOINT
CHECKPOINT_SHA256 = e1.CHECKPOINT_SHA256

#: `[확실]` 지시서 1절 - 60 s 시점은 평형이 **아니다**.
POSE_NAME = "60초 관측 자세"
POSE_CAVEAT = (
    "[확실] 60 s 시점에도 발은 아직 움직인다(미끄러짐 0.462 mm/s · 시간상수 "
    "≈143.65 s). 그러므로 이것을 **평형 자세라고 확정할 수 없다** - '60초 관측 "
    "자세'라고만 부르고, 이 자세가 정책의 고정점이라는 주장을 하지 않는다")

#: `[확실]` 단일 자세 선택에 쓰는 특징. 다리 12관절 + 몸통 높이 + 기울기.
LEG_JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
)
MEDOID_RULE = (
    "[확실] 특징마다 환경 **중앙값**을 중심으로, 중앙절대편차(MAD)로 나눈 L1 거리가 "
    "가장 작은 환경 **하나**를 고른다. MAD가 0인 특징은 기여 0으로 두고 이름을 "
    "남긴다. 동점이면 색인이 작은 쪽. **환경 평균을 쓰지 않는다** - 평균 자세는 "
    "어느 환경에서도 **실현되지 않은** 자세이고 물리적으로 가능한지도 모른다")

#: `[확실]` CPU 사전검증의 문턱. 돌리기 **전에** 정한다.
LIMIT_MARGIN_RAD = 0.01        # 단단한 한계에서 떨어져 있어야 하는 여유
MAX_INIT_JOINT_VEL = 0.5       # rad/s - 이보다 빠르면 "정지 자세"가 아니다
MAX_INIT_BASE_SPEED = 0.05     # m/s
MAX_INIT_BASE_ANG = 0.20       # rad/s
MIN_FOOT_HEIGHT_M = -0.001     # 지면 관통 허용 오차 (접촉 판정의 수치 잡음)
BASE_HEIGHT_RANGE_M = (0.60, 0.85)
STANCE_WIDTH_RANGE_M = (0.10, 0.60)
READBACK_TOL = 1e-4

#: `[확실]` 세 팔. `restore`는 **진단용**이고 `pose1`만 배치 가능하다.
ARMS: tuple[dict[str, Any], ...] = (
    {"id": "base", "what": "기존 초기 자세 (자산 기본 자세 + 리셋 속도 킥)",
     "deployable": True, "snapshot": True,
     "why": ("[확실] D425 2차와 **같은 조건**이다. 스냅샷을 뜨는 실행이 곧 기준선이 "
             "되므로 팔이 하나 더 들지 않는다. D425와 견주어 재현성도 본다")},
    {"id": "restore", "what": "환경별 60초 관측 자세를 **그대로 복원** (속도까지)",
     "deployable": False, "snapshot": False,
     "why": ("[확실] 환경마다 다른 상태를 쓰므로 **배치할 수 없다** - 자세 불일치가 "
             "원인인지 가리는 **진단용 상한**이다(지시서 5절). 복원은 리셋 속도 킥도 "
             "덮어쓰므로 '자세'와 '정지 출발'이 함께 들어간다")},
    {"id": "pose1", "what": "단일 60초 관측 자세를 `init_state`로 (리셋 킥은 그대로)",
     "deployable": True, "snapshot": False,
     "why": ("[확실] 환경 하나의 실현된 자세를 모든 환경의 기본 자세로 쓴다. 리셋 "
             "조건은 기준선과 **같게 두므로** 기준선과 직접 견줄 수 있고, 이것이 "
             "**실제로 배치 가능한** 유일한 팔이다")},
)

STOPPING_RULE = (
    "[확실] 순서는 base → restore → pose1이다. **`restore`(진단용 상한)가 W1을 "
    "개선하지 못하면**(발 변위 중앙값과 들림 없는 환경 비율이 기준선과 구분되지 "
    "않으면) 자세 불일치 가설이 죽은 것이므로 **거기서 멈춘다** - `pose1`을 돌리지 "
    "않고 보고한다")

PREREG: dict[str, Any] = {
    "registered": "D426 (초기 자세 보정 E-3)",
    "approved": ("사용자 조건부 승인 2026-11-20 (E-3 소규모 진단만 · PPO 학습과 "
                 "GF 폐루프 불승인)"),
    "policy": "r0clip (D421 기준 정책 · **가중치·자산·정책 불변**)",
    "checkpoint": CHECKPOINT,
    "checkpoint_sha256": CHECKPOINT_SHA256,
    "hand_clip": "on",
    "command": [0.0, 0.0, 0.0],
    "total_s": e1.TOTAL_S,
    "windows": [dict(w) for w in e1.WINDOWS],
    "thresholds": dict(e1.THRESHOLDS),
    "criteria_source": "D423 PREREGISTER_STAGE1 · D425와 **같은 문턱·같은 창**",
    "pose_name": POSE_NAME,
    "pose_caveat": POSE_CAVEAT,
    "pose_source": ("[확실] D425 기록에는 관절 상태가 **없다**(발 xy·몸통 집계·기울기 "
                    "뿐). 그래서 `base` 팔을 돌려 60 s 시점의 **실제 상태**를 뜬다 - "
                    "평균 보폭으로 자세를 만들지 않는다(지시서 2절)"),
    "snapshot_fields": ["관절각 37", "관절속도 37", "몸통 위치·사원수",
                        "몸통 선속도·각속도", "발 링크 위치·사원수·높이",
                        "발 법선력·접촉", "제어기 목표각", "정책의 이전 행동",
                        "기울기", "보폭"],
    "medoid_rule": MEDOID_RULE,
    "medoid_features": list(LEG_JOINTS) + ["root_z_m", "tilt_deg"],
    "arms": [dict(a) for a in ARMS],
    "stopping_rule": STOPPING_RULE,
    "cpu_gates": [
        f"단단한 한계에서 여유 ≥ {LIMIT_MARGIN_RAD} rad",
        f"발 높이 ≥ {MIN_FOOT_HEIGHT_M} m (지면 관통 없음)",
        "스냅샷 시점에 **두 발 모두 접촉**",
        f"관절속도 ≤ {MAX_INIT_JOINT_VEL} rad/s",
        f"몸통 속도 ≤ {MAX_INIT_BASE_SPEED} m/s · 각속도 ≤ {MAX_INIT_BASE_ANG} rad/s",
        "좌우 발이 몸통을 사이에 두고 벌어져 있다 (보폭 "
        f"{STANCE_WIDTH_RANGE_M[0]}~{STANCE_WIDTH_RANGE_M[1]} m)",
        f"몸통 높이 {BASE_HEIGHT_RANGE_M[0]}~{BASE_HEIGHT_RANGE_M[1]} m",
        "체크포인트 sha256 · 손 14관절 자르기 ON · 에피소드 ≥ 관찰 + 5 s · "
        "최종 평가 시드 미사용",
        f"시뮬레이터에 쓴 값과 읽은 값의 차 ≤ {READBACK_TOL}",
    ],
    "num_envs": 512,
    "seed": 20261119,
    "final_seed_forbidden": 20271119,
    "training": 0,
    "gpu_hours_reference": 0.045,
    "gpu_hours_note": (
        "[확실] 기준 0.045 h은 평가 **한 판**의 값이다. E-3은 세 판이 필요하다 - "
        "① `base`(스냅샷을 뜨는 실행이자 기준선) ② `restore`(진단용 상한) "
        "③ `pose1`(배치 가능한 단일 자세). 멈출 조건이 걸리면 두 판에서 끝난다. "
        "배선 확인 한 판을 더 쓰므로 예상 총액은 **약 0.13 h**이고, 실측을 뒤에 적는다"),
    "out_of_scope": ["PPO 재학습", "GF 폐루프 실행", "회피·복귀 평가",
                     "자산(USD) 변경", "정책 가중치 변경", "실물 전송"],
    "preserved": ["D403 논문의 수치와 판정", "D425의 결과·판정 파일(덮어쓰지 않는다)",
                  "D424의 결과", "R0clip 체크포인트와 손 관절 제한 설정"],
    "forbidden_claims": (
        "[확실] ① 초기 정지가 좋아져도 **회피 능력까지 개선됐다고 적지 않는다** - "
        "회피를 재지 않는다 ② 환경별 복원(`restore`)의 결과를 '배치 가능한 초기 자세를 "
        "찾았다'로 적지 않는다 - 진단용 비교다 ③ 60 s 자세를 **평형**이라고 적지 "
        "않는다 ④ 30 s를 기다려 통과한 것을 '초기부터 완전 정지'로 적지 않는다 "
        "⑤ 1시드 결과를 일반적 우월성으로 단정하지 않는다"),
}


def prereg_problems(reg: Mapping[str, Any] = PREREG) -> list[str]:
    problems: list[str] = []
    if reg.get("training") != 0:
        problems.append("학습이 들어 있다 - 승인 범위를 넘는다 (PPO 불승인)")
    if reg.get("seed") == reg.get("final_seed_forbidden"):
        problems.append("최종 평가 시드를 쓰고 있다")
    if reg.get("hand_clip") != "on":
        problems.append("손 관절 클리핑이 ON이 아니다")
    if reg.get("checkpoint_sha256") != CHECKPOINT_SHA256:
        problems.append("기준 정책 체크포인트가 다르다")
    if dict(reg.get("thresholds") or {}) != dict(e1.THRESHOLDS):
        problems.append("D425·D423의 문턱을 바꾸고 있다")
    if [w["id"] for w in (reg.get("windows") or [])] != ["W1", "W2", "W3"]:
        problems.append("창이 D425의 세 창이 아니다")
    if int(reg.get("num_envs") or 0) < 512:
        problems.append("정지 평가가 512환경이 아니다")
    if not any(a["id"] == "pose1" and a["deployable"] for a in reg.get("arms") or []):
        problems.append("배치 가능한 단일 자세 팔이 없다")
    if any(a["id"] == "restore" and a["deployable"] for a in reg.get("arms") or []):
        problems.append("환경별 복원을 배치 가능으로 적고 있다 - 진단용이다")
    if "평형" in str(reg.get("pose_name") or ""):
        problems.append("60초 자세를 평형이라고 부르고 있다")
    for item in ("폐루프", "PPO 재학습"):
        if not any(item in entry for entry in reg.get("out_of_scope") or []):
            problems.append(f"'{item}'을 범위 밖으로 적지 않았다")
    if "회피" not in str(reg.get("forbidden_claims") or ""):
        problems.append("회피 개선 주장 금지를 적지 않았다")
    return problems


# --------------------------------------------------------------------------- #
# 스냅샷
# --------------------------------------------------------------------------- #

_SNAPSHOT_ROWS = ("joint_pos", "joint_vel", "root", "feet", "target_joint_pos",
                  "prev_action")


def snapshot_problems(snap: Mapping[str, Any]) -> list[str]:
    """스냅샷이 **실제 관절 상태**를 담고 있는가 (지시서 2절)."""
    problems: list[str] = []
    names = snap.get("joint_names")
    if not names:
        problems.append("joint_names가 없다 - 어느 관절인지 모르면 자세가 아니다")
        return problems
    n_envs = snap.get("n_envs")
    for key in _SNAPSHOT_ROWS:
        rows = snap.get(key)
        if rows is None:
            problems.append(f"{key}가 없다 - 스냅샷이 불완전하다")
            continue
        if n_envs is not None and len(rows) != int(n_envs):
            problems.append(f"{key}의 환경 수가 {len(rows)}로 "
                            f"{n_envs}와 다르다")
    for key in ("joint_pos", "joint_vel", "target_joint_pos", "prev_action"):
        rows = snap.get(key) or []
        bad = [i for i, row in enumerate(rows) if len(row) != len(names)]
        if bad:
            problems.append(f"{key}의 관절 수가 {len(names)}와 다른 환경이 "
                            f"{len(bad)}개 (예: env {bad[0]})")
    return problems


# --------------------------------------------------------------------------- #
# 단일 자세 선택 - medoid
# --------------------------------------------------------------------------- #

def _feature_matrix(snap: Mapping[str, Any],
                    features: Sequence[str]) -> tuple[list[list[float]], list[str]]:
    names = list(snap["joint_names"])
    rows: list[list[float]] = []
    used: list[str] = []
    for feature in features:
        if feature == "root_z_m":
            rows.append([float(r["pos"][2]) for r in snap["root"]])
        elif feature == "tilt_deg":
            rows.append([float(r["tilt_deg"]) for r in snap["root"]])
        elif feature in names:
            index = names.index(feature)
            rows.append([float(row[index]) for row in snap["joint_pos"]])
        else:
            continue
        used.append(feature)
    return rows, used


def medoid_env(snap: Mapping[str, Any],
               features: Sequence[str] = tuple(LEG_JOINTS) + ("root_z_m", "tilt_deg")
               ) -> dict:
    """중앙값에 가장 가까운 환경 **하나**. 평균 자세를 만들지 않는다."""
    columns, used = _feature_matrix(snap, features)
    if not columns:
        raise ValueError("쓸 수 있는 특징이 없다")
    n_envs = len(columns[0])
    centres = [st.median(col) for col in columns]
    scales, degenerate = [], []
    for name, col, centre in zip(used, columns, centres):
        mad = st.median([abs(v - centre) for v in col])
        if mad <= 0.0:
            degenerate.append(name)
            scales.append(None)
        else:
            scales.append(mad)
    distances = []
    for env in range(n_envs):
        total = 0.0
        for col, centre, scale in zip(columns, centres, scales):
            if scale is None:
                continue
            total += abs(col[env] - centre) / scale
        distances.append(total)
    best = min(range(n_envs), key=lambda e: (distances[e], e))
    order = sorted(range(n_envs), key=lambda e: (distances[e], e))
    return {
        "env": best,
        "distance": round(distances[best], 9),
        "distance_median": round(st.median(distances), 9),
        "distance_max": round(max(distances), 9),
        "rank_second": order[1] if n_envs > 1 else None,
        "features_used": used,
        "degenerate_features": degenerate,
        "n_envs": n_envs,
        "rule": MEDOID_RULE,
    }


def pose_from_env(snap: Mapping[str, Any], env: int) -> dict:
    """환경 하나의 **실현된** 자세를 배치용 초기 자세로 옮긴다.

    배치 가능한 자세는 **정지에서 시작한다** - 관절속도와 몸통 속도를 0으로 두고
    yaw는 버린다(리셋이 어차피 ±π로 무작위화한다).
    """
    n_envs = int(snap.get("n_envs") or len(snap["joint_pos"]))
    if env < 0 or env >= n_envs:
        raise IndexError(f"환경 {env}는 0~{n_envs - 1} 밖이다")
    names = list(snap["joint_names"])
    row = snap["joint_pos"][env]
    root = snap["root"][env]
    quat = [float(v) for v in root["quat"]]
    roll, pitch, yaw = euler_from_quat_xyzw(quat)
    return {
        "name": POSE_NAME,
        "caveat": POSE_CAVEAT,
        "env": env,
        "t_s": snap.get("t_s"),
        "joint_pos": {name: round(float(v), 9) for name, v in zip(names, row)},
        "joint_vel": {name: 0.0 for name in names},
        "root_z_m": round(float(root["pos"][2]), 9),
        # **읽은 그대로** 둔다 - 복원 팔이 이 값을 되쓰므로 반올림하지 않는다
        "root_quat_measured": list(quat),
        "root_rpy_measured_rad": [round(roll, 9), round(pitch, 9), round(yaw, 9)],
        "root_quat_layout": QUAT_LAYOUT,
        "root_quat_yaw_dropped": [round(v, 9)
                                  for v in quat_xyzw_from_euler(roll, pitch, 0.0)],
        "root_lin_vel": [0.0, 0.0, 0.0],
        "root_ang_vel": [0.0, 0.0, 0.0],
        "tilt_deg": round(float(root["tilt_deg"]), 9),
        "yaw_dropped": True,
        "yaw_why": ("[확실] 리셋 사건이 yaw를 ±π로 무작위화하므로 기본 자세의 yaw는 "
                    "뜻이 없다. roll·pitch는 **남긴다** - 기울기가 자세의 일부다"),
    }


#: `[확실]` 이 IsaacLab 판의 사원수는 **(x, y, z, w)**다 - `data.root_quat_w`의
#: 꼬리표(`QUAT_XYZW_ELEMENT_NAMES`) · `write_root_pose_to_sim_index`의 문서 ·
#: `InitialStateCfg.rot`의 문서가 모두 xyzw이고, 저장소의 `f1_logic.yaw_from_quat`도
#: xyzw를 받는다. 규약을 **바꾸지 않고** 읽은 그대로 되쓴다.
QUAT_LAYOUT = "xyzw"


def euler_from_quat_xyzw(quat: Sequence[float]) -> tuple[float, float, float]:
    """(x, y, z, w) → (roll, pitch, yaw)."""
    x, y, z, w = (float(v) for v in quat)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sin_pitch = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sin_pitch)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def quat_xyzw_from_euler(roll: float, pitch: float, yaw: float) -> list[float]:
    """(roll, pitch, yaw) → (x, y, z, w)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy]


# --------------------------------------------------------------------------- #
# CPU 사전검증
# --------------------------------------------------------------------------- #

def _limit_map(limits: Sequence[Mapping[str, Any]]) -> dict[str, tuple[float, float]]:
    return {str(row["name"]): (float(row["lower_rad_f32"]),
                               float(row["upper_rad_f32"])) for row in limits}


#: `[확실]` **관문 정정 (D426-A)**. 처음 등록한 관문은 다리용 여유 0.01 rad을
#: **37관절 전부**에 걸어서 **기준선 자신의 상태를 떨어뜨렸다**: `left_one_joint`가
#: 1.200001(한계 1.200000)이고 `four`·`six`는 한계가 정확히 0.0인데 측정이 1e-5다.
#: 이것은 결함이 아니라 **자산의 설계**다(D412 - 손 관절의 기본 자세가 단단한 한계와
#: 같다). 아무것도 가르지 못하는 관문이므로 D408의 교훈대로 고치고, 고친 관문을
#: **기준선에 먼저 돌려** 통과하는지 확인한다. 문턱을 '낮춘' 것이 아니라 **대상을
#: 가른** 것이다 - 다리·허리의 여유 요구는 그대로다.
HAND_CLAMP_TOL_RAD = 1e-4
GATE_AMENDMENT: dict[str, Any] = {
    "id": "D426-A",
    "when": "2026-11-20, `base` 팔 직후 · `restore`·`pose1` 실행 **전**",
    "what": ("손 14관절과 **서기를 구동하는 관절**(다리·허리·그 밖)을 가른다. "
             "다리 쪽은 여유 0.01 rad을 그대로 요구하고, 손 쪽은 **한계 밖으로 "
             f"{HAND_CLAMP_TOL_RAD} rad를 넘지 않으면** 통과시키고 자세를 한계 "
             "안으로 **자른다**(자른 양을 기록한다)"),
    "why": ("[확실] 처음 관문은 **기준선 자신의 측정 상태**를 떨어뜨렸다 - 손 관절은 "
            "D412가 적은 자산 결함 때문에 설계상 한계에 붙어 있다. 기준선도 떨어지는 "
            "관문은 아무것도 가르지 못한다(D408의 교훈)"),
    "not_a_relaxation": ("[확실] 문턱을 낮춘 것이 아니다 - 다리·허리의 여유 요구는 "
                         "그대로이고, 손은 **손 목표각 제한(D418)**이 이미 다스리는 "
                         "자유도다. 손이 한계에서 1e-4 rad 이상 벗어나면 여전히 "
                         "거부한다"),
    "hand_clamp_tol_rad": HAND_CLAMP_TOL_RAD,
    "clamp_rule": ("[확실] 자르기는 D418의 규칙을 따른다 - 단단한 한계를 float32로 "
                   "내려 한 눈금 **안쪽**으로 당기되, **경계가 정확히 0이면 당기지 "
                   "않는다**(네 결함 관절의 기본각이 0.0이다)"),
    "gate_on_baseline": ("[확실] 고친 관문을 **기준선의 512환경 전부**에 돌려 "
                         "통과하는지 먼저 본다 - 통과하지 못하면 관문이 아니라 "
                         "조건을 다시 본다"),
}


def _is_hand(name: str) -> bool:
    """손 관절인가. D418이 등록한 판정기를 **그대로** 쓴다."""
    try:
        from scripts import f4_joint_limits as jl

        return bool(jl.is_hand(name))
    except Exception:                               # noqa: BLE001
        return any(key in name for key in
                   ("_zero_", "_one_", "_two_", "_three_", "_four_", "_five_",
                    "_six_"))


def _joint_limit_problems(angles: Mapping[str, float],
                          limits: Sequence[Mapping[str, Any]],
                          label: str = "") -> list[str]:
    """한계 검사. 손과 **서기를 구동하는 관절**을 가른다 (D426-A)."""
    table = _limit_map(limits)
    problems: list[str] = []
    for name, value in angles.items():
        if name not in table:
            continue
        lo, hi = table[name]
        value = float(value)
        outside = max(lo - value, value - hi)
        if _is_hand(name):
            if outside > HAND_CLAMP_TOL_RAD:
                problems.append(
                    f"{label}{name}의 각 {value:.6f}가 단단한 한계 "
                    f"[{lo:.6f}, {hi:.6f}] 밖으로 {outside:.3e} rad - 자르기 "
                    f"허용치 {HAND_CLAMP_TOL_RAD}를 넘는다")
            continue
        if outside > 0:
            problems.append(f"{label}{name}의 각 {value:.6f}가 단단한 한계 "
                            f"[{lo:.6f}, {hi:.6f}] 밖이다")
        elif min(value - lo, hi - value) < LIMIT_MARGIN_RAD:
            problems.append(f"{label}{name}의 각 {value:.6f}가 한계에서 여유 "
                            f"{min(value - lo, hi - value):.6f} rad뿐이다 "
                            f"(필요 {LIMIT_MARGIN_RAD})")
    return problems


def clamp_pose(pose: Mapping[str, Any],
               limits: Sequence[Mapping[str, Any]]) -> dict:
    """손 관절을 단단한 한계 **안으로** 자른다 (D426-A · D418의 규칙)."""
    try:
        from scripts import f4_joint_limits as jl

        inward_pair = jl.inward
    except Exception:                               # noqa: BLE001
        inward_pair = None
    table = _limit_map(limits)
    angles = dict(pose["joint_pos"])
    clamped: list[dict[str, Any]] = []
    for name, value in list(angles.items()):
        if name not in table:
            continue
        lo, hi = table[name]
        value = float(value)
        if lo <= value <= hi:
            continue
        # D418의 `inward`는 (하한, 상한)을 **쌍으로** 한 눈금 당겨 준다.
        # 경계가 정확히 0이면 당기지 않는다(그 쪽은 원래 값을 그대로 쓴다).
        upper_hit = value > hi
        target = hi if upper_hit else lo
        if target != 0.0 and inward_pair is not None:
            pulled_lo, pulled_hi = inward_pair(lo, hi)
            pulled = pulled_hi if upper_hit else pulled_lo
            if lo <= pulled <= hi:
                target = pulled
        angles[name] = target
        clamped.append({"joint": name, "from_rad": value, "to_rad": target,
                        "amount_rad": abs(value - target),
                        "is_hand": _is_hand(name)})
    out = dict(pose)
    out["joint_pos"] = angles
    out["clamped_to_limits"] = bool(clamped)
    out["clamp_rule"] = GATE_AMENDMENT["clamp_rule"]
    return {"pose": out, "clamped": clamped}


def gate_on_baseline(snap: Mapping[str, Any],
                     limits: Sequence[Mapping[str, Any]]) -> dict:
    """고친 관문을 **기준선의 모든 환경**에 돌린다 (D408의 교훈)."""
    names = list(snap["joint_names"])
    n_envs = int(snap.get("n_envs") or len(snap["joint_pos"]))
    failing = []
    for env in range(n_envs):
        angles = {name: float(v) for name, v in zip(names, snap["joint_pos"][env])}
        if _joint_limit_problems(angles, limits):
            failing.append(env)
    passing = n_envs - len(failing)
    return {
        "n_envs": n_envs, "envs_passing": passing,
        "envs_failing": failing[:10],
        "discriminates": bool(passing == n_envs),
        "verdict": (f"[확실] 기준선 {n_envs}환경이 모두 관문을 지난다 - 관문이 "
                    f"조건을 **가를 수 있다**" if passing == n_envs else
                    f"[확실] 기준선 {n_envs}환경 가운데 {len(failing)}개가 관문에 "
                    f"걸린다 - 이 관문은 아무것도 **가르지 못한다**(D408)"),
        "amendment": GATE_AMENDMENT["id"],
    }


def pose_problems(pose: Mapping[str, Any],
                  limits: Sequence[Mapping[str, Any]],
                  snap: Mapping[str, Any], env: int) -> list[str]:
    """단일 자세의 CPU 사전검증 (지시서 3절). 흠이 있으면 **GPU를 쓰지 않는다**."""
    problems = _joint_limit_problems(pose["joint_pos"], limits)
    feet = snap["feet"][env]
    heights = [float(v) for v in feet["height_m"]]
    if min(heights) < MIN_FOOT_HEIGHT_M:
        problems.append(f"발 높이 최소 {min(heights):.6f} m - 지면 관통이다")
    if not all(bool(v) for v in feet["touching"]):
        problems.append(f"스냅샷 시점에 두 발이 모두 접촉하지 않았다 "
                        f"{list(feet['touching'])}")
    vels = [abs(float(v)) for v in snap["joint_vel"][env]]
    if max(vels) > MAX_INIT_JOINT_VEL:
        problems.append(f"초기 관절속도 최대 {max(vels):.4f} rad/s > "
                        f"{MAX_INIT_JOINT_VEL} - 정지 자세가 아니다")
    root = snap["root"][env]
    speed = math.sqrt(sum(float(v) ** 2 for v in root["lin_vel"]))
    ang = math.sqrt(sum(float(v) ** 2 for v in root["ang_vel"]))
    if speed > MAX_INIT_BASE_SPEED:
        problems.append(f"몸통 속도 {speed:.4f} m/s > {MAX_INIT_BASE_SPEED} - "
                        "아직 표류하는 상태다")
    if ang > MAX_INIT_BASE_ANG:
        problems.append(f"몸통 각속도 {ang:.4f} rad/s > {MAX_INIT_BASE_ANG}")
    height = float(pose["root_z_m"])
    if not (BASE_HEIGHT_RANGE_M[0] <= height <= BASE_HEIGHT_RANGE_M[1]):
        problems.append(f"몸통 높이 {height:.4f} m가 "
                        f"{BASE_HEIGHT_RANGE_M} 밖이다")
    problems.extend(_stance_problems(feet, snap["root"][env]))
    return problems


#: `[확실]` **관문 정정 둘째 (D426-B)**. 좌우 검사를 **세계 좌표의 y 부호**로 했더니
#: env 원점(세계 y ≈ 12.6)이 섞여 들어가 두 발이 늘 같은 부호로 보였다 - 내 검사의
#: 버그다. 몸통의 **횡축**에 투영해서 본다. 그리고 복원 팔의 입력은 **측정**이므로
#: '설계 여유'가 아니라 '물리적으로 실현 가능한가'를 묻는다.
RESTORE_CLAMP_TOL_RAD = 5e-3
BODY_BETWEEN_FEET_M = 0.35
GATE_AMENDMENT_B: dict[str, Any] = {
    "id": "D426-B",
    "when": "2026-11-20, `restore`·`pose1` 실행 **전**",
    "what": ("① 좌우 일관성을 **몸통 횡축 투영**으로 본다(세계 좌표 y 부호가 아니다) "
             "② 복원 팔은 `restore_gate`로 따로 본다 - 한계 밖 "
             f"{RESTORE_CLAMP_TOL_RAD} rad까지는 **자르고 세며**(물리가 이미 잡고 "
             "있는 값이다) 관절속도가 빠른 환경은 **세어서 분모에 남긴다** "
             "③ **발이 공중인 환경도 막지 않고 센다** - 복원은 '그 상태가 무엇이든 "
             "그대로' 두는 진단이고, 60 s에 공중이었다는 것도 측정 사실이다"),
    "why": ("[확실] ① 발 위치가 세계 좌표라 env 원점이 섞여 '두 발이 한쪽에 몰렸다'는 "
            "거짓 경보가 났다 - 관문의 버그다 ② 복원의 입력은 **내가 고른 자세가 "
            "아니라 측정된 상태**다. 측정에 설계 여유를 요구하면 꼬리 환경 하나가 "
            "진단 전체를 막고, 그 환경을 빼면 규칙 5(실패를 분모에 남긴다)를 "
            "어긴다"),
    "restore_clamp_tol_rad": RESTORE_CLAMP_TOL_RAD,
    "blocking_rule": ("[확실] 복원 팔에서 **막는 것**: 한계 밖 "
                      f"{RESTORE_CLAMP_TOL_RAD} rad 초과 · 지면 관통(물리적으로 "
                      "불가능한 상태). **막지 않고 적는 것**: 관절속도 초과 환경 · "
                      "**두 발이 공중**인 환경 · 한 발만 닿은 환경의 수와 비율"),
    "single_pose_unchanged": ("[확실] 배치 가능한 단일 자세의 관문은 그대로 "
                              "엄격하다 - 다리·허리 여유 0.01 rad을 요구한다"),
}


def _stance_problems(feet: Mapping[str, Any],
                     root: Mapping[str, Any] | None = None) -> list[str]:
    """좌우 발이 **몸통을 사이에 두고** 벌어져 있는가 (D426-B).

    발 위치는 세계 좌표이고 env 원점이 섞여 있으므로, 몸통 위치를 빼고 몸통의
    **횡축**(yaw로 돌린 +y)에 투영해서 왼발이 +, 오른발이 −인지 본다.
    """
    pos = feet.get("pos_w")
    if not pos or len(pos) != 2:
        return ["발 위치가 두 개가 아니다 - 좌우 일관성을 볼 수 없다"]
    left, right = [[float(c) for c in p] for p in pos]
    width = math.dist(left[:2], right[:2])
    problems: list[str] = []
    if not (STANCE_WIDTH_RANGE_M[0] <= width <= STANCE_WIDTH_RANGE_M[1]):
        problems.append(f"좌우 발 간격 {width:.4f} m가 "
                        f"{STANCE_WIDTH_RANGE_M} 밖이다")
    if root is None:
        return problems
    base = [float(c) for c in root["pos"]][:2]
    yaw = euler_from_quat_xyzw(root["quat"])[2]
    lateral = (-math.sin(yaw), math.cos(yaw))
    lx = (left[0] - base[0]) * lateral[0] + (left[1] - base[1]) * lateral[1]
    rx = (right[0] - base[0]) * lateral[0] + (right[1] - base[1]) * lateral[1]
    if lx <= 0.0 or rx >= 0.0:
        problems.append(
            f"좌우 발이 몸통 한쪽에 몰려 있다 (몸통 횡축 투영 왼 {lx:+.4f} · "
            f"오른 {rx:+.4f} m - 왼발이 +, 오른발이 −여야 한다)")
    mid = [(left[i] + right[i]) / 2.0 for i in range(2)]
    offset = math.dist(base, mid)
    if offset > BODY_BETWEEN_FEET_M:
        problems.append(f"몸통이 두 발 사이에 없다 - 발 중점에서 {offset:.4f} m "
                        f"떨어져 있다 (허용 {BODY_BETWEEN_FEET_M})")
    return problems


def restore_gate(snap: Mapping[str, Any],
                 limits: Sequence[Mapping[str, Any]]) -> dict:
    """복원 팔의 관문 (D426-B). **측정된 상태**를 묻는 자다.

    막는 것: 한계 밖 `RESTORE_CLAMP_TOL_RAD` 초과 · 지면 관통 · 두 발 비접촉.
    적는 것: 자른 환경, 관절속도가 빠른 환경 - **분모에 남긴다**(규칙 5).
    """
    names = list(snap["joint_names"])
    table = _limit_map(limits)
    n_envs = int(snap.get("n_envs") or len(snap["joint_pos"]))
    blocking: list[str] = []
    clamped_envs, fast_envs = [], []
    airborne_envs, one_foot_envs = [], []
    clamp_max = 0.0
    for env in range(n_envs):
        worst = 0.0
        for name, value in zip(names, snap["joint_pos"][env]):
            if name not in table:
                continue
            lo, hi = table[name]
            outside = max(lo - float(value), float(value) - hi)
            if outside > 0:
                worst = max(worst, outside)
                if outside > RESTORE_CLAMP_TOL_RAD:
                    blocking.append(
                        f"env {env}: {name}의 각 {float(value):.6f}가 한계 "
                        f"[{lo:.6f}, {hi:.6f}] 밖으로 {outside:.3e} rad - 자르기 "
                        f"허용치 {RESTORE_CLAMP_TOL_RAD}를 넘는다")
        if worst > 0:
            clamped_envs.append(env)
            clamp_max = max(clamp_max, worst)
        if max(abs(float(v)) for v in snap["joint_vel"][env]) > MAX_INIT_JOINT_VEL:
            fast_envs.append(env)
        feet = snap["feet"][env]
        if min(float(v) for v in feet["height_m"]) < MIN_FOOT_HEIGHT_M:
            blocking.append(f"env {env}: 발이 지면을 관통한다 "
                            f"(최소 {min(float(v) for v in feet['height_m']):.6f} m)")
        touching = [bool(v) for v in feet["touching"]]
        if not any(touching):
            airborne_envs.append(env)
        elif not all(touching):
            one_foot_envs.append(env)
    return {
        "n_envs": n_envs,
        "blocking": blocking[:10],
        "n_blocking": len(blocking),
        "clamped_envs": clamped_envs[:10],
        "n_clamped": len(clamped_envs),
        "clamp_max_rad": round(clamp_max, 9),
        "fast_envs": fast_envs[:10],
        "n_fast": len(fast_envs),
        "fast_share": round(len(fast_envs) / max(1, n_envs), 6),
        "airborne_envs": airborne_envs[:10],
        "n_airborne": len(airborne_envs),
        "airborne_share": round(len(airborne_envs) / max(1, n_envs), 6),
        "one_foot_envs": one_foot_envs[:10],
        "n_one_foot": len(one_foot_envs),
        "usable": not blocking,
        "amendment": GATE_AMENDMENT_B["id"],
        "note": ("[확실] 관절속도가 빠른 환경과 **발이 공중인 환경**은 "
                 "**빼지 않는다** - 세어서 분모에 남기고(규칙 5) 결과를 읽을 때 "
                 "함께 적는다. 복원은 '그 상태가 무엇이었든 그대로' 두는 진단이고, "
                 "**공중**에 있었다는 것도 측정 사실이기 때문이다"),
    }


def restore_problems(snap: Mapping[str, Any],
                     limits: Sequence[Mapping[str, Any]],
                     max_report: int = 5) -> list[str]:
    """환경별 복원의 사전검증 - **모든 환경**을 보고 나쁜 것을 이름으로 적는다."""
    names = list(snap["joint_names"])
    n_envs = int(snap.get("n_envs") or len(snap["joint_pos"]))
    problems: list[str] = []
    for env in range(n_envs):
        angles = {name: float(v) for name, v in zip(names, snap["joint_pos"][env])}
        rows = _joint_limit_problems(angles, limits, label=f"env {env}: ")
        feet = snap["feet"][env]
        if min(float(v) for v in feet["height_m"]) < MIN_FOOT_HEIGHT_M:
            rows.append(f"env {env}: 발이 지면을 관통한다")
        if max(abs(float(v)) for v in snap["joint_vel"][env]) > MAX_INIT_JOINT_VEL:
            rows.append(f"env {env}: 초기 관절속도가 "
                        f"{MAX_INIT_JOINT_VEL} rad/s를 넘는다")
        problems.extend(rows)
        if len(problems) >= max_report:
            problems.append(f"... 환경 {n_envs}개 가운데 앞의 것만 적었다")
            break
    return problems


def condition_problems(episode_length_s: float, total_s: float, hand_clip: str,
                       checkpoint_sha256: str, seed: int) -> list[str]:
    """조건 대조 - 체크포인트·자르기·에피소드·시드 (지시서 3·6절)."""
    problems = list(e1.episode_problems(total_s, episode_length_s))
    if str(hand_clip) != "on":
        problems.append("손 14관절 클리핑이 ON이 아니다 - 기준 정책이 아니게 된다")
    if str(checkpoint_sha256) != CHECKPOINT_SHA256:
        problems.append(f"체크포인트 sha256이 다르다: {checkpoint_sha256}")
    if int(seed) == int(PREREG["final_seed_forbidden"]):
        problems.append("최종 평가 시드 20271119를 쓰고 있다 - 금지")
    return problems


def readback_problems(written: Mapping[str, Sequence[float]],
                      read: Mapping[str, Sequence[float]],
                      tol: float = READBACK_TOL) -> list[str]:
    """시뮬레이터에 **쓴 값**과 **읽은 값**이 같은가 (지시서 3절 마지막)."""
    problems: list[str] = []
    for key, values in written.items():
        if key not in read:
            problems.append(f"{key}를 다시 읽지 못했다 - 상태 일치를 확인할 수 없다")
            continue
        got = read[key]
        if len(got) != len(values):
            problems.append(f"{key}의 길이가 다르다 {len(got)} 대 {len(values)}")
            continue
        diffs = [abs(float(a) - float(b)) for a, b in zip(values, got)]
        if diffs and max(diffs) > float(tol):
            index = diffs.index(max(diffs))
            problems.append(f"{key}의 최대 차 {max(diffs):.3e} > {tol} "
                            f"(칸 {index}: 쓴 값 {float(values[index]):.6f} · "
                            f"읽은 값 {float(got[index]):.6f})")
    return problems


# --------------------------------------------------------------------------- #
# 리셋 속도 킥 - 이 조건에서 **무작위로 주어진다**
# --------------------------------------------------------------------------- #

def kick_summary(post_reset: Mapping[str, Any]) -> dict:
    """리셋 직후 몸통 속도의 분포. 초기 과도의 **또 하나의 원인**이다."""
    rows = post_reset.get("root") or []
    lin = [math.sqrt(sum(float(v) ** 2 for v in r["lin_vel"])) for r in rows]
    ang = [math.sqrt(sum(float(v) ** 2 for v in r["ang_vel"])) for r in rows]
    return {
        "n_envs": len(rows),
        "lin_speed_m_s": e1._stats(lin),
        "ang_speed_rad_s": e1._stats(ang),
        "registered_range": {"lin_vel_m_s": 0.5, "ang_vel_rad_s": 0.5,
                             "source": ("velocity_env_cfg.reset_base - 축마다 "
                                        "±0.5 균일")},
        "note": ("[확실] `reset_base`가 리셋마다 축별 ±0.5 m/s · ±0.5 rad/s를 "
                 "**무작위로** 준다. 관절 초기각은 G1 설정이 "
                 "`position_range (1.0, 1.0)`으로 덮어 **무작위가 아니다**. 곧 "
                 "초기 과도의 원인은 '자세 불일치'와 '속도 킥' 둘이고, 이 둘을 "
                 "`pose1`(킥 있음)과 `restore`(킥을 덮어씀)의 차로 가른다"),
    }


def kick_correlation(kick: Sequence[float], outcome: Sequence[float]) -> dict:
    """킥 크기와 W1 결과의 순위 상관. 킥이 설명하는 몫을 보는 눈이다."""
    rho = sm.spearman(list(kick), list(outcome))
    return {
        "spearman": rho,
        "n": sum(1 for a, b in zip(kick, outcome)
                 if a is not None and b is not None),
        "verdict": ("[모름] - 상관을 셀 표본이 없다" if rho is None else
                    "킥이 클수록 결과가 나쁘다 - 초기 과도의 **상당 부분이 킥**이다"
                    if rho >= 0.3 else
                    "킥과 결과가 거의 무관하다 - 초기 과도는 **킥 탓이 아니다**"
                    if abs(rho) < 0.3 else
                    "[불확실] - 부호가 가설과 반대다"),
    }


def decompose(medians: Mapping[str, float | None]) -> dict:
    """세 팔의 W1 지표를 **자세 몫**과 **정지 출발·환경별 맞춤 몫**으로 가른다."""
    base, pose1, restore = (medians.get("base"), medians.get("pose1"),
                            medians.get("restore"))
    pose_effect = (None if base is None or pose1 is None
                   else round(float(pose1) - float(base), 9))
    rest_effect = (None if pose1 is None or restore is None
                   else round(float(restore) - float(pose1), 9))
    total = (None if base is None or restore is None
             else round(float(restore) - float(base), 9))
    known = pose_effect is not None and rest_effect is not None
    return {
        "base": base, "pose1": pose1, "restore": restore,
        "pose_effect": pose_effect,
        "rest_and_per_env_effect": rest_effect,
        "total": total,
        "verdict": ("[모름] - 팔 하나가 비어 분해할 수 없다" if not known else
                    "자세 교체가 대부분을 설명한다" if abs(pose_effect) >= abs(rest_effect)
                    else "정지 출발·환경별 맞춤이 대부분을 설명한다"),
        "note": ("[확실] `pose1` − `base` = **자세 몫**(리셋 킥은 두 팔에 같다) · "
                 "`restore` − `pose1` = **정지 출발 + 환경별 맞춤 몫**(복원이 킥을 "
                 "덮어쓰고 환경마다 다른 자세를 쓴다). 둘째 항은 두 원인이 섞여 "
                 "있으므로 더 쪼개지 않는다"),
    }


# --------------------------------------------------------------------------- #
# 팔 사이 비교 (지시서 7절)
# --------------------------------------------------------------------------- #

#: `[확실]` 진단용 상한이 기준선과 **구분되지 않으면** 자세 가설이 죽는다.
RESTORE_IMPROVEMENT_SHARE = 0.10        # W1 변위가 10 % 이상 줄어야 "도움"이다
_ARM_DEPLOYABLE = {a["id"]: bool(a["deployable"]) for a in ARMS}
_ARM_WHY = {a["id"]: a["why"] for a in ARMS}


def compare_arms(rows: Mapping[str, Mapping[str, Any]]) -> dict:
    """기준선 대비 각 팔이 **무엇을 고쳤는가**. 회피는 재지 않으므로 `[모름]`이다."""
    if "base" not in rows:
        raise KeyError("기준선(base) 팔이 없다 - 비교할 자리가 없다")
    base = rows["base"]
    out: dict[str, Any] = {"arms": {}}
    for arm, row in rows.items():
        disp = row.get("w1_foot_disp_median_m")
        base_disp = base.get("w1_foot_disp_median_m")
        share = (None if disp is None or not base_disp
                 else round((float(disp) - float(base_disp)) / float(base_disp), 6))
        width = row.get("w1_width_change_m")
        base_width = base.get("w1_width_change_m")
        width_share = (None if width is None or not base_width else
                       round((float(width) - float(base_width))
                             / float(base_width), 6))
        lift_free = row.get("w1_lift_free_share")
        meets = (None if disp is None
                 else bool(float(disp) <= THRESHOLD_W1_M))
        lift_gone = (None if lift_free is None
                     else bool(float(lift_free) >= e1.THRESHOLDS[
                         "lift_free_share_min"]))
        passed = bool(meets and lift_gone)
        out["arms"][arm] = {
            "deployable": _ARM_DEPLOYABLE.get(arm),
            "why": _ARM_WHY.get(arm, ""),
            "w1_foot_disp_median_m": disp,
            "w1_change_share": share,
            "w1_improved": (None if share is None else bool(share < 0.0)),
            "w1_lift_free_share": lift_free,
            "lift_gone": lift_gone,
            "meets_15mm": meets,
            "w1_both_contact_full_envs": row.get("w1_both_contact_full_envs"),
            "w1_width_change_m": width,
            "width_change_share": width_share,
            "outward_reduced": (None if width_share is None
                                else bool(width_share < 0.0)),
            "fall_rate": row.get("fall_rate"),
            "kick_lin_median_m_s": row.get("kick_lin_median_m_s"),
            "w3_foot_disp_median_m": row.get("w3_foot_disp_median_m"),
            "verdict": _arm_verdict(arm, passed, meets, lift_gone, share),
        }
    restore = out["arms"].get("restore")
    stop = False
    reason = ("[확실] 진단용 상한(`restore`)을 아직 돌리지 않았다 - 멈출 조건을 "
              "판정할 수 없다")
    rule: dict[str, Any] = {"evaluated": False}
    if restore is not None:
        share = restore["w1_change_share"]
        reduced = (None if share is None
                   else bool(share <= -RESTORE_IMPROVEMENT_SHARE))
        lift_gone = restore["lift_gone"]
        helped = bool(reduced) or bool(lift_gone)
        stop = not helped
        rule = {
            "evaluated": True,
            "w1_change_share": share,
            "required_reduction_share": RESTORE_IMPROVEMENT_SHARE,
            "c1_w1_reduced_10pct": reduced,
            "c2_lift_gone": lift_gone,
            "pose1_eligible": helped,
            "rule": ("[확실] 등록(D426 §3): 둘 다 실패하면 멈추고 `pose1`을 돌리지 "
                     "않는다 · 하나라도 성공하면 `pose1` 실행 자격이 있다"),
        }
        met = [name for name, ok in (("W1 10 % 이상 감소", reduced),
                                     ("들림 제거", lift_gone)) if ok]
        reason = (
            f"[확실] `restore`가 W1을 {share} 만큼 바꾸고 들림 없는 환경 비율이 "
            f"{restore['w1_lift_free_share']}다 - 두 조건 모두 실패했으므로 자세 "
            f"불일치 가설을 기각한다. 등록한 멈출 조건대로 **여기서 멈춘다**"
            if stop else
            f"[확실] `restore`가 W1을 {share} 만큼 바꿨고 들림 없는 환경 비율이 "
            f"{restore['w1_lift_free_share']}다 - 성공한 조건: {' · '.join(met)}. "
            f"멈출 조건이 걸리지 않았으므로 `pose1` **실행 자격이 있다**(실행 "
            f"여부는 별도 승인)")
    out["stop_after_restore"] = stop
    out["stop_reason"] = reason
    out["stop_rule"] = rule
    out["dodge"] = {
        "passed": None,
        "verdict": ("[모름] - 이번 E-3에서 **회피를 재지 않았다**. 초기 정지가 "
                    "좋아져도 회피 능력까지 개선됐다고 적지 않는다 (지시서 5절)"),
    }
    out["threshold_w1_m"] = THRESHOLD_W1_M
    out["note"] = ("[확실] W1(0~3 s)의 문턱은 D423이 등록한 0.015 m을 **그대로** "
                   "쓴다. 창이 3 s이므로 같은 문턱이 5 mm/s를 허용한다는 사실을 "
                   "함께 적는다 (되풀이하지 말 것 ⑭)")
    return out


#: `[확실]` W1에 거는 문턱은 D423의 등록값과 **같은 숫자**다.
THRESHOLD_W1_M = e1.THRESHOLDS["slip_median_m"]


def _arm_verdict(arm: str, passed: bool, meets, lift_gone, share) -> str:
    if passed and _ARM_DEPLOYABLE.get(arm):
        return ("**초기부터 선다** - 15 mm 문턱과 들림 없음을 함께 통과했고 "
                "**배치 가능한** 자세다")
    if passed:
        return ("초기부터 서지만 **배치할 수 없다** - 환경별 복원은 진단용 "
                "상한이다 (지시서 5절)")
    bits = []
    if meets is False:
        bits.append("15 mm **미달**")
    if lift_gone is False:
        bits.append("발 들림 **남음**")
    direction = ("좋아졌다" if share is not None and share < 0 else
                 "나빠졌다" if share is not None and share > 0 else "같다")
    return f"{' · '.join(bits) or '판정 불가'} (기준선 대비 {direction})"


_DODGE_CLAIMS = ("회피",)
_DEPLOY_CLAIMS = ("배치 가능", "배치할 수 있", "실물에 쓸 수 있")


def claim_problems(comparison: Mapping[str, Any], claim: str) -> list[str]:
    """보고 문구가 증거를 넘는지 검사한다 (지시서 5절의 금지 문구)."""
    problems: list[str] = []
    text = str(claim)
    if any(key in text for key in _DODGE_CLAIMS):
        problems.append("회피를 재지 않았는데 회피를 말하고 있다 - "
                        + comparison["dodge"]["verdict"])
    if any(key in text for key in _DEPLOY_CLAIMS):
        deployable_pass = any(
            row.get("deployable") and row.get("meets_15mm") and row.get("lift_gone")
            for arm, row in comparison["arms"].items() if arm != "base")
        if not deployable_pass:
            problems.append(
                "배치 가능한 팔이 문턱을 통과하지 않았는데 '배치 가능'이라고 "
                "적고 있다 - 환경별 복원은 진단용이다")
    return problems


# --------------------------------------------------------------------------- #
# 결과 분석 보강 (D426 결과 - 2026-11-23)
# --------------------------------------------------------------------------- #

#: `[확실]` 복원 팔에서 **복원되지 않는** 상태. 코드에서 읽은 사실이다.
NOT_RESTORED: tuple[dict, ...] = (
    {"what": "정책 관측의 '마지막 행동'(37칸)",
     "source": ("`mdp.last_action`은 `action_manager.action`(`_action`)을 읽는데 "
                "복원은 `_prev_action`만 쓴다. 리셋이 `_action`을 0으로 채우므로 "
                "첫 관측의 37칸은 **두 팔 모두 0**이다 (isaaclab/envs/mdp/"
                "observations.py:891 · managers/action_manager.py:373·394)"),
     "effect": ("[확실] `base`와 **같은** 조건이므로 두 팔의 차이를 만들지 않는다. "
                "[확실] 그러나 '60 s 상태를 완전히 되살렸다'고는 적지 않는다. 첫 "
                "`process_action`이 `_prev_action`을 `_action`(0)으로 덮으므로 복원한 "
                "`_prev_action`은 `action_rate` 보상 한 번에만 닿는다")},
    {"what": "제어기 목표각(`joint_pos_target`)",
     "source": "복원이 쓰지 않는다 - 리셋 값이 남는다",
     "effect": ("[확실] 첫 스텝의 `process_action`·`apply_action`이 물리 스텝 "
                "**전에** 다시 계산하므로 시뮬레이션에 닿지 않는다")},
    {"what": "접촉 센서 버퍼(힘·공중 시간)",
     "source": "쓰기 직후에는 물리 스텝이 없어 법선력 0 · 접촉 없음으로 읽힌다",
     "effect": ("[확실] 정책 관측에 접촉이 없으므로 정책에는 닿지 않는다. 계측에서는 "
                "W1 첫 표본의 `was_touching`이 거짓이 되어 **첫 걸음의 들림 하나를 "
                "놓칠 수 있다** - 들림을 적게 세는 쪽의 치우침이다")},
    {"what": "손 관절의 한계 밖 미소량",
     "source": "복원은 측정값을 **자르지 않고** 쓴다(복원 관문은 5e-3 rad까지 허용)",
     "effect": "[확실] 손 관절만이고 최대 1.594e-03 rad - 서기를 구동하지 않는다"},
)


def lift_profile(per_foot: Mapping[str, Any], step_ms: float) -> dict:
    """한 창의 개별 발 들림 - 횟수만이 아니라 **길이**를 적는다.

    `lift_longest_ms`는 창 시작부터 공중이던 구간(`was_touching` 거짓)도 센다 -
    `lift_count`는 '닿아 있다가 뜬' 사건만 센다. 둘은 다른 양이다.
    """
    counts = [sum(int(v) for v in row) for row in per_foot["lift_count"]]
    longest = [max(float(v) for v in row) for row in per_foot["lift_longest_ms"]]
    lifted = [i for i, c in enumerate(counts) if c > 0]
    longest_lifted = [longest[i] for i in lifted]
    return {
        "n_envs": len(counts),
        "lifted_envs": len(lifted),
        "lift_events": sum(counts),
        "lift_events_per_lifted_env_median": (
            None if not lifted else st.median(counts[i] for i in lifted)),
        "longest_ms_among_lifted": (None if not lifted
                                    else e1._stats(longest_lifted)),
        "envs_longest_ge_20ms": sum(1 for v in longest if v >= 20.0),
        "envs_longest_ge_100ms": sum(1 for v in longest if v >= 100.0),
        "physics_step_ms": float(step_ms),
        "note": ("[확실] 들림은 접촉 ‖force‖ > 1 N이 끊긴 사건이다. 한 물리 스텝은 "
                 f"{float(step_ms)} ms이므로 2.5 ms 들림은 **두 스텝**짜리다"),
    }


def _diff_rows(a: Sequence, b: Sequence) -> list[float]:
    """환경별 최대 절대 차. 행은 숫자 목록이거나 목록의 목록이다."""
    def flat(x):
        if isinstance(x, (list, tuple)):
            for v in x:
                yield from flat(v)
        else:
            yield float(x)
    out = []
    for ra, rb in zip(a, b):
        fa, fb = list(flat(ra)), list(flat(rb))
        if len(fa) != len(fb):
            out.append(math.inf)
            continue
        out.append(max((abs(x - y) for x, y in zip(fa, fb)), default=0.0))
    return out


def restore_fidelity(target: Mapping[str, Any], post: Mapping[str, Any], *,
                     w1_foot_xy_start: Sequence | None = None,
                     tol: float = 1e-6, xy_tol: float = 1e-3) -> dict:
    """환경별 복원이 **실제로** 그 상태를 만들었는가 (지시서 4).

    두 겹으로 본다 `[확실]`:
    ① **버퍼 대조** - 복원 직후 `capture_state`가 읽은 값 대 60 s 스냅샷.
       쓰기 API가 데이터 버퍼도 갱신하므로 이것만으로는 시뮬레이터가 받았다는
       증거가 **아니다**.
    ② **시뮬레이터 대조** - 물리가 돈 뒤 W1 첫 표본의 발 xy 대 60 s 발 xy.
       복원이 먹지 않았으면 자산 기본 자세에서 시작해 수 cm 어긋난다.
    """
    if list(target.get("joint_names") or []) != list(post.get("joint_names") or []):
        raise ValueError("관절 순서가 다르다 - 대조할 수 없다")
    n = len(target["joint_pos"])
    if len(post["joint_pos"]) != n:
        raise ValueError(f"환경 수가 다르다 {len(post['joint_pos'])} 대 {n}")

    fields: dict[str, list[float]] = {}
    for key in ("joint_pos", "joint_vel", "prev_action"):
        if target.get(key) is not None and post.get(key) is not None:
            fields[key] = _diff_rows(target[key], post[key])
    for key in ("pos", "quat", "lin_vel", "ang_vel"):
        fields[f"root_{key}"] = _diff_rows([r[key] for r in target["root"]],
                                           [r[key] for r in post["root"]])
    fields["foot_pos_w"] = _diff_rows([r["pos_w"] for r in target["feet"]],
                                      [r["pos_w"] for r in post["feet"]])
    fields["foot_height_m"] = _diff_rows([r["height_m"] for r in target["feet"]],
                                         [r["height_m"] for r in post["feet"]])
    buffer = {key: {"max": max(vals), "n_envs_over_tol":
                    sum(1 for v in vals if v > tol)}
              for key, vals in fields.items()}
    buffer_ok = all(row["n_envs_over_tol"] == 0 for row in buffer.values())

    t_touch = [list(r["touching"]) for r in target["feet"]]
    p_touch = [list(r["touching"]) for r in post["feet"]]
    contact = {
        "target_both_feet_envs": sum(1 for r in t_touch if all(r)),
        "target_no_foot_envs": sum(1 for r in t_touch if not any(r)),
        "post_any_touching_envs": sum(1 for r in p_touch if any(r)),
        "post_normal_force_max_n": max(max(float(v) for v in r["normal_force_n"])
                                       for r in post["feet"]),
    }
    contact["sensor_stale"] = bool(contact["post_any_touching_envs"] == 0
                                   and contact["post_normal_force_max_n"] == 0.0)
    contact["note"] = (
        "[확실] 쓰기 직후에는 물리 스텝이 없어 접촉 센서가 **갱신되지 않았다** "
        "(법선력 0). 발 높이가 60 s 값과 같으므로 **기하학적 접촉은 복원**되었고, "
        "센서는 첫 물리 스텝에서 다시 채워진다"
        if contact["sensor_stale"] else
        "[확실] 복원 직후 접촉 센서가 값을 갖는다")

    sim: dict[str, Any] = {"evaluated": False}
    if w1_foot_xy_start is not None:
        target_xy = [[list(p[:2]) for p in r["pos_w"]] for r in target["feet"]]
        d = _diff_rows(target_xy, w1_foot_xy_start)
        worst = sorted(range(n), key=lambda i: -d[i])[:5]
        sim = {"evaluated": True, "foot_xy_diff_m": e1._stats(d),
               "xy_tol_m": xy_tol,
               "envs_over_tol": [i for i in range(n) if d[i] > xy_tol],
               "worst_envs": [{"env": i, "diff_m": round(d[i], 9)} for i in worst]}
        sim["n_envs_over_tol"] = len(sim["envs_over_tol"])

    sim_ok = (not sim["evaluated"]) or sim["n_envs_over_tol"] <= contact[
        "target_no_foot_envs"]
    return {
        "n_envs": n,
        "buffer": buffer, "buffer_tol": tol, "buffer_consistent": buffer_ok,
        "contact": contact,
        "simulator": sim,
        "not_restored": [dict(row) for row in NOT_RESTORED],
        "consistent": bool(buffer_ok and sim_ok),
        "verdict": (
            "[확실] 관절각·관절속도·몸통 위치·자세·속도·발 위치가 **모든 환경에서** "
            "60 s 스냅샷과 같고, 물리가 돈 뒤의 발 xy도 "
            + ("어긋난 환경이 60 s에 이미 공중이던 환경 수 이내다"
               if sim["evaluated"] else "확인하지 않았다")
            + ". 정책 관측의 '마지막 행동'은 복원되지 않았다(두 팔 같음)"
            if buffer_ok and sim_ok else
            "[확실] 복원이 일관되지 않다 - 어긋난 칸을 먼저 본다"),
    }


def hypothesis_verdict(comparison: Mapping[str, Any],
                       fidelity: Mapping[str, Any] | None) -> dict:
    """초기 자세 가설의 판정을 **주장 단위로** 가른다 (지시서 7).

    `restore`는 ① 자세 ② 리셋 속도 킥 ③ 약 19 mm 낙하 셋을 **한꺼번에** 없앤다.
    그래서 이 팔만으로는 '자세 몫'을 따로 말할 수 없다 - 그것이 `pose1`의 일이다.
    """
    rule = comparison.get("stop_rule") or {}
    arms = comparison.get("arms") or {}
    restore, pose1 = arms.get("restore"), arms.get("pose1")
    faithful = bool(fidelity and fidelity.get("consistent"))
    claims = []
    if not rule.get("evaluated"):
        claims.append({"claim": "멈춤 규칙", "verdict": "판정 불가",
                       "why": "[확실] `restore`가 없다"})
    else:
        claims.append({
            "claim": "등록된 멈춤 규칙으로 자세 가설이 기각되는가",
            "verdict": "기각" if not rule["pose1_eligible"] else "기각되지 않음",
            "evidence": {"w1_change_share": rule["w1_change_share"],
                         "c1_w1_reduced_10pct": rule["c1_w1_reduced_10pct"],
                         "c2_lift_gone": rule["c2_lift_gone"]},
        })
        claims.append({
            "claim": ("초기 상태 묶음(자세 + 킥 없음 + 낙하 없음)이 W1 과도의 "
                      "주된 원인이다"),
            "verdict": ("판정 불가" if not faithful else
                        "지지" if rule["c1_w1_reduced_10pct"] else "기각"),
            "evidence": {"w1_base_m": arms["base"]["w1_foot_disp_median_m"],
                         "w1_restore_m": restore["w1_foot_disp_median_m"],
                         "w1_change_share": rule["w1_change_share"],
                         "restore_consistent": faithful},
            "why": ("[확실] 같은 정책·같은 시드에서 초기 상태만 바꿨다"
                    if faithful else "[확실] 복원이 일관되지 않아 조건을 모른다"),
        })
        claims.append({
            "claim": "초기 상태를 맞추면 초기 발 들림이 없어진다",
            "verdict": "지지" if rule["c2_lift_gone"] else "기각",
            "evidence": {"w1_lift_free_share_base":
                         arms["base"]["w1_lift_free_share"],
                         "w1_lift_free_share_restore":
                         restore["w1_lift_free_share"]},
            "why": ("[확실] 등록 문턱은 들림 없는 환경 비율 1.0이다 - 들림의 "
                    "길이가 짧아진 것은 문턱을 바꾸지 않는다"),
        })
    claims.append({
        "claim": ("**자세 불일치 단독**이 W1 과도의 원인이다 (배치 가능한 단일 "
                  "자세로 고칠 수 있다)"),
        "verdict": ("판정 불가" if pose1 is None else
                    "지지" if pose1.get("w1_change_share") is not None
                    and pose1["w1_change_share"] <= -RESTORE_IMPROVEMENT_SHARE
                    else "기각"),
        "why": ("[확실] `pose1`을 돌리지 않았다. `restore`는 자세·킥·낙하를 함께 "
                "없애므로 자세 몫을 가르지 못한다. 이 결과로 '배치 가능한 초기 "
                "자세를 확보했다'고 적지 않는다" if pose1 is None else
                "[확실] `pose1` − `base` = 자세 몫(킥은 두 팔에 같다)"),
    })
    return {"claims": claims,
            "pose1_eligible": rule.get("pose1_eligible"),
            "pose1_run": pose1 is not None}


# --------------------------------------------------------------------------- #
# D427 - pose1을 **자세만** 바꾸는 조건으로 다시 배선한다 (2026-11-23)
# --------------------------------------------------------------------------- #
#
# D426의 `single` 경로(`init_state`로 넣기)는 실행 전 검사에서 **두 흠**이 나왔다 `[확실]`:
#
# ① `init_state.joint_pos`는 `default_joint_pos`를 정한다. 행동 항의 오프셋
#    (`JointPositionAction._offset = default_joint_pos`, joint_actions.py:194)과 관측
#    `joint_pos_rel = joint_pos − default_joint_pos`가 함께 바뀐다 - 초기 자세가 아니라
#    **정책의 제어 법칙**을 바꾸는 조건이 된다.
# ② `reset_root_state_uniform`은 `quat_mul(기본 자세, 무작위 yaw)`로 yaw를 **몸체 z축**
#    둘레로 돌린다(events.py:1314). 기본 자세가 2.77° 기울어 있으면 두 발 높이가 yaw에 따라
#    바뀌어, base와 같은 yaw 추첨에서 **428/512 환경의 한 발이 지면을 1 mm 넘게 파고든다**
#    (최대 8.5 mm). base는 기본 자세가 단위 사원수라 두 합성이 같다.
#
# 그래서 D427의 pose1은 `single_reset`: 설정은 건드리지 않고, 리셋(킥·xy·yaw 추첨은 base와
# 같다)이 끝난 **뒤에** 관절각·몸통 높이·기울기를 쓴다. yaw는 **세계 z축** 둘레로 합성한다.

#: `[확실]` 몸통 높이 · 발 높이 대조의 허용 오차 (D427 등록)
FOOT_HEIGHT_TOL_M = 1e-3
STATE_TOL = 1e-4
KICK_TOL = 1e-6


def quat_mul_xyzw(a: Sequence[float], b: Sequence[float]) -> list[float]:
    """해밀턴 곱 a ⊗ b. 두 사원수 모두 (x, y, z, w)."""
    ax, ay, az, aw = (float(v) for v in a)
    bx, by, bz, bw = (float(v) for v in b)
    return [aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz]


def _normalised(q: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(v) ** 2 for v in q))
    if norm == 0.0:
        raise ValueError("사원수의 크기가 0이다")
    return [float(v) / norm for v in q]


def yaw_of_pure_yaw_xyzw(q: Sequence[float], tol: float = 1e-5) -> float:
    """리셋 직후 사원수(기본 자세가 단위이므로 **yaw만** 있다)에서 yaw를 읽는다."""
    x, y, z, w = (float(v) for v in q)
    if abs(x) > tol or abs(y) > tol:
        raise ValueError(f"yaw만 있는 사원수가 아니다 (x {x:.3e} · y {y:.3e}) - "
                         "기본 자세가 단위 사원수인지 확인한다")
    return 2.0 * math.atan2(z, w)


def yaw_quat_xyzw(yaw: float) -> list[float]:
    return [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]


def _rotate(q: Sequence[float], v: Sequence[float]) -> list[float]:
    qv = [float(v[0]), float(v[1]), float(v[2]), 0.0]
    conj = [-float(q[0]), -float(q[1]), -float(q[2]), float(q[3])]
    out = quat_mul_xyzw(quat_mul_xyzw(q, qv), conj)
    return out[:3]


def foot_heights_under_yaw(snap: Mapping[str, Any], env: int, pose: Mapping[str, Any],
                           yaw: float, composition: str) -> list[float]:
    """대표 자세를 yaw만큼 돌렸을 때 두 발 원점 높이 (평지, 관절각은 그 환경 그대로).

    `composition="body"`는 IsaacLab 리셋의 합성(`기울기 ⊗ yaw`, 몸체 z축 둘레),
    `"world"`는 D427의 합성(`yaw ⊗ 기울기`, 세계 z축 둘레)이다.
    """
    root = snap["root"][env]
    q_env = _normalised(root["quat"])
    conj = [-q_env[0], -q_env[1], -q_env[2], q_env[3]]
    tilt = _normalised(pose["root_quat_yaw_dropped"])
    if composition == "body":
        q_new = quat_mul_xyzw(tilt, yaw_quat_xyzw(yaw))
    elif composition == "world":
        q_new = quat_mul_xyzw(yaw_quat_xyzw(yaw), tilt)
    else:
        raise ValueError(f"composition은 body·world다: {composition!r}")
    out = []
    for foot in snap["feet"][env]["pos_w"]:
        d_world = [float(foot[i]) - float(root["pos"][i]) for i in range(3)]
        d_body = _rotate(conj, d_world)
        out.append(float(pose["root_z_m"]) + _rotate(q_new, d_body)[2])
    return out


def penetration_census(snap: Mapping[str, Any], pose: Mapping[str, Any],
                       yaws: Sequence[float], composition: str) -> dict:
    """주어진 yaw 추첨마다 두 발 높이를 예측해 **관통·공중**을 센다 (실행 전 CPU 관문)."""
    env = int(pose["env"])
    ref = [float(v) for v in snap["feet"][env]["height_m"]]
    lows, highs = [], []
    for yaw in yaws:
        h = foot_heights_under_yaw(snap, env, pose, float(yaw), composition)
        lows.append(min(hi - r for hi, r in zip(h, ref)))
        highs.append(max(hi - r for hi, r in zip(h, ref)))
    return {
        "composition": composition,
        "n_envs": len(lows),
        "reference_foot_height_m": ref,
        "max_penetration_m": round(-min(lows), 9) if lows else None,
        "max_rise_m": round(max(highs), 9) if highs else None,
        "envs_penetrating_over_tol": sum(1 for v in lows if v < -FOOT_HEIGHT_TOL_M),
        "envs_rising_over_tol": sum(1 for v in highs if v > FOOT_HEIGHT_TOL_M),
        "tol_m": FOOT_HEIGHT_TOL_M,
    }


def single_reset_rows(pose: Mapping[str, Any], joint_names: Sequence[str],
                      reset_root: Sequence[Mapping[str, Any]],
                      default_root_z: float) -> dict:
    """리셋 **뒤에** 쓸 환경별 상태. 킥·xy·yaw는 리셋이 준 값을 **그대로** 둔다.

    - 관절각 = 대표 자세 37개, 관절속도 = 0 (base의 리셋도 0이다)
    - 몸통 높이 = 리셋 높이 − 기본 높이 + 자세 높이 (평지에서 0.74 → 0.719957)
    - 몸통 사원수 = yaw(리셋 추첨) ⊗ 기울기(자세) - **세계 z축** 둘레
    - 몸통 선·각속도 = 리셋 킥 그대로
    """
    joints = pose["joint_pos"]
    missing = [name for name in joint_names if name not in joints]
    if missing:
        raise ValueError(f"자세에 관절이 빠졌다: {missing[:5]} (총 {len(missing)})")
    row = [float(joints[name]) for name in joint_names]
    tilt = _normalised(pose["root_quat_yaw_dropped"])
    out = {"joint_pos": [], "joint_vel": [], "root_pose": [], "root_vel": [],
           "yaw": []}
    for r in reset_root:
        yaw = yaw_of_pure_yaw_xyzw(r["quat"])
        q = _normalised(quat_mul_xyzw(yaw_quat_xyzw(yaw), tilt))
        pos = [float(r["pos"][0]), float(r["pos"][1]),
               float(r["pos"][2]) - float(default_root_z) + float(pose["root_z_m"])]
        out["joint_pos"].append(list(row))
        out["joint_vel"].append([0.0] * len(row))
        out["root_pose"].append(pos + q)
        out["root_vel"].append([float(v) for v in r["lin_vel"]]
                               + [float(v) for v in r["ang_vel"]])
        out["yaw"].append(yaw)
    return out


def single_reset_problems(pre: Mapping[str, Any], post: Mapping[str, Any],
                          pose: Mapping[str, Any], snap_ref_heights: Sequence[float],
                          default_root_z: float) -> list[str]:
    """쓴 뒤 **스텝을 돌리기 전에** 거는 관문 (D427 §1의 1~5·7)."""
    problems: list[str] = []
    names = list(post["joint_names"])
    want = [float(pose["joint_pos"][n]) for n in names]
    tilt_deg = float(pose["tilt_deg"])
    n = len(post["joint_pos"])
    bad = {"joint_pos": [], "joint_vel": [], "kick": [], "xy": [], "yaw": [],
           "z": [], "tilt": [], "foot": [], "action": []}
    for e in range(n):
        if max(abs(a - b) for a, b in zip(post["joint_pos"][e], want)) > STATE_TOL:
            bad["joint_pos"].append(e)
        if max(abs(float(v)) for v in post["joint_vel"][e]) > STATE_TOL:
            bad["joint_vel"].append(e)
        r0, r1 = pre["root"][e], post["root"][e]
        kick = max(abs(float(a) - float(b)) for a, b in
                   zip(list(r0["lin_vel"]) + list(r0["ang_vel"]),
                       list(r1["lin_vel"]) + list(r1["ang_vel"])))
        if kick > KICK_TOL:
            bad["kick"].append(e)
        if max(abs(float(r0["pos"][i]) - float(r1["pos"][i])) for i in (0, 1)) > KICK_TOL:
            bad["xy"].append(e)
        want_z = float(r0["pos"][2]) - float(default_root_z) + float(pose["root_z_m"])
        if abs(float(r1["pos"][2]) - want_z) > STATE_TOL:
            bad["z"].append(e)
        yaw0 = yaw_of_pure_yaw_xyzw(r0["quat"])
        q1 = _normalised(r1["quat"])
        # 세계 yaw를 되돌리면 기울기만 남아야 한다
        rest = quat_mul_xyzw(yaw_quat_xyzw(-yaw0), q1)
        tilt_q = _normalised(pose["root_quat_yaw_dropped"])
        dot = abs(sum(a * b for a, b in zip(rest, tilt_q)))
        if dot < 1.0 - 1e-8:
            bad["yaw"].append(e)
        if abs(float(r1["tilt_deg"]) - tilt_deg) > 1e-3:
            bad["tilt"].append(e)
        heights = post["feet"][e]["height_m"]
        if max(abs(float(h) - float(r)) for h, r in
               zip(heights, snap_ref_heights)) > FOOT_HEIGHT_TOL_M:
            bad["foot"].append(e)
        action = post.get("action")
        if action is None or max(abs(float(v)) for v in action[e]) != 0.0:
            bad["action"].append(e)
    labels = {
        "joint_pos": "관절각이 대표 자세와 다르다", "joint_vel": "관절속도가 0이 아니다",
        "kick": "리셋 킥(몸통 선·각속도)이 바뀌었다", "xy": "몸통 xy가 리셋 값과 다르다",
        "yaw": "yaw가 세계 z축 둘레 합성이 아니다", "z": "몸통 높이가 등록값이 아니다",
        "tilt": "기울기가 대표 자세와 다르다",
        "foot": f"발 높이가 대표 자세의 발 높이에서 {FOOT_HEIGHT_TOL_M} m 넘게 벗어났다 "
                "(관통 또는 낙하)",
        "action": "정책 관측의 마지막 행동(`action_manager.action`)이 0이 아니거나 "
                  "기록되지 않았다 (base와 같지 않다)",
    }
    for key, envs in bad.items():
        if envs:
            problems.append(f"{labels[key]}: {len(envs)}/{n} 환경 (예 {envs[:5]})")
    return problems


#: `[확실]` pose1과 base가 **같아야 하는** 설정 칸 - 다른 칸은 이름을 적어 허용한다
SETUP_MAY_DIFFER = ("label", "init_pose", "default_joint_pos_env0",
                    "action_offset_env0", "single_reset",
                    # D428 - 킥 OFF 실행이 더 적는 칸
                    "reset_kick", "reset_base_velocity_range", "randomisation_values")


def setup_differences(base_setup: Mapping[str, Any],
                      arm_setup: Mapping[str, Any]) -> list[str]:
    """두 실행의 설정 차이 - 허용 목록 밖의 차이는 조건 위반이다."""
    out = []
    for key in sorted(set(base_setup) | set(arm_setup)):
        if key in SETUP_MAY_DIFFER:
            continue
        if base_setup.get(key) != arm_setup.get(key):
            out.append(f"{key}: base {str(base_setup.get(key))[:80]} · "
                       f"pose1 {str(arm_setup.get(key))[:80]}")
    return out


def same_draw_problems(base_post: Mapping[str, Any], pre: Mapping[str, Any]) -> list[str]:
    """pose1의 리셋 추첨(킥·xy·yaw)이 base와 **같은가** - 같은 시드의 확인."""
    problems = []
    n = len(base_post["root"])
    if len(pre["root"]) != n:
        return [f"환경 수가 다르다 {len(pre['root'])} 대 {n}"]
    worst = 0.0
    for a, b in zip(base_post["root"], pre["root"]):
        va = list(a["pos"]) + list(a["quat"]) + list(a["lin_vel"]) + list(a["ang_vel"])
        vb = list(b["pos"]) + list(b["quat"]) + list(b["lin_vel"]) + list(b["ang_vel"])
        worst = max(worst, max(abs(float(x) - float(y)) for x, y in zip(va, vb)))
    if worst > KICK_TOL:
        problems.append(f"리셋 추첨이 base와 다르다 (최대 차 {worst:.3e})")
    return problems


#: `[확실]` D427 사전등록 - **자료를 보기 전에** 썼다 (2026-11-23)
PREREG_D427: dict[str, Any] = {
    "registered": "D427 (E-3 pose1 단독 진단 - D426 `single` 경로의 두 흠을 고친 배선)",
    "approved": ("사용자 승인 2026-11-23 - pose1 GPU 진단 평가 **1회**(≈0.042 GPU h) · "
                 "PPO 학습 0건 · GF 폐루프 금지 · 체크포인트·D403 논문 불변 · "
                 "최종 시드 20271119 금지"),
    "base_commit": "54eadf7",
    "policy": "r0clip (D421 · 가중치·자산·정책 불변)",
    "checkpoint_sha256": CHECKPOINT_SHA256,
    "hand_clip": "on",
    "seed": 20261119,
    "final_seed_forbidden": 20271119,
    "num_envs": 512,
    "command": [0.0, 0.0, 0.0],
    "windows": [{"id": "W1", "t0_s": 0.0, "t1_s": 3.0},
                {"id": "W2", "t0_s": 3.0, "t1_s": 33.0},
                {"id": "W3", "t0_s": 30.0, "t1_s": 60.0}],
    "episode_rule": "에피소드 ≥ 관찰 60 s + 5 s (실행 전 `condition_problems`가 막는다)",
    "mode": "single_reset",
    "pose_source": "reports/f4/f4_init_pose_single.json (env 384 medoid, D426 §8)",
    "defects_found_before_run": [
        ("① `init_state.joint_pos`는 `default_joint_pos`를 정해 행동 오프셋"
         "(joint_actions.py:194)과 관측 `joint_pos_rel`의 기준까지 바꾼다 - 초기 자세가 "
         "아니라 제어 법칙을 바꾸는 조건이 된다"),
        ("② 리셋의 yaw가 `quat_mul(기본 자세, yaw)`로 **몸체 z축** 둘레를 돈다"
         "(events.py:1314) - 2.77° 기운 자세에서 base와 같은 yaw 추첨이면 428/512 "
         "환경의 한 발이 1 mm 넘게 지면을 파고든다(최대 8.5 mm)"),
    ],
    "what_changes_vs_base": {
        "joint_pos": "자산 기본 자세 → env 384의 60 s 관절각 37개 (손은 한계 안으로 1e-6 rad 자름)",
        "root_z_m": "0.74 → 0.719957 (−20.0 mm)",
        "root_tilt_deg": "0.000 → 2.7697 (roll +0.01063 · pitch −0.04716 rad), yaw는 리셋 추첨",
        "foot_start_height_m": "0.0535 (19 mm 낙하) → 0.0344 (닿은 채 시작)",
    },
    "what_stays_as_base": [
        "리셋 추첨 - 몸통 xy ±0.5 m · yaw ±π · 선속도 ±0.5 m/s · 각속도 ±0.5 rad/s (같은 시드 → 같은 값)",
        "관절속도 0", "`default_joint_pos`·행동 오프셋·관측 기준 (= 자산 기본값)",
        "정책 관측 `last_action` 0 (`_action`을 건드리지 않는다)",
        "질량 무작위화 · 손 14관절 자르기 · 체크포인트 · 명령 0 · 512환경 · 시드",
    ],
    "interpretation": (
        "[확실] 몸통 높이·발 높이는 관절각과 기울기가 정하므로 **자세만 바꿀 수 없다** - "
        "자세를 바꾸면 발이 땅에 닿게 하려고 몸통 높이가 20 mm 내려가고 19 mm 낙하가 "
        "사라진다. 그래서 `pose1 − base`는 '자세 단독 효과'가 아니라 **'초기 기구학적 "
        "상태 변경 효과'**(관절각 + 기울기 + 몸통 높이 + 낙하 없음, 킥은 그대로)로 읽는다"),
    "pre_step_gates": [
        "관절각 = 대표 자세 (|차| ≤ 1e-4 rad) · 관절속도 0",
        "몸통 선·각속도 = 리셋 킥 그대로 (≤ 1e-6) · 몸통 xy = 리셋 값",
        "yaw는 리셋 추첨 · 기울기는 대표 자세 (세계 z축 합성)",
        "몸통 높이 = 리셋 높이 − 0.74 + 0.719957",
        "두 발 높이 = 대표 자세의 60 s 발 높이 ± 1 mm (관통·낙하 없음)",
        "정책 관측 `last_action` = 0",
    ],
    "post_run_checks": [
        "설정이 base와 같다 (허용 차이: label · init_pose · 오프셋 기록 칸)",
        "리셋 추첨(쓰기 전 상태)이 base의 리셋 직후 상태와 같다 (≤ 1e-6)",
        "`default_joint_pos`·행동 오프셋 = base의 리셋 직후 관절각(자산 기본값)",
    ],
    "pass_criteria": {
        "w1_foot_disp_median_m_max": 0.015,
        "w1_foot_disp_p95_m_max": 0.030,
        "w1_lift_free_share_min": 1.0,
        "falls_max": 0,
        "w2_w3_stability": "D425 등록 B 판정(안정화 뒤 유지) 통과",
        "rule": "하나라도 미달이면 '초기 정지 완성'이라고 적지 않는다",
    },
    "comparisons": {
        "A_vs_base": "실제로 쓸 수 있는 단일 초기 설정의 개선 효과 (초기 기구학적 상태 변경 효과)",
        "B_vs_restore": "환경별 복원이 준 개선 가운데 대표 초기 설정 하나로 재현되는 몫",
    },
    "lift_cause_plan": [
        "초기화 충격: pose1의 킥은 base와 같다 - 환경별 킥 크기와 W1 들림·변위의 순위 상관",
        "접촉 상태: 시작 발 높이(관문이 ±1 mm로 묶는다)와 첫 접촉 시각",
        "정책 제어: restore(킥 없음)에도 짧은 들림이 남았다 - 들림 길이 분포를 세 팔로 견준다",
        "몸통 자세: 환경별 60 s 자세와 대표 자세의 거리(medoid 거리)와 들림의 관계는 restore에서만 볼 수 있다",
    ],
    "forbidden_claims": [
        "env 384는 같은 검증 시드·같은 환경 집합에서 골랐다 - **독립적인 일반화 검증이 아니다**",
        "회피 즉시성·회피 뒤 복귀는 재지 않는다 - `[모름]`",
        "모든 합격 기준을 넘지 못하면 '초기 정지 완성'이라 적지 않는다",
        "60 s 자세를 평형이라 부르지 않는다",
    ],
    "gpu_budget_h": 0.042,
    "runs": 1,
    "training": 0,
}


def d427_registration_problems(reg: Mapping[str, Any] = PREREG_D427) -> list[str]:
    """등록이 승인 범위를 넘지 않는가."""
    problems = []
    if reg.get("training") != 0:
        problems.append("학습이 0건이 아니다")
    if reg.get("runs") != 1:
        problems.append("pose1은 1회만 승인되었다")
    if int(reg.get("seed")) == int(reg.get("final_seed_forbidden")):
        problems.append("최종 평가 시드를 쓰고 있다")
    if reg.get("mode") != "single_reset":
        problems.append("D427 pose1은 `single_reset`이어야 한다 (init_state 경로는 흠이 있다)")
    if "평형" in str(reg.get("pose_source")):
        problems.append("자세를 평형이라 부르고 있다")
    if not any("일반화" in c for c in reg.get("forbidden_claims", [])):
        problems.append("독립 일반화 검증이 아님을 적지 않았다")
    return problems


def d427_verdict(arms: Mapping[str, Mapping[str, Any]], b_passed: bool | None) -> dict:
    """D427 합격 판정과 두 비교 (등록 §pass_criteria · §comparisons). 자료 전에 썼다.

    `arms`는 `f4_init_pose_report.arm_row`의 `row` 묶음이고 `b_passed`는 pose1의 D425
    등록 B 판정(안정화 뒤 유지)이다.
    """
    crit = PREREG_D427["pass_criteria"]
    p = arms["pose1"]
    checks = {
        "w1_median": (p["w1_foot_disp_median_m"] is not None
                      and p["w1_foot_disp_median_m"] <= crit["w1_foot_disp_median_m_max"]),
        "w1_p95": (p["w1_foot_disp_p95_m"] is not None
                   and p["w1_foot_disp_p95_m"] <= crit["w1_foot_disp_p95_m_max"]),
        "w1_lift_free": (p["w1_lift_free_share"] is not None
                         and p["w1_lift_free_share"] >= crit["w1_lift_free_share_min"]),
        "no_falls": p.get("falls") is not None and p["falls"] <= crit["falls_max"],
        "w2_w3_stable": bool(b_passed),
    }
    passed = all(checks.values())

    def share(key: str, a: str, b: str) -> float | None:
        va, vb = arms.get(a, {}).get(key), arms.get(b, {}).get(key)
        return None if va in (None, 0) or vb is None else round((vb - va) / va, 6)

    base, restore = arms.get("base", {}), arms.get("restore", {})
    key = "w1_foot_disp_median_m"
    reproduced = None
    if base.get(key) is not None and restore.get(key) is not None:
        gap = base[key] - restore[key]
        reproduced = (None if gap == 0 else
                      round((base[key] - p[key]) / gap, 6))
    lift_reproduced = None
    if base.get("w1_lift_free_share") is not None and restore.get(
            "w1_lift_free_share") is not None:
        gap = restore["w1_lift_free_share"] - base["w1_lift_free_share"]
        lift_reproduced = (None if gap == 0 else round(
            (p["w1_lift_free_share"] - base["w1_lift_free_share"]) / gap, 6))
    return {
        "checks": checks,
        "passed": passed,
        "verdict": ("모든 등록 기준을 넘었다 - 이 검증 조건(1시드·같은 환경 집합)에서 "
                    "대표 초기 설정으로 초기 정지 기준을 만족한다"
                    if passed else
                    "등록 기준 가운데 미달이 있다 - '초기 정지 완성'이라 적지 않는다"),
        "A_vs_base": {
            "what": PREREG_D427["comparisons"]["A_vs_base"],
            "w1_median_change_share": share(key, "base", "pose1"),
            "w1_p95_change_share": share("w1_foot_disp_p95_m", "base", "pose1"),
            "lift_free_share": [base.get("w1_lift_free_share"),
                                p["w1_lift_free_share"]],
        },
        "B_vs_restore": {
            "what": PREREG_D427["comparisons"]["B_vs_restore"],
            "w1_median_gap_reproduced_share": reproduced,
            "lift_free_gap_reproduced_share": lift_reproduced,
            "note": ("[확실] (base − pose1) / (base − restore). 1이면 환경별 복원의 개선을 "
                     "대표 설정 하나로 전부 재현, 0이면 하나도 못 한다. 1을 넘으면 pose1이 "
                     "restore보다 낫다. restore는 킥이 없으므로 둘의 차에는 킥 몫이 섞인다"),
        },
        "interpretation": PREREG_D427["interpretation"],
        "not_claimed": list(PREREG_D427["forbidden_claims"]),
    }


# --------------------------------------------------------------------------- #
# D428 - 리셋 킥 × 초기 기구학적 상태 2 × 2 (2026-11-23, 자료 전에 썼다)
# --------------------------------------------------------------------------- #

#: `[확실]` 정책 한 스텝(0.02 s). 이보다 짧은 들림은 정책이 명령한 걸음일 수 없다
POLICY_STEP_MS = 20.0
RUNAWAY_M = 1.0


def kick_off_problems(root_rows: Sequence[Mapping[str, Any]], tol: float = 1e-6) -> list[str]:
    """킥 OFF인데 리셋 직후 몸통 선·각속도가 0이 아닌 환경."""
    bad = [i for i, r in enumerate(root_rows)
           if max(abs(float(v)) for v in list(r["lin_vel"]) + list(r["ang_vel"])) > tol]
    return ([] if not bad else
            [f"몸통 속도가 0이 아닌 환경 {len(bad)}/{len(root_rows)} (예 {bad[:5]})"])


def lift_split(per_foot: Mapping[str, Any]) -> dict:
    """들림을 **깜빡임**(최장 < 정책 한 스텝)과 **실제 들림**(≥ 한 스텝)으로 나눠 적는다.

    판정 기준(들림 없는 환경 비율 1.0)은 이 구분과 **무관하게** 모든 들림을 센다 -
    깜빡임이라고 면제하지 않는다. `start_airborne_only`는 '뜬 사건'은 없지만 시작부터
    공중이던 구간(base의 19 mm 낙하)만 있는 환경이다.
    """
    counts = [sum(int(v) for v in row) for row in per_foot["lift_count"]]
    longest = [max(float(v) for v in row) for row in per_foot["lift_longest_ms"]]
    lifted = [c > 0 for c in counts]
    real = [l and m >= POLICY_STEP_MS for l, m in zip(lifted, longest)]
    flicker = [l and m < POLICY_STEP_MS for l, m in zip(lifted, longest)]
    start_only = [(not l) and m > 0 for l, m in zip(lifted, longest)]
    n = len(counts)
    return {
        "n_envs": n,
        "lifted_envs": sum(lifted),
        "lift_free_share": round(1 - sum(lifted) / n, 6) if n else None,
        "real_lift_envs": sum(real),
        "flicker_only_envs": sum(flicker),
        "start_airborne_only_envs": sum(start_only),
        "policy_step_ms": POLICY_STEP_MS,
        "per_env": {"lifted": lifted, "real": real},
        "note": ("[확실] 깜빡임도 판정에서는 **들림으로 센다**. 구분은 원인을 읽기 위한 "
                 "것이다"),
    }


def runaway_envs(per_foot: Mapping[str, Any], limit_m: float = RUNAWAY_M) -> list[int]:
    disp = [max(float(v) for v in row) for row in per_foot["origin_max_disp_m"]]
    return [i for i, d in enumerate(disp) if d > limit_m]


CELLS = (("base", "on"), ("base", "off"), ("pose1", "on"), ("pose1", "off"))


def factorial_2x2(cells: Mapping[tuple[str, str], Mapping[str, Any]],
                  keys: Sequence[str]) -> dict:
    """킥 효과 · 초기 기구학적 상태 효과 · 상호작용 (지표마다, 셀 값의 차).

    - 킥 효과(같은 자세) = OFF − ON
    - 초기 기구학적 상태 효과(같은 킥) = pose1 − base
    - 상호작용 = (pose1 − base | OFF) − (pose1 − base | ON)
    """
    out = {}
    for key in keys:
        v = {c: (None if cells[c].get(key) is None else float(cells[c][key]))
             for c in CELLS}
        def d(a, b):
            return None if v[a] is None or v[b] is None else round(v[a] - v[b], 9)
        kin_on, kin_off = d(("pose1", "on"), ("base", "on")), d(("pose1", "off"), ("base", "off"))
        out[key] = {
            "cells": {f"{p}_{k}": v[(p, k)] for p, k in CELLS},
            "kick_effect_base": d(("base", "off"), ("base", "on")),
            "kick_effect_pose1": d(("pose1", "off"), ("pose1", "on")),
            "kinematic_effect_kick_on": kin_on,
            "kinematic_effect_kick_off": kin_off,
            "interaction": (None if kin_on is None or kin_off is None
                            else round(kin_off - kin_on, 9)),
        }
    return out


def paired_transitions(a: Sequence[bool], b: Sequence[bool]) -> dict:
    """같은 환경 번호끼리 짝지은 들림 여부의 바뀜 (a → b). 같은 추첨이라 짝이 맞다."""
    if len(a) != len(b):
        raise ValueError("환경 수가 다르다")
    return {"stayed_lifted": sum(1 for x, y in zip(a, b) if x and y),
            "stopped_lifting": sum(1 for x, y in zip(a, b) if x and not y),
            "started_lifting": sum(1 for x, y in zip(a, b) if (not x) and y),
            "stayed_free": sum(1 for x, y in zip(a, b) if not x and not y)}


def d428_cell_pass(row: Mapping[str, Any], b_passed: bool | None) -> dict:
    """D427과 **같은** 엄격 기준 (사후 변경 없음)."""
    crit = PREREG_D427["pass_criteria"]
    checks = {
        "w1_median": row["w1_foot_disp_median_m"] <= crit["w1_foot_disp_median_m_max"],
        "w1_p95": row["w1_foot_disp_p95_m"] <= crit["w1_foot_disp_p95_m_max"],
        "w1_lift_free": row["w1_lift_free_share"] >= crit["w1_lift_free_share_min"],
        "no_falls": row["falls"] <= crit["falls_max"],
        "w2_w3_stable": bool(b_passed),
    }
    return {"checks": checks, "passed": all(checks.values())}


def d428_decision(passed: Mapping[str, bool]) -> dict:
    """등록된 후속 판단 규칙 (사용자 지시 §5)."""
    base_off, pose_off = passed.get("base_off"), passed.get("pose1_off")
    if base_off:
        what = ("base + 킥 OFF가 엄격 기준을 통과 → **우선 검토할 기준 초기화 방식**으로 "
                "제안한다")
    elif pose_off:
        what = ("pose1 + 킥 OFF만 통과 → 그 초기화의 **안정성과 환경 간 변동**을 추가로 "
                "검토한다")
    else:
        what = ("둘 다 실패 → 초기 자세만으로 해결되지 않는 문제다. **정지 제어 정책의 "
                "개선 필요성**을 검토한다")
    return {"base_off_passed": base_off, "pose1_off_passed": pose_off, "decision": what,
            "caveat": ("[확실] 킥 OFF에서 성공해도 킥 ON의 **충격 복원 능력**까지 해결했다고 "
                       "적지 않는다")}


PREREG_D428: dict[str, Any] = {
    "registered": "D428 (리셋 킥 × 초기 기구학적 상태 2 × 2 - 초기 STAND)",
    "approved": ("사용자 승인 2026-11-23 - 신규 GPU 평가 **2건**(base 킥 OFF · pose1 킥 OFF, "
                 "≈0.085 GPU h) · PPO 학습 0 · GF 폐루프 없음 · R0clip 유지 · D403·기존 결과 "
                 "불변 · 최종 시드 20271119 금지 · 추가 시드 없음"),
    "base_commit": "d770748",
    "cells": {
        "base_on": "기존 base (D426) - 재실행하지 않는다",
        "base_off": "신규 - 자산 기본 자세 + 킥 OFF",
        "pose1_on": "기존 pose1 (D427) - 재실행하지 않는다",
        "pose1_off": "신규 - single_reset(env 384) + 킥 OFF",
    },
    "kick_off_changes": {
        "changed": "reset_base.velocity_range 여섯 축 (±0.5) → (0, 0). 몸통 초기 선·각속도가 0",
        "unchanged": [
            "관절 초기 속도 0 (원래 0)", "초기 자세·몸통 높이 (킥과 무관)",
            "몸통 xy ±0.5 · yaw ±π 추첨 - torch.rand(n, 6)이 같은 수를 뽑는다 (math.py:1400)",
            "관절 리셋 추첨 (뒤따르는 난수가 같다)",
            "질량(×[0.8, 1.25])·마찰(0.8/0.6 고정) - `startup` 사건, 리셋 전에 끝난다",
            "밀기·외력 - 이 평가 경로에서 꺼져 있다 (setup에 적힌 그대로)",
            "접촉 초기화 - base는 19 mm 위에서 떨어지고, pose1은 닿은 채 시작 (킥과 무관)",
            "정책 관측·last_action 0 · 손 14관절 자르기 · 체크포인트 · 명령 0",
        ],
    },
    "checks": [
        "실행 전: 체크포인트 sha · 손 자르기 · 에피소드 ≥ 65 s · 시드 ≠ 20271119",
        "스텝 전: 리셋 직후 몸통 선·각속도가 전 환경에서 0 (`kick_off_problems`)",
        "pose1 OFF 스텝 전: D427과 같은 쓰기 관문 (발 높이 ±1 mm · last_action 0 …)",
        "실행 뒤: 설정이 짝 셀(같은 자세·킥 ON)과 같다 - 허용 칸 밖 차이 0",
        "실행 뒤: 몸통 xy·yaw 추첨이 킥 ON 셀과 같다 (≤ 1e-6)",
        "실행 뒤: 두 OFF 실행의 질량·마찰 값이 같다 (읽을 수 있으면)",
    ],
    "num_envs": 512, "seed": 20261119, "final_seed_forbidden": 20271119,
    "windows": ["W1 0~3 s (핵심)", "W2 3~33 s", "W3 30~60 s"],
    "pass_criteria": "D427과 같다 - W1 중앙값 ≤ 15 mm · p95 ≤ 30 mm · 들림 없는 환경 1.0 · "
                     "낙상 0 · D425 B 통과. **사후 변경 없음**",
    "lift_classes": ("깜빡임 = 최장 들림 < 20 ms(정책 한 스텝) · 실제 들림 = ≥ 20 ms. 따로 "
                     "적지만 **판정에서는 둘 다 들림이다**"),
    "measures": ["W1 발 최대 변위 중앙값·p95", "들림 없는 환경 비율 · 깜빡임/실제 들림 환경",
                 "낙상(60 s)", "몸통 속도·각속도", "1 m 넘게 움직인 환경(폭주)",
                 "양발 접촉 유지율", "W2·W3 변위·들림·B 판정"],
    "effects": ("킥 효과 = OFF − ON (같은 자세) · 초기 기구학적 상태 효과 = pose1 − base "
                "(같은 킥) · 상호작용 = 두 기구학 효과의 차. 환경 번호로 짝지은 들림 바뀜도 센다"),
    "naming": ("pose1은 관절각과 몸통 높이·기울기·낙하 제거가 함께 바뀐다 - '순수 관절 자세 "
               "효과'가 아니라 **'초기 기구학적 상태 효과'**"),
    "decision_rule": [
        "base + 킥 OFF 통과 → 우선 검토할 기준 초기화 방식으로 제안",
        "pose1 + 킥 OFF만 통과 → 그 초기화의 안정성·환경 간 변동 추가 검토",
        "둘 다 실패 → 초기 자세만으로는 안 된다 → 정지 제어 정책 개선 필요성 검토",
    ],
    "forbidden_claims": [
        "킥 OFF 성공을 킥 ON의 충격 복원 능력 해결로 적지 않는다",
        "env 384는 같은 검증 환경에서 골랐다 - 독립 일반화 검증이 아니다",
        "회피 즉시성·복귀는 `[모름]`", "1시드",
    ],
    "runs": 2, "training": 0, "gpu_budget_h": 0.085,
}


# --------------------------------------------------------------------------- #
# D429 - pose1 + 킥 OFF 독립 시드 STAND 검증 (2026-11-23, 자료 전에 썼다)
# --------------------------------------------------------------------------- #

#: `[확실]` 이 저장소가 지금까지 쓴 시드(평가·학습). D429 시드는 이 집합 밖이어야 한다
USED_SEEDS = (20230907, 20240312, 20250615, 20261018, 20261019, 20261020, 20261021,
              20261118, 20261119, 20271101, 20271231, 20281101, 20281105, 20281201,
              20291101, 20291105, 20311101)
D429_SEED = 20261123

PREREG_D429: dict[str, Any] = {
    "registered": "D429 (pose1 + 킥 OFF 독립 시드 STAND 단독 검증)",
    "approved": ("사용자 승인 2026-11-23 - 독립 시드 1회 · STAND 60 s · 512환경 · pose1 고정 · "
                 "킥 OFF · R0clip · 손 자르기 ON · PPO 0 · GF 폐루프 없음 · 시드 20271119 금지"),
    "base_commit": "30c3b88",
    "seed": D429_SEED,
    "seed_rule": ("[확실] 저장소 전체(scripts·docs·configs·results·tests·reports·runs·paper)에서 "
                  "한 번도 나오지 않는 수. 오늘 날짜다 - 결과를 보고 고른 것이 아니다"),
    "final_seed_forbidden": 20271119,
    "pose": ("reports/f4/f4_init_pose_single_reset.json 그대로 (env 384, D426 §8) - **다시 고치거나 "
             "최적화하지 않는다**"),
    "reset_kick": "off",
    "randomisation": ("기존과 같은 범위 - 몸통 질량 ×[0.8, 1.25] log-uniform(관성은 질량 비율로 "
                      "다시 계산, recompute_inertia=True) · 마찰 0.8/0.6 고정 · 몸통 xy ±0.5 m · "
                      "yaw ±π. 새 시드가 **독립적으로** 다시 뽑는다"),
    "independence_checks": [
        "시드가 USED_SEEDS 밖이고 20271119가 아니다",
        "환경별 몸통 질량 벡터가 검증 시드(20261119)와 다르다 (같은 값인 환경 비율을 적는다)",
        "몸통 xy·yaw 추첨이 검증 시드와 다르다",
    ],
    "pass_criteria": "D427과 같다 - W1 중앙값 ≤ 15 mm · p95 ≤ 30 mm · 들림 없는 환경 1.0 · "
                     "낙상 0 · D425 B 통과. **사후 변경 없음**",
    "measures": ["다섯 기준", "들림(깜빡임/실제) · 접촉점 미끄러짐 · 낙상 · 폭주(> 1 m)",
                 "몸통 질량(관성)과의 순위 상관 · 질량 사분위별 지표",
                 "시작 직후 몸통 선·각속도 (리셋 직후 · W1 평균·RMS·최대)",
                 "60 s 보폭 변화 (W1 시작 → W3 끝, 환경별)"],
    "comparison": "검증 시드(20261119)의 pose1 + 킥 OFF(D428 ④)와 같은 지표로 나란히",
    "prediction_from_val_seed": (
        "[확실] 등록 전에 **검증 시드 자료에서 이미 본 것**: 몸통 질량과의 순위 상관이 W3 "
        "변위 0.976 · W1 접촉점 미끄러짐 1.000 · 60 s 보폭 변화 1.000 · W1 변위 0.285. "
        "독립 시드에서 이 관계(무거울수록 더 미끄러지고 더 벌어진다)가 재현되는지 본다 - "
        "재현되면 '질량에 민감하다'를, 안 되면 '검증 시드의 우연'을 적는다"),
    "usable_rule": ("다섯 기준을 모두 통과하면 '이 독립 시드에서도 pose1 + 킥 OFF가 쓸 수 있는 "
                    "초기 설정'이라고 적는다. 하나라도 미달이면 그렇게 적지 않는다"),
    "forbidden_claims": [
        "512환경에 실패가 없어도 **모든 환경에 대한 보편적 안전성**을 증명했다고 적지 않는다",
        "킥 ON의 충격 복원 능력은 말하지 않는다", "회피·복귀는 `[모름]`",
        "1개 독립 시드다",
    ],
    "runs": 1, "training": 0, "gpu_budget_h": 0.042,
}


def d429_seed_problems(seed: int = D429_SEED) -> list[str]:
    problems = []
    if int(seed) in USED_SEEDS:
        problems.append(f"시드 {seed}는 이미 쓴 시드다")
    if int(seed) == int(PREREG_D429["final_seed_forbidden"]):
        problems.append("최종 평가 시드다 - 금지")
    return problems


def rank_correlation(x: Sequence[float], y: Sequence[float]) -> float | None:
    return sm.spearman(list(x), list(y))


def quartile_medians(key: Sequence[float], values: Sequence[float]) -> dict:
    """`key`(예: 몸통 질량)의 아래·위 사분위에서 `values`의 중앙값."""
    order = sorted(range(len(key)), key=lambda i: key[i])
    q = len(order) // 4
    if q == 0:
        return {"low": None, "high": None, "n": 0}
    return {"low": st.median(values[i] for i in order[:q]),
            "high": st.median(values[i] for i in order[-q:]),
            "key_low_max": key[order[q - 1]], "key_high_min": key[order[-q]], "n": q}


def stance_width_change(w_first: Mapping[str, Any], w_last: Mapping[str, Any]) -> list[float]:
    """환경별 보폭 변화 = |왼발 − 오른발|(마지막 창 끝) − |…|(첫 창 시작)."""
    def width(rows):
        return [math.dist(r[0][:2], r[1][:2]) for r in rows]
    a = width(w_first["per_foot"]["xy_start_m"])
    b = width(w_last["per_foot"]["xy_end_m"])
    return [round(y - x, 9) for x, y in zip(a, b)]


# --------------------------------------------------------------------------- #
# D430 - STAND → DODGE → STAND 통합 (2026-11-23, 자료 전에 썼다)
# --------------------------------------------------------------------------- #

#: `[확실]` D421 기준값 (자산 기본 자세 + 킥 ON · 안정화 1.8 s · 회피 뒤 2.5 s) - **참고만**
D421_REFERENCE = {"first_2cm_s": 0.08875, "clear_0p22_s": 0.38375,
                  "clear_0p37_s": 0.50625, "recovery_s": 1.44}

PREREG_D430: dict[str, Any] = {
    "registered": "D430 (STAND → DODGE → STAND 통합 - R 대 P)",
    "approved": ("사용자 승인 2026-11-23 - R(기존 초기 자세 + 킥 ON) · P(pose1 + 킥 OFF) 두 조건 · "
                 "좌·우 · ≈0.09 GPU h · PPO 0 · GF 회로 연결 없음 · 시드 20271119 금지 · "
                 "D403·원시 자료·체크포인트 불변"),
    "base_commit": "abf5187",
    "arms": {"R": "자산 기본 자세(19 mm 낙하) + 리셋 킥 ON",
             "P": "pose1(single_reset, env 384) + 리셋 킥 OFF"},
    "arm_note": ("[확실] 두 조건은 초기 자세와 킥이 **함께** 다르다 - 차이는 '초기화 방식 전체'의 "
                 "비교이고 자세 효과가 아니다"),
    "seed": 20261119, "num_envs": 512, "max_vy_m_s": 2.0,
    "schedule_s": {"stand": [0.0, 3.0], "dodge": [3.0, 4.5], "stand_after": [4.5, 34.5]},
    "windows": {"PRE": [0.0, 3.0], "DRIVE": [3.0, 4.5],
                "POST": [7.5, 34.5]},
    "post_reference": ("[확실] 복귀 뒤 정지의 기준 위치는 **회피 뒤 정지 위치** - POST 창의 시작"
                       "(명령 해제 3.0 s 뒤)의 발 위치다. 원래 출발점으로 돌아오는 것을 보지 않는다"),
    "episode_rule": "에피소드 ≥ 34.5 + 5 s · `episode_length_buf` 감소로 중간 리셋을 세고 0이어야 한다",
    "criteria": {
        "I_initial_stand": ("PRE 창: 발 최대 변위 중앙값 ≤ 15 mm · p95 ≤ 30 mm · 들림 없는 환경 1.0 "
                            "(D427과 같은 수치) · PRE 안 폭주(> 1 m) 0"),
        "II_dodge_not_degraded": (
            "P 대 R (같은 환경 짝): 첫 2 cm · 0.22 m · 0.37 m 시간의 짝 차 중앙값 ≤ +0.02 s(정책 한 "
            "스텝) · 0.22 m를 회피 명령 1.5 s 안에 못 넘은 비율 P ≤ R + 0.01 · 방향 정확도(해제 "
            "순간 명령 방향 변위 > 0) P ≥ 0.99"),
        "III_stand_after_dodge": (
            "명령 해제 뒤 3.0 s 안에 정지 판정(0.5 s 창 네 조건) 도달 - 실패 0 · POST 창(7.5~34.5 s, "
            "기준 = 회피 뒤 정지 위치): 들림 없는 환경 1.0(추가 걸음 없음) · 발 최대 변위 중앙값 "
            "≤ 15 mm · p95 ≤ 30 mm"),
        "IV_whole_run": "낙상 0 · 중간 리셋 0 · POST 폭주(> 1 m) 0",
        "integrated": ("P가 I·II·III·IV를 좌·우 **모두**에서 통과해야 통합 성공. 처음 3 s가 통과해도 "
                       "회피 뒤 추가 걸음이 있으면 **미완성**"),
    },
    "report_only": [
        "D421 기준값(0.08875 · 0.38375 · 0.50625 · 1.44 s)과의 차 - 다른 일정이므로 참고만",
        "실현 횡속도(명령 구간 평균, 명령 방향 +) · 해제 순간 횡변위 - 명령 2.0 m/s는 목표일 뿐",
        "토크·무릎·발목 각·연한 한계 위반 비율·자세 문제 (명령 시점부터 끝까지)",
        "양발 접촉 회복 · POST 미끄러짐 · 해제 뒤 관성 이동",
    ],
    "forbidden_claims": [
        "R과 P의 차를 순수한 자세 효과로 적지 않는다",
        "0.38375 s가 P에서 유지된다고 가정하지 않는다",
        "킥 OFF의 결과를 킥 ON의 충격 복원으로 적지 않는다",
        "GF 경보 지연은 이 실험에 없다 - GF 폐루프 성능을 말하지 않는다",
        "1시드 · 512환경 - 보편적 안전성 아님",
    ],
    "runs": 2, "training": 0, "gpu_budget_h": 0.09,
}

POLICY_STEP_S = 0.02
RECOVERY_LIMIT_S = 3.0


def paired_median_diff(a: Sequence[float | None], b: Sequence[float | None],
                       n_boot: int = 2000, seed: int = 0) -> dict:
    """같은 환경 짝의 차 (b − a). 어느 쪽이 None이면 그 짝은 빼고 **센다**."""
    import random
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    diffs = [float(y) - float(x) for x, y in pairs]
    out = {"n_pairs": len(diffs), "n_dropped": len(a) - len(diffs)}
    if not diffs:
        return dict(out, median=None, ci95=None)
    rng = random.Random(seed)
    boots = sorted(st.median(rng.choices(diffs, k=len(diffs))) for _ in range(n_boot))
    return dict(out, median=round(st.median(diffs), 6),
                ci95=[round(boots[int(0.025 * n_boot)], 6),
                      round(boots[int(0.975 * n_boot) - 1], 6)])


def failure_rate(times: Sequence[float | None], limit_s: float) -> float:
    return round(sum(1 for t in times if t is None or float(t) > limit_s) / len(times), 6)


def d430_side_verdict(p: Mapping[str, Any], r: Mapping[str, Any]) -> dict:
    """한 방향(좌 또는 우)의 네 묶음 판정. `p`·`r`은 `d430_side_row`의 출력."""
    pre = p["PRE"]
    I = {"median": pre["disp_median_m"] <= 0.015, "p95": pre["disp_p95_m"] <= 0.030,
         "lift_free": pre["lift_free_share"] >= 1.0, "no_runaway": pre["runaway"] == 0}
    II = {
        "first_2cm": (p["paired"]["first_2cm"]["median"] is not None
                      and p["paired"]["first_2cm"]["median"] <= POLICY_STEP_S),
        "clear_0p22": (p["paired"]["clear_0p22"]["median"] is not None
                       and p["paired"]["clear_0p22"]["median"] <= POLICY_STEP_S),
        "clear_0p37": (p["paired"]["clear_0p37"]["median"] is not None
                       and p["paired"]["clear_0p37"]["median"] <= POLICY_STEP_S),
        "fail_0p22": p["fail_0p22_within_drive"] <= r["fail_0p22_within_drive"] + 0.01,
        "direction": p["direction_accuracy"] >= 0.99,
    }
    post = p["POST"]
    III = {"recovery": p["recovery_fail_rate"] == 0.0,
           "no_extra_steps": post["lift_free_share"] >= 1.0,
           "median": post["disp_median_m"] <= 0.015, "p95": post["disp_p95_m"] <= 0.030}
    IV = {"no_falls": p["falls"] == 0, "no_mid_resets": p["mid_resets"] == 0,
          "no_post_runaway": post["runaway"] == 0}
    groups = {"I_initial_stand": I, "II_dodge_not_degraded": II,
              "III_stand_after_dodge": III, "IV_whole_run": IV}
    return {"groups": {k: {"checks": v, "passed": all(v.values())} for k, v in groups.items()},
            "passed": all(all(v.values()) for v in groups.values())}
