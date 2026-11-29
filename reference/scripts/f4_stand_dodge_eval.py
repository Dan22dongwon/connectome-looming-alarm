"""Stand-to-Dodge 평가 한 판 (D405). 공·감지기·학습 **없다** - 몸만 잰다.

무엇을 재는가 (지시서 8절의 여덟 묶음) `[확실]`:

    정지      발 접촉 유지율 · 발 이동 거리
    자세      몸통 흔들림(속도) · 머리 각속도 RMS
    반응      경보 → 첫 명령 지연      (이 판에서는 재지 않는다 - 상위층의 성질이다)
    초기 이동  첫 명령 → 첫 2 cm
    회피      0.22 m · 0.37 m 도달 시간
    균형      넘어짐 · 접촉 손실 · 방향 전환
    복귀      회피 뒤 **정지 네 조건**으로 돌아오는 시간
    종합      실제 회피율(공이 필요하다 - 재지 않는다) · 헛경보 때 불필요한 이동

모든 칸은 평균뿐 아니라 **중앙값 · p95 · 실패율**을 적는다(`f4_logic.distribution`).
정지 판정은 D254의 네 조건 그대로이고, 판정 자체는 `f1_logic`의 순수 함수가 한다 -
이 파일은 표본을 모으는 일만 한다.

**A안(분리형) 측정**: `--stand_checkpoint`를 주면 정지 구간은 그 정책, 회피 구간은
`--checkpoint` 정책이 돌고, 전환 순간 **같은 관측에 대한 두 정책의 행동 차**를
관절 목표각(rad)으로 적는다 (D405 ㄷ).

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f4_stand_dodge_eval.py \
        --label v5 --num_envs 256 --max_vy 2.0
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SETTLE_S = 3.0          # `stand30`의 앞 안정화 (f1_controller_eval과 같다)
STAND_S = 30.0          # 정지 창 (f1_controller_eval의 기준 ③ 창과 같다)
WATCH_S = 6.0           # `settle`의 관찰 길이 (f1_settle_length와 같다)
DRIVE_S = 1.5           # 회피 명령을 유지하는 시간 (f1_controller_eval의 균형 창과 같다)
RELEASE_S = 2.5         # 명령을 끊고 복귀를 지켜보는 시간
TOL_N = 1.0             # 접지로 보는 접촉력
FIRST_MOVE_M = 0.02     # "첫 2 cm" (f3_env의 move2cm와 같은 문턱)
E1_TOTAL_S = 60.0       # E-1(D425)의 60 s 관찰 - 세 창이 이 안에 든다
#: D430 STAND → DODGE → STAND 일정 (초) - 사용자 지시 2026-11-23
SDS_PRE_S, SDS_DRIVE_S, SDS_POST_S = 3.0, 1.5, 30.0
SDS_TOTAL_S = SDS_PRE_S + SDS_DRIVE_S + SDS_POST_S
#: D430 창 - PRE(초기 STAND) · DRIVE(회피) · POST(복귀 뒤 정지, 명령 해제 3 s 뒤부터)
SDS_WINDOWS = ({"id": "PRE", "t0_s": 0.0, "t1_s": 3.0},
               {"id": "DRIVE", "t0_s": 3.0, "t1_s": 4.5},
               {"id": "POST", "t0_s": 7.5, "t1_s": 34.5})


def _pose_reset_from(init_pose):
    """`single_reset` 자세 파일 → (자세, 발 높이 기준). 다른 방식이면 None (D427)."""
    if init_pose is None or init_pose["mode"] != "single_reset":
        return None
    ref = init_pose.get("foot_height_ref_m")
    if not ref or len(ref) != 2:
        raise SystemExit("대표 자세 파일에 발 높이 기준(`foot_height_ref_m`)이 "
                         "없다 - 관통 관문을 걸 수 없다")
    return (init_pose["pose"], [float(v) for v in ref])


def _randomisation_values(robot) -> dict:
    """질량·마찰 무작위화의 실제 값 (D428). 읽을 수 없으면 그 사실을 적는다."""
    import hashlib

    from scripts.f1_dodge import _as_torch
    out: dict = {}
    for name, getter in (
            ("body_mass", lambda: robot.data.body_mass),
            ("default_mass", lambda: robot.data.default_mass),
            ("masses_view", lambda: robot.root_view.get_masses()),
            ("material_view", lambda: robot.root_view.get_material_properties())):
        try:
            value = getter()
            value = value.torch if hasattr(value, "torch") else value
            value = _as_torch(value) if not hasattr(value, "tolist") else value
            flat = [round(float(v), 7) for v in value.flatten().tolist()]
            out[name] = {"n": len(flat), "sum": round(sum(flat), 6),
                         "sha256": hashlib.sha256(
                             json.dumps(flat).encode()).hexdigest()}
        except Exception as error:              # noqa: BLE001
            out[name] = {"unreadable": repr(error)[:160]}
    # 환경별 몸통 질량 (무작위화 대상은 torso_link 하나다 - G1 설정 141줄)
    try:
        idx = list(robot.body_names).index("torso_link")
        for name in ("body_mass", "default_mass"):
            value = getattr(robot.data, name, None)
            if value is None:
                continue
            value = _as_torch(value.torch if hasattr(value, "torch") else value)
            if value.dim() >= 2:
                out["torso_mass_per_env"] = [round(float(v), 6)
                                             for v in value[:, idx].flatten().tolist()]
                out["torso_mass_source"] = name
                break
    except Exception as error:                  # noqa: BLE001
        out["torso_mass_per_env"] = {"unreadable": repr(error)[:160]}
    return out


def main(argv=None) -> int:              # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="Stand-to-Dodge 평가 (D405)")
    parser.add_argument("--label", default="v5", help="제어기 이름 (보고에 적는다)")
    parser.add_argument("--checkpoint", default=None,
                        help="회피 쪽 정책. 기본은 설정의 그 이름 체크포인트")
    parser.add_argument("--stand_checkpoint", default=None,
                        help="A안: 정지 구간에 쓸 **다른** 정책 (주면 분리형이 된다)")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--max_vy", type=float, default=None,
                        help="회피 명령 크기. 기본은 설정의 그 제어기 값")
    parser.add_argument("--settle_s", type=float, default=None,
                        help="회피 단계의 앞 안정화. 기본은 설정의 L (1.8 s)")
    parser.add_argument("--stages", default="settle,stand30,dodge,reversal")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=WATCH_S)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--physics_dt", type=float, default=None)
    parser.add_argument("--allow_stock", action="store_true")
    parser.add_argument("--out", default=None)
    parser.add_argument("--train_json", default=None,
                        help=("학습 기록(`runs/<run_id>/train.json`). 주면 학습 "
                              "환경과 평가 환경의 `cfg.clip`을 자동으로 맞댄다 "
                              "(D419 §2)"))
    parser.add_argument("--hand_clip", default="off", choices=("off", "on"),
                        help=("손 14관절 목표각 제한(D). 'on'이면 "
                              "reports/f4/f4_joint_limits.json의 **고친 경계**를 "
                              "쓴다 (D418 §1). 기본은 off - 기존 보고를 바꾸지 "
                              "않는다"))
    parser.add_argument("--stand_seconds", type=float, default=STAND_S,
                        help=("`stand30`의 정지 창 길이. 기본값이 등록된 "
                              f"{STAND_S} s이므로 **기존 평가는 그대로다** - "
                              "계측 배선을 싸게 확인할 때만 줄인다"))
    parser.add_argument("--stand_audit", action="store_true",
                        help=("M-1~M-4 계측을 켠다 (D424 §1) - 발별 접촉·들림, "
                              "**접촉점 미끄러짐과 발 구름의 분리**, 관절 진동, "
                              "몸통 선·각속도. 기본은 꺼짐이므로 **기존 평가의 "
                              "경로와 수치가 그대로다**"))
    parser.add_argument("--audit_envs", default="",
                        help=("걸음별 흔적을 남길 환경 번호(쉼표). 들림이 있는 "
                              "환경의 원인을 추적하는 용도다 (D424 §2)"))
    parser.add_argument("--stand_e1", action="store_true",
                        help=("E-1·E-2 계측을 켠다 (D425). `stand60` 단계에서 "
                              "**창 세 개**(0~3 · 3~33 · 30~60 s)를 각자의 "
                              "기준점으로 따로 재고, 발별 **세계 좌표 xy**와 "
                              "구간별(기본 1 s) 시계열을 남긴다. 기본 꺼짐"))
    parser.add_argument("--e1_total_s", type=float, default=E1_TOTAL_S,
                        help=f"`stand60`의 전체 길이. 등록값 {E1_TOTAL_S} s")
    parser.add_argument("--e1_bin_s", type=float, default=1.0,
                        help="E-1 시계열의 구간 길이 (기본 1 s)")
    parser.add_argument("--stand_snapshot", action="store_true",
                        help=("E-3(D426)의 **상태 스냅샷**을 켠다 - 관찰 끝 시각의 "
                              "관절각·관절속도·몸통 자세·속도·발 위치·사원수·높이·"
                              "법선력·접촉·목표각·이전 행동을 환경마다 적고, 리셋 "
                              "직후 상태도 함께 적는다. 기본 꺼짐"))
    parser.add_argument("--reset_kick", default="on", choices=("on", "off"),
                        help=("D428 - 리셋 속도 킥(몸통 선·각속도 ±0.5). off면 속도 "
                              "범위만 0으로 두고 다른 무작위화는 그대로다"))
    parser.add_argument("--allow_init_state_offset", action="store_true",
                        help=("D427 - `mode: single`(init_state)은 행동 오프셋·관측 "
                              "기준까지 바꾼다. 그 사실을 알고 쓸 때만 적는다"))
    parser.add_argument("--init_pose", default=None,
                        help=("E-3(D426) 초기 자세 파일. `mode: single`이면 그 자세를 "
                              "`init_state`로 쓰고(배치 가능), `mode: per_env`면 "
                              "리셋 뒤에 환경별 상태를 **그대로 복원**한다(진단용)"))
    # ---- D431 영상 제작 (연구 측정이 아니다) -------------------------------- #
    # 기본값이 꺼짐이라 기존 실행의 경로·수치가 그대로다. 켜면 `stand_dodge_stand`
    # 단계에서 한 환경을 Newton GL(헤드리스)로 찍고, 그 환경의 실제 상태를 프레임마다 적는다.
    parser.add_argument("--video_env", type=int, default=None,
                        help="D431 - 찍을 환경 번호 (stand_dodge_stand 전용)")
    parser.add_argument("--video_dir", default=None,
                        help="D431 - 원본 프레임 영상·궤적을 쓸 폴더")
    parser.add_argument("--video_fps", type=int, default=50,
                        help="D431 - 프레임률 (물리 스텝의 정수배여야 한다)")
    parser.add_argument("--video_size", default="960x720",
                        help="D431 - 시점 하나의 해상도 WxH")
    parser.add_argument("--video_probe", action="store_true",
                        help="D431 - 리셋 직후 시점마다 한 장만 찍고 멈춘다 (카메라 맞추기)")
    # ---- D435 실제 외형 영상 - 기록만 하고 Newton GL 렌더는 끈다 (기본 꺼짐) ---- #
    parser.add_argument("--video_kinematics", action="store_true",
                        help="D435 - 프레임마다 몸통 자세·관절각 37·링크 위치 44를 적는다")
    parser.add_argument("--video_no_render", action="store_true",
                        help="D435 - Newton GL 렌더를 끈다 (외형은 CPU로 따로 그린다)")
    # ---- D437 E4 관절 토크 한계 검증 (기본: 지금까지와 같다) --------------------- #
    parser.add_argument("--effort_limits", default="default", choices=("default", "urdf2024"),
                        help="D437 - default = Isaac Lab G1_CFG(300/20 N·m) · urdf2024 = 최초 공식 "
                             "g1.urdf(unitree_ros 727e8f84)의 관절별 effort")
    parser.add_argument("--torque_audit", action="store_true",
                        help="D437 - 관절별 요구 토크·솔버 적용 토크·포화·속도를 물리 스텝마다 집계")
    parser.add_argument("--e1_windows", default="",
                        help=("창을 바꿔 **배선만** 확인할 때 쓴다 "
                              "(\"0:1,1:3,2:4\" 꼴). 비우면 등록된 세 창이다 - "
                              "본 실행은 반드시 비운다"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import f4_logic as f4
    from scripts import p1_logic as p1
    from scripts.f1_dodge import _as_torch
    from scripts.p1_env_check import LOCAL_USD, POLICIES, _apply_common
    from src import manifest as mf

    stages = [s for s in args.stages.split(",") if s]
    out_path = Path(args.out or (PROJECT_ROOT / "reports"
                                 / f"f4_stand_dodge_{args.label}.json"))
    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                             play_mode=True, overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    # ---- 리셋 속도 킥 (D428) ----------------------------------------------- #
    # `reset_root_state_uniform`은 속도 범위가 0이어도 `torch.rand(n, 6)`을 **똑같이**
    # 뽑는다(math.py:1400) - 그래서 끄더라도 그 뒤의 추첨(관절 리셋)과 xy·yaw 추첨이
    # 같다. 질량·마찰은 `startup` 사건이라 리셋 전에 끝난다. 기본은 켜짐(기존 실행 그대로).
    if args.reset_kick == "off":
        term = env_cfg.events.reset_base
        before = {k: tuple(v) for k, v in term.params["velocity_range"].items()}
        term.params["velocity_range"] = {k: (0.0, 0.0) for k in before}
        setup["reset_kick"] = "off"
        setup["reset_base_velocity_range"] = {
            "registered_default": {k: list(v) for k, v in before.items()},
            "used": {k: [0.0, 0.0] for k in before},
            "pose_range_unchanged": {k: list(v) for k, v in
                                     term.params["pose_range"].items()},
        }
    # ---- 손 목표각 제한 (D418 §2) ------------------------------------------ #
    # `f4_stand_dodge_eval.py`에는 자르기 지원이 **없었다**. 그래서 D417의 구간
    # 평가는 R1의 가중치를 **자르기 없는** 환경에서 쟀다 (D418 ㄴ). 셀을 가려
    # 재려면 여기서 켤 수 있어야 한다.
    setup["hand_clip"] = str(args.hand_clip)
    setup["hand_clip_cfg"] = None
    if args.hand_clip == "on":
        from scripts import f4_joint_limits as jl

        limits = jl.load()
        clip_cfg = {name: tuple(float(v) for v in bounds)
                    for name, bounds in limits["hand_clip_cfg"].items()}
        if len(clip_cfg) != 14:
            raise SystemExit(f"자르기 경계가 손 14개가 아니다: {len(clip_cfg)}")
        problems = jl.rounded_bound_problems(
            {k: list(v) for k, v in clip_cfg.items()}, limits["joints"])
        if problems:
            raise SystemExit("자르기 경계에 흠이 있다 - 멈춘다:\n  "
                             + "\n  ".join(problems))
        env_cfg.actions.joint_pos.clip = clip_cfg
        setup["hand_clip_cfg"] = {k: list(v) for k, v in clip_cfg.items()}
        setup["hand_clip_source"] = "reports/f4/f4_joint_limits.json (D418 §1)"
    # ---- E-3 초기 자세 (D426) --------------------------------------------- #
    # `single`은 **설정**으로 들어가고(배치 가능한 기본 자세), `per_env`는 리셋 뒤에
    # 상태를 되쓴다(진단용). 어느 쪽이든 측정 파일에 어느 자세였는지 적는다.
    init_pose = None
    if args.init_pose:
        from scripts import f4_init_pose as ipm

        init_pose = json.loads(Path(args.init_pose).read_text(encoding="utf-8"))
        mode = str(init_pose.get("mode") or "")
        if mode not in ("single", "per_env", "single_reset"):
            raise SystemExit(f"`mode`가 single·per_env가 아니다 (D427: single_reset도 "
                             f"받는다): {mode!r}")
        if mode == "single" and not args.allow_init_state_offset:
            # D427 실행 전 검사 `[확실]`: `init_state.joint_pos`는 `default_joint_pos`를
            # 바꿔 정책의 행동 오프셋과 관측 기준까지 바꾸고, 리셋의 yaw가 기울어진
            # 몸체 z축 둘레로 돌아 발이 지면을 파고든다(428/512). `single_reset`을 쓴다.
            raise SystemExit("`single`은 정책의 행동 오프셋·관측 기준을 바꾸고 발이 "
                             "지면을 파고든다 (D427) - `single_reset`을 쓰거나, 알고 "
                             "쓰려면 --allow_init_state_offset을 적는다")
        setup["init_pose"] = {
            "mode": mode, "path": str(args.init_pose),
            "name": init_pose.get("name"),
            "caveat": init_pose.get("caveat"),
            "source_env": (init_pose.get("pose") or {}).get("env"),
            "deployable": mode == "single",
            "note": ("[확실] `per_env`는 환경마다 다른 상태를 쓰므로 **배치할 수 "
                     "없다** - 진단용 상한이다 (D426 §5)"),
        }
        if mode == "single":
            pose = init_pose["pose"]
            robot_cfg = env_cfg.scene.robot
            robot_cfg.init_state.joint_pos = {
                name: float(value) for name, value in pose["joint_pos"].items()}
            base = list(robot_cfg.init_state.pos)
            robot_cfg.init_state.pos = (base[0], base[1], float(pose["root_z_m"]))
            robot_cfg.init_state.rot = tuple(
                float(v) for v in pose["root_quat_yaw_dropped"])
            setup["init_pose"]["applied"] = {
                "joint_pos_n": len(robot_cfg.init_state.joint_pos),
                "pos": list(robot_cfg.init_state.pos),
                "rot_xyzw": list(robot_cfg.init_state.rot),
                "quat_layout": ipm.QUAT_LAYOUT,
                "joint_vel": "0 (기본값) - 배치 가능한 자세는 **정지**에서 시작한다",
            }
        elif mode == "single_reset":
            # D427 - 설정(`init_state`)은 **건드리지 않는다**. 리셋이 끝난 뒤 자세를 쓴다
            pose = init_pose["pose"]
            setup["init_pose"]["source_env"] = pose.get("env")
            setup["init_pose"]["applied"] = {
                "how": ("리셋(킥·xy·yaw 추첨은 base와 같다) **뒤에** 관절각 37 · 몸통 높이 · "
                        "기울기를 쓴다. yaw는 세계 z축 둘레로 합성한다"),
                "init_state_changed": False,
                "default_root_z_m": float(env_cfg.scene.robot.init_state.pos[2]),
                "root_z_m": float(pose["root_z_m"]),
                "root_quat_yaw_dropped": list(pose["root_quat_yaw_dropped"]),
                "tilt_deg": float(pose["tilt_deg"]),
                "joint_vel": "0 - base의 리셋과 같다",
                "kick": "리셋이 준 몸통 선·각속도를 **그대로** 둔다",
                "quat_layout": ipm.QUAT_LAYOUT,
            }
    audit_envs = tuple(int(x) for x in str(args.audit_envs).split(",")
                       if x.strip()) if args.audit_envs else ()
    if audit_envs and not args.stand_audit:
        raise SystemExit("--audit_envs는 --stand_audit과 함께 쓴다")
    if any(e < 0 or e >= args.num_envs for e in audit_envs):
        raise SystemExit(f"--audit_envs가 환경 범위(0~{args.num_envs - 1})를 넘는다")
    # ---- E-1·E-2 창 (D425) ------------------------------------------------- #
    # 등록된 창을 **코드가 검사한다**. 임시 창은 `--e1_windows`로만 들어오고
    # 그 사실을 측정 파일에 적는다 (되풀이하지 말 것 ⑧ - 계기마다 조건 확인).
    e1_windows = None
    if args.stand_e1:
        from scripts import f4_stand_e1 as e1m

        if "stand60" not in stages:
            raise SystemExit("--stand_e1은 `stand60` 단계와 함께 쓴다")
        if args.e1_windows:
            e1_windows = tuple(
                {"id": f"W{i + 1}", "t0_s": float(part.split(":")[0]),
                 "t1_s": float(part.split(":")[1]), "what": "배선 확인용 임시 창",
                 "why": "[확실] `--e1_windows`로 들어온 **등록 밖** 창이다"}
                for i, part in enumerate(str(args.e1_windows).split(",")))
            setup_e1_note = ("[확실] **등록된 창이 아니다** - `--e1_windows`로 "
                             "바꾼 배선 확인 실행이므로 판정에 쓰지 않는다")
        else:
            e1_windows = e1m.WINDOWS
            problems = e1m.window_problems(e1_windows, float(args.e1_total_s))
            if problems:
                raise SystemExit("E-1 창 정의에 흠이 있다 - 멈춘다:\n  "
                                 + "\n  ".join(problems))
            setup_e1_note = e1m.WINDOW_NOTE
    elif "stand60" in stages:
        raise SystemExit("`stand60` 단계는 --stand_e1과 함께 쓴다")
    usd_path = str(PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.scene.robot.spawn.usd_path = usd_path
    setup["usd_path"] = usd_path
    env_cfg.scene.ground_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*",
        filter_shape_prim_expr=[f1.GROUND_SHAPE],
        history_length=1,
    )
    # 넘어져도 에피소드를 끊지 않는다 - 넘어짐은 **측정 대상**이다 (기울기로 센다)
    env_cfg.terminations.base_contact = None
    # **0.0이어야 한다** `[확실]`: `_apply_common`이 부르는 `zero_velocity_commands`가
    # 이것을 1.0으로 올리는데, 그러면 명령 항의 `_update_command`가 매 스텝 "정지 환경"의
    # 명령을 0으로 덮어써서 우리가 적은 회피 명령이 **정책에 닿지 않는다**
    # (`isaaclab/envs/mdp/commands/velocity_command.py:196`). 2026-11-18 연기 시험에서
    # 실현 횡속도 0 · 2 cm 도달 실패 0.875로 들켰다. `f1_controller_eval.py:96`도 0.0이다.
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.sim.dt = float(args.physics_dt or f1.PHYSICS_DT_S)
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    longest = SETTLE_S + STAND_S + 5.0
    if args.stand_e1:
        # **D425 1차 실행의 흠을 고친다** `[확실]`: 위의 `longest`는 `stand30`
        # 일정(3+30+5 = 38 s)에 맞춰 박혀 있어 60 s 관찰을 셈에 넣지 않았고,
        # 그래서 37.5 s에서 **시간 초과 리셋**이 일어나 W3이 그것을 품었다.
        from scripts import f4_stand_e1 as _e1m

        longest = max(longest,
                      _e1m.required_episode_length_s(float(args.e1_total_s)))
    if "stand_dodge_stand" in stages:
        # D430 - 관찰 34.5 s + 여유 5 s. 기존 `longest`(38 s)로는 모자란다
        longest = max(longest, SDS_TOTAL_S + 5.0)
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), longest)
    # 계기마다 조건을 **따로** 적는다 (되풀이하지 말 것 ⑧) - `_apply_common`이
    # 적은 `episode_length_s`는 이 덮어쓰기 **전**의 값이라 1차 실행의 파일에는
    # 6.0이 남아 있었다. 실제로 쓰인 값을 따로 남긴다.
    setup["episode_length_s_effective"] = float(env_cfg.episode_length_s)
    setup["physics_dt_s"] = float(env_cfg.sim.dt)
    setup["policy_dt_s"] = float(policy_dt)

    f3_config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
    detail = (f3_config.get("extensions") or {}).get("control_detail") or {}
    by_name = detail.get("low_level_checkpoints") or {}
    checkpoint = p1.resolve_checkpoint(args.checkpoint or by_name.get(args.label),
                                       detail.get("low_level_checkpoint"))
    if not Path(checkpoint).exists():
        raise SystemExit(f"체크포인트가 없다: {checkpoint}")
    if Path(checkpoint) == Path(POLICIES[args.policy]["checkpoint"]) and not args.allow_stock:
        raise SystemExit("재고 체크포인트다 - 쓰려면 --allow_stock을 적는다")
    stand_checkpoint = (Path(p1.resolve_checkpoint(args.stand_checkpoint, None))
                        if args.stand_checkpoint else None)
    if stand_checkpoint is not None and not stand_checkpoint.exists():
        raise SystemExit(f"정지 쪽 체크포인트가 없다: {stand_checkpoint}")

    max_vy = float(args.max_vy if args.max_vy is not None
                   else (detail.get("dodge_command_m_s") or {}).get(args.label, 1.0))
    settle_s = float(args.settle_s if args.settle_s is not None
                     else detail.get("settle_length_s", 1.8))
    setup.update({
        "label": args.label,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": mf.sha256_file(Path(checkpoint)),
        "stand_checkpoint": (None if stand_checkpoint is None else str(stand_checkpoint)),
        "stand_checkpoint_sha256": (None if stand_checkpoint is None
                                    else mf.sha256_file(stand_checkpoint)),
        "architecture": ("A안 분리형 (정지 정책 ≠ 회피 정책)" if stand_checkpoint
                         else "단일 정책"),
        "registered": "D404 (연구 등록) · D405 (지표·A안 측정)",
        "max_vy_m_s": max_vy,
        "settle_s": settle_s,
        "stages": stages,
        "thresholds": dict(f4.STANDSTILL, contact_tol_n=TOL_N,
                           first_move_m=FIRST_MOVE_M,
                           clear_distances_m=list(f4.CLEAR_DISTANCES_M),
                           fall_tilt_deg=f1.FALL_TILT_DEG),
        "note": ("[확실] 공·감지기·학습 없다. 변위는 **명령 시점 몸체 y축** 성분이다 "
                 "(D236 ③와 같은 정의). 넘어짐은 기울기 45°이고 에피소드를 끊지 않는다"),
    })

    # ---- D437 - 관절별 토크 한계 (설정 단계, gym.make 전) ---------------------- #
    effort_plan = None
    if args.effort_limits == "urdf2024":
        # `[확실]` unitree_ros 727e8f84 robots/g1_description/g1.urdf = g1.usd의 USD MaxForce (D436)
        effort_plan = {
            "legs": {".*_hip_yaw_joint": 88.0, ".*_hip_roll_joint": 88.0,
                     ".*_hip_pitch_joint": 88.0, ".*_knee_joint": 139.0, "torso_joint": 88.0},
            "feet": {".*_ankle_pitch_joint": 40.0, ".*_ankle_roll_joint": 40.0},
            "arms": {".*_shoulder_pitch_joint": 21.0, ".*_shoulder_roll_joint": 21.0,
                     ".*_shoulder_yaw_joint": 21.0, ".*_elbow_pitch_joint": 21.0,
                     ".*_elbow_roll_joint": 21.0, ".*_five_joint": 0.7, ".*_three_joint": 0.7,
                     ".*_six_joint": 0.7, ".*_four_joint": 0.7, ".*_zero_joint": 0.7,
                     ".*_one_joint": 0.7, ".*_two_joint": 0.7},
        }
        acts = env_cfg.scene.robot.actuators
        before = {g: acts[g].joint_effort_limit for g in acts}
        for g, lim in effort_plan.items():
            acts[g].joint_effort_limit = dict(lim)
        setup["effort_limits"] = {
            "mode": "urdf2024", "source": "unitree_ros 727e8f84 robots/g1_description/g1.urdf",
            "before": {g: (v if not isinstance(v, dict) else dict(v)) for g, v in before.items()},
            "after": effort_plan,
            "note": "[확실] 정책·Kp·Kd·armature·물리 그대로, 토크 한계만 바꾼다 (D437)"}
    else:
        setup["effort_limits"] = {"mode": "default (Isaac Lab G1_CFG)"}
    URDF2024_VEL = {"hip": 32.0, "torso": 32.0, "knee": 20.0, "ankle": 53.0, "shoulder": 53.0,
                    "elbow": 53.0, "hand": 23.0}

    video_cfg = None
    if args.video_env is not None:
        if stages != ["stand_dodge_stand"]:
            raise SystemExit("--video_env는 `--stages stand_dodge_stand` 하나와만 쓴다 (D431)")
        if not 0 <= int(args.video_env) < int(args.num_envs):
            raise SystemExit(f"--video_env가 환경 범위(0~{args.num_envs - 1})를 넘는다")
        if not args.video_dir:
            raise SystemExit("--video_env에는 --video_dir가 필요하다")
        vw, vh = (int(x) for x in str(args.video_size).lower().split("x"))
        if (args.video_no_render or args.video_kinematics) and args.video_probe:
            raise SystemExit("--video_probe는 D431 렌더 경로 전용이다")
        if args.video_no_render and not args.video_kinematics:
            raise SystemExit("--video_no_render는 --video_kinematics와 함께 쓴다 (D435)")
    if args.video_env is not None and not args.video_no_render:
        from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

        # `visible_env_indices`를 **명시**한다 - `max_visible_envs`만 주면 python
        # `random.sample`을 부른다(base_visualizer.py:291). 표시는 물리에 끼어들지 않는다.
        env_cfg.sim.visualizer_cfgs = [NewtonGLVisualizerCfg(
            headless=True, window_width=vw, window_height=vh,
            visible_env_indices=[int(args.video_env)], streaming_view=False,
            enable_markers=False, enable_live_plots=False, enable_picking=False,
            # `[확실]` 이 판의 Newton 모델에는 G1의 **충돌 형상만** 있다 (시각 메시 0) -
            # 켜지 않으면 화면이 비어 있다 (2026-11-23 시험 3회). 영상은 물리 형상을 그린다
            show_collision=True, focal_length=24.0)]
    if args.video_env is not None:
        video_cfg = {"env": int(args.video_env), "dir": Path(args.video_dir),
                     "fps": int(args.video_fps), "w": vw, "h": vh,
                     "probe": bool(args.video_probe),
                     "kinematics": bool(args.video_kinematics),
                     "render": not bool(args.video_no_render)}
        video_cfg["dir"].mkdir(parents=True, exist_ok=True)
        setup["video_d431"] = {
            "env": video_cfg["env"], "fps": video_cfg["fps"], "size": [vw, vh],
            "renderer": "Newton GL 래스터라이저 (헤드리스) - 시뮬레이션 상태를 그대로 그린다",
            "geometry": ("[확실] 물리 충돌 형상 (색은 형상마다 임의) - Newton 모델에 시각 메시가 "
                         "없다. 매끈한 외형이 아니라 바닥과 실제로 닿는 형상이다"),
            "purpose": ("[확실] D431 영상 제작용 실행 - 연구 원시 결과가 아니다. D430 수치·"
                        "원시 결과를 바꾸지 않는다"),
        }
        if args.video_kinematics:
            setup["video_d435"] = {
                "kinematics": True, "newton_gl_render": not args.video_no_render,
                "purpose": ("[확실] D435 실제 외형 영상 제작용 실행 - 연구 원시 결과가 아니다. "
                            "기록만 더하고 물리·정책·자산은 그대로다"),
            }

    started = time.monotonic()
    rows: dict[str, dict] = {}
    switch_gaps: list[dict] = []
    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        import torch

        import isaaclab_tasks  # noqa: F401
        from isaaclab_rl.rsl_rl import (
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())

        def load(path) -> object:
            runner = create_rsl_rl_runner(wrapped, agent_cfg)
            runner.load(str(path))
            return runner.get_inference_policy(device=wrapped.unwrapped.device)

        dodge_policy = load(checkpoint)
        stand_policy = load(stand_checkpoint) if stand_checkpoint is not None else None

        u = wrapped.unwrapped
        robot = u.scene["robot"]
        ground_contact = u.scene["ground_contact"]
        ground_names = list(ground_contact.body_names)
        feet = [b for b in ground_names if b.endswith("ankle_roll_link")]
        feet_ids = [ground_names.index(b) for b in feet]
        body_names = list(robot.body_names)
        foot_body_ids = [body_names.index(b) for b in feet if b in body_names]
        head_idx = body_names.index("head_link")
        joint_names = list(robot.joint_names)
        setup["joint_names"] = joint_names
        knee_ids = [i for i, nm in enumerate(joint_names) if "knee" in nm]
        ankle_ids = [i for i, nm in enumerate(joint_names) if "ankle" in nm]
        # --- 자르기를 **측정으로** 확인한다 (D419 §2) ---------------------- #
        # 설정에 ON이라고 적혀 있다는 이유만으로 적용됐다고 판정하지 않는다.
        hand_keys = ("_zero_", "_one_", "_two_", "_three_", "_four_", "_five_",
                     "_six_")
        hand_ids = [i for i, nm in enumerate(joint_names)
                    if any(k in nm for k in hand_keys)]
        hard_limits = _as_torch(robot.data.joint_pos_limits).float()
        if hard_limits.dim() == 2:
            hard_limits = hard_limits.unsqueeze(0)
        action_term = u.action_manager.get_term("joint_pos")
        if init_pose is not None:
            # D427 `[확실]` - 행동 오프셋과 관측 기준이 base와 같은지 실행 뒤에 대조한다
            setup["default_joint_pos_env0"] = [
                round(float(v), 9) for v in _as_torch(robot.data.default_joint_pos)[0].tolist()]
            offset = getattr(action_term, "_offset", None)
            setup["action_offset_env0"] = (
                None if offset is None or isinstance(offset, float)
                else [round(float(v), 9) for v in _as_torch(offset)[0].tolist()])
        if args.reset_kick == "off":
            # D428 - 질량·마찰 무작위화 값을 적어 두 킥 OFF 실행끼리 대조한다
            setup["randomisation_values"] = _randomisation_values(robot)
        term_clip = getattr(action_term, "_clip", None)
        setup["action_term_clip_present"] = bool(
            getattr(action_term.cfg, "clip", None) is not None)
        setup["action_term_clip_joints"] = (
            0 if getattr(action_term.cfg, "clip", None) is None
            else len(action_term.cfg.clip))
        if term_clip is not None:
            bounds_t = _as_torch(term_clip).float()
            finite = torch.isfinite(bounds_t).all(dim=-1)[0]
            setup["action_term_clip_finite_joints"] = [
                joint_names[i] for i in range(len(joint_names)) if bool(finite[i])]
            setup["action_term_clip_infinite_count"] = int((~finite).sum())
        else:
            setup["action_term_clip_finite_joints"] = []
            setup["action_term_clip_infinite_count"] = len(joint_names)
        # 학습 때의 자르기와 맞대어 본다 - 두 환경이 어긋나면 적어 둔다
        if args.train_json:
            train_path = Path(args.train_json)
            if not train_path.is_absolute():
                train_path = PROJECT_ROOT / train_path
            train_cfg = json.loads(train_path.read_text(encoding="utf-8"))
            trained = train_cfg.get("action_clip") or {}
            got = {k: [float(v[0]), float(v[1])]
                   for k, v in (getattr(action_term.cfg, "clip", None) or {}).items()}
            diffs = {}
            for name in sorted(set(trained) | set(got)):
                a = trained.get(name)
                b = got.get(name)
                if a is None or b is None:
                    diffs[name] = {"train": a, "eval": b, "max_abs_diff_rad": None}
                elif a != b:
                    diffs[name] = {
                        "train": a, "eval": b,
                        "max_abs_diff_rad": max(abs(a[0] - b[0]),
                                                abs(a[1] - b[1]))}
            setup["train_eval_clip_check"] = {
                "train_json": str(train_path.relative_to(PROJECT_ROOT)),
                "train_clip_joints": len(trained),
                "eval_clip_joints": len(got),
                "same_joint_set": sorted(trained) == sorted(got),
                "differing": diffs,
                "max_abs_diff_rad": (max((d["max_abs_diff_rad"] or 0.0)
                                         for d in diffs.values())
                                     if diffs else 0.0),
                "note": ("[확실] 학습 환경과 평가 환경의 `cfg.clip`을 맞댄다. "
                         "R1은 D416의 **둥근** 경계로 배웠고 D419는 D418의 고친 "
                         "경계로 재므로 손 관절마다 최대 2.03e-06 rad 어긋난다 - "
                         "숨기지 않고 적는다"),
            }
        try:
            soft_limits = _as_torch(robot.data.soft_joint_pos_limits)
            if soft_limits.dim() == 2:          # (관절, 2) → 환경 축을 붙인다
                soft_limits = soft_limits.unsqueeze(0)
        except Exception as error:              # noqa: BLE001
            soft_limits = None
            setup["soft_limit_note"] = f"[모름] 연한 관절 한계를 읽지 못했다: {error!r}"
        setup["safety_joints"] = {
            "knee": [joint_names[i] for i in knee_ids],
            "ankle": [joint_names[i] for i in ankle_ids],
            "soft_limits_available": soft_limits is not None,
        }
        n, dev = u.num_envs, u.device
        physics_dt = float(u.step_dt)
        sample_dt = physics_dt * hold
        setup["sensors"] = {"feet": feet, "head": "head_link", "contact_tol_n": TOL_N}
        setup["physics_step_s"] = physics_dt
        setup["sample_step_s"] = sample_dt
        setup["obs_dim"] = int(sum(u.observation_manager.group_obs_dim["policy"]))
        setup["action_dim"] = int(u.action_manager.total_action_dim)

        # ---- D437 - 솔버가 실제로 쓰는 토크 한계와 적용 토크 ------------------- #
        torque_ctx = None
        if args.torque_audit or args.effort_limits != "default":
            import re as _re

            import warp as _wp
            from isaaclab_newton.physics.newton_manager import NewtonManager

            solver = NewtonManager._solver
            mjm, mjd = solver.mjw_model, solver.mjw_data
            qpos = _wp.to_torch(mjd.qpos)
            nv = int(mjm.nv)
            jq = _as_torch(robot.data.joint_pos)
            # 관절 순서 대응 - **이름으로** 잇고(관절각이 같은 관절이 많아 값으로는 모호하다),
            # mj qpos 대 Isaac Lab 관절각으로 **검증**한다
            nmodel = solver.model
            j2d = _wp.to_torch(solver.mjc_jnt_to_newton_dof)
            j2d = j2d if j2d.dim() == 2 else j2d.unsqueeze(0)
            qd_start = nmodel.joint_qd_start.numpy()
            labels = list(nmodel.joint_label)
            dof_to_name = {}
            for jj in range(len(labels)):
                dof_to_name[int(qd_start[jj])] = labels[jj].rsplit("/", 1)[-1]
            mj_name = {}
            for k in range(j2d.shape[1]):
                d = int(j2d[0, k])
                if d >= 0 and d in dof_to_name:
                    mj_name[dof_to_name[d]] = k
            missing = [nm for nm in joint_names if nm not in mj_name]
            if missing:
                raise SystemExit(f"[D437] mj 관절을 찾지 못한 관절: {missing[:5]}")
            jnt_of = torch.tensor([mj_name[nm] for nm in joint_names], device=dev).long()
            jdof = _wp.to_torch(mjm.jnt_dofadr).long()
            jqadr = _wp.to_torch(mjm.jnt_qposadr).long()
            dof_of = jdof[jnt_of]
            qadr_of = jqadr[jnt_of]
            # mj qpos는 첫 물리 스텝 전까지 관절이 0이다(2026-11-23 확인) - 대응 검증은
            # 측정 실행의 **첫 스텝 뒤**에 한다 (`run` 안, 넘으면 멈춤)
            perm_err = None
            afr = _wp.to_torch(mjm.jnt_actfrcrange)
            afr = afr if afr.dim() == 3 else afr.unsqueeze(0)
            solver_lim = afr[:, jnt_of, 1]                  # (월드 또는 1, 관절)
            lab_lim = _as_torch(robot.data.joint_effort_limits)
            lab_lim = lab_lim if lab_lim.dim() == 2 else lab_lim.unsqueeze(0)
            gate = (solver_lim - lab_lim[: solver_lim.shape[0]]).abs().max().item()
            if gate > 1e-3:
                raise SystemExit(f"[D437] 솔버 actfrcrange가 Isaac Lab 한계와 다르다: {gate}")
            if effort_plan is not None:
                want = []
                for nm in joint_names:
                    v = None
                    for grp in effort_plan.values():
                        for pat, lim in grp.items():
                            if _re.fullmatch(pat, nm):
                                v = lim
                    want.append(v)
                if None in want:
                    raise SystemExit("[D437] 한계가 정해지지 않은 관절이 있다")
                w = torch.tensor(want, device=dev)
                bad = (solver_lim - w).abs().max().item()
                if bad > 1e-4:
                    raise SystemExit(f"[D437] 솔버 한계가 urdf2024와 다르다: {bad}")
            limited = _wp.to_torch(mjm.jnt_actfrclimited)
            limited = limited if limited.dim() == 2 else limited.unsqueeze(0)
            setup["torque_gate_d437"] = {
                "mj_nv": nv, "perm_check": "측정 실행 첫 스텝 뒤 (rows.*.torque_audit_d437)",
                "solver_actfrcrange_by_joint": {joint_names[j]: float(solver_lim[0, j])
                                                for j in range(len(joint_names))},
                "solver_actfrclimited_all": bool(limited[:, jnt_of].bool().all()),
                "solver_vs_lab_max_diff": gate,
                "solver_limit_worlds": int(solver_lim.shape[0]),
                "integrator": int(mjm.opt.integrator),
                "applied_torque_source": ("[확실] mjw_data.qfrc_actuator (솔버가 그 부분 스텝에 "
                                          "낸 관절 구동력, actfrcrange로 잘린 값). 물리 tick당 "
                                          "부분 스텝 2개 중 **마지막** 값이다. implicitfast의 "
                                          "암시적 감쇠 보정은 이 값에 들어 있지 않다"),
                "demand_source": ("Isaac Lab `computed_torque` = Kp·(목표−각) + Kd·(0−속도), "
                                  "자르기 전 PD 요구량 (텔레메트리)"),
            }
            vel_lim = []
            for nm in joint_names:
                key = ("hand" if any(k in nm for k in ("_zero_", "_one_", "_two_", "_three_",
                                                        "_four_", "_five_", "_six_"))
                       else next(k for k in URDF2024_VEL if k in nm))
                vel_lim.append(URDF2024_VEL[key])
            torque_ctx = {"qfrc": _wp.to_torch(mjd.qfrc_actuator), "dof_of": dof_of,
                          "qpos": qpos, "qadr_of": qadr_of,
                          "lim": solver_lim[0] if solver_lim.shape[0] == 1 else solver_lim,
                          "vel_lim": torch.tensor(vel_lim, device=dev)}

        def touching_now():
            force = torch.linalg.norm(
                _as_torch(ground_contact.data.force_matrix_w), dim=-1).amax(dim=-1)
            return force[:, feet_ids] > TOL_N

        def tilt_now():
            return torch.rad2deg(torch.arccos(
                (-_as_torch(robot.data.projected_gravity_b)[:, 2]).clamp(-1.0, 1.0)))

        def body_axis():
            """지금 자세의 몸체 y축 (세계 평면). D236 ③·f3_env와 같은 식."""
            yaw = torch.tensor([f1.yaw_from_quat(q) for q in
                                _as_torch(robot.data.root_quat_w).tolist()], device=dev)
            return torch.stack([-torch.sin(yaw), torch.cos(yaw)], dim=-1)

        nf = len(foot_body_ids)        # 발 개수 - E1Window와 `run()`이 함께 쓴다

        def capture_state(t_s):
            """E-3 상태 스냅샷 (D426 §2) - **실제 관절 상태**를 환경마다 적는다.

            사원수는 이 판의 규약인 **(x, y, z, w)**로 읽은 **그대로** 적는다 -
            복원 팔이 이 값을 되쓰므로 규약을 바꾸면 자세가 틀어진다.
            """
            fpos = _as_torch(robot.data.body_pos_w)[:, foot_body_ids]
            try:
                fquat = _as_torch(robot.data.body_quat_w)[:, foot_body_ids]
                foot_quat = [[[round(float(c), 9) for c in foot] for foot in row]
                             for row in fquat.tolist()]
            except Exception as error:              # noqa: BLE001
                foot_quat = None
                print(f"[f4] 발 사원수를 읽지 못했다 (적지 않는다): {error!r}",
                      flush=True)
            fmat = _as_torch(ground_contact.data.force_matrix_w)
            fz = fmat[:, feet_ids].reshape(n, nf, -1, 3)[..., 2].sum(dim=-1)
            touching = touching_now()
            jpos = _as_torch(robot.data.joint_pos)
            jvel = _as_torch(robot.data.joint_vel)
            root_pos = _as_torch(robot.data.root_pos_w)
            root_quat = _as_torch(robot.data.root_quat_w)
            root_lin = _as_torch(robot.data.root_lin_vel_w)
            root_ang = _as_torch(robot.data.root_ang_vel_w)
            tilt = tilt_now()
            target = _as_torch(action_term.processed_actions).float()
            prev = getattr(u.action_manager, "prev_action", None)
            # D427 - 정책 관측 `last_action`이 읽는 값(`action_manager.action`)
            last = getattr(u.action_manager, "action", None)
            width = torch.linalg.norm(fpos[:, 0, :2] - fpos[:, 1, :2], dim=-1)
            return {
                "t_s": round(float(t_s), 6),
                "n_envs": int(n),
                "joint_names": joint_names,
                "quat_layout": "xyzw",
                "joint_pos": [[round(float(v), 9) for v in row]
                              for row in jpos.tolist()],
                "joint_vel": [[round(float(v), 9) for v in row]
                              for row in jvel.tolist()],
                "target_joint_pos": [[round(float(v), 9) for v in row]
                                     for row in target.tolist()],
                "prev_action": (None if prev is None else
                                [[round(float(v), 9) for v in row]
                                 for row in prev.tolist()]),
                "action": (None if last is None else
                           [[round(float(v), 9) for v in row]
                            for row in _as_torch(last).tolist()]),
                "root": [{"pos": [round(float(c), 9) for c in p],
                          "quat": [float(c) for c in q],
                          "lin_vel": [round(float(c), 9) for c in lv],
                          "ang_vel": [round(float(c), 9) for c in av],
                          "tilt_deg": round(float(t), 9)}
                         for p, q, lv, av, t in zip(
                             root_pos.tolist(), root_quat.tolist(),
                             root_lin.tolist(), root_ang.tolist(), tilt.tolist())],
                "feet": [{"pos_w": [[round(float(c), 9) for c in foot]
                                    for foot in fp],
                          "height_m": [round(float(foot[2]), 9) for foot in fp],
                          "normal_force_n": [round(float(v), 6) for v in fzr],
                          "touching": [bool(v) for v in tr]}
                         for fp, fzr, tr in zip(fpos.tolist(), fz.tolist(),
                                                touching.tolist())],
                "foot_quat_w": foot_quat,
                "stance_width_m": [round(float(v), 9) for v in width.tolist()],
                "feet_names": feet,
            }

        def restore_state(snapshot):
            """환경별 상태를 **그대로 되쓴다** (진단용 팔, D426 §5).

            쓴 뒤 **되읽어 대조**한다 - 쓰기가 먹지 않았는데 측정하면 조건을 모르는
            결과가 된다(되풀이하지 말 것 ⑧).
            """
            from scripts import f4_init_pose as ipm

            names = list(snapshot["joint_names"])
            if names != list(joint_names):
                order = [names.index(name) for name in joint_names]
                def reorder(rows):
                    return [[row[i] for i in order] for row in rows]
            else:
                order = None
                def reorder(rows):
                    return rows
            jp = torch.tensor(reorder(snapshot["joint_pos"]), device=dev,
                              dtype=torch.float32)
            jv = torch.tensor(reorder(snapshot["joint_vel"]), device=dev,
                              dtype=torch.float32)
            pose7 = torch.tensor(
                [list(r["pos"]) + list(r["quat"]) for r in snapshot["root"]],
                device=dev, dtype=torch.float32)
            vel6 = torch.tensor(
                [list(r["lin_vel"]) + list(r["ang_vel"]) for r in snapshot["root"]],
                device=dev, dtype=torch.float32)
            env_ids = torch.arange(n, device=dev, dtype=torch.long)
            used = "index"
            try:
                robot.write_root_pose_to_sim_index(root_pose=pose7, env_ids=env_ids)
                robot.write_root_velocity_to_sim_index(root_velocity=vel6,
                                                       env_ids=env_ids)
                robot.write_joint_position_to_sim_index(position=jp, env_ids=env_ids)
                robot.write_joint_velocity_to_sim_index(velocity=jv, env_ids=env_ids)
            except (AttributeError, TypeError) as error:
                used = f"legacy ({error!r})"
                robot.write_root_state_to_sim(torch.cat((pose7, vel6), dim=-1))
                robot.write_joint_state_to_sim(jp, jv)
            restored_prev = False
            prev_rows = snapshot.get("prev_action")
            if prev_rows is not None and hasattr(u.action_manager, "_prev_action"):
                u.action_manager._prev_action[:] = torch.tensor(
                    reorder(prev_rows), device=dev, dtype=torch.float32)
                restored_prev = True
            u.scene.update(physics_dt)
            read = {
                "joint_pos": _as_torch(robot.data.joint_pos).flatten().tolist(),
                "joint_vel": _as_torch(robot.data.joint_vel).flatten().tolist(),
                "root_pos": _as_torch(robot.data.root_pos_w).flatten().tolist(),
                "root_quat": _as_torch(robot.data.root_quat_w).flatten().tolist(),
            }
            written = {
                "joint_pos": jp.flatten().tolist(),
                "joint_vel": jv.flatten().tolist(),
                "root_pos": pose7[:, :3].flatten().tolist(),
                "root_quat": pose7[:, 3:].flatten().tolist(),
            }
            problems = ipm.readback_problems(written, read, tol=1e-3)
            record = {"write_api": used, "joint_order_remapped": order is not None,
                      "prev_action_restored": restored_prev,
                      "readback_tol": 1e-3, "readback_problems": problems,
                      "n_envs": int(n)}
            if problems:
                raise SystemExit("초기 자세 복원이 되읽기 대조를 통과하지 못했다 "
                                 "- 멈춘다:\n  " + "\n  ".join(problems))
            heights = _as_torch(robot.data.body_pos_w)[:, foot_body_ids, 2]
            record["min_foot_height_m"] = round(float(heights.min()), 9)
            if float(heights.min()) < ipm.MIN_FOOT_HEIGHT_M:
                raise SystemExit(f"복원 뒤 발이 지면을 관통한다 "
                                 f"(최소 {float(heights.min()):.6f} m) - 멈춘다")
            return record

        def write_single_pose(pose, ref_heights):
            """D427 `single_reset` - 리셋 **뒤에** 대표 자세 하나를 모든 환경에 쓴다.

            킥·xy·yaw 추첨은 리셋이 준 값을 그대로 두고, 관절각·몸통 높이·기울기만
            바꾼다. yaw는 세계 z축 둘레로 합성한다. 쓴 뒤 **스텝을 돌리기 전에**
            `single_reset_problems`로 대조하고, 하나라도 걸리면 멈춘다.
            """
            from scripts import f4_init_pose as ipm

            pre = capture_state(0.0)
            default_z = float(env_cfg.scene.robot.init_state.pos[2])
            rows_w = ipm.single_reset_rows(pose, joint_names, pre["root"], default_z)
            env_ids = torch.arange(n, device=dev, dtype=torch.long)
            jp = torch.tensor(rows_w["joint_pos"], device=dev, dtype=torch.float32)
            jv = torch.tensor(rows_w["joint_vel"], device=dev, dtype=torch.float32)
            pose7 = torch.tensor(rows_w["root_pose"], device=dev, dtype=torch.float32)
            vel6 = torch.tensor(rows_w["root_vel"], device=dev, dtype=torch.float32)
            robot.write_root_pose_to_sim_index(root_pose=pose7, env_ids=env_ids)
            robot.write_root_velocity_to_sim_index(root_velocity=vel6, env_ids=env_ids)
            robot.write_joint_position_to_sim_index(position=jp, env_ids=env_ids)
            robot.write_joint_velocity_to_sim_index(velocity=jv, env_ids=env_ids)
            # 복원 팔과 같게 장면을 한 번 갱신한다(높이 스캔이 새 몸통 자세를 보게)
            u.scene.update(physics_dt)
            post = capture_state(0.0)
            problems = ipm.single_reset_problems(pre, post, pose, ref_heights,
                                                 default_z)
            record = {"write_api": "index", "default_root_z_m": default_z,
                      "scene_update_after_write": True,
                      "composition": "world (yaw ⊗ 기울기)",
                      "gate_problems": problems,
                      "foot_height_ref_m": list(ref_heights),
                      "min_foot_height_m": min(min(r["height_m"]) for r in post["feet"]),
                      "max_foot_height_m": max(max(r["height_m"]) for r in post["feet"]),
                      "n_envs": int(n)}
            if problems:
                raise SystemExit("D427 대표 자세 쓰기가 관문을 통과하지 못했다 - "
                                 "스텝을 돌리기 전에 멈춘다:\n  " + "\n  ".join(problems))
            return record, pre, post

        class E1Window:
            """E-1 창 하나의 누적기 (D425 · `--stand_e1`일 때만).

            창마다 **기준점을 다시 집는다** `[확실]`: 변위는 그 창이 시작되는
            순간의 발 위치에서 센다. 정의는 D424와 같다 - 접촉은 ‖force‖ > 1 N,
            구름은 v_c = v_원점 + ω × r로 뺀다.
            """

            def __init__(self, spec):
                self.spec = dict(spec)
                self.steps = 0
                self.contact = torch.zeros((n, nf), device=dev)
                self.lift_count = torch.zeros((n, nf), device=dev)
                self.lift_steps = torch.zeros((n, nf), device=dev)
                self.lift_run = torch.zeros((n, nf), device=dev)
                self.lift_run_max = torch.zeros((n, nf), device=dev)
                self.both_contact = torch.zeros(n, device=dev)
                self.origin_path = torch.zeros((n, nf), device=dev)
                self.slip_path = torch.zeros((n, nf), device=dev)
                self.roll_path = torch.zeros((n, nf), device=dev)
                self.slip_vec = torch.zeros((n, nf, 2), device=dev)
                self.slip_max = torch.zeros((n, nf), device=dev)
                self.origin_disp = torch.zeros((n, nf), device=dev)
                self.base_path = torch.zeros(n, device=dev)
                self.base_speed_sum = torch.zeros(n, device=dev)
                self.base_ang_sq = torch.zeros(n, device=dev)
                self.base_ang_max = torch.zeros(n, device=dev)
                self.tilt_sum = torch.zeros(n, device=dev)
                self.was_touching = None
                self.foot_start = self.foot_end = None
                self.base_start = self.base_end = None
                self.tilt_start = self.tilt_end = None

            def begin(self, touching, foot_xy, root_xy, tilt):
                self.was_touching = touching.clone()
                self.foot_start = foot_xy.clone()
                self.base_start = root_xy.clone()
                self.tilt_start = tilt.clone()

            def add(self, touching, foot_xy, v_origin, roll, root_xy, rvel,
                    rang, tilt):
                self.steps += 1
                self.contact += touching.float()
                lifted = ~touching
                self.lift_steps += lifted.float()
                self.lift_count += (lifted & self.was_touching).float()
                self.lift_run = torch.where(lifted, self.lift_run + 1.0,
                                            torch.zeros_like(self.lift_run))
                self.lift_run_max = torch.maximum(self.lift_run_max,
                                                  self.lift_run)
                self.was_touching = touching.clone()
                self.both_contact += touching.all(dim=1).float()
                inc = touching.float()
                v_contact = v_origin + roll
                self.origin_path += (torch.linalg.norm(v_origin, dim=-1)
                                     * inc * physics_dt)
                self.roll_path += (torch.linalg.norm(roll, dim=-1)
                                   * inc * physics_dt)
                slip_speed = torch.linalg.norm(v_contact, dim=-1) * inc
                self.slip_path += slip_speed * physics_dt
                self.slip_vec += v_contact * inc.unsqueeze(-1) * physics_dt
                self.slip_max = torch.maximum(self.slip_max, slip_speed)
                self.origin_disp = torch.maximum(
                    self.origin_disp,
                    torch.linalg.norm(foot_xy - self.foot_start, dim=-1))
                self.base_path += torch.linalg.norm(rvel, dim=-1) * physics_dt
                self.base_speed_sum += torch.linalg.norm(rvel, dim=-1)
                self.base_ang_sq += rang ** 2
                self.base_ang_max = torch.maximum(self.base_ang_max, rang)
                self.tilt_sum += tilt

            def finish(self, foot_xy, root_xy, tilt):
                self.foot_end = foot_xy.clone()
                self.base_end = root_xy.clone()
                self.tilt_end = tilt.clone()

            def payload(self):
                steps = max(1, self.steps)
                def rows2(t, scale=1.0):
                    return [[round(float(v) * scale, 9) for v in row]
                            for row in t.tolist()]
                def rows1(t, scale=1.0):
                    return [round(float(v) * scale, 9) for v in t.tolist()]
                net = (None if self.base_end is None or self.base_start is None
                       else rows1(torch.linalg.norm(self.base_end
                                                    - self.base_start, dim=-1)))
                return {
                    **self.spec,
                    "n_steps_measured": self.steps,
                    "both_contact_share": rows1(self.both_contact / steps),
                    "per_foot": {
                        "contact_share": rows2(self.contact / steps),
                        "lift_count": [[int(v) for v in row]
                                       for row in self.lift_count.tolist()],
                        "lift_steps": [[int(v) for v in row]
                                       for row in self.lift_steps.tolist()],
                        "lift_longest_ms": rows2(self.lift_run_max,
                                                 physics_dt * 1000.0),
                        "origin_max_disp_m": rows2(self.origin_disp),
                        "origin_path_m": rows2(self.origin_path),
                        "contact_slip_path_m": rows2(self.slip_path),
                        "rolling_path_m": rows2(self.roll_path),
                        "slip_speed_max_m_s": rows2(self.slip_max),
                        "slip_net_vec_m": [
                            [[round(float(c), 9) for c in foot] for foot in row]
                            for row in self.slip_vec.tolist()],
                        # E-2: 발별 **세계 좌표 xy**를 창 시작·끝에서 따로 적는다
                        "xy_start_m": (None if self.foot_start is None else [
                            [[round(float(c), 9) for c in foot] for foot in row]
                            for row in self.foot_start.tolist()]),
                        "xy_end_m": (None if self.foot_end is None else [
                            [[round(float(c), 9) for c in foot] for foot in row]
                            for row in self.foot_end.tolist()]),
                    },
                    "base": {
                        "path_m": rows1(self.base_path),
                        "net_disp_m": net,
                        "speed_mean_m_s": rows1(self.base_speed_sum / steps),
                        "ang_vel_rms_rad_s": [
                            round(math.sqrt(float(v) / steps), 9)
                            for v in self.base_ang_sq.tolist()],
                        "ang_vel_max_rad_s": rows1(self.base_ang_max),
                        "tilt_mean_deg": rows1(self.tilt_sum / steps),
                        "tilt_start_deg": (None if self.tilt_start is None
                                           else rows1(self.tilt_start)),
                        "tilt_end_deg": (None if self.tilt_end is None
                                         else rows1(self.tilt_end)),
                    },
                }

        # ---- D431 영상 - 한 환경의 **실제** 상태만 찍는다 ---------------------- #
        def video_begin(video, total):
            import subprocess

            e = video_cfg["env"]
            stride = round(1.0 / (video_cfg["fps"] * physics_dt))
            if abs(stride * physics_dt * video_cfg["fps"] - 1.0) > 1e-6:
                raise SystemExit(f"프레임 간격이 물리 스텝의 정수배가 아니다: {stride}")
            viz = [v for v in u.sim.visualizers
                   if getattr(v.cfg, "visualizer_type", None) == "newton_gl"]
            if not viz and video_cfg["render"]:
                raise SystemExit("Newton GL 시각화기가 없다 - 영상을 찍을 수 없다")
            if not viz:
                viz = [None]
            root = _as_torch(robot.data.root_pos_w)[e].tolist()
            yaw = f1.yaw_from_quat(_as_torch(robot.data.root_quat_w)[e].tolist())
            fx, fy = math.cos(yaw), math.sin(yaw)        # 몸체 x축 (앞)
            lx, ly = -math.sin(yaw), math.cos(yaw)       # 몸체 y축 (왼쪽 +)
            sign = float(video["sign"])

            def at(fwd, left, up):
                return (root[0] + fwd * fx + left * lx, root[1] + fwd * fy + left * ly,
                        float(up))

            mid = sign * 1.4                              # 회피 경로의 가운데쯤
            views = {
                "front": (at(6.0, mid, 1.0), at(0.0, mid, 0.62)),
                "oblique": (at(-3.0, mid - sign * 3.4, 2.1), at(0.0, mid, 0.35)),
            }
            if video_cfg["probe"]:
                import os
                import numpy as np
                from PIL import Image

                vz = viz[0]
                print("[D431 probe] root", root, "yaw", yaw, "visible",
                      vz._resolved_visible_env_ids, "cam", tuple(vz._viewer.camera.pos),
                      "up", getattr(vz._viewer.camera, "up_axis", None),
                      "bodies", vz.backend.model.body_count, flush=True)
                mdl = vz.backend.model
                flags = mdl.shape_flags.numpy() if hasattr(mdl, "shape_flags") else None
                sw = mdl.shape_world.numpy() if hasattr(mdl, "shape_world") else None
                print("[D431 probe] shapes", mdl.shape_count, "flags uniq",
                      None if flags is None else np.unique(flags, return_counts=True),
                      "world -1 shapes", None if sw is None else int((sw == -1).sum()),
                      "env366 shapes", None if sw is None else int((sw == 366).sum()), flush=True)
                for tag, pose in (("default", None),
                                  ("far", ((root[0] + 6, root[1] + 6, 4.0), tuple(root)))):
                    if pose is not None:
                        vz.set_camera_view(*pose)
                    fr = np.asarray(vz.render_rgb_array())
                    print("[D431 probe]", tag, fr.shape, fr.dtype, fr.min(), fr.max(), flush=True)
                    Image.fromarray(fr[:, :, :3].astype("uint8")).save(
                        video_cfg["dir"] / f"dbg_{tag}.png")
            procs = {}
            if not video_cfg["probe"] and video_cfg["render"]:
                for name in views:
                    path = video_cfg["dir"] / f"raw_{video['side']}_{name}.mp4"
                    procs[name] = subprocess.Popen(
                        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                         "-pix_fmt", "rgb24", "-s", f"{video_cfg['w']}x{video_cfg['h']}",
                         "-r", str(video_cfg["fps"]), "-i", "-", "-c:v", "libx264",
                         "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
                         str(path)], stdin=subprocess.PIPE)
            vid = {"e": e, "stride": int(stride), "viz": viz[0], "views": views,
                   "procs": procs, "side": video["side"], "sign": sign,
                   "start_xy": root[:2], "axis": (lx, ly), "yaw0": yaw,
                   "lost": torch.zeros(nf, dtype=torch.bool, device=dev),
                   "was": torch.ones(nf, dtype=torch.bool, device=dev),
                   "lifts": [0] * nf, "frames": [], "foot_names": feet,
                   "max_force": torch.zeros(nf, device=dev)}
            return vid

        def capture(vid, step, row):
            import numpy as np

            for name, (eye, target) in (vid["views"].items() if video_cfg["render"]
                                        else ()):
                vid["viz"].set_camera_view(eye, target)
                frame = vid["viz"].render_rgb_array()
                frame = np.ascontiguousarray(np.asarray(frame)[:, :, :3], dtype=np.uint8)
                if vid["procs"]:
                    vid["procs"][name].stdin.write(frame.tobytes())
                else:
                    from PIL import Image

                    Image.fromarray(frame).save(
                        video_cfg["dir"] / f"probe_{vid['side']}_{name}_{step + 1}.png")
            if row is not None:
                vid["frames"].append(row)
            if video_cfg["probe"] and len(vid["frames"]) >= 3:
                raise SystemExit(0)

        def video_step(vid, step, touching, tilt_here):
            e = vid["e"]
            t_e = touching[e]
            # 프레임 사이의 **모든** 물리 스텝을 본다 - 20 ms 미만 깜박임도 놓치지 않는다
            vid["lost"] |= ~t_e
            for k in range(nf):
                if bool(vid["was"][k]) and not bool(t_e[k]):
                    vid["lifts"][k] += 1
            vid["was"] = t_e.clone()
            if (step + 1) % vid["stride"]:
                return
            root = _as_torch(robot.data.root_pos_w)[e].tolist()
            dx, dy = root[0] - vid["start_xy"][0], root[1] - vid["start_xy"][1]
            fpos = _as_torch(robot.data.body_pos_w)[e, foot_body_ids].tolist()
            vel = _as_torch(robot.data.root_lin_vel_w)[e].tolist()
            cmd = u.command_manager.get_term("base_velocity").vel_command_b[e].tolist()
            row = {"step": step + 1, "t_s": round((step + 1) * physics_dt, 5),
                   "cmd_vy_m_s": round(float(cmd[1]), 4),
                   "root_xyz_m": [round(float(v), 5) for v in root],
                   "lateral_from_start_m": round(dx * vid["axis"][0]
                                                 + dy * vid["axis"][1], 5),
                   "vy_body_m_s": round(vel[0] * vid["axis"][0]
                                        + vel[1] * vid["axis"][1], 4),
                   "touching_now": [bool(v) for v in t_e.tolist()],
                   "all_touching_since_last_frame": [bool(not v) for v in
                                                     vid["lost"].tolist()],
                   "lift_events_cum": list(vid["lifts"]),
                   "foot_z_m": [round(float(p[2]), 4) for p in fpos],
                   "tilt_deg": round(float(tilt_here[e]), 3)}
            if video_cfg["kinematics"]:
                # D435 - 외형을 CPU로 다시 그리고 FK를 프레임마다 대조하는 데 쓴다 (반올림 없음)
                row["root_quat_xyzw"] = [float(v) for v in
                                         _as_torch(robot.data.root_quat_w)[e].tolist()]
                row["root_pos_w"] = [float(v) for v in root]
                row["joint_pos"] = [float(v) for v in
                                    _as_torch(robot.data.joint_pos)[e].tolist()]
                row["body_pos_w"] = [[float(c) for c in b] for b in
                                     _as_torch(robot.data.body_pos_w)[e].tolist()]
                row["feet_pos_w"] = [[float(c) for c in pp] for pp in fpos]
                row["feet_quat_xyzw"] = [[float(c) for c in q] for q in
                                         _as_torch(robot.data.body_quat_w)[
                                             e, foot_body_ids].tolist()]
            vid["lost"] = torch.zeros(nf, dtype=torch.bool, device=dev)
            capture(vid, step, row)

        def video_end(vid):
            for proc in vid["procs"].values():
                proc.stdin.close()
                if proc.wait() != 0:
                    raise SystemExit("ffmpeg가 실패했다")
            path = video_cfg["dir"] / f"trace_{vid['side']}.json"
            path.write_text(json.dumps({
                "env": vid["e"], "side": vid["side"], "sign": vid["sign"],
                "fps": video_cfg["fps"], "stride_physics_steps": vid["stride"],
                "physics_dt_s": physics_dt, "feet": vid["foot_names"],
                "views": {k: {"eye": list(a), "target": list(b)}
                          for k, (a, b) in vid["views"].items()},
                "start_xy_m": vid["start_xy"], "yaw0_rad": vid["yaw0"],
                "lateral_axis": "몸체 y축(왼쪽 +), 리셋·자세 쓰기 직후 출발 위치 기준",
                "contact_rule": f"발 접촉력 > {TOL_N} N, 프레임 사이 모든 물리 스텝을 본다",
                "joint_names": joint_names if video_cfg["kinematics"] else None,
                "body_names": body_names if video_cfg["kinematics"] else None,
                "quat_layout": "xyzw" if video_cfg["kinematics"] else None,
                "frames": vid["frames"]}, ensure_ascii=False), encoding="utf-8")
            return str(path)

        def run(schedule, *, collect_from=None, sample_quantities=False,
                ref_segment=None, second_ref_segment=None, audit=False,
                audit_envs=(), e1_specs=None, e1_bin_s=None,
                snapshot=False, restore=None, pose_reset=None, video=None):
            """명령 일정을 돌리고 쓸 만한 것을 전부 모아 온다.

            `schedule`은 (초, (vx, vy, yaw)) 묶음. `ref_segment`는 변위·시간의 기준이
            되는 칸, `collect_from`은 정지 창 표본을 모으기 시작하는 칸이다.
            """
            bounds, acc = [], 0
            for seconds, command in schedule:
                steps_here = int(round(float(seconds) / physics_dt))
                bounds.append((acc, acc + steps_here, command))
                acc += steps_here
            total = acc
            ref_step = None if ref_segment is None else bounds[ref_segment][0]
            second_ref = (None if second_ref_segment is None
                          else bounds[second_ref_segment][0])
            collect_step = None if collect_from is None else bounds[collect_from][0]

            wrapped.reset()
            # --- E-3 (D426) - 리셋 **직후** 상태와 초기 자세 복원 -------------- #
            # 리셋 직후 상태를 적는 까닭 `[확실]`: `reset_base`가 축마다 ±0.5 m/s ·
            # ±0.5 rad/s의 **속도 킥**을 무작위로 준다. 초기 과도의 원인을 '자세
            # 불일치'와 '킥'으로 가르려면 그 킥의 크기를 알아야 한다.
            post_reset = (capture_state(0.0)
                          if (snapshot or e1_specs is not None) else None)
            if args.reset_kick == "off":
                # D428 - 리셋 직후 몸통 속도가 **정확히 0**인지 스텝 전에 확인한다
                from scripts import f4_init_pose as ipm

                state = post_reset if post_reset is not None else capture_state(0.0)
                bad = ipm.kick_off_problems(state["root"])
                if bad:
                    raise SystemExit("킥 OFF인데 리셋 직후 몸통 속도가 0이 아니다 - "
                                     "스텝 전에 멈춘다:\n  " + "\n  ".join(bad))
            restore_record = None
            if restore is not None:
                restore_record = restore_state(restore)
                post_reset = capture_state(0.0)
            single_record = pre_write = None
            if pose_reset is not None:
                single_record, pre_write, post_reset = write_single_pose(*pose_reset)
            end_state = None
            obs = wrapped.get_observations()
            action = None
            switching = stand_policy is not None
            base_xy = axis = foot_base = None
            second_base = second_axis = None
            second_sign = (1.0 if second_ref_segment is None
                           else (1.0 if schedule[second_ref_segment][1][1] >= 0 else -1.0))
            crossed = {d: torch.full((n,), -1, dtype=torch.long, device=dev)
                       for d in (FIRST_MOVE_M,) + f4.CLEAR_DISTANCES_M}
            second_crossed = torch.full((n,), -1, dtype=torch.long, device=dev)
            fell = torch.zeros(n, dtype=torch.bool, device=dev)
            contact_loss = torch.zeros(n, dtype=torch.bool, device=dev)
            air_accum = torch.zeros(n, dtype=torch.long, device=dev)
            airborne_both_total = 0
            both_contact_steps = torch.zeros(n, device=dev)
            measured_steps = 0
            foot_travel = torch.zeros(n, device=dev)
            head_sq = torch.zeros(n, device=dev)
            speed_sum = torch.zeros(n, device=dev)
            last_lateral = torch.zeros(n, device=dev)
            vy_sum = torch.zeros(n, device=dev)
            vy_steps = 0
            samples: list[list[dict]] = [[] for _ in range(n)]
            # --- M-1~M-4 계측 (D424 · `--stand_audit`일 때만) -------------- #
            # 기본값이 꺼짐이므로 기존 평가의 **경로와 수치가 그대로다**.
            nf = len(foot_body_ids)
            aud_contact_steps = torch.zeros((n, nf), device=dev)
            aud_lift_count = torch.zeros((n, nf), device=dev)
            aud_lift_steps = torch.zeros((n, nf), device=dev)
            aud_lift_run = torch.zeros((n, nf), device=dev)
            aud_lift_run_max = torch.zeros((n, nf), device=dev)
            aud_was_touching = torch.ones((n, nf), dtype=torch.bool, device=dev)
            aud_origin_disp = torch.zeros((n, nf), device=dev)
            aud_origin_path = torch.zeros((n, nf), device=dev)
            aud_slip_path = torch.zeros((n, nf), device=dev)
            aud_slip_vec = torch.zeros((n, nf, 2), device=dev)
            aud_slip_max = torch.zeros((n, nf), device=dev)
            aud_roll_path = torch.zeros((n, nf), device=dev)
            aud_fz_sum = torch.zeros((n, nf), device=dev)
            aud_fz_min = torch.full((n, nf), float("inf"), device=dev)
            aud_height_sum = torch.zeros((n, nf), device=dev)
            aud_jvel_sq = torch.zeros((n, len(joint_names)), device=dev)
            aud_jvel_sign = torch.zeros((n, len(joint_names)), device=dev)
            aud_jvel_prev = torch.zeros((n, len(joint_names)), device=dev)
            aud_jpos_min = torch.full((n, len(joint_names)), float("inf"),
                                      device=dev)
            aud_jpos_max = torch.full((n, len(joint_names)), float("-inf"),
                                      device=dev)
            aud_base_path = torch.zeros(n, device=dev)
            aud_base_vec = torch.zeros((n, 2), device=dev)
            aud_base_ang_sq = torch.zeros(n, device=dev)
            aud_base_ang_max = torch.zeros(n, device=dev)
            aud_tilt_sum = torch.zeros(n, device=dev)
            aud_root_base = None
            aud_steps = 0
            aud_traces: dict[int, list[dict]] = {int(e): [] for e in audit_envs}
            # --- E-1·E-2 창별 계측과 구간 시계열 (D425) -------------------- #
            e1_accs = (None if not e1_specs
                       else [E1Window(spec) for spec in e1_specs])
            e1_bins = e1_bin_steps = None
            nbins = 0
            if e1_accs is not None and e1_bin_s:
                nbins = max(1, int(math.ceil(total * physics_dt
                                             / float(e1_bin_s))))
                e1_bins = {key: torch.zeros((n, nbins), device=dev) for key in
                           ("slip_path_m", "origin_path_m", "roll_path_m",
                            "base_speed_m_s", "tilt_deg", "both_contact",
                            "stance_width_m")}
                e1_bin_steps = torch.zeros(nbins, device=dev)
            gap_here = None
            lateral_at_release = None          # 명령을 끊는 순간의 변위
            lateral_signed_at_release = None   # D430 - 명령 방향이 + (방향 정확도)
            cmd_sign = (None if ref_segment is None else
                        (1.0 if schedule[ref_segment][1][1] >= 0 else -1.0))
            vy_signed_sum = torch.zeros(n, device=dev)
            # D430 - 중간 리셋 감지: `episode_length_buf`가 줄면 그 환경이 리셋된 것이다
            ep_prev = _as_torch(u.episode_length_buf).clone()
            mid_resets = torch.zeros(n, dtype=torch.long, device=dev)
            air_burst = torch.zeros(n, dtype=torch.long, device=dev)
            air_burst_max = torch.zeros(n, dtype=torch.long, device=dev)
            # --- 안전성 점검 (지시서 6절) ---------------------------------- #
            torque_max = torch.zeros(n, device=dev)
            torque_sum = torch.zeros(n, device=dev)
            knee_max = torch.zeros(n, device=dev)
            ankle_max = torch.zeros(n, device=dev)
            root_z_min = torch.full((n,), 9.9, device=dev)
            tilt_max = torch.zeros(n, device=dev)
            limit_steps = torch.zeros(n, device=dev)
            # 손 관절의 자르기 증거 - 설정이 아니라 **값**으로 본다
            hand_torque_max = torch.zeros(n, device=dev)
            hand_excess_max = torch.zeros(n, device=dev)
            hand_clip_hits = torch.zeros(n, device=dev)
            hand_steps = 0
            safety_steps = 0
            action_at_ref = None
            action_after_ref = None
            step_gap = None
            vid = None if video is None else video_begin(video, total)
            ta = None
            if torque_ctx is not None and args.torque_audit:
                tw = {"PRE": (0.0, 3.0), "DRIVE": (3.0, 4.5), "REC": (4.5, 7.5),
                      "POST": (7.5, 1e9)}
                nj = len(joint_names)

                def _z():
                    return {"dem_max": torch.zeros(nj, device=dev),
                            "dem_sum": torch.zeros(nj, device=dev),
                            "app_max": torch.zeros(nj, device=dev),
                            "app_sum": torch.zeros(nj, device=dev),
                            "sat_steps": torch.zeros(nj, device=dev),
                            "env_sat": torch.zeros((n, nj), dtype=torch.bool, device=dev),
                            "vel_max": torch.zeros(nj, device=dev),
                            "vel_over": torch.zeros(nj, device=dev),
                            "env_app_max": torch.zeros((n, nj), device=dev),
                            "steps": 0}
                ta = {k: _z() for k in tw}

            for step in range(total):
                command = (0.0, 0.0, 0.0)
                for low, high, cmd in bounds:
                    if low <= step < high:
                        command = cmd
                        break
                term = u.command_manager.get_term("base_velocity")
                term.vel_command_b[:, 0] = command[0]
                term.vel_command_b[:, 1] = command[1]
                term.vel_command_b[:, 2] = command[2]
                standing_cmd = math.hypot(command[0], command[1]) < f4.STAND_COMMAND_THRESHOLD
                if step % hold == 0:
                    with torch.inference_mode():
                        if switching:
                            # A안: 전환 순간에 **같은 관측**으로 두 정책을 돌려 차를 적는다
                            a_stand = stand_policy(obs)
                            a_dodge = dodge_policy(obs)
                            if ref_step is not None and step == ref_step:
                                delta = (a_dodge - a_stand).abs().mean(dim=0)
                                gap_here = f4.joint_target_gap_rad(delta.tolist())
                                gap_here["l_inf_rad_worst_env"] = float(
                                    (a_dodge - a_stand).abs().max() * f4.ACTION_SCALE)
                                # **어느 관절인가**가 해석을 가른다 `[확실]`: 손가락이
                                # 1.4 rad 튀는 것과 무릎이 튀는 것은 전혀 다르다.
                                order = sorted(range(len(joint_names)),
                                               key=lambda j: -float(delta[j]))
                                gap_here["top_joints_rad"] = [
                                    {"joint": joint_names[j],
                                     "gap_rad": round(float(delta[j])
                                                      * f4.ACTION_SCALE, 5)}
                                    for j in order[:8]]
                                gap_here["leg_joints_rad"] = {
                                    joint_names[j]: round(float(delta[j])
                                                          * f4.ACTION_SCALE, 5)
                                    for j in range(len(joint_names))
                                    if any(key in joint_names[j] for key in
                                           ("hip", "knee", "ankle", "waist", "torso"))}
                                legs = list(gap_here["leg_joints_rad"].values())
                                gap_here["l_inf_rad_legs_only"] = (max(legs) if legs
                                                                   else None)
                            action = a_stand if standing_cmd else a_dodge
                        else:
                            action = dodge_policy(obs)
                    # 명령이 바뀐 **그 추론**과 **다음 추론**의 행동 차 - 단일 정책에도
                    # A안과 **같은 자로** 관절 목표 불연속을 잰다 `[확실]`. 한 정책
                    # 스텝 늦는 것은 obs가 지난 스텝의 명령을 담기 때문이다.
                    if ref_step is not None and step == ref_step:
                        action_at_ref = action.detach().clone()
                    elif (ref_step is not None and action_at_ref is not None
                          and action_after_ref is None and step == ref_step + hold):
                        action_after_ref = action.detach().clone()
                        delta = (action_after_ref - action_at_ref).abs().mean(dim=0)
                        step_gap = f4.joint_target_gap_rad(delta.flatten().tolist())
                        step_gap["l_inf_rad_worst_env"] = float(
                            (action_after_ref - action_at_ref).abs().max()
                            * f4.ACTION_SCALE)
                        flat = delta.flatten().tolist()
                        order = sorted(range(len(joint_names)),
                                       key=lambda j: -float(flat[j]))
                        step_gap["top_joints_rad"] = [
                            {"joint": joint_names[j],
                             "gap_rad": round(float(flat[j]) * f4.ACTION_SCALE, 5)}
                            for j in order[:8]]
                        legs = [float(flat[j]) * f4.ACTION_SCALE
                                for j in range(len(joint_names))
                                if any(key in joint_names[j] for key in
                                       ("hip", "knee", "ankle", "waist", "torso"))]
                        step_gap["l_inf_rad_legs_only"] = (max(legs) if legs else None)
                with torch.inference_mode():
                    obs, _, _, _ = wrapped.step(action)
                if ta is not None:
                    t_now = (step + 1) * physics_dt
                    key = next(k for k, (a0, a1) in tw.items() if a0 < t_now <= a1 or
                               (k == "PRE" and t_now <= a1))
                    acc = ta[key]
                    if step == 0:
                        perr = float((torque_ctx["qpos"][:, torque_ctx["qadr_of"]]
                                      - _as_torch(robot.data.joint_pos)).abs().max())
                        ta["_perm_err_rad"] = perr
                        if perr > 1e-4:
                            raise SystemExit(f"[D437] 이름 대응 검증 실패(첫 스텝 뒤): {perr:.2e}")
                    dem = _as_torch(robot.data.computed_torque).abs()
                    app = torque_ctx["qfrc"][:, torque_ctx["dof_of"]].abs()
                    lim = torque_ctx["lim"]
                    sat = app >= 0.995 * lim
                    qd = _as_torch(robot.data.joint_vel).abs()
                    acc["dem_max"] = torch.maximum(acc["dem_max"], dem.amax(0))
                    acc["dem_sum"] += dem.sum(0)
                    acc["app_max"] = torch.maximum(acc["app_max"], app.amax(0))
                    acc["app_sum"] += app.sum(0)
                    acc["sat_steps"] += sat.float().sum(0)
                    acc["env_sat"] |= sat
                    acc["env_app_max"] = torch.maximum(acc["env_app_max"], app)
                    acc["vel_max"] = torch.maximum(acc["vel_max"], qd.amax(0))
                    acc["vel_over"] += (qd > torque_ctx["vel_lim"]).float().sum(0)
                    acc["steps"] += 1
                ep_now = _as_torch(u.episode_length_buf)
                mid_resets += (ep_now < ep_prev).long()
                ep_prev = ep_now.clone()

                touching = touching_now()
                both_air = (~touching).all(dim=1)
                air_accum += both_air.long()
                # 동시 공중의 **가장 긴 한 구간** (물리 스텝 단위). 걸음의 비행 상은
                # 당연하므로 "손실이 있었나"보다 **얼마나 길었나**가 읽을 거리다.
                air_burst = torch.where(both_air, air_burst + 1,
                                        torch.zeros_like(air_burst))
                air_burst_max = torch.maximum(air_burst_max, air_burst)
                if ref_step is not None and step >= ref_step:
                    contact_loss |= both_air
                if step == ref_step:
                    base_xy = _as_torch(robot.data.root_pos_w)[:, :2].clone()
                    axis = body_axis()
                if step == second_ref:
                    second_base = _as_torch(robot.data.root_pos_w)[:, :2].clone()
                    second_axis = body_axis()
                if collect_step is not None and step == collect_step:
                    foot_base = (_as_torch(robot.data.body_pos_w)[:, foot_body_ids, :2]
                                 .clone())
                    if base_xy is not None:
                        # 회피 단계에서 `collect_from`은 **명령을 끊는 칸**이다
                        delta_rel = (_as_torch(robot.data.root_pos_w)[:, :2] - base_xy)
                        lateral_at_release = (delta_rel * axis).sum(dim=-1).abs().clone()
                        lateral_signed_at_release = ((delta_rel * axis).sum(dim=-1)
                                                     * cmd_sign).clone()

                if base_xy is not None:
                    delta = _as_torch(robot.data.root_pos_w)[:, :2] - base_xy
                    lateral = (delta * axis).sum(dim=-1).abs()
                    last_lateral = lateral
                    for distance, marks in crossed.items():
                        marks[(lateral >= float(distance)) & (marks < 0)] = step
                if second_base is not None:
                    # **부호를 새 명령 쪽으로 본다** `[확실]`: 절댓값으로 보면 전환
                    # 직후에도 **원래 방향으로 미끄러지는 동안** 거리를 채워 버린다
                    # (2026-11-18 연기 시험에서 0.125 s로 들켰다 - 전환이 아니라 관성).
                    delta2 = _as_torch(robot.data.root_pos_w)[:, :2] - second_base
                    lateral2 = (delta2 * second_axis).sum(dim=-1) * second_sign
                    second_crossed[(lateral2 >= f4.CLEAR_DISTANCES_M[0])
                                   & (second_crossed < 0)] = step
                tilt_here = tilt_now()
                fell |= tilt_here > f1.FALL_TILT_DEG
                if vid is not None:
                    video_step(vid, step, touching, tilt_here)
                measure_from = ref_step if ref_step is not None else collect_step
                if measure_from is not None and step >= measure_from:
                    torque = _as_torch(robot.data.applied_torque).abs()
                    torque_max = torch.maximum(torque_max, torque.amax(dim=1))
                    torque_sum += torque.amax(dim=1)
                    if hand_ids:
                        hand_torque_max = torch.maximum(
                            hand_torque_max, torque[:, hand_ids].amax(dim=1))
                        target_now = _as_torch(action_term.processed_actions).float()
                        below = (hard_limits[..., 0] - target_now).clamp(min=0.0)
                        above = (target_now - hard_limits[..., 1]).clamp(min=0.0)
                        over = (below + above)[:, hand_ids]
                        hand_excess_max = torch.maximum(hand_excess_max,
                                                        over.amax(dim=1))
                        raw_now = _as_torch(action_term.raw_actions).float()
                        pre = (raw_now * _as_torch(action_term._scale)
                               + _as_torch(action_term._offset)).float()
                        hand_clip_hits += (
                            (pre[:, hand_ids] != target_now[:, hand_ids])
                            .any(dim=1).float())
                        hand_steps += 1
                    angles = _as_torch(robot.data.joint_pos)
                    if knee_ids:
                        knee_max = torch.maximum(knee_max,
                                                 angles[:, knee_ids].abs().amax(dim=1))
                    if ankle_ids:
                        ankle_max = torch.maximum(ankle_max,
                                                  angles[:, ankle_ids].abs().amax(dim=1))
                    root_z_min = torch.minimum(
                        root_z_min, _as_torch(robot.data.root_pos_w)[:, 2])
                    tilt_max = torch.maximum(tilt_max, tilt_here)
                    if soft_limits is not None:
                        below = (angles < soft_limits[..., 0]).any(dim=1)
                        above = (angles > soft_limits[..., 1]).any(dim=1)
                        limit_steps += (below | above).float()
                    safety_steps += 1
                if (ref_step is not None and step >= ref_step
                        and any(low <= step < high
                                and math.hypot(c[0], c[1]) >= f4.STAND_COMMAND_THRESHOLD
                                for low, high, c in bounds)):
                    # 명령이 걸린 구간의 **실현 횡속도** - 명령이 정책에 닿았는지 보는 눈
                    vy_sum += _as_torch(robot.data.root_lin_vel_b)[:, 1].abs()
                    vy_signed_sum += _as_torch(robot.data.root_lin_vel_b)[:, 1] * cmd_sign
                    vy_steps += 1

                if collect_step is not None and step >= collect_step:
                    both_contact_steps += touching.all(dim=1).float()
                    airborne_both_total += int(both_air.sum())
                    measured_steps += 1
                    travel = torch.linalg.norm(
                        _as_torch(robot.data.body_pos_w)[:, foot_body_ids, :2] - foot_base,
                        dim=-1).amax(dim=1)
                    foot_travel = torch.maximum(foot_travel, travel)
                    if audit:
                        aud_steps += 1
                        # M-1 발별 접촉과 들림 -------------------------------- #
                        aud_contact_steps += touching.float()
                        lifted = ~touching
                        aud_lift_steps += lifted.float()
                        aud_lift_count += (lifted & aud_was_touching).float()
                        aud_lift_run = torch.where(lifted, aud_lift_run + 1.0,
                                                   torch.zeros_like(aud_lift_run))
                        aud_lift_run_max = torch.maximum(aud_lift_run_max,
                                                         aud_lift_run)
                        aud_was_touching = touching.clone()
                        # M-2 접촉점 미끄러짐 ---------------------------------- #
                        # v_c = v_원점 + ω × r,  r = (0, 0, −h)  ⇒
                        #   v_c,x = v_x − ω_y·h,  v_c,y = v_y + ω_x·h
                        fpos = _as_torch(robot.data.body_pos_w)[:, foot_body_ids]
                        fvel = _as_torch(robot.data.body_lin_vel_w)[:, foot_body_ids]
                        fang = _as_torch(robot.data.body_ang_vel_w)[:, foot_body_ids]
                        h = fpos[:, :, 2]
                        aud_height_sum += h
                        roll = torch.stack((-fang[:, :, 1] * h,
                                            fang[:, :, 0] * h), dim=-1)
                        v_origin = fvel[:, :, :2]
                        v_contact = v_origin + roll
                        inc = touching.float()
                        aud_origin_path += (torch.linalg.norm(v_origin, dim=-1)
                                            * inc * physics_dt)
                        aud_roll_path += (torch.linalg.norm(roll, dim=-1)
                                          * inc * physics_dt)
                        slip_speed = torch.linalg.norm(v_contact, dim=-1) * inc
                        aud_slip_path += slip_speed * physics_dt
                        aud_slip_vec += v_contact * inc.unsqueeze(-1) * physics_dt
                        aud_slip_max = torch.maximum(aud_slip_max, slip_speed)
                        aud_origin_disp = torch.maximum(
                            aud_origin_disp,
                            torch.linalg.norm(fpos[:, :, :2] - foot_base, dim=-1))
                        fmat = _as_torch(ground_contact.data.force_matrix_w)
                        fz = fmat[:, feet_ids].reshape(n, nf, -1, 3)[..., 2]
                        fz = fz.sum(dim=-1)
                        aud_fz_sum += fz
                        aud_fz_min = torch.minimum(aud_fz_min, fz)
                        # M-3 관절 진동 --------------------------------------- #
                        jvel = _as_torch(robot.data.joint_vel)
                        jpos = _as_torch(robot.data.joint_pos)
                        aud_jvel_sq += jvel ** 2
                        aud_jvel_sign += ((jvel * aud_jvel_prev) < 0).float()
                        aud_jvel_prev = jvel.clone()
                        aud_jpos_min = torch.minimum(aud_jpos_min, jpos)
                        aud_jpos_max = torch.maximum(aud_jpos_max, jpos)
                        # M-4 몸통 ------------------------------------------- #
                        root_xy = _as_torch(robot.data.root_pos_w)[:, :2]
                        if aud_root_base is None:
                            aud_root_base = root_xy.clone()
                        rvel = _as_torch(robot.data.root_lin_vel_w)[:, :2]
                        rang = torch.linalg.norm(
                            _as_torch(robot.data.root_ang_vel_w), dim=-1)
                        aud_base_path += torch.linalg.norm(rvel, dim=-1) * physics_dt
                        aud_base_vec += rvel * physics_dt
                        aud_base_ang_sq += rang ** 2
                        aud_base_ang_max = torch.maximum(aud_base_ang_max, rang)
                        aud_tilt_sum += tilt_now()
                        # 지정한 환경의 걸음별 흔적 (원인 추적용) -------------- #
                        if aud_traces and (step - collect_step) % hold == 0:
                            tilt_here = tilt_now()
                            for e in aud_traces:
                                aud_traces[e].append({
                                    "t_s": round((step - collect_step) * physics_dt, 5),
                                    "contact": [bool(v) for v in touching[e].tolist()],
                                    "fz_n": [round(float(v), 3) for v in fz[e].tolist()],
                                    "foot_h_m": [round(float(v), 6)
                                                 for v in h[e].tolist()],
                                    "slip_mm_s": [round(float(v) * 1000.0, 4)
                                                  for v in slip_speed[e].tolist()],
                                    "origin_mm_s": [
                                        round(float(v) * 1000.0, 4) for v in
                                        torch.linalg.norm(v_origin[e], dim=-1).tolist()],
                                    "roll_mm_s": [
                                        round(float(v) * 1000.0, 4) for v in
                                        torch.linalg.norm(roll[e], dim=-1).tolist()],
                                    "ankle_rad": [round(float(jpos[e, j]), 6)
                                                  for j in ankle_ids],
                                    "base_speed_m_s": round(
                                        float(torch.linalg.norm(rvel[e])), 6),
                                    "base_ang_rad_s": round(float(rang[e]), 6),
                                    "tilt_deg": round(float(tilt_here[e]), 4),
                                })

                # --- E-1·E-2 (D425) - `collect_step`과 무관하게 **0 s부터** --- #
                # W1(0~3 s)을 재려면 안정화 구간을 건너뛸 수 없다. D424가 이
                # 구간을 비워 둔 것이 이번 실험의 까닭이다.
                if e1_accs is not None:
                    fpos = _as_torch(robot.data.body_pos_w)[:, foot_body_ids]
                    fvel = _as_torch(robot.data.body_lin_vel_w)[:, foot_body_ids]
                    fang = _as_torch(robot.data.body_ang_vel_w)[:, foot_body_ids]
                    h_e1 = fpos[:, :, 2]
                    roll_e1 = torch.stack((-fang[:, :, 1] * h_e1,
                                           fang[:, :, 0] * h_e1), dim=-1)
                    v_origin_e1 = fvel[:, :, :2]
                    foot_xy_e1 = fpos[:, :, :2]
                    root_xy_e1 = _as_torch(robot.data.root_pos_w)[:, :2]
                    rvel_e1 = _as_torch(robot.data.root_lin_vel_w)[:, :2]
                    rang_e1 = torch.linalg.norm(
                        _as_torch(robot.data.root_ang_vel_w), dim=-1)
                    for acc in e1_accs:
                        s0, s1 = acc.spec["step0"], acc.spec["step1"]
                        if step == s0:
                            acc.begin(touching, foot_xy_e1, root_xy_e1, tilt_here)
                        if s0 <= step < s1:
                            acc.add(touching, foot_xy_e1, v_origin_e1, roll_e1,
                                    root_xy_e1, rvel_e1, rang_e1, tilt_here)
                            if step == s1 - 1:
                                acc.finish(foot_xy_e1, root_xy_e1, tilt_here)
                    if e1_bins is not None:
                        b = min(nbins - 1,
                                int(step * physics_dt / float(e1_bin_s)))
                        inc_e1 = touching.float()
                        slip_e1 = torch.linalg.norm(v_origin_e1 + roll_e1,
                                                    dim=-1) * inc_e1
                        e1_bins["slip_path_m"][:, b] += (slip_e1.mean(dim=1)
                                                         * physics_dt)
                        e1_bins["origin_path_m"][:, b] += (
                            (torch.linalg.norm(v_origin_e1, dim=-1) * inc_e1)
                            .mean(dim=1) * physics_dt)
                        e1_bins["roll_path_m"][:, b] += (
                            (torch.linalg.norm(roll_e1, dim=-1) * inc_e1)
                            .mean(dim=1) * physics_dt)
                        e1_bins["base_speed_m_s"][:, b] += torch.linalg.norm(
                            rvel_e1, dim=-1)
                        e1_bins["tilt_deg"][:, b] += tilt_here
                        e1_bins["both_contact"][:, b] += touching.all(dim=1).float()
                        e1_bins["stance_width_m"][:, b] += torch.linalg.norm(
                            foot_xy_e1[:, 0] - foot_xy_e1[:, 1], dim=-1)
                        e1_bin_steps[b] += 1
                    # 관찰 **끝 시각**의 상태 (E-3의 초기 자세가 여기서 나온다)
                    if snapshot and step == total - 1:
                        end_state = capture_state((step + 1) * physics_dt)

                if step % hold:
                    air_window = None
                else:
                    air_window = air_accum.clone()
                    air_accum.zero_()
                if sample_quantities and air_window is not None and (
                        collect_step is None or step >= collect_step):
                    foot_xy = _as_torch(robot.data.body_pos_w)[:, foot_body_ids, :2]
                    speed = torch.linalg.norm(
                        _as_torch(robot.data.root_lin_vel_w)[:, :2], dim=-1)
                    head = torch.linalg.norm(
                        _as_torch(robot.data.body_ang_vel_w)[:, head_idx], dim=-1)
                    for e, (a, xy, s, h) in enumerate(zip(
                            air_window.tolist(), foot_xy.tolist(), speed.tolist(),
                            head.tolist())):
                        samples[e].append({"feet_airborne": int(a), "foot_xy": xy,
                                           "base_speed_m_s": s,
                                           "head_ang_vel_rad_s": h})
                if air_window is not None and collect_step is not None and (
                        step >= collect_step):
                    head_sq += torch.linalg.norm(
                        _as_torch(robot.data.body_ang_vel_w)[:, head_idx], dim=-1) ** 2
                    speed_sum += torch.linalg.norm(
                        _as_torch(robot.data.root_lin_vel_w)[:, :2], dim=-1)

            def times(marks, origin):
                return [None if int(m) < 0 else (int(m) - origin) * physics_dt
                        for m in marks.tolist()]

            policy_samples = max(1, measured_steps // hold)
            video_extra = {} if vid is None else {"video_trace_d431": video_end(vid)}
            if ta is not None:
                lim_l = (torque_ctx["lim"] if torque_ctx["lim"].dim() == 1
                         else torque_ctx["lim"][0])
                audit_out = {}
                audit_out["perm_check_max_err_rad"] = ta.pop("_perm_err_rad", None)
                for k, acc in ta.items():
                    cnt = max(1, acc["steps"] * n)
                    audit_out[k] = {
                        "steps": acc["steps"],
                        "per_joint": {joint_names[j]: {
                            "limit_nm": round(float(lim_l[j]), 4),
                            "demand_abs_max_nm": round(float(acc["dem_max"][j]), 3),
                            "demand_abs_mean_nm": round(float(acc["dem_sum"][j]) / cnt, 4),
                            "applied_abs_max_nm": round(float(acc["app_max"][j]), 3),
                            "applied_abs_mean_nm": round(float(acc["app_sum"][j]) / cnt, 4),
                            "saturated_step_share": float(acc["sat_steps"][j]) / cnt,
                            "envs_ever_saturated": int(acc["env_sat"][:, j].sum()),
                            "applied_env_max_p50_nm": round(float(
                                acc["env_app_max"][:, j].median()), 3),
                            "vel_abs_max_rad_s": round(float(acc["vel_max"][j]), 3),
                            "vel_over_urdf_share": float(acc["vel_over"][j]) / cnt,
                            "vel_limit_rad_s": float(torque_ctx["vel_lim"][j])}
                            for j in range(len(joint_names))}}
                video_extra["torque_audit_d437"] = audit_out
            return {
                **video_extra,
                "n_envs": n,
                "schedule": [{"seconds": s, "command": list(c)} for s, c in schedule],
                "total_steps": total,
                "crossings": {str(d): times(m, ref_step or 0)
                              for d, m in crossed.items()},
                "second_crossing_0p22": times(second_crossed, second_ref or 0),
                "fell": [bool(v) for v in fell.tolist()],
                "contact_loss": [bool(v) for v in contact_loss.tolist()],
                "last_lateral_m": [float(v) for v in last_lateral.tolist()],
                "lateral_at_release_m": (None if lateral_at_release is None else
                                         [float(v) for v in lateral_at_release.tolist()]),
                "airborne_longest_ms": [float(v) * physics_dt * 1000.0
                                        for v in air_burst_max.tolist()],
                "both_contact_share": [float(v) for v in
                                       (both_contact_steps
                                        / max(1, measured_steps)).tolist()],
                "airborne_both_count": airborne_both_total,
                "foot_travel_m": [float(v) for v in foot_travel.tolist()],
                "head_rate_rms": [math.sqrt(float(v) / policy_samples)
                                  for v in head_sq.tolist()],
                "base_speed_mean": [float(v) / policy_samples
                                    for v in speed_sum.tolist()],
                "measured_steps": measured_steps,
                "realised_vy_mean_m_s": (None if not vy_steps
                                         else float(vy_sum.mean()) / vy_steps),
                "realised_vy_steps": vy_steps,
                "realised_vy_signed_per_env_m_s": (
                    None if not vy_steps else
                    [float(v) / vy_steps for v in vy_signed_sum.tolist()]),
                "lateral_signed_at_release_m": (
                    None if lateral_signed_at_release is None else
                    [float(v) for v in lateral_signed_at_release.tolist()]),
                "mid_episode_resets": [int(v) for v in mid_resets.tolist()],
                "safety": {
                    "n_steps": safety_steps,
                    "torque_abs_max_nm": [float(v) for v in torque_max.tolist()],
                    "torque_abs_mean_nm": [float(v) / max(1, safety_steps)
                                           for v in torque_sum.tolist()],
                    "knee_abs_max_rad": [float(v) for v in knee_max.tolist()],
                    "ankle_abs_max_rad": [float(v) for v in ankle_max.tolist()],
                    "root_z_min_m": [float(v) for v in root_z_min.tolist()],
                    "tilt_max_deg": [float(v) for v in tilt_max.tolist()],
                    "soft_limit_violation_share": [
                        float(v) / max(1, safety_steps) for v in limit_steps.tolist()],
                    "hand_torque_abs_max_nm": [float(v) for v in
                                               hand_torque_max.tolist()],
                    "hand_post_clip_excess_max_rad": [
                        float(v) for v in hand_excess_max.tolist()],
                    "hand_clip_step_share": [float(v) / max(1, hand_steps)
                                             for v in hand_clip_hits.tolist()],
                    "hand_steps": hand_steps,
                },
                "command_step_gap": step_gap,
                "samples": samples if sample_quantities else None,
                "switch_gap": gap_here,
                "audit": (None if not audit else {
                    "n_steps": aud_steps,
                    "physics_dt_s": physics_dt,
                    "window_s": aud_steps * physics_dt,
                    "feet": feet,
                    "contact_sensor": {
                        "sensor": "ContactSensorCfg(robot bodies vs ground)",
                        "field": "force_matrix_w",
                        "touch_rule": f"‖force‖ 최대값 > {TOL_N} N",
                        "normal_rule": "force_matrix_w 의 z 성분 합",
                        "threshold_n": TOL_N,
                        "sample_interval_s": physics_dt,
                        "history_length": 1,
                    },
                    "contact_point_model": (
                        "[추정] 접촉점을 발 링크 원점 **바로 아래**(r = (0,0,−h))로 "
                        "잡고 v_c = v_원점 + ω × r 로 구름을 뺐다. 발바닥이 평평히 "
                        "닿아 있을 때 맞고, 발끝·발꿈치로만 서면 지레팔의 수평 "
                        "성분이 빠진다 - 그래서 발 원점 높이와 법선력을 같이 적는다"),
                    "m1_per_foot": {
                        "contact_share": [[float(v) / max(1, aud_steps) for v in row]
                                          for row in aud_contact_steps.tolist()],
                        "lift_count": [[int(v) for v in row]
                                       for row in aud_lift_count.tolist()],
                        "lift_steps": [[int(v) for v in row]
                                       for row in aud_lift_steps.tolist()],
                        "lift_longest_ms": [[float(v) * physics_dt * 1000.0
                                             for v in row]
                                            for row in aud_lift_run_max.tolist()],
                    },
                    "m2_per_foot": {
                        "origin_max_disp_m": [[float(v) for v in row] for row in
                                              aud_origin_disp.tolist()],
                        "origin_path_m": [[float(v) for v in row] for row in
                                          aud_origin_path.tolist()],
                        "contact_slip_path_m": [[float(v) for v in row] for row in
                                                aud_slip_path.tolist()],
                        "rolling_path_m": [[float(v) for v in row] for row in
                                           aud_roll_path.tolist()],
                        "slip_net_vec_m": [[[float(c) for c in foot] for foot in row]
                                           for row in aud_slip_vec.tolist()],
                        "slip_speed_max_m_s": [[float(v) for v in row] for row in
                                               aud_slip_max.tolist()],
                        "normal_force_mean_n": [[float(v) / max(1, aud_steps)
                                                 for v in row]
                                                for row in aud_fz_sum.tolist()],
                        "normal_force_min_n": [[float(v) for v in row] for row in
                                               aud_fz_min.tolist()],
                        "foot_height_mean_m": [[float(v) / max(1, aud_steps)
                                                for v in row]
                                               for row in aud_height_sum.tolist()],
                    },
                    "m3_joints": {
                        "joint_names": joint_names,
                        "vel_rms_rad_s": [[math.sqrt(float(v) / max(1, aud_steps))
                                           for v in row]
                                          for row in aud_jvel_sq.tolist()],
                        "vel_sign_changes": [[int(v) for v in row]
                                             for row in aud_jvel_sign.tolist()],
                        "pos_range_rad": [[float(hi) - float(lo) for hi, lo in
                                           zip(hrow, lrow)]
                                          for hrow, lrow in zip(
                                              aud_jpos_max.tolist(),
                                              aud_jpos_min.tolist())],
                    },
                    "m4_base": {
                        "path_m": [float(v) for v in aud_base_path.tolist()],
                        "net_vec_m": [[float(c) for c in row]
                                      for row in aud_base_vec.tolist()],
                        "net_disp_m": (None if aud_root_base is None else [
                            float(v) for v in torch.linalg.norm(
                                _as_torch(robot.data.root_pos_w)[:, :2]
                                - aud_root_base, dim=-1).tolist()]),
                        "ang_vel_rms_rad_s": [math.sqrt(float(v) / max(1, aud_steps))
                                              for v in aud_base_ang_sq.tolist()],
                        "ang_vel_max_rad_s": [float(v) for v in
                                              aud_base_ang_max.tolist()],
                        "tilt_mean_deg": [float(v) / max(1, aud_steps)
                                          for v in aud_tilt_sum.tolist()],
                    },
                    "traces": {str(k): v for k, v in aud_traces.items()},
                }),
                "snapshot": (None if (post_reset is None and end_state is None
                                      and restore_record is None
                                      and single_record is None) else {
                    "post_reset": post_reset,
                    "end": end_state,
                    "restore": restore_record,
                    "single_reset": single_record,
                    "pre_write": pre_write,
                    "note": ("[확실] `post_reset`은 리셋 **직후**(복원 팔은 복원 "
                             "뒤) 상태이고 `end`는 관찰 끝 시각의 상태다. 사원수는 "
                             "이 판의 규약인 (x, y, z, w)로 **읽은 그대로** 적었다"),
                }),
                "e1": (None if e1_accs is None else {
                    "physics_dt_s": physics_dt,
                    "total_s": total * physics_dt,
                    "feet": feet,
                    "windows": [acc.payload() for acc in e1_accs],
                    "contact_sensor": {
                        "sensor": "ContactSensorCfg(robot bodies vs ground)",
                        "field": "force_matrix_w",
                        "touch_rule": f"‖force‖ 최대값 > {TOL_N} N",
                        "threshold_n": TOL_N,
                        "sample_interval_s": physics_dt,
                        "history_length": 1,
                    },
                    "contact_point_model": (
                        "[추정] D424와 **같은 식**이다 - 접촉점을 발 링크 원점 "
                        "바로 아래(r = (0,0,−h))로 잡고 v_c = v_원점 + ω × r로 "
                        "구름을 뺐다"),
                    "bins": (None if e1_bins is None else {
                        "bin_s": float(e1_bin_s),
                        "n_bins": nbins,
                        "steps_per_bin": [int(v) for v in e1_bin_steps.tolist()],
                        "feet_reduction": ("[확실] 발 관련 구간값은 두 발의 "
                                           "**평균**이다"),
                        "values": {key: [[round(float(v), 9) for v in row]
                                         for row in tensor.tolist()]
                                   for key, tensor in e1_bins.items()},
                        "note": ("[확실] `*_path_m`과 `both_contact`는 구간 안의 "
                                 "**합**이다 - 비율·속도로 바꿀 때 "
                                 "`steps_per_bin`으로 나눈다"),
                    }),
                }),
            }

        if "settle" in stages:
            print("[f4] settle - 명령 0으로 정지 도달 시각", flush=True)
            rows["settle"] = run([(float(args.seconds), (0.0, 0.0, 0.0))],
                                 collect_from=0, sample_quantities=True)
        if "stand30" in stages:
            print(f"[f4] stand30 - {SETTLE_S} s 안정 뒤 {args.stand_seconds} s 정지 창", flush=True)
            rows["stand30"] = run([(SETTLE_S, (0.0, 0.0, 0.0)),
                                   (float(args.stand_seconds), (0.0, 0.0, 0.0))],
                                  collect_from=1,
                                  audit=bool(args.stand_audit),
                                  audit_envs=audit_envs)
        if "stand60" in stages:
            from scripts import f4_stand_e1 as e1m

            specs = e1m.window_steps(e1_windows, physics_dt,
                                     float(args.e1_total_s))
            # **시뮬레이터를 더 돌리기 전에** 에피소드가 관찰을 덮는지 본다
            bad = e1m.episode_problems(
                float(args.e1_total_s),
                float(setup["episode_length_s_effective"]))
            if bad:
                raise SystemExit("E-1 조건에 흠이 있다 - 멈춘다:\n  "
                                 + "\n  ".join(bad))
            setup["e1"] = {
                "total_s": float(args.e1_total_s),
                "bin_s": float(args.e1_bin_s),
                "windows": specs,
                "registered_windows": not bool(args.e1_windows),
                "note": setup_e1_note,
                "drift_rates_mm_s": e1m.window_drift_rates(e1_windows),
            }
            print(f"[f4] stand60 - 명령 0으로 {args.e1_total_s} s · 창 "
                  + " · ".join(f"{s['id']} {s['t0_s']}~{s['t1_s']} s"
                               for s in specs), flush=True)
            # ---- E-3 조건 대조 (D426 §3) - GPU를 더 쓰기 **전에** 멈춘다 ---- #
            if args.stand_snapshot or init_pose is not None:
                from scripts import f4_init_pose as ipm

                bad = ipm.condition_problems(
                    episode_length_s=float(setup["episode_length_s_effective"]),
                    total_s=float(args.e1_total_s),
                    hand_clip=str(args.hand_clip),
                    checkpoint_sha256=str(setup.get("checkpoint_sha256")),
                    seed=int(args.seed))
                if bad:
                    raise SystemExit("E-3 조건에 흠이 있다 - 멈춘다:\n  "
                                     + "\n  ".join(bad))
                setup["e3_condition_gate"] = "통과 (조건 대조 D426 §3)"
            restore_rows = None
            pose_reset = _pose_reset_from(init_pose)
            if init_pose is not None and init_pose["mode"] == "per_env":
                restore_rows = init_pose["snapshot"]
                if int(restore_rows.get("n_envs") or 0) != int(args.num_envs):
                    raise SystemExit(
                        f"복원 스냅샷의 환경 수 {restore_rows.get('n_envs')}가 "
                        f"이번 실행의 {args.num_envs}와 다르다 - 멈춘다")
            rows["stand60"] = run([(float(args.e1_total_s), (0.0, 0.0, 0.0))],
                                  collect_from=0, e1_specs=specs,
                                  e1_bin_s=float(args.e1_bin_s),
                                  snapshot=bool(args.stand_snapshot),
                                  restore=restore_rows, pose_reset=pose_reset)
        if "dodge" in stages:
            for sign, side in ((1.0, "left"), (-1.0, "right")):
                print(f"[f4] dodge_{side} - 명령 {sign * max_vy} m/s", flush=True)
                rows[f"dodge_{side}"] = run(
                    [(settle_s, (0.0, 0.0, 0.0)),
                     (DRIVE_S, (0.0, sign * max_vy, 0.0)),
                     (RELEASE_S, (0.0, 0.0, 0.0))],
                    ref_segment=1, collect_from=2, sample_quantities=True)
        if "stand_dodge_stand" in stages:
            # D430 - STAND 3 s → DODGE 1.5 s → STAND 30 s. 행은 `dodge_left/right`로 둬서
            # `summarise`가 D421과 **같은 정의**로 첫 2 cm · 0.22/0.37 m · 복귀를 낸다.
            from scripts import f4_stand_e1 as e1m

            sds_specs = e1m.window_steps(SDS_WINDOWS, physics_dt, SDS_TOTAL_S)
            bad = e1m.episode_problems(SDS_TOTAL_S,
                                       float(setup["episode_length_s_effective"]))
            if bad:
                raise SystemExit("D430 에피소드가 관찰을 덮지 않는다 - 멈춘다:\n  "
                                 + "\n  ".join(bad))
            from scripts import f4_init_pose as ipm

            bad = ipm.condition_problems(
                episode_length_s=float(setup["episode_length_s_effective"]),
                total_s=SDS_TOTAL_S, hand_clip=str(args.hand_clip),
                checkpoint_sha256=str(setup.get("checkpoint_sha256")),
                seed=int(args.seed))
            if bad:
                raise SystemExit("D430 조건에 흠이 있다 - 멈춘다:\n  " + "\n  ".join(bad))
            setup["sds"] = {"pre_s": SDS_PRE_S, "drive_s": SDS_DRIVE_S,
                            "post_s": SDS_POST_S, "total_s": SDS_TOTAL_S,
                            "max_vy_m_s": max_vy, "windows": sds_specs,
                            "registered": "D430"}
            sds_pose = _pose_reset_from(init_pose)
            for sign, side in ((1.0, "left"), (-1.0, "right")):
                print(f"[f4] stand_dodge_stand_{side} - {SDS_PRE_S} s 정지 → "
                      f"{sign * max_vy} m/s {SDS_DRIVE_S} s → {SDS_POST_S} s 정지",
                      flush=True)
                rows[f"dodge_{side}"] = run(
                    [(SDS_PRE_S, (0.0, 0.0, 0.0)),
                     (SDS_DRIVE_S, (0.0, sign * max_vy, 0.0)),
                     (SDS_POST_S, (0.0, 0.0, 0.0))],
                    ref_segment=1, collect_from=2, sample_quantities=True,
                    e1_specs=sds_specs, e1_bin_s=1.0,
                    snapshot=bool(args.stand_snapshot), pose_reset=sds_pose,
                    video=(None if video_cfg is None
                           else {"side": side, "sign": sign}))
                # 환경별 복귀 시각 (명령 해제부터, 0.5 s 창 네 조건) - 짝 비교에 쓴다
                rec = []
                for sample in (rows[f"dodge_{side}"].get("samples") or []):
                    try:
                        rec.append(f1.first_standing_time(sample, sample_dt))
                    except ValueError:
                        rec.append(None)
                rows[f"dodge_{side}"]["recovery_s_per_env"] = rec
        if "reversal" in stages:
            print("[f4] reversal - 좌 → 우 급전환", flush=True)
            rows["reversal"] = run(
                [(settle_s, (0.0, 0.0, 0.0)),
                 (DRIVE_S, (0.0, max_vy, 0.0)),
                 (DRIVE_S, (0.0, -max_vy, 0.0))],
                ref_segment=1, second_ref_segment=2)

        payload = {"stage": "f4_stand_dodge_eval", "setup": setup, "rows": {}}
        # ---- 판정과 요약은 **시뮬레이터 밖의 순수 함수**가 한다 ------------- #
        payload["rows"] = {k: {kk: vv for kk, vv in v.items()
                               if kk not in ("samples", "audit", "e1",
                                             "snapshot")}
                           for k, v in rows.items()}
        snapshot_block = (rows.get("stand60") or {}).get("snapshot")
        if snapshot_block:
            payload["stand_snapshot"] = snapshot_block
        if args.stand_e1:
            payload["stand_e1"] = (rows.get("stand60") or {}).get("e1")
        if "stand_dodge_stand" in stages:
            payload["sds"] = {side: {"e1": (rows.get(f"dodge_{side}") or {}).get("e1"),
                                     "snapshot": (rows.get(f"dodge_{side}") or {}).get(
                                         "snapshot")}
                              for side in ("left", "right")}
        if args.stand_audit:
            payload["stand_audit"] = (rows.get("stand30") or {}).get("audit")
            payload["stand_audit_envs"] = list(audit_envs)
        payload["metrics"] = summarise(rows, f1, f4, sample_dt, settle_s)
        payload["switch"] = ({"per_stage": {k: v["switch_gap"] for k, v in rows.items()
                                            if v.get("switch_gap")},
                              "note": ("[확실] 같은 관측에서 두 정책의 행동 차를 관절 "
                                       "목표각(rad)으로 적은 것이다. 합격·불합격을 "
                                       "정하지 않는다 (D405 ㄷ)")}
                             if stand_policy is not None else None)
        payload["runtime_s"] = round(time.monotonic() - started, 1)
        payload["metric_contract_problems"] = f4.report_problems(payload["metrics"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                       default=str) + "\n", encoding="utf-8")
        env.close()

    print(f"[f4] -> {out_path}")
    print(json.dumps({g: {k: {"median": c.get("median"), "p95": c.get("p95"),
                              "fail_rate": c.get("fail_rate")}
                          for k, c in cells.items() if isinstance(c, dict)}
                      for g, cells in payload["metrics"].items()
                      if not g.startswith("_")},
                     indent=1, ensure_ascii=False))
    if payload["metric_contract_problems"]:
        print("[f4] 지표 계약 문제:", payload["metric_contract_problems"])
    return 0


def safety_block(dodges, stand, f4) -> dict:
    """지시서 6절의 안전성 점검. **회피 구간**의 값을 쓴다 - 거기가 가장 험하다.

    `command_step_gap_*`은 환경 평균의 관절별 차에서 나온 **단일 값**이므로 분포가 아니다.
    그래도 계약을 맞추려고 같은 꼴로 담는다(단계 수가 표본 수다).
    """
    def pooled(key):
        out = []
        for row in dodges:
            block = row.get("safety") or {}
            out.extend(block.get(key) or [])
        return out

    gaps_legs, gaps_all = [], []
    for row in dodges:
        gap = row.get("command_step_gap")
        if gap:
            gaps_legs.append(gap.get("l_inf_rad_legs_only"))
            gaps_all.append(gap.get("l_inf_rad"))
    block = {
        "torque_abs_max_nm": f4.distribution(pooled("torque_abs_max_nm")),
        "torque_abs_mean_nm": f4.distribution(pooled("torque_abs_mean_nm")),
        "knee_abs_max_rad": f4.distribution(pooled("knee_abs_max_rad")),
        "ankle_abs_max_rad": f4.distribution(pooled("ankle_abs_max_rad")),
        "root_z_min_m": f4.distribution(pooled("root_z_min_m")),
        "tilt_max_deg": f4.distribution(pooled("tilt_max_deg")),
        "soft_limit_violation_share": f4.distribution(
            pooled("soft_limit_violation_share")),
        "command_step_gap_legs_rad": f4.distribution(gaps_legs),
        "command_step_gap_all_rad": f4.distribution(gaps_all),
    }
    # 등록 기준 ⑥(자세 한계)을 **그 자리에서** 대조한다 - 바꾸지 않는다
    knee = block["knee_abs_max_rad"]["max"]
    root = block["root_z_min_m"]["min"]
    tilt = block["tilt_max_deg"]["max"]
    block["posture_problems"] = f4.posture_problems(knee, root, tilt)
    block["posture_limits"] = dict(f4.POSTURE_LIMITS)
    block["note"] = ("[확실] 회피 구간(명령 시점부터)의 값이다. 정지 구간의 토크·자세는 "
                     "`rows.stand30.safety`에 따로 있다. `command_step_gap_*`은 명령이 "
                     "바뀐 추론과 다음 추론의 행동 차를 관절 목표각(rad)으로 바꾼 것이다")
    return block


def summarise(rows, f1, f4, sample_dt: float, settle_s: float) -> dict:
    """모은 표본을 **여덟 묶음**으로 접는다. 실패는 분모에 남는다 (규칙 5)."""
    stand = rows.get("stand30") or {}
    settle = rows.get("settle") or {}
    dodges = [rows[k] for k in ("dodge_left", "dodge_right") if k in rows]
    reversal = rows.get("reversal") or {}

    def pooled(key):
        out = []
        for row in dodges:
            out.extend(row.get(key) or [])
        return out

    # 정지 도달 시각 (창 0.5 s · 네 조건) - 순수 함수가 판정한다
    first_standing = []
    if settle.get("samples"):
        for sample in settle["samples"]:
            first_standing.append(f1.first_standing_time(sample, sample_dt))
    # 회피 뒤 복귀: 명령을 끊은 뒤 모은 표본에서 첫 정지 창
    recovery = []
    for row in dodges:
        for sample in (row.get("samples") or []):
            try:
                recovery.append(f1.first_standing_time(sample, sample_dt))
            except ValueError:
                recovery.append(None)

    clear_keys = [str(d) for d in f4.CLEAR_DISTANCES_M]
    first_move_key = str(0.02)
    metrics = {
        "정지": {
            "foot_contact_keep_rate": f4.distribution(stand.get("both_contact_share")
                                                      or []),
            "foot_travel_m": f4.distribution(stand.get("foot_travel_m") or []),
        },
        "자세": {
            "base_speed_m_s": f4.distribution(stand.get("base_speed_mean") or []),
            "head_rate_rms_rad_s": f4.distribution(stand.get("head_rate_rms") or []),
        },
        "반응": {
            "alarm_to_first_command_s": dict(
                f4.distribution([]),
                reason=("[확실] 이 판에는 경보가 없다 - 경보 → 첫 명령은 상위층의 "
                        "성질이므로 공과 감지기가 있는 판(f3_env의 first_cmd_step)에서 "
                        "잰다. 여기서는 명령 시점을 기준점으로 쓴다")),
        },
        "초기 이동": {
            "first_command_to_2cm_s": f4.distribution(
                [t for row in dodges
                 for t in ((row.get("crossings") or {}).get(first_move_key) or [])]),
        },
        "회피": {
            f"clear_{k.replace('.', 'p')}_s": f4.distribution(
                [t for row in dodges
                 for t in ((row.get("crossings") or {}).get(k) or [])])
            for k in clear_keys
        },
        "균형": {
            "fall_rate": f4.distribution([1.0 if v else 0.0 for v in pooled("fell")]),
            "contact_loss_rate": f4.distribution(
                [1.0 if v else 0.0 for v in pooled("contact_loss")]),
            "reversal_fall_rate": f4.distribution(
                [1.0 if v else 0.0 for v in (reversal.get("fell") or [])]),
        },
        "복귀": {
            "recovery_to_standstill_s": f4.distribution(recovery),
        },
        "안전": safety_block(dodges, stand, f4),
        "종합": {
            "avoid_rate": dict(
                f4.distribution([]),
                reason=("[확실] 공이 필요하다 - 이 판은 몸만 잰다. 회피율은 공·감지기가 "
                        "있는 폐루프에서 잰다")),
            "false_alarm_travel_m": f4.distribution(pooled("lateral_at_release_m")),
            "coast_after_release_m": f4.distribution(
                [abs(float(a) - float(b)) for row in dodges
                 for a, b in zip(row.get("last_lateral_m") or [],
                                 row.get("lateral_at_release_m") or [])]),
        },
    }
    metrics["정지"]["standstill_reached_s"] = f4.distribution(first_standing)
    metrics["균형"]["reversal_clear_0p22_s"] = f4.distribution(
        reversal.get("second_crossing_0p22") or [])
    metrics["균형"]["airborne_longest_ms"] = f4.distribution(
        pooled("airborne_longest_ms"))
    metrics["_note"] = {
        "false_alarm_travel_m": ("[확실] 공 없이 회피 명령을 낸 뒤 **명령을 끊는 "
                                 "순간**의 변위다 - 헛경보 한 번이 치르는 몫으로 읽는다. "
                                 f"명령을 {DRIVE_S} s 쥐고 있었으므로 그 길이에 비례해 "
                                 "커진다 - 다른 유지 시간과 바로 견주지 않는다"),
        "coast_after_release_m": ("[확실] 명령을 끊은 뒤 더 밀려 나간 거리 - 멈추는 데 "
                                  "드는 몫이다"),
        "airborne_longest_ms": ("[확실] 동시 공중의 **가장 긴 한 구간**. 걸음의 비행 상은 "
                                "당연하므로 접촉 손실 여부보다 이 길이를 읽는다"),
        "standstill_reached_s": ("[확실] 리셋 뒤 네 조건이 0.5 s 연속 만족되기 시작한 "
                                 "시각. 끝까지 없으면 실패로 분모에 남는다"),
        "recovery_to_standstill_s": ("[확실] 명령을 끊은 시점부터 같은 네 조건으로 "
                                     "돌아오기까지. 돌아오지 못하면 실패다"),
        "settle_s_used": settle_s,
    }
    return metrics


if __name__ == "__main__":
    raise SystemExit(main())
