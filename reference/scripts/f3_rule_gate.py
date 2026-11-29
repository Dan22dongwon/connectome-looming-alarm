"""감지기 학습 전 관문 (D160) — **사람 규칙**을 감지기마다 실제 폐루프로 돌린다.

왜: 지금의 규칙 기준점 0.925는 **정답 신호**로 돌린 값이다(D135). 감지기 입력의
상한은 그보다 낮을 수밖에 없다 - 경보가 늦거나 없거나 방향이 틀리면 **규칙 자체가**
손해를 본다. 그 상한을 입력마다 재 두고, 같은 규칙을 **대리 신호**로 돌린 값과 맞대
대리 분포의 충실도를 확인한다.

기준 (D160, 실행 전 커밋):

1. **(가) 학습 자격** — 폐루프 규칙 회피율이 하한 ⑤b보다 **구간 비중첩으로 높아야**
   그 입력을 학습한다. 못 넘으면 학습하지 않고 결과로 보고한다.
2. **(나) 대리 분포 충실도** — 대리 신호로 돌린 규칙 값과 폐루프 값의 95 % 구간이
   **겹쳐야** 그 대리 분포로 학습한다. 비중첩이면 표집 규칙을 고치고 다시 잰다.

학습은 하지 않는다(규칙 정책 그대로). 하위 제어기는 동결이고(D84) 설정은 학습과 같다.
GPU를 쓰므로 **①·⑤ 배치의 일시정지 지점**에서 돌린다(D165).

    OMNI_KIT_ACCEPT_EULA=yes <LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python \
        scripts/f3_rule_gate.py --detectors circuit_pattern,circuit_gf \
        --num_envs 32 --episodes 32
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: 관문 8차에서 측정한 하한 ⑤b (`results/f3_gate/f3_gate8_constant_silent.json`)
FLOOR_AVOID = 0.0018
FLOOR_CI = (0.0007, 0.0045)


MAIN_RECORDS = PROJECT_ROOT / "reports" / "f3_closed_loop_records.json"


def guard_dump_path(dump_path, *, allow_main: bool = False) -> None:
    """**이미 있는** 주 기록 파일을 덮어쓰지 못하게 막는다 (D200 · 2026-10-27 결함).

    왜 막는가 `[확실]`: `reports/f3_closed_loop_records.json`은 2단계 학습과
    폐루프 ⓐ가 읽는 **대리 표의 원본**(사람 규칙 폐루프 5,941줄 · 감지기 다섯)이다.
    이 기본 경로로 판독 하나를 돌리면 그 표가 **그 판독의 줄로 덮인다** -
    되살리려면 관문을 다시 돌려야 한다(약 51분).

    왜 **모든 실행**에서 보는가 `[확실]`: 예전 수비는 "등록되지 않은 판독"일
    때만 불렸다. 그래서 ⑥(등록된 감지기)으로 **녹화**를 한 번 돌린 것이 그 표를
    2,344줄로 덮었다(2026-10-27 10:14Z). 되살릴 수 있었던 것은 `results/`에
    git으로 보존된 사본 덕이지 수비 덕이 아니다. 같은 자리에서 두 번 덮였으므로
    이제 **판독 종류와 무관하게** 막고, 일부러 덮으려면 `--overwrite-main-records`로
    **명시**해야 한다(등록된 관문 실행이 그 경우다).
    """
    if not dump_path or Path(dump_path).resolve() != MAIN_RECORDS.resolve():
        return
    if allow_main or not MAIN_RECORDS.exists():
        return
    raise SystemExit(
        f"이미 있는 주 기록 파일을 **덮어쓸 수 없다**: {MAIN_RECORDS}\n"
        f"  이 파일은 2단계 학습·폐루프 ⓐ가 읽는 대리 표의 원본이다 "
        f"(사람 규칙 폐루프 · 감지기 다섯).\n"
        f"  --dump-closed-loop reports/f3_spec/records_<판독>.json 처럼 "
        f"따로 지정한다.\n"
        f"  일부러 다시 만드는 관문 실행이면 --overwrite-main-records를 붙인다")


def verdict(avoid_rate: float, ci, *, floor_ci=FLOOR_CI) -> dict:
    """(가) 학습 자격: 하한보다 **구간 비중첩으로 높아야** 한다."""
    low, high = float(ci[0]), float(ci[1])
    above = low > float(floor_ci[1])
    return {"avoid_rate": round(float(avoid_rate), 4), "ci95": [round(low, 4),
                                                                round(high, 4)],
            "floor_ci95": [float(floor_ci[0]), float(floor_ci[1])],
            "qualifies": bool(above),
            "reason": ("하한 구간보다 위로 비중첩" if above
                       else "하한 구간과 겹치거나 아래다 - 이 신호로는 과제가 지탱되지 "
                            "않는다(학습하지 않고 결과로 보고한다)")}


def fidelity(closed_loop: dict, surrogate: dict) -> dict:
    """(나) 충실도: 두 구간이 **겹쳐야** 그 대리 분포를 쓴다."""
    a, b = closed_loop["ci95"], surrogate["ci95"]
    overlap = not (b[0] > a[1] or a[0] > b[1])
    return {"closed_loop": closed_loop["avoid_rate"], "surrogate": surrogate["avoid_rate"],
            "ci95_closed_loop": a, "ci95_surrogate": b, "overlap": bool(overlap),
            "verdict": ("대리 분포를 쓴다" if overlap
                        else "비중첩 - 표집 규칙을 고치고 다시 잰 뒤 학습을 시작한다")}


def plan_start_for(starts, detector: str, n_envs: int) -> list[int]:
    """감지기의 환경별 시작 계획 번호. 없으면 0 (D314: 감지기마다 처음부터)."""
    table = (starts or {}).get(detector) or {}
    return [int(table.get(str(e), table.get(e, 0))) for e in range(int(n_envs))]


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="감지기 학습 전 관문 (D160)")
    parser.add_argument("--detectors",
                        default="circuit_pattern,circuit_gf,circuit_shuffled,"
                                "engineered,ttc_integrator")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=32,
                        help="환경당 에피소드 창 수 (공 수는 절반 비율로 정해진다, D99)")
    parser.add_argument("--surrogate", default="on",
                        help="같은 규칙을 대리 신호로도 돌린다 (D160 기준 (나))")
    parser.add_argument("--surrogate-variants", dest="surrogate_variants",
                        default="full",
                        help="대리 변형 목록 (full·no_fa·perfect_direction·no_miss). "
                             "간격이 어디서 오는지 가르는 **진단**이고 학습에는 "
                             "`full`만 쓴다")
    parser.add_argument("--clip-records", dest="clip_records",
                        default=str(PROJECT_ROOT / "reports" / "f3_clip_records.json"))
    parser.add_argument("--timing", default=None,
                        help="경보 임계값을 읽을 자료 × 판독 파일. **적지 않으면 "
                             "등록된 다섯 감지기는 거부된다**(D206 가드): 등록 보정은 "
                             "reports/f3_alarm_timing_coincide.json이고 "
                             "reports/f3_alarm_timing.json은 재촬영 전 보정이다")
    parser.add_argument("--readout-report", dest="readout_report", default=None,
                        help="D200 판독의 해독기·보정값 파일 (기본값은 "
                             "reports/f3_gf_readouts.json = 재촬영 전 캡처로 보정한 "
                             "1단계 적합. 등록 보정으로 다시 적합한 것은 "
                             "reports/f3_gf_readouts_coincide.json, D208)")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--speed", type=float, default=None)
    parser.add_argument("--distance", type=float, default=None)
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--textured_floor", action="store_true")
    parser.add_argument("--env_spacing", type=float, default=None)
    parser.add_argument("--seconds", type=float, default=1000.0)
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--action-mode", dest="action_mode", default="discrete3")
    parser.add_argument("--action-hold", dest="action_hold", type=int, default=1)
    parser.add_argument("--lead-aim", dest="lead_aim", default="on")
    parser.add_argument("--aim-noise", dest="aim_noise", type=float, default=None)
    #: 실험 C의 칸 (D270): 조준을 **오프셋**으로 고정한다. 등록된 값만 받는다 - D302에서
    #: 필요 변위를 오프셋 자리에 넣어 실험 A의 18칸을 버린 적이 있다.
    parser.add_argument("--fixed-aim", dest="fixed_aim", type=float, default=None,
                        help="조준 오프셋 (D238: 0 · 0.10 · 0.15 · 0.20). 생략하면 표집")
    parser.add_argument("--paired", action="store_true",
                        help="짝 에피소드 (D263) - 2차는 켠다")
    #: D314·D318: 감지기마다 짝 계획 번호를 **처음부터** 다시 센다. 이 파일을 주면
    #: {감지기: {환경: 시작 번호}}로 시작 자리를 정한다 (원 실행의 장면 묶음 재현).
    parser.add_argument("--plan-start", dest="plan_start", default=None,
                        help="감지기별·환경별 시작 계획 번호 JSON (생략: 모두 0)")
    #: 보조 판독 (D295): **로봇 보정 캡처로 적합한** 해독기를 쓸 때만 적는다.
    #: 생략하면 등록 해독기(dev 적합, D162)다 - 주 판독은 바뀌지 않는다.
    parser.add_argument("--alarm-decoders", dest="alarm_decoders", default=None,
                        help="경보 확률 해독기 파일 (생략: 등록 dev 적합)")
    parser.add_argument("--decoders", default=None,
                        help="방향 해독기 파일 (생략: 등록 dev 적합)")
    parser.add_argument("--reward-timing", dest="reward_timing", default="per_step")
    parser.add_argument("--shaping", dest="shaping", default="on")
    parser.add_argument("--pilot-config", dest="pilot_config",
                        default=str(PROJECT_ROOT / "configs" / "F3_connectome.yaml"))
    parser.add_argument("--dump-closed-loop", dest="dump_closed_loop",
                        default=str(PROJECT_ROOT / "reports"
                                    / "f3_closed_loop_records.json"),
                        help="폐루프에서 경보가 켜진 순간의 **에피소드별 기록**. "
                             "클립별 기록과 같은 꼴이라 **반응을 포함한** 대리 표를 "
                             "만들 수 있다")
    parser.add_argument("--closed-loop", dest="closed_loop", default="on",
                        help="실제 감지기 폐루프를 돌린다. `off`면 **앞선 실행의 줄을 "
                             "그대로 쓰고** 대리 쪽만 다시 돌린다(D173의 재구성 재측정) "
                             "- 그때는 `--previous`가 필요하다")
    parser.add_argument("--previous", default=None,
                        help="앞선 관문 결과 JSON (`--closed-loop off`일 때 폐루프 "
                             "줄의 출처)")
    parser.add_argument("--record", default="off",
                        help="장면을 녹화한다 (D179). 3인칭 카메라가 하나 더 붙는다")
    parser.add_argument("--record-envs", dest="record_envs", type=int, default=4,
                        help="녹화에 담을 환경 수 (앞에서 N개) - 기억을 아낀다")
    parser.add_argument("--record-dir", dest="record_dir", default=None,
                        help="영상 폴더 (기본값 reports/video/f3, git 제외)")
    #: 주 기록 파일을 **일부러** 다시 만드는 관문 실행만 이것을 붙인다
    parser.add_argument("--overwrite-main-records", dest="overwrite_main_records",
                        action="store_true",
                        help="reports/f3_closed_loop_records.json을 덮어쓴다 "
                             "(등록된 관문 실행용)")
    #: (c)2 신호 바꿔치기 팔 (D216). 정답 주입은 `src/eval/` 안에서만 한다(규칙 3).
    parser.add_argument("--swap-arm", dest="swap_arm", default=None,
                        help="A·B·C 중 하나 - (c)2 신호 바꿔치기 (D216)")
    #: D402 실행 전 조건 대조. 어긋난 채로 돌려야 하면 **까닭을 적어야** 지나간다.
    parser.add_argument("--accept-condition-mismatch", dest="accept_mismatch",
                        default=None,
                        help="실행 조건이 설정과 달라도 돌린다 - 까닭을 문장으로 적는다 "
                             "(기록에 남는다, D402)")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_rule_gate.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    args.plain_floor = not args.textured_floor

    import numpy as np

    from scripts import f1_logic as f1
    from scripts import f3_closed_loop as cl
    from scripts import f3_imitate as imitate
    from scripts import f3_logic as f3
    from scripts import f3_surrogate as sur
    from scripts import p1_logic as p1
    from scripts.f1_logic import _wilson
    from scripts.f3_smoke import build
    from scripts.f3_train import aggregate, evaluate
    from scripts.p1_env_check import POLICIES

    detectors = [d for d in args.detectors.split(",") if d]
    run_closed_loop = str(args.closed_loop).lower() == "on"
    previous_rows: dict[str, dict] = {}
    if not run_closed_loop:
        if not args.previous:
            raise SystemExit("--closed-loop off에는 --previous <앞선 관문 JSON>이 필요하다")
        payload_before = json.loads(Path(args.previous).read_text(encoding="utf-8"))
        previous_rows = {str(r.get("detector")): r for r in payload_before.get("rows", [])
                         if r.get("signal") == "폐루프 (실제 감지기)"}
        missing = [d for d in detectors if d not in previous_rows]
        if missing:
            # 규칙 5: 없는 줄을 0으로 바꾸지 않는다 - 멈추고 무엇이 없는지 적는다
            raise SystemExit(f"앞선 실행에 폐루프 줄이 없다: {missing}")
    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
    env_cfg.scene.head_cam = cl.head_camera_cfg(f3.POLICY_DT_S)
    recording = str(args.record).lower() == "on"
    if recording:
        # 3인칭은 **녹화용 센서**다 - 감지기는 머리 카메라만 본다 (D179)
        env_cfg.scene.third_cam = cl.third_person_camera_cfg(f3.POLICY_DT_S)
    setup["camera"] = {"width": 160, "height": 120, "fps": round(1.0 / f3.POLICY_DT_S, 1),
                       "mount": "매 정책 스텝 수동 포즈 (D96)"}
    # 해독기는 **작업자 쪽에서** 읽는다. 여기서는 있는지만 확인한다.
    for needed in ("f3_alarm_decoders.json", "f3_decoders.json"):
        if not (PROJECT_ROOT / "reports" / needed).is_file():
            raise SystemExit(f"해독기 파일이 없다: reports/{needed}")
    # D200 판독은 해독기·임계값이 **다른 파일**에 있다 - 없으면 작업자가 뜬 뒤에
    # 죽으므로 여기서 먼저 멈춘다
    if [d for d in detectors if d not in cl.DETECTORS]:
        if not cl.SPECIFICITY_REPORT.is_file():
            raise SystemExit(f"D200 판독 보고서가 없다: {cl.SPECIFICITY_REPORT} "
                             f"(scripts/f3_gf_specificity.py를 먼저 돌린다)")
    # 수비는 **모든 실행**에서 본다 - 분기 안에 두었다가 ⑥ 녹화가 주 기록 파일을
    # 덮었다 (2026-10-27). 시뮬레이터를 띄우기 **전에** 멈춘다.
    guard_dump_path(args.dump_closed_loop,
                    allow_main=bool(args.overwrite_main_records))
    swap_arm = None if args.swap_arm is None else str(args.swap_arm).upper()
    if swap_arm is not None:
        # 바꿔치기는 **eval 경계 안**에서만 만든다 (CLAUDE.md 규칙 3)
        from src.eval.f3_signal_swap import ARM_INNER_READOUT, ARMS

        if swap_arm not in ARM_INNER_READOUT:
            raise SystemExit(f"모르는 바꿔치기 팔: {args.swap_arm!r} (후보 {ARMS})")
        if len(detectors) != 1:
            raise SystemExit("바꿔치기 팔은 판독 **하나**로 돌린다 "
                             f"(받은 것: {detectors})")
        want = ARM_INNER_READOUT[swap_arm]
        if detectors[0] != want:
            raise SystemExit(f"팔 {swap_arm}의 안쪽 판독은 {want}다 (D216) - "
                             f"받은 것: {detectors[0]}")
    # D402: **시뮬레이터를 띄우기 전에** 실행 조건을 설정과 맞댄다. D400(폐루프가
    # 설정 기본값 v1을 읽는데 논문은 v5로 적혀 있었다)이 실행 때 아무것도 멈추지
    # 않았기 때문에 뒤늦게 드러났다 - 같은 일이 생기면 여기서 GPU를 쓰기 전에 멈춘다.
    from src import manifest as mf

    from scripts import run_preflight as pre

    f3_config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
    detail = pre.control_detail(f3_config)
    pre_controller = str(detail.get("low_level_controller") or "")
    pre_checkpoint = p1.resolve_checkpoint(
        args.checkpoint, detail.get("low_level_checkpoint")
        or POLICIES[args.policy]["checkpoint"])
    pre_digest = (mf.sha256_file(Path(pre_checkpoint))
                  if Path(pre_checkpoint).is_file() else None)
    pre_capture = pre.readout_capture_dir(args.readout_report or cl.SPECIFICITY_REPORT)
    setup["preflight"] = {
        "controller": pre_controller, "checkpoint_sha256": pre_digest,
        "dodge_command_m_s": f3.dodge_command_m_s(pre_controller),
        "camera_pitch_correction_deg": pre.RULE_GATE_PITCH_DEG,
        "calibration_capture_dir": pre_capture,
        "calibration_capture_controller": pre.capture_controller(pre_capture, f3_config),
        "accepted_mismatch": args.accept_mismatch,
    }
    setup["preflight"]["problems"] = pre.preflight(
        f3_config, strict=args.accept_mismatch is None,
        controller=pre_controller, checkpoint_sha256=pre_digest,
        dodge_command_m_s=f3.dodge_command_m_s(pre_controller),
        camera_pitch_correction_deg=pre.RULE_GATE_PITCH_DEG,
        capture_dir=pre_capture)
    started = time.monotonic()

    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        import torch
        from isaaclab.utils.math import quat_apply, quat_mul

        import isaaclab_tasks  # noqa: F401
        from isaaclab_rl.rsl_rl import (
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )

        from scripts import f3_record as rc
        from scripts.f1_dodge import _as_torch
        from scripts.f3_env import DodgeVecEnv
        from src import manifest as mf
        from src.encoder import features as fe

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        low_runner = create_rsl_rl_runner(wrapped, agent_cfg)
        checkpoint = Path(pre_checkpoint)
        low_runner.load(str(checkpoint))
        low_level = low_runner.get_inference_policy(device=wrapped.unwrapped.device)
        setup["checkpoint"] = str(checkpoint)
        setup["checkpoint_sha256"] = mf.sha256_file(Path(checkpoint))

        u = wrapped.unwrapped
        robot, camera = u.scene["robot"], u.scene["head_cam"]
        third_cam = u.scene["third_cam"] if recording else None
        head_idx = list(robot.body_names).index("head_link")
        n, dev = u.num_envs, u.device
        cam_offset = torch.tensor((0.08, 0.0, 0.05), device=dev).repeat(n, 1)
        corr = torch.tensor(f1.pitch_correction_quat(pre.RULE_GATE_PITCH_DEG),
                            device=dev).repeat(n, 1)

        # 3인칭은 **세계 좌표 오프셋**으로 둔다 - 몸 회전을 따라가면 화면이 돈다
        third_eye = torch.tensor((-1.8, -1.8, 1.3), device=dev).repeat(n, 1)
        third_look = torch.tensor((0.0, 0.0, 0.5), device=dev).repeat(n, 1)

        def pose_camera():
            head_pos = _as_torch(robot.data.body_pos_w)[:, head_idx]
            head_quat = _as_torch(robot.data.body_quat_w)[:, head_idx]
            camera.set_world_poses(head_pos + quat_apply(head_quat, cam_offset),
                                   quat_mul(head_quat, corr), convention="world")
            if third_cam is not None:
                root = _as_torch(robot.data.root_pos_w)
                third_cam.set_world_poses_from_view(root + third_eye, root + third_look)

        #: 녹화가 **감지기와 같은 스텝의 화면**을 쓰도록, 프레임을 읽는 그 자리에서
        #: 원본(120행)과 3인칭을 함께 떠 둔다 - 시간 동기가 구성상 보장된다 (D179)
        stash: dict = {"head": None, "third": None}

        def frames_now():
            """머리 카메라 프레임 → 폐루프 크롭 회색 프레임 (환경별)."""
            rgb = _as_torch(camera.data.output["rgb"])[..., :3].float().mean(dim=-1)
            grey = rgb.clamp(0, 255).to(torch.uint8).cpu().numpy()
            if recording:
                stash["head"] = grey
                stash["third"] = (_as_torch(third_cam.data.output["rgb"])[..., :3]
                                  .clamp(0, 255).to(torch.uint8).cpu().numpy())
            return fe.crop_for_closed_loop(grey)

        class ClosedLoopDodgeEnv(DodgeVecEnv):
            """카메라를 **스텝 앞에서** 옮겨 두는 환경 (센서는 스텝 중에 렌더한다)."""

            def step(self, actions):
                pose_camera()
                return super().step(actions)

            def reset(self):
                pose_camera()
                return super().reset()

        #: 조준 오프셋 → 필요 변위는 **등록 표**에서 온다 (D238 · D302).
        from scripts.f3_expA import required_displacement
        clear_target = (None if args.fixed_aim is None
                        else required_displacement(float(args.fixed_aim)))

        holder = {"fn": None}
        capture_fps = round(1.0 / f3.POLICY_DT_S, 1)

        def make_env():
            return ClosedLoopDodgeEnv(
                wrapped, low_level, lambda e, s: holder["fn"](e, s), seed=args.seed,
                speed_m_s=args.speed or f3.TRAIN_SPEED_M_S,
                distance_m=args.distance or f3.LAUNCH_DISTANCE_M,
                aim_lateral=True, coupling=f3.MAIN_COUPLING,
                lead_aim=str(args.lead_aim).lower() == "on", aim_noise_m=args.aim_noise,
                reward_timing=args.reward_timing, action_mode=args.action_mode,
                action_hold=args.action_hold, epsilon_side=0.0,
                shaping=str(args.shaping).lower() == "on",
                paired_episodes=bool(args.paired),
                fixed_aim_m=args.fixed_aim, clear_target_m=clear_target)

        dodge = make_env()
        plan_starts = (json.loads(Path(args.plan_start).read_text(encoding="utf-8"))
                       if args.plan_start else None)

        def rule_policy(obs):
            flat = obs["policy"]
            return imitate.rule_targets(flat[:, 0], flat[:, 2], torch).unsqueeze(-1)

        rows, closed_loop_records = [], []
        book = rc.SceneBook(seed=int(args.seed)) if recording else None
        #: 녹화 폴더는 **이 실행 전용**이다 (D230) - 감지기마다 파일 이름이 다르므로
        #: 한 실행의 감지기들은 같은 폴더를 함께 쓴다.
        video_dir = (rc.run_video_dir(args.record_dir or rc.VIDEO_DIR,
                                      run_id=f"seed{args.seed}")
                     if recording else None)
        if video_dir is not None:
            print(f"[녹화] 폴더 {video_dir}", flush=True)
        recordings: list[dict] = []
        for detector in detectors:
            # 감지기는 **별 프로세스**(.venv)에서 돈다 - Isaac 쪽에는 pandas·brian2가
            # 없다(D172). 프레임을 보내고 (경보, 쪽)을 받는다.
            if not run_closed_loop:
                # 폐루프 숫자는 **다시 재지 않는다** - 앞선 실행의 줄을 그대로
                # 쓰고(출처를 적는다) 대리 쪽만 새 표로 돌린다 (D173 재측정)
                row = {**previous_rows[detector],
                       "source": f"앞선 실행: {args.previous}"}
                rows.append(row)
                print(f"[{detector}] 폐루프 규칙 회피 {row['avoid_rate']} "
                      f"{row['ci95']} (앞선 실행에서 읽었다)", flush=True)
            else:
                swap = None
                if args.paired:
                    # D314: 환경을 감지기들이 이어 쓰므로 짝 계획 번호를 **감지기마다
                    # 다시 놓는다** - 그러지 않으면 감지기마다 다른 장면 묶음을 본다.
                    dodge.episode_index = plan_start_for(plan_starts, detector, int(n))
                if swap_arm is not None:
                    from src.eval.f3_signal_swap import SignalSwap

                    swap = SignalSwap(swap_arm, n_envs=int(n), seed=int(args.seed))
                    print(f"[바꿔치기] {swap.report()['label']} · 정답 주입: "
                          f"{swap.report()['truth_injected']}", flush=True)
                signal = cl.WorkerSignal(
                    detector, frames_now, n_envs=int(n), rows=fe.CLOSED_LOOP_ROWS,
                    cols=160, fps=capture_fps, seed=args.seed, timing=args.timing,
                    pilot_config=args.pilot_config,
                    alarm_decoders=args.alarm_decoders, decoders=args.decoders,
                    readout_report=args.readout_report, swap=swap)
                calibration = signal.worker_report.get("calibration", {})
                holder["fn"] = signal
                recorder = None
                if recording:
                    recorder = rc.SceneRecorder(
                        detector, record_envs=min(int(args.record_envs), int(n)),
                        fps=capture_fps, book=book, out_dir=video_dir,
                        crop_rows=fe.CLOSED_LOOP_ROWS,
                        #: 한 실행의 두 번째 감지기는 같은 폴더에 **이어서** 쓴다
                        allow_existing=True)

                def on_step(step_now, vy, extras, recorder=recorder, signal=signal):
                    """끝난 에피소드의 결과를 신호 줄에 합치고(늘), 녹화도 한다(D179)."""
                    if recorder is not None and stash["head"] is not None:
                        recorder.push([int(v) for v in step_now], stash["head"],
                                      signal.last_diagnostics, [float(v) for v in vy],
                                      third_person=stash["third"],
                                      bearings=[float(v) for v in dodge.bearing])
                    episode = (extras or {}).get("episode_records") or {}
                    for index, env_id in enumerate(episode.get("env_ids", [])):
                        row = {k: episode[k][index] for k in
                               ("has_ball", "hit", "fell", "bearing_deg",
                                "episode_steps") if k in episode}
                        filmed = (recorder is not None
                                  and int(env_id) < recorder.record_envs)
                        if filmed:
                            # 공 없는 에피소드는 **경보가 켜졌을 때만** 장면이다
                            # (D174). `note_outcome`이 방금 닫힌 줄의 자리를 비우므로
                            # **그 전에** 묻는다 (2026-10-22 결함: 늘 False였다).
                            row["alarmed"] = bool(
                                signal.alarmed_in_closed_episode(int(env_id)))
                            # "틀린 방향으로 움직여 맞음" 칸을 가리는 값 (D219).
                            # 경보가 없었으면 `None`이고 그 칸으로 가지 않는다.
                            row["direction_correct"] = (
                                signal.direction_correct_in_closed_episode(
                                    int(env_id)))
                        # 결과는 **에피소드 줄의 일부**다 - 참/헛 경보별 회피율을
                        # 재려면 그 줄에 맞음 여부가 있어야 한다 (D174)
                        signal.note_outcome(int(env_id), row)
                        if not filmed:
                            continue
                        # `write_video`는 쓰지 못하면 **올린다**(2026-10-22 결함:
                        # 사전이 참이라는 이유로 성공 줄을 찍어 로그가 거짓이었다).
                        written = recorder.finish_episode(int(env_id), row)
                        if written and written.get("written"):
                            print(f"  [녹화] {written['cell']} → {Path(written['file']).name} "
                                  f"({written['n_frames']}프레임)", flush=True)

                try:
                    records = evaluate(dodge, rule_policy, int(args.episodes), torch=torch,
                                       f3=f3, on_step=on_step)
                finally:
                    signal.close()
                    if recorder is not None:
                        recordings.append(recorder.report())
                metrics = aggregate(records)
                hits = int(round((1.0 - float(metrics["avoid_rate"])) * int(metrics["n_ball"])))
                ci = tuple(sorted(1 - x for x in _wilson(hits, int(metrics["n_ball"]))))
                # 공 없는 에피소드의 **에피소드 단위 헛경보율**: 규칙은 경보가 켜질 때만
                # 움직이므로 "공 없는 에피소드에서 움직였다" = "헛경보가 켜졌다"다 (과제 1).
                # 기록에는 **조용한 에피소드도** 줄로 있으므로(규칙 5) 경보가 켠 줄만 센다
                null_alarms = sum(1 for r in signal.episode_rows
                                  if not r.get("has_ball") and r.get("alarmed"))
                row = {"detector": detector, "signal": "폐루프 (실제 감지기)",
                       "n_ball": metrics["n_ball"], "n_null": metrics["n_null"],
                       "command_sum_mean": metrics["command_sum_mean"],
                       "command_sum_mean_null": metrics.get("command_sum_mean_null"),
                       "false_alarm_episodes": null_alarms,
                       "false_alarm_rate_per_episode": round(
                           null_alarms / max(1, int(metrics["n_null"])), 4),
                       "side_flips_mean": (signal.report().get("signal_stats") or {}
                                           ).get("side_flips_mean"),
                       "signal_report": signal.report(), "calibration": calibration,
                       **verdict(metrics["avoid_rate"], ci)}
                rows.append(row)
                closed_loop_records.extend(signal.episode_rows)
                print(f"[{detector}] 폐루프 규칙 회피 {row['avoid_rate']} {row['ci95']} "
                      f"(공 {row['n_ball']}) · 학습 자격 {row['qualifies']}", flush=True)
            if str(args.surrogate).lower() == "on" and Path(args.clip_records).is_file():
                base = sur.load_table(args.clip_records, detector)
                for name in [v for v in args.surrogate_variants.split(",") if v]:
                    table = sur.variant(base, name)
                    holder["fn"] = sur.surrogate_signal(
                        table, seed=args.seed, fps=capture_fps)
                    sur_records = evaluate(dodge, rule_policy, int(args.episodes),
                                           torch=torch, f3=f3)
                    sur_metrics = aggregate(sur_records)
                    sur_hits = int(round((1.0 - float(sur_metrics["avoid_rate"]))
                                         * int(sur_metrics["n_ball"])))
                    sur_ci = tuple(sorted(1 - x for x in
                                          _wilson(sur_hits,
                                                  int(sur_metrics["n_ball"]))))
                    sur_row = {"detector": detector,
                               "signal": f"대리 신호 ({name})", "variant": name,
                               "n_ball": sur_metrics["n_ball"],
                               "n_null": sur_metrics["n_null"],
                               "command_sum_mean": sur_metrics["command_sum_mean"],
                               "false_alarm_rate": base["false_alarm_rate"],
                               **verdict(sur_metrics["avoid_rate"], sur_ci)}
                    rows.append(sur_row)
                    if name == "full":
                        check = fidelity(row, sur_row)
                        rows.append({"detector": detector,
                                     "signal": "충실도 (D160 기준 (나))", **check})
                        print(f"[{detector}] 대리 {check['surrogate']} 대 폐루프 "
                              f"{check['closed_loop']} → {check['verdict']}",
                              flush=True)
                    else:
                        print(f"[{detector}] 대리 변형 {name}: "
                              f"{sur_row['avoid_rate']} {sur_row['ci95']}", flush=True)

        payload = {"stage": "f3_rule_gate", "registered": "D160", "rows": rows,
                   "recordings": (recordings or None),
                   "floor": {"signal": "constant_silent", "avoid_rate": FLOOR_AVOID,
                             "ci95": list(FLOOR_CI)},
                   "num_envs": int(n), "episodes": int(args.episodes),
                   "seed": int(args.seed), "setup": setup,
                   "graph_version": ((rows[0].get("signal_report") or {}).get(
                       "graph_version") if rows else None),
                   "closed_loop": ("이번 실행" if run_closed_loop
                                   else f"앞선 실행: {args.previous}"),
                   "clip_records": str(args.clip_records),
                   "runtime_s": time.monotonic() - started,
                   "note": "[확실] 학습 없음 - 사람 규칙을 그대로 돌렸다. 이 값이 그 "
                           "입력의 **실현 가능 상한**이다. test 분할과 무관하다"}
        Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                             default=str) + "\n", encoding="utf-8")
        if args.dump_closed_loop and closed_loop_records:
            Path(args.dump_closed_loop).write_text(json.dumps(
                {"stage": "f3_closed_loop_records", "n_rows": len(closed_loop_records),
                 "rows": closed_loop_records,
                 "note": "[확실] **폐루프** 에피소드별 기록이다(사람 규칙 정책 "
                         "아래). 경보가 켜진 에피소드는 그 순간의 값을, 켜지지 않은 "
                         "에피소드는 `alarmed: false` 줄을 담는다 - 조용한 "
                         "에피소드를 빼면 대리 표의 **분모가 사라진다**(규칙 5). "
                         "클립별 기록과 같은 꼴이라 대리 표로 쓸 수 있고, 그 표는 "
                         "캡처 클립과 달리 **로봇의 반응을 포함**한다"},
                indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
            print(f"[rule-gate] 폐루프 기록 {len(closed_loop_records)}줄 -> "
                  f"{args.dump_closed_loop}")
        print(f"[rule-gate] -> {args.out}")
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
