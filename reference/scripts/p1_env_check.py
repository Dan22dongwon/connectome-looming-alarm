"""P-1: 환경 점검 실행기 (T04 좌표·단위 / T05 무외력 30초 / T06 시간 정렬).

**isaac_env의 python으로 돌린다** (이 저장소의 .venv에는 Isaac이 없다):

    OMNI_KIT_ACCEPT_EULA=yes <LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python \
        scripts/p1_env_check.py --stage units --headless

판정 규칙은 `scripts/p1_logic.py`에 있고 저장소 venv에서 시험한다. 이 파일은 실행과
기록만 한다. 산출물은 `reports/p1_<stage>.json`.

- 자산은 **받아 둔 로컬 USD**를 쓴다(`configs/g1_assets.yaml`의 sha256과 짝) — 원격
  URL을 다시 받지 않는다.
- 정책은 받아 둔 `newtonmjwarp` 체크포인트 하나(D35).
- T05는 **무외력**이다: play 모드가 무작위 밀기 이벤트를 제거하고(`push_robot`,
  `base_external_force_torque` → None), 속도 명령은 0으로 고정한다(D37 이전 단계라
  PREPARE도 없다).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASK = "Isaac-Velocity-Flat-G1"
LOCAL_USD = PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1/g1_minimal.usd"
CKPT_DIR = PROJECT_ROOT / "data/raw/isaac/g1/PretrainedCheckpoints/rsl_rl"
CHECKPOINT = CKPT_DIR / "Isaac-Velocity-Flat-G1_newtonmjwarp_none_rsl_rl.pt"

#: 진단 요인 (D42): 정책별 과제와 체크포인트. Rough 체크포인트는 관측 310차원
#: (높이 스캔 포함)이라 Flat 과제(123)에 **넣을 수 없다** `[확실]`. 그래서 Rough는
#: 자기 과제로 돌리고 **지형만 평지로** 바꿔 바닥 조건을 Flat과 같게 맞춘다 `[추정]`.
POLICIES = {
    "flat": {"task": "Isaac-Velocity-Flat-G1",
             "checkpoint": CKPT_DIR / "Isaac-Velocity-Flat-G1_newtonmjwarp_none_rsl_rl.pt",
             "force_plane": False},
    "rough": {"task": "Isaac-Velocity-Rough-G1",
              "checkpoint": CKPT_DIR / "Isaac-Velocity-Rough-G1_newtonmjwarp_none_rsl_rl.pt",
              "force_plane": True},
}


def _parse(argv=None) -> argparse.Namespace:
    from isaaclab.app import add_launcher_args

    parser = argparse.ArgumentParser(description="P-1 환경 점검 (T04/T05/T06)")
    parser.add_argument("--stage", choices=("units", "stand", "align"), required=True)
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--out", default=None)
    # 진단 요인 (D42). 기본값은 지금까지 돌린 "원래 설정"이다.
    parser.add_argument("--policy", choices=tuple(POLICIES), default="flat")
    parser.add_argument("--mass_randomisation", choices=("on", "off"), default="on")
    parser.add_argument("--heading", choices=("off", "on"), default="off")
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--align_event", choices=("force", "jump"), default="force",
                        help="T06의 표지 사건: force=몸통 힘 펄스(물리 응답 지연 포함), "
                             "jump=관절 상태를 그 자리에서 바꿔 **세 스트림이 같은 스텝에** 변하게 한다")
    parser.add_argument("--asset", default="g1_minimal.usd",
                        help="로봇 USD 파일 이름 (D64: F-1 이후는 g1.usd)")
    parser.add_argument("--cam_res", default="480x360", help="카메라 해상도 (처리량 측정용)")
    parser.add_argument("--cam_period", type=float, default=0.0,
                        help="카메라 갱신 주기 s (0=매 스텝=50 fps, 0.04=25 fps)")
    parser.add_argument("--with_camera", action="store_true",
                        help="카메라를 붙여 **렌더러 경로**로 돌린다 (D44 재측정용, 영상은 안 쓴다)")
    parser.add_argument("--checkpoint", default=None,
                        help="체크포인트 경로를 바꿔 넣는다 (D79의 재학습 검증용)")
    parser.add_argument("--physics_dt", type=float, default=None,
                        help="물리 스텝 s (D71). 제어 주기 0.02 s는 그대로 두고 decimation을 늘린다")
    add_launcher_args(parser)
    return parser.parse_args(argv)


def checkpoint_dims(path: Path) -> dict:
    """체크포인트에서 관측·동작 차원을 읽는다 (불러오기 전에 비교할 수 있게)."""
    import torch

    state = torch.load(str(path), map_location="cpu", weights_only=False)
    actor = state.get("actor_state_dict") or state.get("model_state_dict") or state
    weights = [(k, tuple(v.shape)) for k, v in actor.items()
               if hasattr(v, "shape") and len(getattr(v, "shape", ())) == 2]
    return {"checkpoint": str(path), "iteration": state.get("iter"),
            "n_tensors": len(actor),
            "actor_first": weights[0] if weights else None,
            "actor_last": weights[-1] if weights else None,
            "obs_dim_policy": weights[0][1][1] if weights else None,
            "action_dim_policy": weights[-1][1][0] if weights else None,
            "keys_sample": [k for k, _ in weights]}


def _apply_common(env_cfg, args, p1) -> dict:
    """로컬 자산·정지 명령·에피소드 길이·진단 요인을 적용하고 내역을 돌려준다."""
    if args.num_envs:
        env_cfg.scene.num_envs = int(args.num_envs)
    # align 단계는 측정 중에 에피소드가 끝나면 안 된다(리셋이 영상·접촉을 흔든다).
    env_cfg.episode_length_s = (float(args.seconds) + 10.0 if args.stage == "align"
                                else float(args.seconds))
    asset = getattr(args, "asset", None) or LOCAL_USD.name
    env_cfg.scene.robot.spawn.usd_path = str(LOCAL_USD.parent / asset)
    env_cfg.seed = int(args.seed)                       # 조건 간 시드 짝짓기
    p1.zero_velocity_commands(env_cfg, keep_heading=(args.heading == "on"))
    if args.mass_randomisation == "off":
        env_cfg.events.add_base_mass = None             # 공칭 질량 (USD 값 그대로)
    if getattr(args, "physics_dt", None):
        # D71: 제어 주기(decimation x dt)를 유지한 채 물리 스텝만 줄인다
        from scripts import f1_logic as f1

        policy_dt = env_cfg.decimation * env_cfg.sim.dt
        env_cfg.sim.dt = float(args.physics_dt)
        env_cfg.decimation = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    if POLICIES[args.policy]["force_plane"]:
        # Rough 과제를 평지에서 돌린다 (높이 스캐너는 남겨 관측 차원을 유지)
        env_cfg.scene.terrain.terrain_type = "plane"
        env_cfg.scene.terrain.terrain_generator = None
        env_cfg.curriculum.terrain_levels = None
    return {
        "task": POLICIES[args.policy]["task"],
        "policy": args.policy,
        "seed": int(args.seed),
        "mass_randomisation": args.mass_randomisation,
        "heading_command_kept": args.heading == "on",
        "heading_factor_note": p1.HEADING_FACTOR_NOTE,
        "num_envs": int(env_cfg.scene.num_envs),
        "episode_length_s": float(env_cfg.episode_length_s),
        "usd_path": str(LOCAL_USD.parent / asset),
        "physics": type(env_cfg.sim.physics).__name__,
        "physics_dt_s": float(env_cfg.sim.dt),
        "decimation": int(env_cfg.decimation),
        "physics_solver": type(getattr(env_cfg.sim.physics, "solver_cfg", None)).__name__,
        "push_robot_event": getattr(env_cfg.events, "push_robot", "absent"),
        "reset_force_event": getattr(env_cfg.events, "base_external_force_torque", "absent"),
        "command_ranges": {
            "lin_vel_x": env_cfg.commands.base_velocity.ranges.lin_vel_x,
            "lin_vel_y": env_cfg.commands.base_velocity.ranges.lin_vel_y,
            "ang_vel_z": env_cfg.commands.base_velocity.ranges.ang_vel_z,
            "rel_standing_envs": env_cfg.commands.base_velocity.rel_standing_envs,
        },
    }


def settings_dump(unwrapped) -> dict:
    """렌더러 유무로 달라질 수 있는 항목을 한자리에 모은다 (D45 (b)).

    물리는 렌더링과 독립이어야 하므로, 아래 값이 두 경로에서 **같아야** 정상이다.
    """
    sim_cfg = unwrapped.sim.cfg
    physics = sim_cfg.physics
    solver = getattr(physics, "solver_cfg", None)
    out = {
        "sim.dt_s": float(sim_cfg.dt),
        "sim.render_interval": int(getattr(sim_cfg, "render_interval", -1)),
        "sim.use_fabric": bool(getattr(sim_cfg, "use_fabric", None)),
        "sim.device": str(getattr(sim_cfg, "device", "")),
        "sim.gravity": [float(x) for x in sim_cfg.gravity],
        "sim.use_newton_actuators": bool(getattr(sim_cfg, "use_newton_actuators", None)),
        "env.decimation": int(unwrapped.cfg.decimation),
        "env.step_dt_s": float(unwrapped.step_dt),
        "env.episode_length_s": float(unwrapped.cfg.episode_length_s),
        "env.num_envs": int(unwrapped.num_envs),
        "physics.backend": type(physics).__name__,
        "physics.num_substeps": getattr(physics, "num_substeps", None),
        "solver.type": type(solver).__name__ if solver is not None else None,
        "visualizers": [type(v).__name__ for v in (sim_cfg.visualizer_cfgs
                        if isinstance(sim_cfg.visualizer_cfgs, list) else [sim_cfg.visualizer_cfgs])],
        "scene.sensors": sorted(unwrapped.scene.sensors.keys()),
        "kit_running": _kit_running(),
    }
    for name in ("njmax", "nconmax", "integrator", "cone", "impratio", "use_mujoco_contacts"):
        if solver is not None and hasattr(solver, name):
            value = getattr(solver, name)
            out[f"solver.{name}"] = value if isinstance(value, (int, float, str, bool)) else str(value)
    return out


def _kit_running() -> bool:
    """Isaac Sim Kit 앱이 떠 있는지 (렌더러 경로인지)."""
    try:
        import omni.kit.app

        return bool(omni.kit.app.get_app().is_running())
    except Exception:                              # noqa: BLE001
        return False


def sim_time_s(unwrapped) -> float:
    """모의 시계. 이 Isaac Lab 커밋의 `SimulationContext`에는 `current_time`이 없어
    **물리 스텝 수 x 물리 간격**으로 읽는다 `[확실]`."""
    return float(unwrapped.sim.get_physics_step_count()) * float(unwrapped.sim.cfg.dt)


def stage_units(env, setup: dict) -> dict:
    """T04: 좌표·단위. 왕복 변환과 질량·중력·각도 단위를 적는다."""
    import torch
    from isaaclab.utils.math import quat_apply, quat_apply_inverse

    robot = env.unwrapped.scene["robot"]
    data = robot.data
    masses = data.default_mass[0]
    joint_limits = data.joint_pos_limits[0]
    root_pos = data.root_pos_w[0]
    quat = data.root_quat_w[0:1]

    point = torch.tensor([[0.3, -0.2, 0.1]], device=root_pos.device)
    there = quat_apply(quat, point)
    back = quat_apply_inverse(quat, there)
    round_trip = float(torch.max(torch.abs(back - point)))

    gravity = env.unwrapped.sim.cfg.gravity
    return {
        "setup": setup,
        "sim": {"dt_s": float(env.unwrapped.sim.cfg.dt),
                "decimation": int(env.unwrapped.cfg.decimation),
                "step_dt_s": float(env.unwrapped.step_dt),
                "gravity_m_s2": [float(x) for x in gravity]},
        "robot": {
            "n_bodies": int(robot.num_bodies),
            "n_joints": int(robot.num_joints),
            "total_mass_kg": float(masses.sum()),
            "root_height_m": float(root_pos[2]),
            "joint_limit_abs_max_rad": float(torch.max(torch.abs(joint_limits))),
            "body_names_sample": list(robot.body_names[:4]),
            "torso_mass_kg": float(masses[list(robot.body_names).index("torso_link")]),
            "mass_randomisation": ("[확실] startup 이벤트 add_base_mass가 torso_link 질량에 "
                                   "±25 % 로그균등 배율을 적용한다"),
        },
        "round_trip_max_error_m": round_trip,
        "checks": {
            "gravity_is_9_81_down": abs(float(gravity[2]) + 9.81) < 0.02
                                    and abs(float(gravity[0])) < 1e-9,
            # USD 합계는 32.239 kg이고, 환경이 **시작 이벤트로 몸통 질량을 ±25 % 로그균등
            # 배율**로 흔든다(`velocity_env_cfg.py:209`, 대상 바디는 G1에서 torso_link).
            # 그래서 정확히 같을 수 없다 - 그 범위 안인지 본다 `[확실]`.
            "total_mass_within_torso_randomisation": (
                32.239 - 6.34 * 0.2 <= float(masses.sum()) <= 32.239 + 6.34 * 0.25),
            "joint_limits_look_like_radians": float(torch.max(torch.abs(joint_limits))) < 7.0,
            "round_trip_within_1e_5_m": round_trip <= 1e-5,
        },
        "units": {"length": "m", "mass": "kg", "angle": "rad", "force": "N",
                  "time": "s", "source": "[확실] Isaac Lab/USD 기본 단위 + 위 수치 확인"},
    }


def stage_stand(env, policy, setup: dict, p1, seconds: float) -> dict:
    """T05: 무외력 30초 유지. 종료(넘어짐) 수와 벽시계 처리량을 적는다."""
    import torch

    unwrapped = env.unwrapped
    steps = int(round(seconds / float(unwrapped.step_dt)))
    n_envs = int(unwrapped.num_envs)
    fell = torch.zeros(n_envs, dtype=torch.bool, device=unwrapped.device)
    first_step = {}
    term_counts: dict[str, int] = {}
    height = []
    camera = unwrapped.scene.sensors.get("chase_cam")   # --with_camera 일 때만 있다
    series: list[dict[str, float]] = []      # 스텝마다 루트 높이·기울기 분포
    tilt_step = max(0, int(0.9 * steps))     # 바디별 자세를 재는 지점 (리셋 전)
    body_tilt: dict = {}

    obs = env.get_observations()
    # 분류 근거: 첫 리셋 직후의 **초기 상태**를 환경별로 적어 둔다. 넘어진 환경과
    # 안 넘어진 환경을 이 값으로 비교하면 "리셋 무작위화(환경 설정)" 때문인지
    # "정지를 못 버티는 것"인지 가를 수 있다. 설정은 바꾸지 않는다.
    initial = {
        "lin_vel_norm": torch.linalg.norm(
            unwrapped.scene["robot"].data.root_lin_vel_w, dim=-1).clone(),
        "ang_vel_norm": torch.linalg.norm(
            unwrapped.scene["robot"].data.root_ang_vel_w, dim=-1).clone(),
        "torso_mass": unwrapped.scene["robot"].data.default_mass[
            :, list(unwrapped.scene["robot"].body_names).index("torso_link")].clone(),
        "height": unwrapped.scene["robot"].data.root_pos_w[:, 2].clone(),
    }
    started = time.monotonic()
    # [확실] 추론 모드가 없으면 정책 출력이 grad를 달고 나와 Warp 커널이 거부한다
    # ("Can't get __cuda_array_interface__ on Variable that requires grad").
    for step in range(steps):
        with torch.inference_mode():
            obs, _, _, _ = env.step(policy(obs))
        if camera is not None:
            # [확실] 카메라는 **데이터를 읽을 때** 렌더한다. 읽지 않으면 렌더 비용이
            # 빠져 처리량 측정이 실제보다 좋게 나온다.
            _ = camera.data.output["rgb"]
        manager = unwrapped.termination_manager
        terminated = manager.terminated.clone()
        for name in manager.active_terms:
            value = manager.get_term(name)
            if name == "time_out":
                continue
            count = int(value.sum())
            if count:
                term_counts[name] = term_counts.get(name, 0) + count
        new = terminated & ~fell
        if bool(new.any()):
            for index in torch.nonzero(new).flatten().tolist():
                first_step[int(index)] = step
        fell |= terminated
        robot_data = unwrapped.scene["robot"].data
        heights = robot_data.root_pos_w[:, 2]
        # 기울기: 몸체 좌표계의 중력 방향(단위 벡터)에서 바로 나온다. 똑바로 서 있으면
        # (0, 0, -1)이므로 기울기 = acos(-g_b_z) `[확실]`.
        gravity_b = robot_data.projected_gravity_b
        up = torch.clamp(-gravity_b[:, 2], -1.0, 1.0)
        tilt_deg = torch.rad2deg(torch.arccos(up))
        # 축 분해 `[확실]`: 똑바로 서면 g_b = (0, 0, -1). 피치 θ(y축)에서 g_b_x = sin θ,
        # 롤 φ(x축)에서 g_b_y = -sin φ. 부호는 몸체 좌표계 기준이고 +x가 앞이다.
        pitch_deg = torch.rad2deg(torch.arcsin(torch.clamp(gravity_b[:, 0], -1.0, 1.0)))
        roll_deg = torch.rad2deg(torch.arcsin(torch.clamp(-gravity_b[:, 1], -1.0, 1.0)))
        series.append({
            "step": step,
            "sim_time_s": sim_time_s(unwrapped),
            "height_p05": float(torch.quantile(heights, 0.05)),
            "height_p50": float(torch.quantile(heights, 0.50)),
            "height_p95": float(torch.quantile(heights, 0.95)),
            "height_min": float(heights.min()),
            "pitch_p50_deg": float(torch.quantile(pitch_deg, 0.50)),
            "pitch_p05_deg": float(torch.quantile(pitch_deg, 0.05)),
            "pitch_p95_deg": float(torch.quantile(pitch_deg, 0.95)),
            "roll_p50_deg": float(torch.quantile(roll_deg, 0.50)),
            "roll_p05_deg": float(torch.quantile(roll_deg, 0.05)),
            "roll_p95_deg": float(torch.quantile(roll_deg, 0.95)),
            "tilt_p50_deg": float(torch.quantile(tilt_deg, 0.50)),
            "tilt_p95_deg": float(torch.quantile(tilt_deg, 0.95)),
            "tilt_max_deg": float(tilt_deg.max()),
        })
        if step % 25 == 0:
            height.append(float(heights.mean()))
        if step == tilt_step:
            # 마지막 스텝은 에피소드 시간 초과로 **리셋된 직후**라 자세가 전부 0이 된다.
            # 그래서 자세는 끝나기 전(90 % 지점)에 잰다 `[확실]`.
            body_tilt = _body_tilt(unwrapped)
    elapsed = time.monotonic() - started

    verdict = p1.stand_verdict(int(fell.sum()), n_envs)
    return {
        "setup": setup,
        "seconds_requested": float(seconds),
        "steps": steps,
        "fall_termination_term": p1.FALL_TERMINATION,
        "termination_counts_excluding_time_out": term_counts,
        "first_termination_step": (min(first_step.values()) if first_step else None),
        "fallen_env_ids": sorted(first_step),
        "first_termination_step_by_env": {str(k): v for k, v in sorted(first_step.items())},
        "first_termination_time_s_by_env": {str(k): round(v * float(unwrapped.step_dt), 2)
                                            for k, v in sorted(first_step.items())},
        "verdict": verdict,
        "settings": settings_dump(unwrapped),
        "body_tilt_deg": body_tilt | {"measured_at_step": tilt_step,
                                      "measured_at_s": round(tilt_step * float(unwrapped.step_dt), 2)},
        "physics_steps_taken": int(unwrapped.sim.get_physics_step_count()),
        "physics_steps_expected": int(steps * int(unwrapped.cfg.decimation)),
        "throughput": p1.throughput(n_envs, steps, elapsed, step_dt=float(unwrapped.step_dt)),
        "root_height_mean_m": {"first": height[0] if height else None,
                               "last": height[-1] if height else None,
                               "series_every_25_steps": height},
        "initial_state_by_outcome": _by_outcome(initial, fell),
        "distribution": _distribution_summary(series),
        "series_every_50_steps": series[::50],
    }


def _body_tilt(unwrapped, bodies=("pelvis", "torso_link", "head_link")) -> dict:
    """바디별 피치·롤 (마지막 스텝). 카메라가 붙을 바디의 자세를 알기 위해서다.

    루트(`projected_gravity_b`)는 **골반** 기준이다. 허리 관절이 있으므로 몸통·머리는
    다를 수 있다 - 그래서 바디 쿼터니언에서 따로 계산한다 `[확실]`.
    """
    import torch
    from isaaclab.utils.math import quat_apply_inverse

    robot = unwrapped.scene["robot"]
    gravity = torch.tensor([0.0, 0.0, -1.0], device=unwrapped.device).repeat(
        unwrapped.num_envs, 1)
    out = {}
    for name in bodies:
        if name not in robot.body_names:
            out[name] = None
            continue
        index = list(robot.body_names).index(name)
        quat = robot.data.body_quat_w[:, index]
        g_b = quat_apply_inverse(quat, gravity)
        pitch = torch.rad2deg(torch.arcsin(torch.clamp(g_b[:, 0], -1.0, 1.0)))
        roll = torch.rad2deg(torch.arcsin(torch.clamp(-g_b[:, 1], -1.0, 1.0)))
        tilt = torch.rad2deg(torch.arccos(torch.clamp(-g_b[:, 2], -1.0, 1.0)))
        out[name] = {"pitch_p50": float(torch.quantile(pitch, 0.5)),
                     "pitch_p05": float(torch.quantile(pitch, 0.05)),
                     "pitch_p95": float(torch.quantile(pitch, 0.95)),
                     "roll_p50": float(torch.quantile(roll, 0.5)),
                     "tilt_p50": float(torch.quantile(tilt, 0.5))}
    out["note"] = ("[확실] 양수 피치 = 앞으로 숙임(몸체 +x가 아래로), 양수 롤 = 로봇 기준 "
                   "오른쪽으로 기욺. 마지막 스텝의 환경 256개 분위수다.")
    return out


def _by_outcome(initial, fell) -> dict:
    """넘어진 환경 / 안 넘어진 환경의 초기 상태 비교 (원인 분류 근거)."""
    import torch

    out = {}
    for name, values in initial.items():
        groups = {}
        for label, mask in (("fell", fell), ("stood", ~fell)):
            picked = values[mask]
            groups[label] = {
                "n": int(mask.sum()),
                "mean": None if not len(picked) else float(picked.mean()),
                "min": None if not len(picked) else float(picked.min()),
                "max": None if not len(picked) else float(picked.max()),
            }
        out[name] = groups
    # 환경별 원값도 남긴다 - 상관을 나중에 구간까지 계산할 수 있게 (규칙 5: 요약만 남기지 않는다)
    out["per_env"] = {name: [float(x) for x in values.tolist()]
                      for name, values in initial.items()}
    out["per_env"]["fell"] = [bool(x) for x in fell.tolist()]
    out["note"] = ("[확실] 첫 리셋 직후 값이다. lin/ang_vel_norm은 play 모드 `reset_base`가 "
                   "±0.5 범위에서 뽑은 초기 속도, torso_mass는 startup `add_base_mass`가 "
                   "±25 % 배율로 뽑은 질량(kg).")
    return out


def _distribution_summary(series) -> dict:
    """30초 동안의 루트 높이·기울기 분포 요약 (사용자 지시)."""
    import numpy as np

    if not series:
        return {}
    out = {}
    for key in ("height_p05", "height_p50", "height_p95", "height_min",
                "pitch_p05_deg", "pitch_p50_deg", "pitch_p95_deg",
                "roll_p05_deg", "roll_p50_deg", "roll_p95_deg",
                "tilt_p50_deg", "tilt_p95_deg", "tilt_max_deg"):
        values = np.asarray([row[key] for row in series], dtype=float)
        out[key] = {"min": float(values.min()), "median": float(np.median(values)),
                    "max": float(values.max())}
    out["note"] = ("[확실] 각 항목은 스텝마다 **환경 256개에 대한** 분위수이고, 위 요약은 "
                   "그 시계열의 최소·중앙·최대다. height는 m, tilt는 도.")
    return out


def add_camera(env_cfg) -> dict:
    """T06용 머리 카메라. **위치는 잠정값이다 `[추정]`** - E1 전에 확정한다 (D47).

    Isaac Lab의 G1 머리 카메라 설정(`isaaclab_tasks/contrib/robot_pov_camera_cfg.py`)의
    **내부 파라미터만** 가져온다. 그 설정의 `renderer_cfg`는 `MultiBackendRendererCfg`라
    실행기가 거부하므로(`CameraCfg.renderer_cfg must be a concrete RendererCfg or None`)
    렌더러는 기본값으로 둔다 `[확실]`. prim 경로도 받은 USD의 평평한 계층에 맞춘다
    (`/g1/head_link`는 `torso_link`의 자식이 아니다).
    """
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/head_link/RobotHeadCam",
        update_period=0.0,                   # 매 정책 스텝 = 50 fps (D51). 요청 주기가
                                             # 스텝의 배수가 아니면 올림된다(D49).
        width=640, height=480,
        data_types=["rgb"],
        # [확실] D54: 조리개 20.0 mm면 FOV가 E0 카메라(fx=fy=120, 160x120)와 정확히 같다.
        spawn=sim_utils.PinholeCameraCfg(focal_length=15.0, horizontal_aperture=20.0,
                                         clipping_range=(0.1, 20.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.05, 0.0, 0.05),
                                   rot=(-0.5, 0.5, -0.5, 0.5), convention="ros"),
    )
    env_cfg.scene.front_cam = camera
    return {"prim_path": camera.prim_path, "update_period_s": camera.update_period,
            "width": camera.width, "height": camera.height,
            "focal_length_mm": 15.0, "horizontal_aperture_mm": 20.0,
            "offset_pos": list(camera.offset.pos), "offset_rot": list(camera.offset.rot),
            "note": ("[추정] 위치·방향은 잠정값이다. 자세가 22.4° 숙여져 있어(D47) E1 전에 "
                     "보정 여부를 정해야 한다. T06은 **시각 정렬만** 보므로 영향이 없다")}


def _onset(values, baseline_end: int, pulse_step: int, k: float = 6.0,
           baseline_span: int = 50):
    """기준 구간의 평균+k·표준편차를 처음 넘는 (사건 이후) 지수.

    기준 구간은 **사건 직전**만 쓴다. 시작부터 쓰면 생성 직후의 자세 안정 과도가 섞여
    표준편차가 부풀고 문턱이 과하게 높아진다 `[확실]`.
    """
    import numpy as np

    series = np.asarray(values, dtype=float)
    start = max(0, min(baseline_end, pulse_step) - int(baseline_span))
    base = series[start:min(baseline_end, pulse_step)]
    base = base[np.isfinite(base)]
    if not len(base):
        return None, None
    limit = float(base.mean() + k * (base.std() + 1e-12))
    after = np.arange(len(series)) >= pulse_step
    hits = np.flatnonzero(after & (series > limit))
    return (int(hits[0]) if len(hits) else None), limit


def stage_align(env, policy, setup: dict, p1, seconds: float,
                force_n: float = 600.0, pulse_steps: int = 10,
                event: str = "force") -> dict:
    """T06: 몸통에 사각 힘 펄스를 한 번 주고 세 스트림이 언제 반응하는지 본다.

    펄스는 **타이밍 표지**다 - E1의 외력 수준(D38)과 무관하고 P-3에서 따로 정한다.
    """
    import numpy as np
    import torch

    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    camera = unwrapped.scene["front_cam"]
    contact = unwrapped.scene["contact_forces"]
    torso = list(robot.body_names).index("torso_link")
    knee_ids = [i for i, name in enumerate(robot.joint_names) if "knee" in name]

    steps = int(round(seconds / float(unwrapped.step_dt)))
    warmup = int(round(1.0 / float(unwrapped.step_dt)))
    baseline_end = warmup + int(round(1.0 / float(unwrapped.step_dt)))
    pulse_step = baseline_end + int(round(0.5 / float(unwrapped.step_dt)))

    rows = []
    previous = None
    previous_joint_pos = None
    obs = env.get_observations()
    for step in range(steps):
        if step == pulse_step:
            if event == "jump":
                # 관절 상태를 그 자리에서 바꾼다. 관절·접촉·영상이 **같은 스텝에** 바뀌므로
                # 물리 응답 지연 없이 **시계 정렬만** 본다 `[확실]`.
                joint_pos = robot.data.joint_pos.clone()
                joint_pos[:, knee_ids] += 0.35
                robot.write_joint_state_to_sim(joint_pos, robot.data.joint_vel.clone())
            else:
                forces = torch.zeros((unwrapped.num_envs, 1, 3), device=unwrapped.device)
                forces[:, 0, 0] = float(force_n)      # 몸통 +x (앞) 방향
                torques = torch.zeros_like(forces)
                robot.permanent_wrench_composer.set_forces_and_torques_index(
                    forces=forces, torques=torques, body_ids=[torso], env_ids=slice(None))
        if event == "force" and step == pulse_step + pulse_steps:
            robot.permanent_wrench_composer.reset(env_ids=slice(None))

        with torch.inference_mode():
            obs, _, _, _ = env.step(policy(obs))

        rgb = camera.data.output["rgb"]
        frame = rgb.detach().to(torch.float32)
        camera_change = (float(torch.mean(torch.abs(frame - previous)))
                         if previous is not None else float("nan"))
        previous = frame.clone()
        joint_pos_now = robot.data.joint_pos
        joint_change = (0.0 if previous_joint_pos is None
                        else float(torch.mean(torch.abs(joint_pos_now - previous_joint_pos))))
        previous_joint_pos = joint_pos_now.clone()
        rows.append({
            "step": step,
            "sim_time_s": sim_time_s(unwrapped),
            "monotonic_ns": int(time.monotonic_ns()),
            "camera_change": camera_change,
            # 환경·관절 평균을 쓴다. 최댓값은 한 관절의 잡음에 휘둘려 문턱이 과하게 높아진다.
            "joint_vel_mean": float(torch.mean(torch.abs(robot.data.joint_vel))),
            # 위치를 바꾸는 사건(jump)에는 속도가 반응하지 않는다 - 위치 변화도 같이 본다
            "joint_pos_change": joint_change,
            "contact_force_mean": float(torch.mean(
                torch.linalg.norm(contact.data.net_forces_w, dim=-1))),
        })

    onsets = {}
    limits = {}
    joint_key = "joint_pos_change" if event == "jump" else "joint_vel_mean"
    for name, key in (("camera", "camera_change"), ("joint", joint_key),
                      ("contact", "contact_force_mean")):
        index, limit = _onset([r[key] for r in rows], baseline_end, pulse_step, k=4.0)
        onsets[name] = None if index is None else rows[index]["sim_time_s"]
        limits[name] = {"threshold": limit, "onset_step": index}

    verdict = p1.alignment_verdict(onsets, fps=1.0 / float(camera.cfg.update_period)
                                   if camera.cfg.update_period else 50.0)
    monotonic = np.diff([r["monotonic_ns"] for r in rows]) / 1e6
    refreshed = [i for i, r in enumerate(rows) if i and r["camera_change"] > 0.0]
    camera_period_steps = (float(np.median(np.diff(refreshed))) if len(refreshed) > 1 else None)
    return {
        "setup": setup,
        "pulse": {"event": event, "knee_joints": [robot.joint_names[i] for i in knee_ids],
                  "force_n": float(force_n), "steps": pulse_steps, "body": "torso_link",
                  "direction": "+x (앞)", "applied_at_step": pulse_step,
                  "applied_at_sim_time_s": rows[pulse_step]["sim_time_s"],
                  "note": "[확실] 타이밍 표지일 뿐이다. E1 외력 수준은 P-3에서 정한다(D38)"},
        "onsets_sim_time_s": onsets,
        "onset_detail": limits,
        "verdict": verdict,
        "camera_refresh": {
            "requested_period_s": float(camera.cfg.update_period),
            "observed_period_steps": camera_period_steps,
            "observed_period_s": (None if camera_period_steps is None
                                  else camera_period_steps * float(unwrapped.step_dt)),
            "note": ("[확실] 카메라는 정책 스텝 경계에서만 갱신되므로 요청 주기가 스텝의 "
                     "배수가 아니면 **실효 주기가 올라간다**"),
        },
        "clocks": {"sim_clock": "물리 스텝 수 x 물리 간격 (s)",
                   "monotonic_clock": "time.monotonic_ns (ns)",
                   "monotonic_step_ms_median": float(np.median(monotonic)),
                   "both_recorded": True},
        "series_head": rows[:3],
        "series_around_pulse": rows[max(0, pulse_step - 2):pulse_step + 8],
    }


def main(argv=None) -> int:
    import sys
    sys.path.insert(0, str(PROJECT_ROOT))
    args = _parse(argv)
    from scripts import p1_logic as p1

    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    if not LOCAL_USD.exists():
        raise FileNotFoundError(f"{LOCAL_USD} 가 없다 (D35 자산을 먼저 받아야 한다)")
    task = POLICIES[args.policy]["task"]
    checkpoint = p1.resolve_checkpoint(args.checkpoint, POLICIES[args.policy]["checkpoint"])
    if not checkpoint.exists():
        raise FileNotFoundError(f"{checkpoint} 가 없다")
    dims = checkpoint_dims(checkpoint)

    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                              overrides=[])   # sys.argv를 읽지 않게 한다
    setup = _apply_common(env_cfg, args, p1)
    setup["checkpoint_dims"] = dims
    if args.stage == "align":
        setup["camera"] = add_camera(env_cfg)
    if getattr(args, "with_camera", False):
        from scripts.p1_record import add_chase_camera

        width, height = (int(x) for x in str(args.cam_res).lower().split("x"))
        setup["camera"] = add_chase_camera(env_cfg, width=width, height=height,
                                           update_period=args.cam_period)
        setup["renderer_path"] = True

    out_path = Path(args.out or (PROJECT_ROOT / "reports" / f"p1_{args.stage}.json"))
    with launch_simulation(env_cfg, args):
        import gymnasium as gym

        import isaaclab_tasks  # noqa: F401
        from isaaclab_rl.rsl_rl import (
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )

        env = gym.make(task, cfg=env_cfg)
        payload: dict = {"stage": args.stage}
        try:
            setup["obs_dim_env"] = int(sum(env.unwrapped.observation_manager
                                           .group_obs_dim["policy"]))
            setup["action_dim_env"] = int(env.unwrapped.action_manager.total_action_dim)
            if args.stage == "units":
                payload |= stage_units(env, setup)
            else:
                wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
                # 설치된 rsl-rl 버전에 맞춰 설정을 옮긴다. 이 호출을 빼면 rsl-rl 5.x에서
                # `MLPModel.__init__() got an unexpected keyword argument 'stochastic'`로
                # 죽는다 (play 진입점이 하는 일과 같다) `[확실]`.
                installed = check_rsl_rl_version()
                agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed)
                setup["rsl_rl_version"] = str(installed)
                runner = create_rsl_rl_runner(wrapped, agent_cfg)
                try:
                    runner.load(str(checkpoint))
                except Exception as error:                     # noqa: BLE001
                    payload |= {"setup": setup, "load_failed": repr(error),
                                "classification": p1.classify_stand_failure({
                                    "obs_dim_env": setup["obs_dim_env"],
                                    "obs_dim_policy": dims["obs_dim_policy"] or -1,
                                    "action_dim_env": setup["action_dim_env"],
                                    "action_dim_policy": dims["action_dim_policy"] or -1,
                                    "first_termination_step": None, "n_terminated": 0})}
                    out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                                   default=str) + "\n", encoding="utf-8")
                    print(f"[p1] 체크포인트 불러오기 실패 -> {out_path}")
                    return 1
                policy = runner.get_inference_policy(device=wrapped.unwrapped.device)
                if args.stage == "align":
                    payload |= stage_align(wrapped, policy, setup, p1, args.seconds,
                                           event=args.align_event)
                else:
                    payload |= stage_stand(wrapped, policy, setup, p1, args.seconds)
        finally:
            # [확실] Kit(렌더러)을 띄운 실행에서는 컨텍스트를 빠져나올 때 프로세스가 그대로
            # 끝나 버린다. 그래서 보고서는 **빠져나오기 전에** 쓴다. (이 자리에 두지 않으면
            # `--with_camera` 실행이 결과 없이 exit 0으로 끝난다.)
            if payload:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(
                    json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n",
                    encoding="utf-8")
            env.close()

    print(f"[p1] {args.stage} -> {out_path}")
    print(json.dumps(payload.get("checks") or payload.get("verdict") or {},
                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")   # 사용자가 동의함 (D35)
    raise SystemExit(main())
