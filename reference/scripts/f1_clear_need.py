"""D236 ④: **맞지 않으려면 몸통 중심이 얼마나 움직여야 하는가** (필요 회피 거리 실측).

조준 좌우 오프셋을 쓸면서 **전신 공 접촉**을 센다. 조준점은 발사 순간의 루트 기준이므로
(`f1_dodge.py`) 몸을 d만큼 옮기는 것은 조준을 d만큼 옮기는 것과 같다 - 그래서 오프셋
쓸기가 곧 필요 변위 측정이다. 0.248 m(몸통 상자 반폭 + 공 반지름)가 **팔·어깨를 넣으면**
실제보다 작은지 본다.

자세 두 가지: `stand`(명령 0, v1의 제자리걸음 자세) · `sidestep`(발사 0.4 s 전부터 횡 최대
명령 - 팔이 더 벌어지는지). `sidestep`은 로봇이 움직이므로 F-3의 선행 조준
(`f3_logic.lead_aim_offset`)으로 비행 시간 뒤 위치를 겨눈다 - 남는 조준 오차를 함께 적는다.

정답 정보도, 감지기도, 학습도 없다. 공을 쏘고 접촉을 세는 측정뿐이다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_clear_need.py --num_envs 256
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SETTLE_S = 3.0
OBSERVE_AFTER_S = 0.4          # 공이 지나간 뒤 관찰 (착지 전 창만 세므로 짧게)
SIDESTEP_LEAD_S = 0.4          # 발사 전에 횡걸음을 시작하는 시간
#: 조준 높이는 **몸통 충돌체 중심**(몸체 좌표 +0.147 m) 하나로 고정한다 - 좌우 범위만
#: 재는 측정이므로 높이를 흔들면 경계가 흐려진다. 이 높이에는 팔(팔꿈치)도 들어온다.
AIM_HEIGHT_M = 0.147


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="필요 회피 거리 실측 (D236 ④)")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument("--bearing", type=float, default=0.0)
    parser.add_argument("--postures", default="stand,sidestep")
    parser.add_argument("--offsets", default=None,
                        help="쓸기 격자 덮어쓰기 (연기 시험용). 기본은 D236의 등록 격자")
    parser.add_argument("--max_vy", type=float, default=1.0,
                        help="횡걸음 자세에 쓸 명령 (v1 = 1.0)")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--physics_dt", type=float, default=None)
    parser.add_argument("--label", default="v1")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f1_clear_need.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import f3_logic as f3
    from scripts import p1_logic as p1
    from scripts.f1_dodge import _as_torch, add_ball, ball_force_norms
    from scripts.p1_env_check import POLICIES, _apply_common

    postures = [p for p in args.postures.split(",") if p]
    offsets = (tuple(float(x) for x in args.offsets.split(",")) if args.offsets
               else f1.CLEAR_NEED_OFFSETS_M)
    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    usd_path = str(PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.scene.robot.spawn.usd_path = usd_path
    setup["usd_path"] = usd_path
    setup["ball"] = add_ball(env_cfg, f1)
    env_cfg.terminations.base_contact = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.sim.dt = float(args.physics_dt or f1.PHYSICS_DT_S)
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), 10.0)
    setup["physics_dt_s"] = float(env_cfg.sim.dt)
    setup["policy_dt_s"] = float(policy_dt)
    setup["checkpoint"] = str(p1.resolve_checkpoint(
        args.checkpoint, POLICIES[args.policy]["checkpoint"]))
    setup["label"] = args.label
    setup["aim_height_body_m"] = AIM_HEIGHT_M
    setup["offsets_m"] = [round(o, 4) for o in offsets]
    setup["offsets_are_registered"] = (tuple(offsets) == f1.CLEAR_NEED_OFFSETS_M)
    setup["aims_m"] = list(f1.CLEAR_NEED_AIMS_M)
    setup["thresholds"] = list(f1.CLEAR_NEED_THRESHOLDS)
    setup["max_vy_command"] = float(args.max_vy)
    setup["registered"] = "D236 ④ (실행 전 커밋)"

    rows, started = [], time.monotonic()
    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        import torch

        import isaaclab_tasks  # noqa: F401
        from isaaclab.utils.math import quat_apply
        from isaaclab_rl.rsl_rl import (
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        runner = create_rsl_rl_runner(wrapped, agent_cfg)
        runner.load(setup["checkpoint"])
        policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

        u = wrapped.unwrapped
        robot, ball = u.scene["robot"], u.scene["ball"]
        ball_contact = u.scene["ball_contact"]
        sensor_names = list(ball_contact.body_names)
        groups = {
            "whole_body": f1.hit_body_ids(sensor_names, f1.HIT_BODIES_WHOLE_BODY),
            "torso_head": f1.hit_body_ids(sensor_names, f1.HIT_BODIES),
            "arms": f1.hit_body_ids(sensor_names, f1.ARM_BODIES),
            "legs": f1.hit_body_ids(sensor_names, f1.LEG_BODIES),
        }
        sphere_names = [b for b in list(robot.body_names) if b in f1.link_spheres()]
        sphere_ids = [list(robot.body_names).index(b) for b in sphere_names]
        head_idx = list(robot.body_names).index("head_link")
        step_dt = float(u.step_dt)
        settle = int(round(SETTLE_S / step_dt))
        flight = f1.flight_time(args.speed)
        steps = settle + int(round((flight + OBSERVE_AFTER_S) / step_dt))
        step_lead = int(round(SIDESTEP_LEAD_S / step_dt))
        window = max(1, f3.lead_window_steps(policy_dt))
        n, dev = u.num_envs, u.device
        # 환경을 절반씩 좌·우로 나눠 좌우 비대칭이 평균에서 상쇄되게 한다
        sign = torch.where(torch.arange(n, device=dev) % 2 == 0, 1.0, -1.0)

        for posture in postures:
            for offset in offsets:
                wrapped.reset()
                obs = wrapped.get_observations()
                action_cmd = None
                aim_dy = sign * float(offset)
                # 횡걸음은 **공이 오는 쪽의 반대**로 (실제 회피와 같은 방향)
                cmd_vy = -torch.sign(aim_dy) * float(args.max_vy) if offset > 0 else sign * float(
                    args.max_vy)
                hit = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in groups}
                hit_geom2 = torch.zeros(n, dtype=torch.bool, device=dev)
                grounded = torch.zeros(n, dtype=torch.bool, device=dev)
                fell_tilt = torch.zeros(n, dtype=torch.bool, device=dev)
                history: list = []
                prev_ball = None
                aim_world = None
                offset_world = None
                yaws_launch = None
                residual = None
                for step in range(steps):
                    term = u.command_manager.get_term("base_velocity")
                    if posture == "sidestep" and step >= settle - step_lead:
                        term.vel_command_b[:, 0] = 0.0
                        term.vel_command_b[:, 1] = cmd_vy
                        term.vel_command_b[:, 2] = 0.0
                    else:
                        term.vel_command_b[:] = 0.0
                    if step % hold == 0:
                        history.append(_as_torch(robot.data.root_lin_vel_w)[:, :2].clone())
                        history = history[-window:]
                    if step == settle:
                        local = torch.stack([torch.zeros_like(aim_dy), aim_dy,
                                             torch.full_like(aim_dy, AIM_HEIGHT_M)], dim=-1)
                        quat = _as_torch(robot.data.root_quat_w)
                        root_now = _as_torch(robot.data.root_pos_w)
                        # 조준 오프셋(몸 기준)을 따로 들고 간다 - 선행 오차에서 뺀다 (D237 보탬)
                        offset_world = quat_apply(quat, local)[:, :2].tolist()
                        yaws_launch = [f1.yaw_from_quat(q) for q in quat.tolist()]
                        aim = root_now + quat_apply(quat, local)
                        if posture == "sidestep":
                            # 선행 조준: 비행 시간 뒤의 위치를 겨눈다 (f3_logic.lead_aim_offset)
                            mean_v = torch.stack(history, dim=0).mean(dim=0)
                            aim[:, 0] += mean_v[:, 0] * flight
                            aim[:, 1] += mean_v[:, 1] * flight
                        aim_world = aim.clone()
                        head_quats = _as_torch(robot.data.body_quat_w)[:, head_idx].tolist()
                        yaws = [f1.yaw_from_quat(q) for q in head_quats]
                        offs = [f1.launch_offset_world(args.bearing, y) for y in yaws]
                        vels = [f1.launch_velocity_world(args.bearing, args.speed, y)
                                for y in yaws]
                        state = ball.data.default_root_state.clone()
                        state[:, 0] = aim[:, 0] + torch.tensor([o[0] for o in offs], device=dev)
                        state[:, 1] = aim[:, 1] + torch.tensor([o[1] for o in offs], device=dev)
                        state[:, 2] = aim[:, 2]
                        state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
                        state[:, 7] = torch.tensor([v[0] for v in vels], device=dev)
                        state[:, 8] = torch.tensor([v[1] for v in vels], device=dev)
                        state[:, 9] = 0.5 * 9.81 * flight
                        state[:, 10:13] = 0.0
                        ball.write_root_state_to_sim(state)
                    if step % hold == 0:
                        with torch.inference_mode():
                            action_cmd = policy(obs)
                    with torch.inference_mode():
                        obs, _, _, _ = wrapped.step(action_cmd)

                    if step < settle:
                        continue
                    forces = ball_force_norms(ball_contact, torch).tolist()
                    ball_z = _as_torch(ball.data.root_pos_w)[:, 2].tolist()
                    grounded |= torch.tensor([f1.ball_on_ground(z) for z in ball_z],
                                             device=dev, dtype=torch.bool)
                    in_flight = ~grounded
                    for key, index in groups.items():
                        touch = torch.tensor(f1.hit_from_ball_forces(forces, index),
                                             device=dev, dtype=torch.bool)
                        hit[key] |= touch & in_flight
                    tilt = torch.rad2deg(torch.arccos(
                        (-_as_torch(robot.data.projected_gravity_b)[:, 2]).clamp(-1.0, 1.0)))
                    fell_tilt |= tilt > f1.FALL_TILT_DEG
                    if ((step - settle) % hold) == 0:
                        ball_now = _as_torch(ball.data.root_pos_w).tolist()
                        if prev_ball is not None:
                            airborne = (~grounded).tolist()
                            root_p = _as_torch(robot.data.root_pos_w).tolist()
                            root_q = _as_torch(robot.data.root_quat_w).tolist()
                            quats = _as_torch(robot.data.body_quat_w)[:, sphere_ids].tolist()
                            poses = _as_torch(robot.data.body_pos_w)[:, sphere_ids].tolist()
                            for e in range(n):
                                if not airborne[e] or bool(hit_geom2[e]):
                                    continue
                                body_poses = {name: (poses[e][i], quats[e][i])
                                              for i, name in enumerate(sphere_names)}
                                if f1.geometric_hit_v2(prev_ball[e], ball_now[e], root_p[e],
                                                       root_q[e], body_poses):
                                    hit_geom2[e] = True
                        prev_ball = ball_now
                    if residual is None and (step - settle) * step_dt >= flight:
                        # 선행 조준이 남긴 좌우 오차만 잰다 - 조준 오프셋은 빼고 (D237 보탬:
                        # 기준 변경이 아니라 측정 결함 수정. 옛 계산은 오프셋이 섞여 있었다)
                        root_now = _as_torch(robot.data.root_pos_w)[:, :2].tolist()
                        aims = aim_world[:, :2].tolist()
                        residual = sum(
                            f1.lead_aim_lateral_error(aims[e], root_now[e],
                                                      offset_world[e], yaws_launch[e])
                            for e in range(n)) / n

                row = {
                    "posture": posture, "offset_m": round(float(offset), 4),
                    "n_envs": n,
                    "hit_rate": {k: round(float(v.float().mean()), 4) for k, v in hit.items()},
                    "n_hit": {k: int(v.sum()) for k, v in hit.items()},
                    "hit_rate_geometric_v2": round(float(hit_geom2.float().mean()), 4),
                    "fall_rate_tilt45": round(float(fell_tilt.float().mean()), 4),
                    "lead_residual_lateral_m": (None if residual is None
                                                else round(residual, 4)),
                    "command_vy": (None if posture != "sidestep" else float(args.max_vy)),
                }
                rows.append(row)
                print(f"  {posture:>9s} 오프셋 {offset:.2f} m -> 전신 {row['hit_rate']['whole_body']:.3f}"
                      f" · 몸통·머리 {row['hit_rate']['torso_head']:.3f}"
                      f" · 팔 {row['hit_rate']['arms']:.3f} · 다리 {row['hit_rate']['legs']:.3f}"
                      f" | 기하 {row['hit_rate_geometric_v2']:.3f}", flush=True)

        payload = {
            "stage": "f1_clear_need", "setup": setup, "rows": rows,
            "verdict": verdicts(rows, f1),
            "runtime_s": round(time.monotonic() - started, 1),
            "note": "[확실] 조준점은 발사 순간의 루트 기준이므로 오프셋 쓸기가 곧 필요 변위다. "
                    "sidestep 자세는 선행 조준을 쓰고 남는 조준 오차를 함께 적는다 - "
                    "`lead_residual_lateral_m`은 조준 오프셋을 뺀 선행 오차뿐이다 (D237 보탬).",
        }
        Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                             default=str) + "\n", encoding="utf-8")
        env.close()
    print(f"[clear_need] -> {args.out}")
    return 0


def verdicts(rows, f1) -> dict:
    """자세별·기준별 경계 오프셋과 조준별 필요 변위 (순수 계산, D236 ④)."""
    out: dict = {}
    for posture in sorted({r["posture"] for r in rows}):
        curve = [(r["offset_m"], r["hit_rate"]["whole_body"])
                 for r in rows if r["posture"] == posture]
        geom = [(r["offset_m"], r["hit_rate_geometric_v2"])
                for r in rows if r["posture"] == posture]
        per_threshold = {}
        for threshold in f1.CLEAR_NEED_THRESHOLDS:
            boundary = f1.clearing_offset(curve, threshold)
            per_threshold[f"{threshold}"] = {
                "clearing_offset_m": boundary,
                "clearing_offset_geometric_v2_m": f1.clearing_offset(geom, threshold),
                "required_displacement_m": {
                    f"{aim}": f1.required_displacement(curve, aim, threshold)
                    for aim in f1.CLEAR_NEED_AIMS_M},
            }
        out[posture] = {
            "curve_whole_body": curve,
            "by_threshold": per_threshold,
            "torso_box_clear_m": round(f1.CLEAR_DISTANCE_M, 4),
        }
    return out


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
