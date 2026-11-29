"""단계 1-②: 머리 카메라를 **매 정책 스텝 수동 포즈**로 옮기고 재측정한다 (D100).

붙여 둔 카메라는 Newton 백엔드에서 링크를 따라가지 않았다(P2: 머리 0.643 m vs 카메라
0.000 m). 그래서 카메라를 장면에 **독립 prim**으로 두고 매 스텝
`set_world_poses(convention="world")`로 머리 링크 자세 ⊗ 고정 피치 보정을 써 넣는다.

재측정 두 가지(D100):
1. **보정값**: 보정 각도를 쓸어 광축 고도각이 0이 되는 값을 찾는다(지평선이 cy에 오는 값)
2. **공 가시성**: 평가 3방향의 공 발사 위치가 프레임 안에 들어오는가

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f3_camera_manual.py --corrections 0,4,8.2,12
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SETTLE_S = 3.0
WALK_S = 1.0
STIMULUS_CAMERA = {"width": 160, "height": 120, "fx": 120.0, "fy": 120.0,
                   "cx": 79.5, "cy": 59.5}
#: 머리 링크 기준 카메라 위치 (링크 좌표). D47의 잠정값을 그대로 쓴다 `[추정]`
CAM_OFFSET_POS = (0.08, 0.0, 0.05)


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="머리 카메라 수동 포즈 재측정")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--corrections", default="0,4,8.2,12")
    parser.add_argument("--distance", type=float, default=None,
                        help="발사 거리 (기본은 D104의 f3_logic.LAUNCH_DISTANCE_M)")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--physics_dt", type=float, default=None)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_camera_manual.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import f3_logic as f3
    from scripts import p1_logic as p1
    from scripts.f1_dodge import _as_torch
    from scripts.p1_env_check import POLICIES, _apply_common

    corrections = [float(x) for x in args.corrections.split(",")]
    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    env_cfg.scene.robot.spawn.usd_path = str(
        PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.terminations.base_contact = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.sim.dt = float(args.physics_dt or f1.PHYSICS_DT_S)
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    env_cfg.episode_length_s = 30.0
    # **링크에 붙이지 않는다**: 장면 루트 아래 독립 prim으로 두고 매 스텝 포즈를 쓴다
    env_cfg.scene.head_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/HeadCam",
        update_period=policy_dt, width=STIMULUS_CAMERA["width"],
        height=STIMULUS_CAMERA["height"], data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=15.0, horizontal_aperture=20.0,
                                         clipping_range=(0.05, 60.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0),
                                   convention="world"),
    )
    setup["camera"] = {"prim_path": "{ENV_REGEX_NS}/HeadCam",
                       "mount": "매 정책 스텝 수동 포즈 (머리 링크 자세 ⊗ 고정 보정)",
                       "offset_pos_head_frame": list(CAM_OFFSET_POS),
                       "resolution": [STIMULUS_CAMERA["width"], STIMULUS_CAMERA["height"]],
                       "launch_distance_m": float(args.distance or f3.LAUNCH_DISTANCE_M)}

    rows, started = [], time.monotonic()
    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        import torch
        from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul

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
        runner = create_rsl_rl_runner(wrapped, agent_cfg)
        checkpoint = p1.resolve_checkpoint(args.checkpoint, POLICIES[args.policy]["checkpoint"])
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=wrapped.unwrapped.device)
        setup["checkpoint"] = str(checkpoint)

        u = wrapped.unwrapped
        robot, camera = u.scene["robot"], u.scene["head_cam"]
        head_idx = list(robot.body_names).index("head_link")
        step_dt = float(u.step_dt)
        n, dev = u.num_envs, u.device
        offset = torch.tensor(CAM_OFFSET_POS, device=dev).repeat(n, 1)
        width, height = STIMULUS_CAMERA["width"], STIMULUS_CAMERA["height"]

        def pose_camera(correction_deg: float):
            """머리 링크 자세 ⊗ 고정 보정을 카메라에 써 넣는다 (D96)."""
            head_pos = _as_torch(robot.data.body_pos_w)[:, head_idx]
            head_quat = _as_torch(robot.data.body_quat_w)[:, head_idx]
            corr = torch.tensor(f1.pitch_correction_quat(correction_deg),
                                device=dev).repeat(n, 1)
            # Isaac Lab의 quat_mul은 (x, y, z, w)를 받는다 (D70)
            cam_quat = quat_mul(head_quat, corr)
            cam_pos = head_pos + quat_apply(head_quat, offset)
            camera.set_world_poses(cam_pos, cam_quat, convention="world")
            return cam_pos, cam_quat

        for correction in corrections:
            wrapped.reset()
            obs = wrapped.get_observations()
            action = None
            for step in range(int(round(SETTLE_S / step_dt))):
                if step % hold == 0:
                    pose_camera(correction)
                    with torch.inference_mode():
                        action = policy(obs)
                with torch.inference_mode():
                    obs, _, _, _ = wrapped.step(action)
            pose_camera(correction)
            _ = camera.data.output["rgb"]

            K = _as_torch(camera.data.intrinsic_matrices)[0].tolist()
            measured = {"fx": round(K[0][0], 3), "fy": round(K[1][1], 3),
                        "cx": round(K[0][2], 3), "cy": round(K[1][2], 3)}
            cam_pos = _as_torch(camera.data.pos_w)
            cam_quat_ros = _as_torch(camera.data.quat_w_ros)
            axis = torch.zeros_like(cam_pos)
            axis[:, 2] = 1.0
            axis_w = quat_apply(cam_quat_ros, axis)
            elevation = torch.rad2deg(torch.asin(axis_w[:, 2].clamp(-1.0, 1.0)))
            v_horizon = measured["cy"] + measured["fy"] * torch.tan(torch.deg2rad(elevation))

            def to_pixels(points_w):
                local = quat_apply_inverse(cam_quat_ros, points_w - cam_pos)
                z = local[:, 2].clamp_min(1e-6)
                return (measured["fx"] * local[:, 0] / z + measured["cx"],
                        measured["fy"] * local[:, 1] / z + measured["cy"], local[:, 2])

            bearings = {}
            root_quat_l = _as_torch(robot.data.root_quat_w).tolist()
            head_quat_l = _as_torch(robot.data.body_quat_w)[:, head_idx].tolist()
            yaws = [f1.yaw_from_quat(q) for q in root_quat_l]
            head_yaws = [f1.yaw_from_quat(q) for q in head_quat_l]
            yaw_gap = [abs((h - r + 3.14159) % 6.28318 - 3.14159) for h, r in
                       zip(head_yaws, yaws)]
            speed = f3.TRAIN_SPEED_M_S        # 주 조건 (D86)
            distance = float(args.distance or f3.LAUNCH_DISTANCE_M)    # D104
            flight = f3.flight_time(speed, distance)
            for bearing in f1.BEARINGS_DEG:
                # D103: 공은 **로봇 머리 방향 기준**으로 배치한다 (요가 ±π로 무작위다)
                offsets = [f1.launch_offset_world(bearing, yaw, distance)
                           for yaw in head_yaws]
                launch = _as_torch(robot.data.root_pos_w).clone()
                launch[:, 0] += torch.tensor([o[0] for o in offsets], device=dev)
                launch[:, 1] += torch.tensor([o[1] for o in offsets], device=dev)
                launch[:, 2] += f1.HIT_COLLIDERS[0]["centre_z"]
                aim = _as_torch(robot.data.root_pos_w).clone()
                aim[:, 2] += f1.HIT_COLLIDERS[0]["centre_z"]
                # 공은 날아오면서 **화면 중앙으로 수렴**한다. 비행 구간을 따라 본다.
                along = {}
                for frac in (0.0, 0.25, 0.5, 0.75, 0.9):
                    point = launch + (aim - launch) * frac
                    # 포물선 상승분 (같은 높이로 되돌아오는 발사, D81)
                    t = frac * flight
                    point[:, 2] += 0.5 * 9.81 * flight * t - 0.5 * 9.81 * t * t
                    uu, vv, zz = to_pixels(point)
                    inside = ((uu >= 0) & (uu < width) & (vv >= 0) & (vv < height) & (zz > 0))
                    # t90까지만 본다: 도착점은 카메라 자기 위치와 겹쳐 투영이 발산한다
                    along[f"t{int(frac*100)}"] = {
                        "u_mean": round(float(uu.mean()), 1),
                        "v_mean": round(float(vv.mean()), 1),
                        "inside": f"{int(inside.sum())}/{n}",
                        "inside_fraction": round(float(inside.float().mean()), 4)}
                bearings[f"{bearing:+.0f}deg"] = along

            # 추적 확인: 전진 1 s 뒤 머리와 카메라의 변위
            head0 = _as_torch(robot.data.body_pos_w)[:, head_idx].clone()
            cam0 = cam_pos.clone()
            for step in range(int(round(WALK_S / step_dt))):
                term = u.command_manager.get_term("base_velocity")
                term.vel_command_b[:, 0] = 1.0
                term.vel_command_b[:, 1] = 0.0
                term.vel_command_b[:, 2] = 0.0
                if step % hold == 0:
                    pose_camera(correction)
                    with torch.inference_mode():
                        action = policy(obs)
                with torch.inference_mode():
                    obs, _, _, _ = wrapped.step(action)
            pose_camera(correction)
            _ = camera.data.output["rgb"]
            head_move = (_as_torch(robot.data.body_pos_w)[:, head_idx] - head0).norm(dim=-1)
            cam_move = (_as_torch(camera.data.pos_w) - cam0).norm(dim=-1)
            tilt = torch.rad2deg(torch.arccos(
                (-_as_torch(robot.data.projected_gravity_b)[:, 2]).clamp(-1.0, 1.0)))

            row = {
                "correction_deg": correction, "intrinsics": measured,
                "intrinsics_match": all(abs(measured[k] - STIMULUS_CAMERA[k]) <= 0.6
                                        for k in ("fx", "fy", "cx", "cy")),
                "optical_axis_elevation_deg": {"mean": round(float(elevation.mean()), 2),
                                               "std": round(float(elevation.std()), 3),
                                               "min": round(float(elevation.min()), 2),
                                               "max": round(float(elevation.max()), 2)},
                "horizon_row_px": {"mean": round(float(v_horizon.mean()), 1),
                                   "cy": measured["cy"], "frame_height": height},
                "ball_in_frame_along_flight": bearings,
                "head_vs_root_yaw_deg": {"mean": round(sum(yaw_gap) / len(yaw_gap) * 57.2958, 2),
                                         "max": round(max(yaw_gap) * 57.2958, 2)},
                "tracking": {"head_moved_m": round(float(head_move.mean()), 4),
                             "camera_moved_m": round(float(cam_move.mean()), 4),
                             "follows_head": bool(float(cam_move.mean())
                                                  > 0.8 * float(head_move.mean())
                                                  and float(head_move.mean()) > 0.1)},
                "body_tilt_deg": {"mean": round(float(tilt.mean()), 2)},
            }
            rows.append(row)
            print(f"  보정 {correction:>5.1f}°: 광축 {row['optical_axis_elevation_deg']['mean']:+.2f}° "
                  f"(분산 {row['optical_axis_elevation_deg']['std']}) 지평선 "
                  f"{row['horizon_row_px']['mean']} px | 추적 머리 "
                  f"{row['tracking']['head_moved_m']} vs 카메라 {row['tracking']['camera_moved_m']} m "
                  f"-> {'O' if row['tracking']['follows_head'] else 'X'} | 공 "
                  + " ".join(f"{k} 발사 {v['t0']['inside']} 중간 {v['t50']['inside']} "
                             f"t90 {v['t90']['inside']}" for k, v in bearings.items()),
                  flush=True)

        Path(args.out).write_text(json.dumps(
            {"stage": "f3_camera_manual", "setup": setup, "rows": rows,
             "runtime_s": time.monotonic() - started,
             "note": "카메라를 링크에 붙이지 않고 매 정책 스텝 포즈를 써 넣는다 (D96)"},
            indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
