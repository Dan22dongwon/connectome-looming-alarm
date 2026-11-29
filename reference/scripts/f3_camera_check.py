"""P2: 폐루프 카메라 기하 확인 (F-3 설계 5절, D87의 +8.2° 보정).

세 가지를 잰다.
1. 머리 카메라의 **내부 파라미터**가 E0 자극 카메라(`configs/E0_stimuli.yaml`: 160×120,
   fx = fy = 120, cx = 79.5, cy = 59.5)와 같은가
2. +8.2° 보정 후 **지평선**이 화면 어디에 오는가 (멀리 있는 눈높이 점을 투영해서)
3. 평가 3방향(−25 / 0 / +25°)에서 **공 발사 위치가 프레임 안에 들어오는가**

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f3_camera_check.py --num_envs 16
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SETTLE_S = 3.0
#: E0 자극 카메라 (configs/E0_stimuli.yaml) - 비교 기준
STIMULUS_CAMERA = {"width": 160, "height": 120, "fx": 120.0, "fy": 120.0,
                   "cx": 79.5, "cy": 59.5}
PITCH_CORRECTION_DEG = 8.2          # D87


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="P2 카메라 기하 확인")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--physics_dt", type=float, default=None)
    parser.add_argument("--pitch_correction", type=float, default=None,
                        help="보정 각도(도). 기본값은 D87의 +8.2")
    parser.add_argument("--tag", default="d87")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_camera_check.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import p1_logic as p1
    from scripts.f1_dodge import _as_torch
    from scripts.p1_env_check import POLICIES, _apply_common

    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    env_cfg.scene.robot.spawn.usd_path = str(
        PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.terminations.base_contact = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.sim.dt = float(args.physics_dt or f1.PHYSICS_DT_S)
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    env_cfg.episode_length_s = 20.0

    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    correction = (PITCH_CORRECTION_DEG if args.pitch_correction is None
                  else float(args.pitch_correction))
    half = math.radians(correction) / 2
    # 몸체 y축 둘레로 **위로** 보정: (x, y, z, w) 순서 (D70)
    rot = (0.0, -math.sin(half), 0.0, math.cos(half))
    env_cfg.scene.head_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/head_link/HeadCam",
        update_period=policy_dt, width=STIMULUS_CAMERA["width"],
        height=STIMULUS_CAMERA["height"], data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=15.0, horizontal_aperture=20.0,
                                         clipping_range=(0.05, 60.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.08, 0.0, 0.05), rot=rot, convention="world"),
    )
    setup["camera"] = {"pitch_correction_deg": correction,
                       "offset_rot_xyzw": list(rot), "focal_length_mm": 15.0,
                       "horizontal_aperture_mm": 20.0,
                       "resolution": [STIMULUS_CAMERA["width"], STIMULUS_CAMERA["height"]]}

    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        import torch
        from isaaclab.utils.math import quat_apply_inverse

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
        step_dt = float(u.step_dt)
        obs = wrapped.get_observations()
        action = None
        for step in range(int(round(SETTLE_S / step_dt))):
            if step % hold == 0:
                with torch.inference_mode():
                    action = policy(obs)
            with torch.inference_mode():
                obs, _, _, _ = wrapped.step(action)
        _ = camera.data.output["rgb"]              # 렌더를 한 번 돌려 데이터를 채운다

        # 0. 카메라가 머리를 **따라가는가**: 전진 명령 1 s 뒤 카메라와 머리의 변위를 비교한다
        head_idx = list(robot.body_names).index("head_link")
        head0 = _as_torch(robot.data.body_pos_w)[:, head_idx].clone()
        cam0 = _as_torch(camera.data.pos_w).clone()
        for step in range(int(round(1.0 / step_dt))):
            term = u.command_manager.get_term("base_velocity")
            term.vel_command_b[:, 0] = 1.0
            term.vel_command_b[:, 1] = 0.0
            term.vel_command_b[:, 2] = 0.0
            if step % hold == 0:
                with torch.inference_mode():
                    action = policy(obs)
            with torch.inference_mode():
                obs, _, _, _ = wrapped.step(action)
        _ = camera.data.output["rgb"]
        head_move = (_as_torch(robot.data.body_pos_w)[:, head_idx] - head0).norm(dim=-1)
        cam_move = (_as_torch(camera.data.pos_w) - cam0).norm(dim=-1)
        tracking = {"head_moved_m": round(float(head_move.mean()), 4),
                    "camera_moved_m": round(float(cam_move.mean()), 4),
                    "follows_head": bool(float(cam_move.mean()) > 0.5 * float(head_move.mean())
                                         and float(head_move.mean()) > 0.1)}

        K = _as_torch(camera.data.intrinsic_matrices)[0].tolist()
        measured = {"fx": round(K[0][0], 3), "fy": round(K[1][1], 3),
                    "cx": round(K[0][2], 3), "cy": round(K[1][2], 3)}
        matches = {k: abs(measured[k] - STIMULUS_CAMERA[k]) <= 0.6
                   for k in ("fx", "fy", "cx", "cy")}

        cam_pos = _as_torch(camera.data.pos_w)
        cam_quat_ros = _as_torch(camera.data.quat_w_ros)
        width, height = STIMULUS_CAMERA["width"], STIMULUS_CAMERA["height"]

        def to_pixels(points_w):
            """세계 좌표 → 픽셀 (ROS 관례: +Z 전방, +X 우, +Y 하)."""
            local = quat_apply_inverse(cam_quat_ros, points_w - cam_pos)
            z = local[:, 2].clamp_min(1e-6)
            uu = measured["fx"] * local[:, 0] / z + measured["cx"]
            vv = measured["fy"] * local[:, 1] / z + measured["cy"]
            return uu, vv, local[:, 2]

        # 2. 지평선: **광축의 고도각**에서 직접 구한다. 멀리 있는 점을 투영하는 방식은
        #    깊이가 0에 가까워질 때 발산해서 쓸 수 없었다(첫 측정에서 −2.5e8이 나왔다).
        from isaaclab.utils.math import quat_apply

        axis = torch.zeros_like(cam_pos)
        axis[:, 2] = 1.0                      # ROS 관례: 광축 = +Z
        axis_w = quat_apply(cam_quat_ros, axis)
        elevation = torch.rad2deg(torch.asin(axis_w[:, 2].clamp(-1.0, 1.0)))   # 위가 양수
        # 광축이 위로 e도면 지평선은 중심보다 fy·tan(e) 아래에 온다
        v_horizon = measured["cy"] + measured["fy"] * torch.tan(torch.deg2rad(elevation))
        # 교차 확인: 10 m 앞 눈높이 점을 투영한다
        fwd_flat = axis_w.clone()
        fwd_flat[:, 2] = 0.0
        fwd_flat = fwd_flat / fwd_flat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        probe = cam_pos + fwd_flat * 10.0
        probe[:, 2] = cam_pos[:, 2]
        _, v_probe, depth_probe = to_pixels(probe)

        # 3. 평가 3방향의 공 발사 위치
        bearings = {}
        for bearing in f1.BEARINGS_DEG:
            lx, ly = f1.launch_xy(bearing)
            aim_z = f1.HIT_COLLIDERS[0]["centre_z"]
            launch = _as_torch(robot.data.root_pos_w).clone()
            launch[:, 0] += lx
            launch[:, 1] += ly
            launch[:, 2] += aim_z
            uu, vv, zz = to_pixels(launch)
            inside = ((uu >= 0) & (uu < width) & (vv >= 0) & (vv < height) & (zz > 0))
            bearings[f"{bearing:+.0f}deg"] = {
                "u_mean": round(float(uu.mean()), 1), "v_mean": round(float(vv.mean()), 1),
                "depth_m_mean": round(float(zz.mean()), 2),
                "inside_frame": f"{int(inside.sum())}/{u.num_envs}",
                "inside_fraction": round(float(inside.float().mean()), 4)}

        tilt = torch.rad2deg(torch.arccos(
            (-_as_torch(robot.data.projected_gravity_b)[:, 2]).clamp(-1.0, 1.0)))
        payload = {
            "stage": "f3_camera_check", "setup": setup, "tracking": tracking,
            "intrinsics": {"measured": measured, "stimulus_reference": STIMULUS_CAMERA,
                           "matches_within_0p6px": matches,
                           "all_match": all(matches.values())},
            "optical_axis_elevation_deg": {"mean": round(float(elevation.mean()), 2),
                                           "min": round(float(elevation.min()), 2),
                                           "max": round(float(elevation.max()), 2)},
            "horizon_row_px_from_10m_probe": {"mean": round(float(v_probe.mean()), 1),
                                              "depth_m": round(float(depth_probe.mean()), 2)},
            "horizon_row_px": {"mean": round(float(v_horizon.mean()), 1),
                               "min": round(float(v_horizon.min()), 1),
                               "max": round(float(v_horizon.max()), 1),
                               "frame_height": height, "image_centre_cy": measured["cy"],
                               "fraction_from_top": round(float(v_horizon.mean()) / height, 3)},
            "ball_launch_in_frame": bearings,
            "body_tilt_deg": {"mean": round(float(tilt.mean()), 2),
                              "max": round(float(tilt.max()), 2)},
            "note": "ROS 관례(+Z 전방)로 투영했다. 지평선 행이 cy에 가까우면 보정이 맞다",
        }
        payload["tag"] = args.tag
        out = Path(args.out)
        if out.exists():
            old = json.loads(out.read_text(encoding="utf-8"))
            runs = [r for r in old.get("runs", []) if r.get("tag") != args.tag]
        else:
            runs = []
        out.write_text(json.dumps({"stage": "f3_camera_check",
                                   "runs": runs + [payload]}, indent=1,
                                  ensure_ascii=False, default=str) + "\n",
                       encoding="utf-8")
        print(f"  추적: 머리 {tracking['head_moved_m']} m 이동 vs 카메라 "
              f"{tracking['camera_moved_m']} m -> "
              f"{'따라간다' if tracking['follows_head'] else '**따라가지 않는다**'}")
        print(f"  내부 파라미터 {measured} vs 자극 {STIMULUS_CAMERA} -> "
              f"{'일치' if payload['intrinsics']['all_match'] else '불일치'}")
        print(f"  광축 고도각 {payload['optical_axis_elevation_deg']['mean']}° "
              f"(10 m 점 투영으로는 {payload['horizon_row_px_from_10m_probe']['mean']} px)")
        print(f"  지평선 행 {payload['horizon_row_px']['mean']} / {height} px "
              f"(cy = {measured['cy']}, 위에서 {payload['horizon_row_px']['fraction_from_top']*100:.0f} %)")
        for name, b in bearings.items():
            print(f"  공 발사 {name}: 픽셀 ({b['u_mean']}, {b['v_mean']}) 깊이 {b['depth_m_mean']} m "
                  f"프레임 안 {b['inside_frame']}")
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
