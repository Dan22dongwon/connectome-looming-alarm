"""D439 E1 - R0clip + pose1 + 킥 OFF + 손 자르기 + URDF 2024 토크 한계에서 RTX 머리 카메라 피치 보정 쓸기.

GF 회로·학습·회피 명령 없음 `[확실]`: 로봇은 명령 0으로 **서 있고**, 카메라는 수동 포즈(D96)로
보정 후보 다섯 개를 블록마다 바꿔 찍는다(카메라는 물리에 끼어들지 않는다). 공은 **유령 공**(충돌 없음)이라
로봇 상태를 바꾸지 않는다. 영상 판독은 `scripts/f4_e1_report.py`(CPU)가 한다 - 여기서는 원자료만 쓴다.

장면은 D403 GF 카메라 경로와 같다(`f3_smoke.build`: 단색 바닥 설정 · 균일 돔 조명 · 환경 간격 100 m ·
물리 0.00125 s) + 카메라 설정은 `f3_capture`와 같다(160×120 · 15 mm/20 mm · 자르기 0.05~60 m).

    OMNI_KIT_ACCEPT_EULA=yes env -u PYTHONPATH ~/miniforge3/envs/isaac_env/bin/python \\
        scripts/f4_e1_camera.py --num_envs 64 --seed 20261125 --label main
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: 사전등록 일정 (D439) `[확실]`
WARM_S = 1.0                       # 0~1 s: 서기 시작 (기록하되 판정에 쓰지 않는다)
BLOCK_S = 0.4                      # 후보 하나의 블록 길이
USE_LAST_S = 0.2                   # 블록의 마지막 0.2 s(10프레임)만 판정에 쓴다 (렌더 지연 배제)
ROUND_S = 1.0                      # 공 한 판
LAUNCH_AT_S = 0.1                  # 판 시작 뒤 발사
SPEED_M_S = 10.0                   # D403 주 속도
DISTANCE_M = 6.0                   # D282 기하 확인 거리
BEARINGS_DEG = (-25.0, -12.5, 0.0, 12.5, 25.0)
SAVE_ENVS = 8                      # 원영상을 전부 남기는 환경 수


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="D439 E1 카메라 피치 보정 쓸기 (RTX)")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--label", default="main")
    parser.add_argument("--smoke", action="store_true", help="배선 확인 - 후보 2개 · 공 2판, 판정에 안 쓴다")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seconds", type=float, default=1000.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--env_spacing", type=float, default=None)
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    args.plain_floor = True
    if hasattr(args, "enable_cameras"):
        args.enable_cameras = True

    import numpy as np

    from scripts import f1_logic as f1
    from scripts import f3_logic as f3
    from scripts import f4_r0clip_profile as rp
    from scripts import p1_logic as p1
    from scripts.f3_smoke import build

    cfg = rp.load()
    bad = rp.profile_problems(cfg) + rp.seed_problems(args.seed)
    if bad:
        raise SystemExit("프로필 관문 실패:\n  " + "\n  ".join(bad))
    candidates = [float(c) for c in cfg["camera"]["e1_candidates_deg"]]
    if args.smoke:
        candidates = candidates[1:3]
    order = candidates + candidates[::-1]          # 정방향 + 역방향 (시간 흐름과 후보를 떼어 놓는다)

    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
    # 유령 공: 충돌을 끈다 - 서 있는 로봇을 맞혀 넘어뜨리지 않게 (영상에는 보인다)
    env_cfg.scene.ball.spawn.collision_props.collision_enabled = False
    rp.apply_env_cfg(env_cfg, cfg, setup)

    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    policy_dt = f3.POLICY_DT_S
    cam = cfg["camera"]
    env_cfg.scene.head_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/HeadCam", update_period=policy_dt,
        width=int(cam["intrinsics"]["width"]), height=int(cam["intrinsics"]["height"]),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=float(cam["intrinsics"]["focal_length_mm"]),
                                         horizontal_aperture=float(cam["intrinsics"]["horizontal_aperture_mm"]),
                                         clipping_range=tuple(cam["clipping_range_m"])),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
    )
    out_dir = PROJECT_ROOT / "reports" / "d439"
    frames_dir = PROJECT_ROOT / "data" / "derived" / f"e1_d439_{args.label}"
    out_path = out_dir / f"e1_raw_{args.label}.json"
    if out_path.exists() or frames_dir.exists():
        raise SystemExit(f"이미 있다 - 덮지 않는다: {out_path} / {frames_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True)

    started = time.monotonic()
    timings = {}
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

        from scripts.f1_dodge import _as_torch

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        runner = create_rsl_rl_runner(wrapped, agent_cfg)
        ckpt = PROJECT_ROOT / cfg["motor_layer"]["checkpoint"]
        runner.load(str(ckpt))
        policy = runner.get_inference_policy(device=wrapped.unwrapped.device)
        u = wrapped.unwrapped
        robot, camera, ball = u.scene["robot"], u.scene["head_cam"], u.scene["ball"]
        setup["r0clip_runtime"] = rp.runtime_checks(u, robot, cfg, ckpt)
        timings["startup_s"] = time.monotonic() - started

        n, dev = u.num_envs, u.device
        step_dt = float(u.step_dt)
        hold = f1.physics_steps_per_decision(policy_dt, step_dt)
        head_idx = list(robot.body_names).index("head_link")
        offset = torch.tensor(cam["offset_m"], device=dev, dtype=torch.float32).repeat(n, 1)
        origins = _as_torch(u.scene.env_origins).clone()

        wrapped.reset()
        setup["pose1_write"] = rp.write_pose1(u, robot, env_cfg, cfg, step_dt)
        obs = wrapped.get_observations()
        term = u.command_manager.get_term("base_velocity")

        def pose_camera(c_deg):
            hp = _as_torch(robot.data.body_pos_w)[:, head_idx]
            hq = _as_torch(robot.data.body_quat_w)[:, head_idx]
            corr = torch.tensor(f1.pitch_correction_quat(c_deg), device=dev).repeat(n, 1)
            camera.set_world_poses(hp + quat_apply(hq, offset), quat_mul(hq, corr), convention="world")

        def park_ball():
            st = ball.data.default_root_state.clone()
            st[:, 0:3] = origins
            st[:, 2] = -30.0                     # 바닥 아래 (불투명 바닥에 가려 안 보인다)
            st[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev)
            st[:, 7:13] = 0.0
            ball.write_root_state_to_sim(st)

        flight = f3.flight_time(SPEED_M_S, DISTANCE_M)
        flight_steps = f3.flight_steps(SPEED_M_S, DISTANCE_M)
        rng = np.random.default_rng(args.seed)

        def launch(round_index):
            hq = _as_torch(robot.data.body_quat_w)[:, head_idx].tolist()
            root = _as_torch(robot.data.root_pos_w)
            st = ball.data.default_root_state.clone()
            plan = []
            for e in range(n):
                b = BEARINGS_DEG[(e + round_index) % len(BEARINGS_DEG)]
                yaw = f1.yaw_from_quat(hq[e])
                lx, ly = f1.launch_offset_world(b, yaw, DISTANCE_M)
                vx, vy = f1.launch_velocity_world(b, SPEED_M_S, yaw)
                dy = f3.couple_offset_to_bearing(f3.sample_aim_lateral(rng), b, f3.MAIN_COUPLING)
                ax = float(root[e, 0]) - dy * math.sin(yaw)
                ay = float(root[e, 1]) + dy * math.cos(yaw)
                st[e, 0], st[e, 1] = ax + lx, ay + ly
                st[e, 2] = float(root[e, 2]) + f1.HIT_COLLIDERS[0]["centre_z"]
                st[e, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev)
                st[e, 7], st[e, 8], st[e, 9] = vx, vy, 0.5 * 9.81 * flight
                st[e, 10:13] = 0.0
                plan.append({"bearing_deg": b, "aim_dy_m": round(dy, 4), "head_yaw_rad": round(yaw, 6)})
            ball.write_root_state_to_sim(st)
            return plan

        K = None
        warm_steps = int(round(WARM_S / policy_dt))
        block_steps = int(round(BLOCK_S / policy_dt))
        round_steps = int(round(ROUND_S / policy_dt))
        launch_off = int(round(LAUNCH_AT_S / policy_dt))
        sched = []                                 # (단계, 후보, 블록/판 번호, 블록 안 스텝)
        for s in range(warm_steps):
            sched.append(("warm", order[0], -1, s))
        for k, c in enumerate(order):
            for s in range(block_steps):
                sched.append(("stand", c, k, s))
        for k, c in enumerate(order):
            for s in range(round_steps):
                sched.append(("ball", c, k, s))
        total = len(sched)
        setup["e1_schedule"] = {"warm_s": WARM_S, "block_s": BLOCK_S, "use_last_s": USE_LAST_S,
                                "round_s": ROUND_S, "launch_at_s": LAUNCH_AT_S, "order": order,
                                "speed_m_s": SPEED_M_S, "distance_m": DISTANCE_M, "flight_s": flight,
                                "flight_steps": flight_steps, "bearings_deg": list(BEARINGS_DEG),
                                "coupling": f3.MAIN_COUPLING, "ball": "유령 공 (충돌 꺼짐)",
                                "policy_steps": total, "hold": hold, "smoke": bool(args.smoke)}
        park_ball()
        frames_rec = []
        saved_stand = {}                           # 블록 마지막 프레임 (모든 환경)
        saved_ball = {}                            # 판별 원영상 (앞 SAVE_ENVS 환경)
        plans = {}
        gray_frames, gray_index = [], []
        loop_start = time.monotonic()
        for i, (phase, c, k, s) in enumerate(sched):
            if phase == "ball" and s == 0:
                park_ball()
            if phase == "ball" and s == launch_off:
                plans[k] = launch(k)
            pose_camera(c)
            with torch.inference_mode():
                action = policy(obs)
            for _ in range(hold):
                term.vel_command_b[:] = 0.0
                with torch.inference_mode():
                    obs, _, _, _ = wrapped.step(action)
            rgb = _as_torch(camera.data.output["rgb"])[..., :3].to(torch.uint8).cpu().numpy()
            if K is None:
                K = _as_torch(camera.data.intrinsic_matrices)[0].tolist()
            cp = _as_torch(camera.data.pos_w)
            cq = _as_torch(camera.data.quat_w_ros)
            z_w = quat_apply(cq, torch.tensor([[0.0, 0.0, 1.0]], device=dev).repeat(n, 1))
            x_w = quat_apply(cq, torch.tensor([[1.0, 0.0, 0.0]], device=dev).repeat(n, 1))
            elev = torch.rad2deg(torch.asin(z_w[:, 2].clamp(-1, 1)))
            roll = torch.rad2deg(torch.asin(x_w[:, 2].clamp(-1, 1)))
            height = cp[:, 2] - origins[:, 2]
            bl = quat_apply_inverse(cq, _as_torch(ball.data.root_pos_w) - cp)
            bz = bl[:, 2].clamp_min(1e-6)
            bu = K[0][0] * bl[:, 0] / bz + K[0][2]
            bv = K[1][1] * bl[:, 1] / bz + K[1][2]
            tilt = torch.rad2deg(torch.arccos((-_as_torch(robot.data.projected_gravity_b)[:, 2]).clamp(-1, 1)))
            rec = {"i": i, "t_s": round((i + 1) * policy_dt, 4), "phase": phase, "c": c, "k": k, "s": s,
                   "elev_pose_deg": [round(float(v), 5) for v in elev],
                   "roll_pose_deg": [round(float(v), 5) for v in roll],
                   "cam_height_m": [round(float(v), 5) for v in height],
                   "tilt_deg": [round(float(v), 4) for v in tilt]}
            if phase == "ball":
                rec["ball_proj"] = [[round(float(a), 2), round(float(b), 2), round(float(z), 3)]
                                    for a, b, z in zip(bu, bv, bl[:, 2])]
                saved_ball.setdefault(k, []).append(rgb[:SAVE_ENVS])
                # 공 판독은 모든 환경에 필요하다 - 공 덩어리만 줄여 남긴다 (화소 마스크 요약은 보고 쪽)
                from scripts import f4_e1_image as im

                g = im.gray(rgb)
                rec["ball_img"] = [im.ball_stats(im.ball_mask(rgb[e]), g[e]) for e in range(n)]
            if phase in ("stand", "warm"):
                # 지평선 판독은 CPU에서 한다 (GPU 시간 절약) - f3_capture와 같은 회색조를 남긴다
                gray_frames.append(rgb.astype(np.float32).mean(axis=-1).clip(0, 255).astype(np.uint8))
                gray_index.append(i)
                if phase == "stand" and s == block_steps - 1:
                    saved_stand[k] = rgb
            frames_rec.append(rec)
            if i % 50 == 0:
                print(f"[e1] {i}/{total} {phase} c={c:+.1f} 경과 {time.monotonic() - loop_start:.0f}s", flush=True)
        timings["loop_s"] = time.monotonic() - loop_start
        np.savez_compressed(frames_dir / "stand_block_end.npz",
                            **{f"k{k}": v for k, v in saved_stand.items()})
        np.savez_compressed(frames_dir / "stand_gray.npz", gray=np.stack(gray_frames),
                            frame_index=np.array(gray_index))
        np.savez_compressed(frames_dir / "ball_rounds.npz",
                            **{f"k{k}": np.stack(v) for k, v in saved_ball.items()})
        payload = {"stage": "d439_e1_camera", "registered": "D439", "label": args.label,
                   "setup": setup, "intrinsics_K": K, "candidates": candidates, "order": order,
                   "plans": plans, "frames": frames_rec, "frames_dir": str(frames_dir.relative_to(PROJECT_ROOT)),
                   "timings_s": timings, "runtime_s": time.monotonic() - started,
                   "note": ("[확실] GF 회로·학습·회피 명령 없음. 공은 유령 공. 카메라 판독은 f4_e1_report.py")}
        out_path.write_text(json.dumps(payload, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        print(f"[e1] 끝 {payload['runtime_s']:.0f}s -> {out_path}", flush=True)
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
