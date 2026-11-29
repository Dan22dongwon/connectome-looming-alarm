"""단계 2-③ 1부: 실제 카메라 프레임을 기록한다 (감지기는 나중에 따로 돌린다).

감지기(특히 Brian2 회로)는 학습 루프 안에서 돌릴 수 없으므로(처리량 실측, 설계 2절),
**프레임을 먼저 기록**하고 감지기는 오프라인으로 돌린다. 기록에는 D91이 요구한
**이동 상태**(정지 / 저속 / 고속)와 **공 없는 에피소드**가 함께 들어간다.

프레임은 회색조 uint8로 `data/derived/f3_capture/`에 저장한다(git 추적 안 함).

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f3_capture.py --speed 10 --episodes 4
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

OUT_DIR = PROJECT_ROOT / "data" / "derived" / "f3_capture"
#: 기록 창: 발사 전 0.2 s부터 도착 뒤 0.1 s까지
PRE_S, POST_S = 0.2, 0.1
#: 이동 상태 (D91). 값은 ‖(vx, vy, yaw)‖₁의 목표 구간이다
MOVEMENT_STATES = {"still": (0.0, 0.0), "slow": (0.1, 0.5), "fast": (0.5, 1.5)}


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="F-3 카메라 프레임 기록")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--speed", type=float, default=10.0)
    parser.add_argument("--distance", type=float, default=None)
    parser.add_argument("--movement", default="still,slow,fast")
    parser.add_argument("--correction_deg", type=float, default=None,
                        help="카메라 피치 보정각. 기본은 설정의 제어기별 값 "
                             "(D87 v1 +8.2° · D281 v5 −3.4°)")
    parser.add_argument("--env_spacing", type=float, default=None)
    parser.add_argument("--textured_floor", action="store_true",
                        help="지면 재질을 원래대로 둔다 (기본은 단색)")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--allow_stock", action="store_true",
                        help="재고 체크포인트를 일부러 쓸 때만 (카메라 기하가 다르다, D279)")
    parser.add_argument("--controller", default=None,
                        help="하위 제어기 이름 - 회피 명령을 설정의 그 제어기 값으로 읽는다")
    parser.add_argument("--paired", action="store_true",
                        help="2차: L·발사 창을 설정에서 받고 계획을 (시드, 환경, 에피소드)로 뽑는다")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=1000.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--out-dir", dest="out_dir", default=str(OUT_DIR),
                        help="클립과 manifest를 쓸 폴더 - 앞선 캡처를 덮지 않으려면 "
                             "새 폴더를 준다 (D121: 독립 결합 캡처는 [탐색]으로 보존)")
    parser.add_argument("--coupling", default=None,
                        help="방위와 맞을 쪽의 결합 (기본값은 f3.MAIN_COUPLING = 일치, D111)")
    parser.add_argument("--profile", default=None, choices=("f4_gf_r0clip",),
                        help="D439 V2: R0clip 운동층(pose1·킥 OFF·손 자르기·URDF 2024 토크 한계)을 "
                             "configs/F4_gf_r0clip.yaml에서 건다. 주지 않으면 기존 경로 그대로다")
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    args.plain_floor = not args.textured_floor

    import numpy as np

    from scripts import f1_logic as f1
    from scripts import f3_logic as f3
    from scripts import p1_logic as p1
    from scripts.f3_smoke import build
    from scripts.p1_env_check import POLICIES

    states = [s for s in args.movement.split(",") if s]
    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
    profile_cfg = None
    if args.profile:
        # D439 V2 - 별도 설정. F3_connectome.yaml의 제어기·보정각 표는 읽지 않는다
        from scripts import f4_r0clip_profile as rp

        profile_cfg = rp.load()
        bad = rp.profile_problems(profile_cfg) + rp.seed_problems(args.seed)
        if bad:
            raise SystemExit("R0clip 프로필 설정 관문 실패:\n  " + "\n  ".join(bad))
        rp.apply_env_cfg(env_cfg, profile_cfg, setup)
        args.correction_deg = rp.correction_for_capture(profile_cfg, args.correction_deg)

    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    policy_dt = f3.POLICY_DT_S
    env_cfg.scene.head_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/HeadCam", update_period=policy_dt,
        width=160, height=120, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=15.0, horizontal_aperture=20.0,
                                         clipping_range=(0.05, 60.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0),
                                   convention="world"),
    )
    setup["camera"] = {"width": 160, "height": 120, "fps": round(1.0 / policy_dt, 1),
                       "correction_deg": args.correction_deg,
                       "mount": "매 정책 스텝 수동 포즈 (D96)"}
    # 상대 경로로 받아도 `relative_to(PROJECT_ROOT)`가 되게 절대 경로로 둔다
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (PROJECT_ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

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

        from scripts.f1_dodge import _as_torch
        from scripts.f3_env import SIGNALS, DodgeVecEnv

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        runner = create_rsl_rl_runner(wrapped, agent_cfg)
        # 기본값은 **설정이 가리키는 제어기**다. 1차 재촬영(`f3_capture_coincide`)이
        # 여기서 조용히 **재고 체크포인트**로 떨어져 평가와 다른 카메라 기하로 찍혔다
        # (D279). 다른 스크립트와 같은 규칙으로 막는다 - 재고를 쓰려면 --allow_stock.
        from src import manifest as mf
        detail = ((mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
                   .get("extensions") or {}).get("control_detail") or {})
        # 보정각도 제어기별이다 (D281). 제어기를 안 적으면 설정이 가리키는 제어기.
        if args.correction_deg is None and profile_cfg is None:
            name = args.controller or detail.get("low_level_controller")
            corrections = detail.get("camera_pitch_correction_deg") or {}
            if name not in corrections:
                raise SystemExit(
                    f"설정에 {name}의 camera_pitch_correction_deg가 없다 - "
                    "어느 카메라 기하로 찍었는지 기록할 수 없다 (D281)")
            args.correction_deg = float(corrections[name])
            print(f"[capture] 보정각 {args.correction_deg}° (설정 · 제어기 {name})",
                  flush=True)
        by_name = detail.get("low_level_checkpoints") or {}
        configured = (by_name.get(args.controller) if args.controller
                      else detail.get("low_level_checkpoint"))
        if profile_cfg is not None:
            configured = str(PROJECT_ROOT / profile_cfg["motor_layer"]["checkpoint"])
            if args.checkpoint and Path(args.checkpoint).resolve() != Path(configured).resolve():
                raise SystemExit("--profile에서는 설정의 R0clip 체크포인트만 쓴다")
        checkpoint = p1.resolve_checkpoint(args.checkpoint, configured)
        if Path(checkpoint) == Path(POLICIES[args.policy]["checkpoint"]) \
                and not args.allow_stock:
            raise SystemExit("재고 체크포인트로 캡처하려 한다 (D73·D279) - "
                             "--allow_stock을 적어야 쓴다")
        runner.load(str(checkpoint))
        low_level = runner.get_inference_policy(device=wrapped.unwrapped.device)
        setup["checkpoint"] = str(checkpoint)

        u = wrapped.unwrapped
        pose_hook = None
        if profile_cfg is not None:
            setup["r0clip_runtime"] = rp.runtime_checks(u, u.scene["robot"], profile_cfg, Path(checkpoint))

            def pose_hook():
                return rp.write_pose1(u, u.scene["robot"], env_cfg, profile_cfg, float(u.step_dt))

            # 회피 명령 크기는 아래 dodge_command_m_s로 주고, 제어기 이름은 기록용으로만 둔다
            args.controller = "r0clip"
        robot, camera = u.scene["robot"], u.scene["head_cam"]
        ball = u.scene["ball"]
        head_idx = list(robot.body_names).index("head_link")
        n, dev = u.num_envs, u.device
        cam_offset = torch.tensor((0.08, 0.0, 0.05), device=dev).repeat(n, 1)
        corr = torch.tensor(f1.pitch_correction_quat(args.correction_deg),
                            device=dev).repeat(n, 1)

        def pose_camera():
            head_pos = _as_torch(robot.data.body_pos_w)[:, head_idx]
            head_quat = _as_torch(robot.data.body_quat_w)[:, head_idx]
            camera.set_world_poses(head_pos + quat_apply(head_quat, cam_offset),
                                   quat_mul(head_quat, corr), convention="world")

        def ball_pixels():
            """공의 화면 좌표 (u, v, 깊이). 놓친 프레임의 원인을 가리기 위해 기록한다."""
            from isaaclab.utils.math import quat_apply_inverse

            cam_pos = _as_torch(camera.data.pos_w)
            cam_quat = _as_torch(camera.data.quat_w_ros)
            K = _as_torch(camera.data.intrinsic_matrices)[0]
            fx, fy = float(K[0][0]), float(K[1][1])
            cx, cy = float(K[0][2]), float(K[1][2])
            local = quat_apply_inverse(cam_quat,
                                       _as_torch(ball.data.root_pos_w) - cam_pos)
            z = local[:, 2].clamp_min(1e-6)
            u = fx * local[:, 0] / z + cx
            v = fy * local[:, 1] / z + cy
            return u.tolist(), v.tolist(), local[:, 2].tolist()

        rng = np.random.default_rng(args.seed)
        manifest = []
        for state in states:
            lo, hi = MOVEMENT_STATES[state]
            dodge = DodgeVecEnv(wrapped, low_level, SIGNALS["oracle"], seed=args.seed,
                                speed_m_s=args.speed,
                                distance_m=args.distance or f3.LAUNCH_DISTANCE_M,
                                aim_lateral=True,
                                coupling=args.coupling or f3.MAIN_COUPLING,
                                # 기록 창이 에피소드를 벗어나지 않게 조기 종료를 끈다
                                # (D142는 학습용이다. 켠 채로는 **0클립**이 나온다)
                                terminate_on_outcome=False,
                                controller=args.controller,
                                dodge_command_m_s=(None if profile_cfg is None else float(
                                    profile_cfg["motor_layer"]["dodge_command_m_s"])),
                                paired_episodes=bool(args.paired),
                                post_reset_hook=pose_hook)
            flight_steps = f3.flight_steps(dodge.speed, dodge.distance)
            pre = int(round(PRE_S / policy_dt))
            post = int(round(POST_S / policy_dt))
            window = pre + flight_steps + post
            obs, _ = dodge.reset()
            frames: dict[int, list] = {}
            meta: dict[int, dict] = {}
            saved: list[dict] = []
            command = torch.zeros((n, 3), device=dev)
            for episode in range(args.episodes):
                # 이동 명령: 이 에피소드의 이동 상태에서 뽑는다 (D91)
                for e in range(n):
                    if hi <= 0.0:
                        command[e] = 0.0
                        continue
                    target = rng.uniform(lo, hi)
                    raw = rng.normal(size=3)
                    raw = raw / max(1e-6, abs(raw).sum()) * target
                    vx, vy, yaw = f3.scale_action((abs(raw[0]), raw[1], raw[2]))
                    command[e, 0], command[e, 1], command[e, 2] = vx, vy, yaw
                # 기록 창: 공이 있으면 발사 기준, 없으면 같은 분포의 가상 발사 시각
                virtual = {e: (int(dodge.launch_step[e]) if bool(dodge.has_ball[e])
                               else int(round((f3.SETTLE_S + rng.uniform(0, f3.LAUNCH_WINDOW_S))
                                              / policy_dt)))
                           for e in range(n)}
                frames = {e: [] for e in range(n)}
                pixels = {e: [] for e in range(n)}
                meta = {e: {"has_ball": bool(dodge.has_ball[e]),
                            "bearing_deg": float(dodge.bearing[e]),
                            "launch_step": int(dodge.launch_step[e]),
                            "window_start": virtual[e] - pre,
                            "movement_state": state,
                            "command": [round(float(v), 3) for v in command[e]],
                            "command_l1": round(float(command[e].abs().sum()), 3),
                            "aim_dy": round(float(dodge.aim_dy[e]), 4),
                            "flight_steps": flight_steps}
                        for e in range(n)}
                for step in range(dodge.max_episode_length):
                    pose_camera()
                    obs, reward, done, extras = dodge.step(command)
                    rgb = camera.data.output["rgb"]
                    bu, bv, bz = ball_pixels()
                    gray = (_as_torch(rgb)[..., :3].float().mean(dim=-1)
                            .clamp(0, 255).to(torch.uint8).cpu().numpy())
                    for e in range(n):
                        start = meta[e]["window_start"]
                        if start <= step < start + window:
                            frames[e].append(gray[e])
                            pixels[e].append([round(bu[e], 1), round(bv[e], 1),
                                              round(bz[e], 2)])
                    if bool(done.any()):
                        break
                for e in range(n):
                    if len(frames[e]) < window:
                        continue                      # 창이 에피소드를 벗어난 경우는 버린다
                    clip_id = f"{state}_{args.speed:.0f}ms_ep{episode}_env{e:03d}"
                    path = out_dir / f"{clip_id}.npy"
                    np.save(path, np.stack(frames[e]))
                    row = {"clip_id": clip_id, "path": str(path.relative_to(PROJECT_ROOT)),
                           "ball_pixels": pixels[e],
                           "n_frames": window, "pre_steps": pre,
                           "hit": bool(dodge.hit[e]) if bool(dodge.has_ball[e]) else None,
                           **meta[e]}
                    saved.append(row)
                print(f"  {state} 에피소드 {episode}: {len(saved)}클립 누적", flush=True)
            manifest.extend(saved)
            if profile_cfg is not None:
                setup.setdefault("pose1_writes", []).extend(dodge.post_reset_records)
        payload = {"stage": "f3_capture", "setup": setup, "speed_m_s": args.speed,
                   "distance_m": args.distance or f3.LAUNCH_DISTANCE_M,
                   "fps": round(1.0 / policy_dt, 1), "window_steps": window,
                   "pre_steps": pre, "post_steps": post,
                   "n_clips": len(manifest), "clips": manifest,
                   "coupling": args.coupling or f3.MAIN_COUPLING,
                   "lead_aim": True,
                   "runtime_s": time.monotonic() - started}
        out = out_dir / f"manifest_{args.speed:.0f}ms.json"
        out.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n",
                       encoding="utf-8")
        print(f"[capture] {len(manifest)}클립 -> {out}")
        if not manifest:
            raise SystemExit(
                "클립이 하나도 저장되지 않았다 - 기록 창이 에피소드를 벗어났다는 뜻이다"
                " (조기 종료가 켜져 있거나 POST_S가 너무 크다). 조용히 넘기지 않는다")
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
