"""제어기 동작 녹화 — 명령을 주고 몸이 어떻게 움직이는지 본다 (D236 녹화 명세).

공도 감지기도 없다. 장면은 등록된 다섯이다: **a** 서 있기(명령 0) · **b** 좌 최대 →
정지 → 우 최대 → 정지 · **c** 방향 전환(좌 최대 → 바로 우 최대) · **d** 최고 속도로
비키기 · **e** 전진(비교용). 화면에 **시각 · 명령값 · 실현 횡속도 · 몸통 높이**를 적는다.

**이 녹화는 `[탐색]` 진단이다** - D236의 녹화 명세는 "합격한 v2와 v1을 같은 장면으로"
였지만 합격한 시드가 없다(D242). 그래서 **왜 미달인지 보이게** 찍는다: 정지 모드(a)와
방향 전환(c)이 판정이 갈린 자리다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_record_controller.py \
        --label v1 --max_vy 1.0
    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_record_controller.py \
        --label v2_seed20240312 --max_vy 2.0 \
        --checkpoint runs/f1_v2_seed20240312/rsl_rl/model_2999.pt
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

VIDEO_ROOT = PROJECT_ROOT / "reports" / "video" / "controller_v2"
VIDEO_FPS = 25                  # 실시간
SLOW_FPS = 6                    # 0.25배속 (같은 프레임을 느린 fps로 쓴다)
SETTLE_S = 3.0                  # 녹화 전 안정 (화면에 담지 않는다)
#: **고정 카메라**의 자리 (뒤·위, 월드에 박는다). 따라가는 카메라는 로봇을 늘 화면
#: 가운데 두므로 **옆으로 움직인 양이 화면에서 상쇄된다** - 제어기 비교에는 못 쓴다.
#: 7 m 뒤에서 보면 가로 화각 약 55°로 좌우 ±3.6 m가 들어온다 (2 m/s × 2 s = 4 m 대비)
FIXED_EYE = (-7.0, 0.0, 2.6)
FIXED_LOOK = (0.0, 0.0, 0.5)
RECORD_WIDTH, RECORD_HEIGHT = 640, 480


def scenes(max_vy: float) -> dict:
    """등록된 다섯 장면 (D236 녹화 명세). 값은 (초, (vx, vy, yaw))."""
    top = float(max_vy)
    return {
        "a_stand": [(10.0, (0.0, 0.0, 0.0))],
        "b_left_right": [(0.5, (0.0, 0.0, 0.0)), (1.0, (0.0, top, 0.0)),
                         (1.0, (0.0, 0.0, 0.0)), (1.0, (0.0, -top, 0.0)),
                         (0.5, (0.0, 0.0, 0.0))],
        "c_reversal": [(0.5, (0.0, 0.0, 0.0)), (1.5, (0.0, top, 0.0)),
                       (1.5, (0.0, -top, 0.0))],
        "d_clear": [(0.5, (0.0, 0.0, 0.0)), (2.0, (0.0, top, 0.0))],
        "e_forward": [(0.5, (0.0, 0.0, 0.0)), (3.0, (1.0, 0.0, 0.0))],
    }


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="제어기 동작 녹화 (D236 녹화 명세)")
    parser.add_argument("--label", required=True, help="제어기 이름 (폴더 이름이 된다)")
    parser.add_argument("--max_vy", type=float, required=True, help="그 제어기의 최대 횡 명령")
    parser.add_argument("--checkpoint", default=None, help="기본은 설정의 v1 제어기")
    parser.add_argument("--only", default=None, help="장면 이름 몇 개만 (쉼표)")
    parser.add_argument("--camera", choices=("fixed", "chase"), default="fixed",
                        help="fixed = 월드에 박는다(옆으로 간 양이 보인다) · "
                             "chase = 로봇을 따라간다(움직임이 상쇄된다)")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--mass_randomisation", default="off")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--physics_dt", type=float, default=None)
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    import imageio.v2 as imageio
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import p1_logic as p1
    from scripts.f1_dodge import _as_torch
    from scripts.f3_record import draw_text
    from scripts.p1_env_check import POLICIES, _apply_common
    from scripts.p1_record import EYE_OFFSET, LOOK_OFFSET, add_chase_camera

    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    usd_path = str(PROJECT_ROOT / "data/raw/isaac/g1/Robots/Unitree/G1" / f1.ASSET)
    env_cfg.scene.robot.spawn.usd_path = usd_path
    setup["usd_path"] = usd_path
    env_cfg.terminations.base_contact = None
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    policy_dt = env_cfg.decimation * env_cfg.sim.dt
    env_cfg.sim.dt = float(args.physics_dt or f1.PHYSICS_DT_S)
    hold = f1.physics_steps_per_decision(policy_dt, env_cfg.sim.dt)
    env_cfg.decimation = 1
    env_cfg.episode_length_s = max(float(env_cfg.episode_length_s), SETTLE_S + 15.0)
    setup["camera"] = add_chase_camera(env_cfg, width=RECORD_WIDTH,
                                       height=RECORD_HEIGHT,
                                       update_period=policy_dt)
    setup["camera"]["mode"] = args.camera
    setup["camera"]["note"] = ("[확실] fixed는 안정 끝 자리에 카메라를 박는다 - "
                               "따라가는 카메라로는 횡 이동량이 화면에서 상쇄된다")
    setup["physics_dt_s"] = float(env_cfg.sim.dt)

    from src import manifest as mf

    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
    else:
        config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
        checkpoint = Path(((config.get("extensions") or {}).get("control_detail") or {}
                           )["low_level_checkpoint"])
    if not checkpoint.exists():
        raise SystemExit(f"체크포인트가 없다: {checkpoint}")
    setup["checkpoint"] = str(checkpoint)
    setup["checkpoint_sha256"] = mf.sha256_file(checkpoint)
    setup["label"] = args.label
    setup["max_vy_command"] = float(args.max_vy)
    setup["registered"] = "D236 녹화 명세 · [탐색] 진단 (합격 시드 없음, D242)"

    plan = scenes(args.max_vy)
    wanted = [s for s in (args.only.split(",") if args.only else plan) if s in plan]
    out_dir = VIDEO_ROOT / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    videos, started = [], time.monotonic()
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
        runner = create_rsl_rl_runner(wrapped, agent_cfg)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

        u = wrapped.unwrapped
        robot, camera = u.scene["robot"], u.scene["chase_cam"]
        chase = args.camera == "chase"
        eye = torch.tensor(EYE_OFFSET if chase else FIXED_EYE, device=u.device)
        look = torch.tensor(LOOK_OFFSET if chase else FIXED_LOOK, device=u.device)
        step_dt = float(u.step_dt)
        settle = int(round(SETTLE_S / step_dt))
        every = hold * 2                    # 50 Hz 정책 -> 25 fps

        for name in wanted:
            schedule = plan[name]
            bounds, acc = [], settle
            for seconds, command in schedule:
                steps_here = int(round(float(seconds) / step_dt))
                bounds.append((acc, acc + steps_here, command))
                acc += steps_here
            total = acc

            wrapped.reset()
            obs = wrapped.get_observations()
            action = None
            base_xy = None
            frames = []
            for step in range(total):
                command = (0.0, 0.0, 0.0)
                for low, high, value in bounds:
                    if low <= step < high:
                        command = value
                        break
                term = u.command_manager.get_term("base_velocity")
                term.vel_command_b[:, 0] = command[0]
                term.vel_command_b[:, 1] = command[1]
                term.vel_command_b[:, 2] = command[2]
                if step % hold == 0:
                    with torch.inference_mode():
                        action = policy(obs)
                with torch.inference_mode():
                    obs, _, _, _ = wrapped.step(action)
                # 고정 카메라는 **안정 구간까지만** 자리를 잡고 그 뒤로 박혀 있다
                if chase or step <= settle:
                    root = robot.data.root_pos_w
                    camera.set_world_poses_from_view(root + eye, root + look)
                if step == settle:
                    base_xy = _as_torch(robot.data.root_pos_w)[:, :2].clone()
                if step < settle or step % every:
                    continue
                lateral = (0.0 if base_xy is None else
                           float(torch.linalg.norm(
                               _as_torch(robot.data.root_pos_w)[:, :2] - base_xy,
                               dim=-1)[0]))
                lines = [
                    f"{args.label} · {name}",
                    f"시각 {(step - settle) * step_dt:5.2f} s",
                    f"명령 vx {command[0]:+.1f} · vy {command[1]:+.1f}",
                    f"실현 횡속도 {float(_as_torch(robot.data.root_lin_vel_b)[0, 1]):+.2f} m/s",
                    f"몸통 높이 {float(_as_torch(robot.data.root_pos_w)[0, 2]):.3f} m",
                    f"누적 변위 {lateral:.3f} m",
                ]
                frame = camera.data.output["rgb"][0, ..., :3].to(torch.uint8).cpu().numpy()
                frames.append(draw_text(frame[..., ::-1], lines)[..., ::-1])

            for suffix, fps in (("", VIDEO_FPS), ("_0p25x", SLOW_FPS)):
                path = out_dir / f"{name}{suffix}.mp4"
                writer = imageio.get_writer(str(path), fps=fps, macro_block_size=1)
                for frame in frames:
                    writer.append_data(frame)
                writer.close()
                videos.append({"scene": name, "speed": "실시간" if not suffix else "0.25배속",
                               "path": str(path.relative_to(PROJECT_ROOT)),
                               "frames": len(frames),
                               "bytes": path.stat().st_size})
            print(f"  {name:<14s} 프레임 {len(frames):4d} -> {out_dir.name}/{name}.mp4",
                  flush=True)

        payload = {"stage": "f1_record_controller", "setup": setup,
                   "scenes": {k: [{"seconds": s, "command": list(c)} for s, c in v]
                              for k, v in plan.items() if k in wanted},
                   "videos": videos,
                   "runtime_s": round(time.monotonic() - started, 1),
                   "note": "[확실] 공·감지기 없음. 화면 글자는 그 프레임의 측정값이다"}
        (out_dir / "record.json").write_text(
            json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8")
        env.close()
    print(f"[record_controller] -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
