"""P-1b 장면 녹화 (화면 없이). 환경별 mp4, 로봇을 따라가는 카메라.

두 번에 나눠 돈다:
  1단계 (카메라 없음) - `scripts/p1_env_check.py --stage stand`로 어느 환경이 넘어지는지와
     몸통 질량을 먼저 기록한다. 빠르다.
  2단계 (이 스크립트) - **같은 시드·같은 설정**으로 다시 돌리면서 고른 환경만 녹화한다.
     1단계의 넘어짐 집합과 다시 비교해 재현됐는지 함께 적는다.

카메라는 로봇에 붙이지 않고 매 스텝 `set_world_poses_from_view`로 루트를 따라가게 둔다
(로봇에 붙이면 넘어질 때 카메라가 같이 구른다).

    OMNI_KIT_ACCEPT_EULA=yes <LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python \
        scripts/p1_record.py --from reports/p1_factor/flat_mass-on_heading-off_n32.json \
        --tag original --keep_fell 4 --keep_stood 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

VIDEO_DIR = PROJECT_ROOT / "reports" / "video" / "p1b"
RECORD_EVERY = 2          # 50 Hz 정책 -> 25 fps 녹화
VIDEO_FPS = 25
WIDTH, HEIGHT = 480, 360
EYE_OFFSET = (-2.2, -1.6, 1.3)     # 월드 고정 오프셋 (뒤·옆·위)
LOOK_OFFSET = (0.0, 0.0, 0.45)


def _parse(argv=None):
    from isaaclab.app import add_launcher_args

    from scripts.p1_env_check import POLICIES

    parser = argparse.ArgumentParser(description="P-1b 환경별 mp4 녹화 (화면 없음)")
    parser.add_argument("--from", dest="source", required=True, help="1단계 결과 JSON")
    parser.add_argument("--tag", required=True, help="파일명에 들어가는 조건 이름")
    parser.add_argument("--keep_fell", type=int, default=4)
    parser.add_argument("--keep_stood", type=int, default=2)
    parser.add_argument("--envs", default=None,
                        help="녹화할 환경 번호를 직접 지정 (쉼표). 주면 keep_* 를 무시한다")
    parser.add_argument("--policy", choices=tuple(POLICIES), default="flat")
    parser.add_argument("--mass_randomisation", choices=("on", "off"), default="on")
    parser.add_argument("--heading", choices=("off", "on"), default="off")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=20261019)
    add_launcher_args(parser)
    return parser.parse_args(argv)


def pick_envs(source: Path, keep_fell: int, keep_stood: int,
              explicit: str | None = None) -> dict:
    """1단계 결과에서 녹화할 환경을 고른다 (넘어진 쪽 먼저, 그다음 버틴 쪽)."""
    payload = json.loads(Path(source).read_text(encoding="utf-8"))
    per_env = payload["initial_state_by_outcome"]["per_env"]
    fell = [i for i, x in enumerate(per_env["fell"]) if x]
    stood = [i for i, x in enumerate(per_env["fell"]) if not x]
    mass = per_env["torso_mass"]
    if explicit:
        wanted = [int(x) for x in str(explicit).split(",") if x.strip() != ""]
        chosen = [(i, i in set(fell)) for i in wanted]
    else:
        chosen = [(i, True) for i in fell[:keep_fell]] + [(i, False) for i in stood[:keep_stood]]
    return {"chosen": chosen, "mass": mass, "n_fell_stage1": len(fell),
            "n_envs_stage1": len(per_env["fell"]), "source": str(source)}


def add_chase_camera(env_cfg, width: int = WIDTH, height: int = HEIGHT,
                     update_period: float = 0.0):
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    env_cfg.scene.chase_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/ChaseCam",
        update_period=float(update_period),   # 0.0 = 매 정책 스텝 = 50 fps (D51)
        width=int(width), height=int(height),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=20.0, clipping_range=(0.05, 60.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0),
                                   convention="world"),
    )
    return {"width": int(width), "height": int(height), "fps": VIDEO_FPS,
            "update_period_s": float(update_period),
            "eye_offset_world_m": list(EYE_OFFSET), "look_offset_m": list(LOOK_OFFSET),
            "note": "[확실] 카메라는 로봇에 붙지 않고 매 스텝 루트 위치를 따라간다"}


def main(argv=None) -> int:
    import imageio.v2 as imageio
    import torch

    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import p1_logic as p1
    from scripts.p1_env_check import POLICIES, _apply_common, checkpoint_dims, sim_time_s

    args = _parse(argv)
    plan = pick_envs(Path(args.source), args.keep_fell, args.keep_stood, args.envs)
    task = POLICIES[args.policy]["task"]
    checkpoint = POLICIES[args.policy]["checkpoint"]

    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=True,
                                             overrides=[])
    setup = _apply_common(env_cfg, args, p1)
    setup["camera"] = add_chase_camera(env_cfg)
    setup["checkpoint_dims"] = checkpoint_dims(checkpoint)
    setup["stage1"] = {k: v for k, v in plan.items() if k != "mass"}

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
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
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        runner = create_rsl_rl_runner(wrapped, agent_cfg)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=wrapped.unwrapped.device)

        unwrapped = wrapped.unwrapped
        robot = unwrapped.scene["robot"]
        camera = unwrapped.scene["chase_cam"]
        torso = list(robot.body_names).index("torso_link")
        mass_now = robot.data.default_mass[:, torso]

        writers = {}
        paths = {}
        for index, _fell_stage1 in plan["chosen"]:
            # 이름은 **이 실행의 결과**로 마지막에 바꾼다 (1단계와 결과가 다를 수 있다)
            paths[index] = VIDEO_DIR / f".tmp_{args.tag}_env{index:03d}.mp4"
            writers[index] = imageio.get_writer(str(paths[index]), fps=VIDEO_FPS,
                                                macro_block_size=1)

        eye = torch.tensor(EYE_OFFSET, device=unwrapped.device)
        look = torch.tensor(LOOK_OFFSET, device=unwrapped.device)
        steps = int(round(args.seconds / float(unwrapped.step_dt)))
        fell = torch.zeros(unwrapped.num_envs, dtype=torch.bool, device=unwrapped.device)
        fall_step: dict[int, int] = {}
        obs = wrapped.get_observations()
        started = time.monotonic()
        for step in range(steps):
            root = robot.data.root_pos_w
            camera.set_world_poses_from_view(root + eye, root + look)
            with torch.inference_mode():
                obs, _, _, _ = wrapped.step(policy(obs))
            terminated = unwrapped.termination_manager.terminated
            for index in torch.nonzero(terminated & ~fell).flatten().tolist():
                fall_step.setdefault(int(index), step)
            fell |= terminated
            if step % RECORD_EVERY == 0:
                frame = camera.data.output["rgb"][..., :3].to(torch.uint8).cpu().numpy()
                for index, writer in writers.items():
                    writer.append_data(frame[index])
        elapsed = time.monotonic() - started
        for writer in writers.values():
            writer.close()

        fell_now = sorted(int(i) for i in torch.nonzero(fell).flatten().tolist())
        for index in list(paths):
            if index in fall_step:
                label = f"fell-at-{fall_step[index] * float(unwrapped.step_dt):.1f}s"
            else:
                label = "stood"
            final = (VIDEO_DIR /
                     f"{args.tag}_env{index:03d}_{label}_mass{float(mass_now[index]):.2f}kg.mp4")
            paths[index].rename(final)
            paths[index] = final
        payload = {
            "setup": setup,
            "videos": [{"env": index, "path": str(path.relative_to(PROJECT_ROOT)),
                        "bytes": path.stat().st_size if path.exists() else None,
                        "fell_stage1": bool(dict(plan["chosen"])[index]),
                        "fell_this_run": index in fell_now,
                        "fall_step": fall_step.get(index),
                        "fall_time_s": (None if index not in fall_step
                                        else round(fall_step[index] * float(unwrapped.step_dt), 2)),
                        "torso_mass_kg": float(mass_now[index])}
                       for index, path in sorted(paths.items())],
            "fell_this_run": fell_now,
            "n_fell_this_run": len(fell_now),
            "reproduced_stage1": fell_now == sorted(i for i, f in plan["chosen"] if f) or None,
            "elapsed_s": elapsed,
            "sim_time_s": sim_time_s(unwrapped),
            "note": "[확실] 화면 없이 녹화만 했다. 카메라를 더한 것 말고 설정은 1단계와 같다.",
        }
        # [확실] Kit 종료가 프로세스를 그대로 끝내 버리는 경우가 있어, 보고서는
        # 컨텍스트를 빠져나오기 **전에** 쓴다.
        out = PROJECT_ROOT / "reports" / f"p1_record_{args.tag}.json"
        out.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n",
                       encoding="utf-8")
        env.close()

    for row in payload["videos"]:
        print(f"{row['path']}  ({row['bytes']} B, 1단계 {'넘어짐' if row['fell_stage1'] else '유지'},"
              f" 이번 실행 {'넘어짐' if row['fell_this_run'] else '유지'})")
    print(f"[record] 이번 실행 넘어짐 {len(fell_now)}개 -> {out}")
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
