"""2차 저수준 제어기(v2) 학습 — 시드마다 한 프로세스 (D235 · D236 ① · D240).

무엇을 바꾸는가 `[확실]`: 학습 환경을 실험 환경과 같게(**평지** · 지형 생성기·커리큘럼
없음 · 높이 스캐너 유지) · 밀기 없음 · 횡 명령 **±2.0** · 정지 명령 환경 2 % → **25 %** ·
**정지 중 발 이동 벌점**(저울 −0.5, 명령이 있으면 0) · 3,000 반복. 자세·발 들기·추종
저울은 **1차 값 그대로**다. 적용 내역은 `f1_logic.apply_v2_training_cfg`가 돌려주고
`runs/<run_id>/train.json`에 그대로 적는다.

**출발 가속 보상은 넣지 않는다**(D240, 사용자 결정) - 사전 측정에서 명령 범위만 넓혀도
0.248 m를 0.341 s에 비웠고(목표 0.35 아래), 저울이 등록되지 않은 새 항은 1차와의 비교에
변수를 더한다.

IsaacLab 저장소는 건드리지 않는다 - 설정 수정과 새 보상 항은 모두 이 저장소에 있다.

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_retrain_v2.py --seed 20271101
    OMNI_KIT_ACCEPT_EULA=yes python scripts/f1_retrain_v2.py --seed 20271101 \
        --lin_vel_y 3.0 --exploratory      # D236 ① 탐색 1시드 (선택 대상 아님)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main(argv=None) -> int:
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="v2 저수준 제어기 학습 (D235·D236·D240)")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--iterations", type=int, default=None,
                        help="기본은 v2 3,000 (D235) · v3 5,000 (D245)")
    parser.add_argument("--resampling", default=None,
                        help="명령 재표집 주기 '하한,상한' 초 (v5 = 1.0,3.0 · D249). "
                             "적지 않으면 재고 10초 그대로")
    parser.add_argument("--rewards", choices=("v2", "v3", "v4"), default="v2",
                        help="v3는 공중 벌점·무릎·몸높이·출발 가속을 더한다(D245) · "
                             "v4는 자세 벌점 둘에 **정지 게이트**를 건다(D247)")
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--lin_vel_y", type=float, default=None,
                        help="횡 명령 상한. 기본은 등록된 2.0 (탐색은 3.0)")
    parser.add_argument("--exploratory", action="store_true",
                        help="`[탐색]`으로 적고 **제어기 선택 대상에서 뺀다** (D236 ①)")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--physics_dt", type=float, default=None,
                        help="학습 물리 스텝. 기본은 1차와 같은 0.005 (D79)")
    parser.add_argument("--asset", default=None,
                        help="기본은 1차 학습과 같은 g1_minimal.usd (D240 보탬)")
    parser.add_argument("--run_id", default=None)
    add_launcher_args(parser)
    args = parser.parse_args(argv)

    from isaaclab.managers import RewardTermCfg as RewTerm
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils.seed import configure_seed
    from isaaclab_tasks.utils import resolve_task_config

    from scripts import f1_logic as f1
    from scripts import f1_rewards_v2 as rw
    from scripts.p1_env_check import LOCAL_USD, POLICIES

    default_iterations = (f1.V2_ITERATIONS if args.rewards == "v2"
                          else f1.V3_ITERATIONS)
    iterations = int(args.iterations or default_iterations)
    lin_vel_y = ((-float(args.lin_vel_y), float(args.lin_vel_y)) if args.lin_vel_y
                 else (f1.V2_EXPLORE_LIN_VEL_Y if args.exploratory else f1.V2_LIN_VEL_Y))
    run_id = args.run_id or (f"f1_v2_seed{args.seed}"
                             + ("_explore" if args.exploratory else ""))
    run_dir = PROJECT_ROOT / "runs" / run_id
    if (run_dir / "train.json").exists():
        raise SystemExit(f"이미 돈 실행이다 (덮지 않는다): {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    task = POLICIES[args.policy]["task"]
    env_cfg, agent_cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point",
                                             play_mode=False, overrides=[])
    # **측정용 `_apply_common`을 쓰지 않는다** - 그것은 명령 범위를 전부 0으로 만든다
    # (연기 시험에서 `lin_vel_x = (0.0, 0.0)`로 들켰다). 학습은 1차 바탕을 그대로 쓰고
    # 등록된 차이만 둔다.
    asset = args.asset or f1.V2_TRAINING_ASSET
    usd_path = str(LOCAL_USD.parent / asset)
    env_cfg.scene.robot.spawn.usd_path = usd_path
    setup = {"task": task, "policy": args.policy, "usd_path": usd_path, "asset": asset}

    # --- 등록된 설정 변경 (D235 · D236 ①) --------------------------------- #
    resampling = (tuple(float(x) for x in args.resampling.split(","))
                  if args.resampling else None)
    applied = f1.apply_v2_training_cfg(env_cfg, lin_vel_y=lin_vel_y,
                                       resampling_s=resampling)
    # --- 새 보상 항 (v2: 하나 D240 · v3: 다섯 D245) ------------------------ #
    feet_sensor = SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link")
    feet_asset = SceneEntityCfg("robot", body_names=".*_ankle_roll_link")
    plan = f1.v2_reward_plan(env_cfg.rewards)
    env_cfg.rewards.stand_still_foot_travel = RewTerm(
        func=rw.stand_still_foot_travel,
        weight=f1.V2_STAND_PENALTY_WEIGHT,
        params={"sensor_cfg": feet_sensor, "asset_cfg": feet_asset,
                "command_name": "base_velocity"},
    )
    if args.rewards == "v4":
        plan = f1.v4_reward_plan()
        env_cfg.rewards.stand_still_feet_air = RewTerm(
            func=rw.stand_still_feet_air,
            weight=f1.V3_AIR_PENALTY_WEIGHT,
            params={"sensor_cfg": feet_sensor, "command_name": "base_velocity"},
        )
        env_cfg.rewards.stand_still_knee_deviation = RewTerm(
            func=rw.stand_still_knee_deviation,
            weight=f1.V4_KNEE_DEVIATION_WEIGHT,
            params={"asset_cfg": SceneEntityCfg("robot",
                                                joint_names=[".*_knee_joint"]),
                    "command_name": "base_velocity"},
        )
        env_cfg.rewards.stand_still_base_height = RewTerm(
            func=rw.stand_still_base_height,
            weight=f1.V4_BASE_HEIGHT_WEIGHT,
            params={"target_height": f1.V3_TARGET_HEIGHT_M,
                    "command_name": "base_velocity"},
        )
        env_cfg.rewards.launch_acceleration = RewTerm(
            func=rw.make_launch_acceleration_cls(),
            weight=f1.V3_LAUNCH_WEIGHT,
            params={"command_name": "base_velocity"},
        )
    if args.rewards == "v3":
        from isaaclab.envs import mdp

        plan = f1.v3_reward_plan()
        env_cfg.rewards.stand_still_feet_air = RewTerm(
            func=rw.stand_still_feet_air,
            weight=f1.V3_AIR_PENALTY_WEIGHT,
            params={"sensor_cfg": feet_sensor, "command_name": "base_velocity"},
        )
        env_cfg.rewards.joint_deviation_knee = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=f1.V3_KNEE_DEVIATION_WEIGHT,
            params={"asset_cfg": SceneEntityCfg("robot",
                                                joint_names=[".*_knee_joint"])},
        )
        env_cfg.rewards.base_height_l2 = RewTerm(
            func=mdp.base_height_l2,
            weight=f1.V3_BASE_HEIGHT_WEIGHT,
            params={"target_height": f1.V3_TARGET_HEIGHT_M},
        )
        env_cfg.rewards.launch_acceleration = RewTerm(
            func=rw.make_launch_acceleration_cls(),
            weight=f1.V3_LAUNCH_WEIGHT,
            params={"command_name": "base_velocity"},
        )

    env_cfg.scene.num_envs = int(args.num_envs)
    if args.physics_dt:
        env_cfg.sim.dt = float(args.physics_dt)
    # 1차 바탕과 대조한다 - 등록되지 않은 차이가 있으면 **학습에 들어가지 않는다**
    seen = {
        "lin_vel_x": tuple(env_cfg.commands.base_velocity.ranges.lin_vel_x),
        "ang_vel_z": tuple(env_cfg.commands.base_velocity.ranges.ang_vel_z),
        "episode_length_s": float(env_cfg.episode_length_s),
        "decimation": int(env_cfg.decimation),
        "sim_dt": float(env_cfg.sim.dt),
        "add_base_mass": getattr(env_cfg.events, "add_base_mass", None) is not None,
        "asset": asset,
    }
    problems = f1.v2_training_baseline_problems(seen)
    if problems:
        raise SystemExit("1차 학습 바탕과 다르다 (등록된 차이가 아니다):\n  "
                         + "\n  ".join(problems))
    setup["baseline_check"] = {"seen": seen, "problems": problems,
                               "source": "D240 보탬 · 1차 params/env.yaml"}
    agent_cfg.max_iterations = iterations
    agent_cfg.seed = int(args.seed)
    env_cfg.seed = int(args.seed)
    agent_cfg.experiment_name = run_id
    log_dir = str(run_dir / "rsl_rl")
    env_cfg.log_dir = log_dir

    setup.update({
        "run_id": run_id, "seed": int(args.seed), "iterations": iterations,
        "num_envs": int(args.num_envs), "physics_dt_s": float(env_cfg.sim.dt),
        "exploratory": bool(args.exploratory),
        "seconds_arg_unused": ("학습은 과제 기본 에피소드 길이를 쓴다 "
                               "(--seconds는 측정 쪽 인자다)"),
        "applied_overrides": applied, "reward_plan": plan,
        "rewards_version": args.rewards,
        "log_dir": log_dir,
        "registered": "D235 (기준·설정·비용) · D236 ① (범위·탐색 시드) · D240 (보상)",
        "note": ("[확실] 탐색 시드는 제어기 선택 대상이 아니다 (D236 ①). "
                 "출발 가속 보상은 넣지 않았다 (D240)"),
    })

    started = time.monotonic()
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
        runner = create_rsl_rl_runner(wrapped, agent_cfg, log_dir=log_dir)
        configure_seed(int(args.seed), torch_deterministic=False)
        print(f"[retrain_v2] {run_id} · 횡 명령 {lin_vel_y} · {iterations} 반복", flush=True)
        runner.learn(num_learning_iterations=iterations,
                     init_at_random_ep_len=agent_cfg.init_at_random_ep_len)
        setup["runtime_s"] = round(time.monotonic() - started, 1)
        checkpoints = sorted(Path(log_dir).glob("model_*.pt"),
                            key=lambda p: p.stat().st_mtime)
        setup["checkpoints"] = len(checkpoints)
        setup["last_checkpoint"] = (str(checkpoints[-1]) if checkpoints else None)
        (run_dir / "train.json").write_text(
            json.dumps(setup, indent=1, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8")
        env.close()
    print(f"[retrain_v2] -> {run_dir / 'train.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
