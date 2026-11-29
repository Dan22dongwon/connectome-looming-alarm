"""D137: 학습 파이프라인 건전성 시험 S1~S3 (설계를 바꾸기 **전에** 돌린다).

학습된 세 정책이 모두 "가만히(보상 0.000)"보다 낮았다(−0.51~−0.71). 공로 배정만으로는
설명이 부족하므로 **배선·회계·행동 변환**을 먼저 본다.

    S1 보상 배선   보상을 이동 벌점만으로 두고 짧게 학습 → 정지에 수렴해야 한다
                   합격: 평가 이동량 <= 10 (최대 480) 그리고 평균 보상 >= −0.05
    S2 보상 회계   학습 로그의 에피소드 보상(rsl_rl rewbuffer, 확률적 정책)과 우리 평가
                   보상(같은 확률적 정책)이 같아야 한다. 합격: 차이 <= 0.05, 부호 일치
    S3 행동 변환   정책 출력의 평균·표준편차·클리핑 비율, init_std 대 명령 범위
                   합격: 클리핑 비율 <= 0.30 그리고 init_std <= 명령 범위 폭의 50 %

하나라도 불합격이면 **원인을 고치고 보고한다**(관문 재실행 금지, D137).

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f3_sanity.py --iterations 60
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: 합격 기준 (D137, 실행 전 등록)
S1_COMMAND_MAX = 10.0
S1_REWARD_MIN = -0.05
S2_REWARD_TOLERANCE = 0.05
S3_CLIP_FRACTION_MAX = 0.30
S3_STD_FRACTION_MAX = 0.50


def action_stats(samples, vy_range=(-1.0, 1.0)) -> dict:
    """표집된 행동의 분포와 클리핑 비율 (S3). `samples`는 (n, 3) 배열이다."""
    import numpy as np

    arr = np.asarray(samples, dtype=float)
    lo, hi = float(vy_range[0]), float(vy_range[1])
    clipped = np.logical_or(arr < lo, arr > hi)
    return {
        "n": int(arr.shape[0]),
        "mean": [round(float(v), 4) for v in arr.mean(axis=0)],
        "std": [round(float(v), 4) for v in arr.std(axis=0)],
        "abs_mean": [round(float(v), 4) for v in np.abs(arr).mean(axis=0)],
        "clip_fraction": round(float(clipped.mean()), 4),
        "clip_fraction_by_channel": [round(float(v), 4) for v in clipped.mean(axis=0)],
    }


def verdict(name: str, passed: bool, detail: dict) -> dict:
    return {"check": name, "passed": bool(passed), **detail}


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="학습 파이프라인 건전성 시험 (D137)")
    parser.add_argument("--checks", default="s3,s1,s2")
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--init-std", dest="init_std", type=float, default=None,
                        help="초기 행동 노이즈 std (주지 않으면 과제 설정값 그대로)")
    parser.add_argument("--entropy-coef", dest="entropy_coef", type=float, default=None,
                        help="엔트로피 계수 (주지 않으면 과제 설정값 그대로)")
    parser.add_argument("--reward-timing", dest="reward_timing", default="per_step",
                        choices=("terminal", "per_step"),
                        help="보상 지급 시점 (D140 기본값 per_step). 총액은 같다")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--steps_per_env", type=int, default=160)
    parser.add_argument("--eval_episodes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--speed", type=float, default=None)
    parser.add_argument("--distance", type=float, default=None)
    parser.add_argument("--env_spacing", type=float, default=None)
    parser.add_argument("--textured_floor", action="store_true")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seconds", type=float, default=1000.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_sanity.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    args.plain_floor = not args.textured_floor
    checks = [c.strip() for c in args.checks.split(",") if c.strip()]

    from scripts import f1_logic as f1
    from scripts import f3_logic as f3
    from scripts import p1_logic as p1
    from scripts.f3_smoke import build
    from scripts.p1_env_check import POLICIES

    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
    results, started = [], time.monotonic()

    with launch_simulation(env_cfg, args):
        import copy

        import gymnasium as gym
        import numpy as np
        import torch

        import isaaclab_tasks  # noqa: F401
        from isaaclab_rl.rsl_rl import (
            RslRlVecEnvWrapper,
            check_rsl_rl_version,
            create_rsl_rl_runner,
            handle_deprecated_rsl_rl_cfg,
        )
        from rsl_rl.runners import OnPolicyRunner

        from src import manifest as mf
        from scripts.f3_env import SIGNALS, DodgeVecEnv
        from scripts.f3_train import aggregate

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        low_runner = create_rsl_rl_runner(wrapped, agent_cfg)
        f3_config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
        configured = ((f3_config.get("extensions") or {}).get("control_detail") or {}
                      ).get("low_level_checkpoint")
        checkpoint = p1.resolve_checkpoint(args.checkpoint,
                                           configured or POLICIES[args.policy]["checkpoint"])
        low_runner.load(str(checkpoint))
        low_level = low_runner.get_inference_policy(device=wrapped.unwrapped.device)
        setup["checkpoint"] = str(checkpoint)
        base_cfg = copy.deepcopy(agent_cfg.to_dict() if hasattr(agent_cfg, "to_dict")
                                 else dict(agent_cfg))

        def make_env(reward_mode="default"):
            return DodgeVecEnv(wrapped, low_level, SIGNALS["oracle"], seed=args.seed,
                               speed_m_s=args.speed or f3.TRAIN_SPEED_M_S,
                               distance_m=args.distance or f3.LAUNCH_DISTANCE_M,
                               aim_lateral=True, coupling=f3.MAIN_COUPLING,
                               lead_aim=True, reward_mode=reward_mode,
                               reward_timing=args.reward_timing)

        def make_runner(dodge, tag):
            cfg = copy.deepcopy(base_cfg)
            cfg["num_steps_per_env"] = int(args.steps_per_env)
            cfg["max_iterations"] = int(args.iterations)
            cfg["save_interval"] = max(50, int(args.iterations))
            cfg["experiment_name"] = f"f3_sanity_{tag}"
            cfg["run_name"] = f"seed{args.seed}"
            cfg["seed"] = int(args.seed)
            from scripts.f3_train import UPPER_POLICY_HIDDEN

            for part in ("actor", "critic"):
                if isinstance(cfg.get(part), dict):
                    cfg[part]["hidden_dims"] = list(UPPER_POLICY_HIDDEN)
                    cfg[part]["obs_normalization"] = True
            dist = (cfg.get("actor") or {}).get("distribution_cfg")
            if isinstance(dist, dict) and args.init_std is not None:
                dist["init_std"] = float(args.init_std)
            if isinstance(cfg.get("algorithm"), dict) and args.entropy_coef is not None:
                cfg["algorithm"]["entropy_coef"] = float(args.entropy_coef)
            log_dir = PROJECT_ROOT / "runs" / f"f3_sanity_{tag}"
            log_dir.mkdir(parents=True, exist_ok=True)
            return OnPolicyRunner(dodge, cfg, str(log_dir), device=str(dodge.device)), cfg

        def run_eval(dodge, policy, stochastic=False):
            records = []
            steps = int(args.eval_episodes) * dodge.max_episode_length
            with torch.inference_mode():
                obs, _ = dodge.reset()
                for _ in range(steps):
                    action = policy(obs)
                    obs, _, _, extras = dodge.step(action)
                    ep = extras.get("episode_records")
                    if ep:
                        for i in range(len(ep["env_ids"])):
                            row = {k: ep[k][i] for k in ("has_ball", "hit", "fell",
                                                         "command_sum", "aim_dy",
                                                         "bearing_deg")}
                            row["reward"] = f3.reward(
                                bool(row["has_ball"]), bool(row["hit"]), bool(row["fell"]),
                                float(row["command_sum"]), mode=dodge.reward_mode)
                            records.append(row)
            return records

        # ---------------- S3: 행동 → 명령 변환 ----------------
        if "s3" in checks:
            dodge = make_env()
            runner, cfg = make_runner(dodge, "s3")
            dist_cfg = ((cfg.get("actor") or {}).get("distribution_cfg") or {})
            init_std = float(dist_cfg.get("init_std", float("nan")))
            width = f3.VY_RANGE[1] - f3.VY_RANGE[0]
            obs = dodge.get_observations()
            with torch.inference_mode():
                sampled = torch.cat([runner.alg.actor(obs, stochastic_output=True)
                                     .detach().cpu() for _ in range(8)], dim=0).numpy()
                mean_action = (runner.alg.actor(obs, stochastic_output=False)
                               .detach().cpu().numpy())
            stats = action_stats(sampled)
            mean_stats = action_stats(mean_action)
            passed = (stats["clip_fraction"] <= S3_CLIP_FRACTION_MAX
                      and init_std <= S3_STD_FRACTION_MAX * width)
            results.append(verdict("S3", passed, {
                "init_std": init_std, "command_width": width,
                "init_std_fraction_of_range": round(init_std / width, 4),
                "clip_fraction_max": S3_CLIP_FRACTION_MAX,
                "sampled": stats, "deterministic_mean": mean_stats,
                "clip_actions_cfg": base_cfg.get("clip_actions",
                                                 getattr(agent_cfg, "clip_actions", None)),
                "note": "표집 행동은 학습 **시작 시점**의 분포다. 정책 출력은 "
                        "f3_logic.scale_action/env에서 명령 범위로 잘린다",
            }))
            print(f"[S3] init_std {init_std} (범위 폭 {width}) | 클리핑 "
                  f"{stats['clip_fraction']} | 표집 std {stats['std']} | 평균 행동 "
                  f"{mean_stats['abs_mean']} -> {'통과' if passed else '불합격'}", flush=True)

        # ---------------- S1: 보상 배선 ----------------
        if "s1" in checks:
            dodge = make_env(reward_mode="move_only")
            runner, cfg = make_runner(dodge, "s1")
            runner.learn(num_learning_iterations=int(args.iterations),
                         init_at_random_ep_len=False)
            train_reward = (float(np.mean(runner.logger.rewbuffer))
                            if getattr(runner, "logger", None) and len(runner.logger.rewbuffer)
                            else None)
            obs_now = dodge.get_observations()
            with torch.inference_mode():
                after = torch.cat([runner.alg.actor(obs_now, stochastic_output=True)
                                   .detach().cpu() for _ in range(8)], dim=0).numpy()
            std_after = action_stats(after)
            policy = runner.get_inference_policy(device=str(dodge.device))
            records = run_eval(dodge, policy)
            metrics = aggregate(records)
            reward_mean = float(np.mean([r["reward"] for r in records])) if records else None
            passed = (metrics["command_sum_mean"] is not None
                      and metrics["command_sum_mean"] <= S1_COMMAND_MAX
                      and reward_mean is not None and reward_mean >= S1_REWARD_MIN)
            results.append(verdict("S1", passed, {
                "reward_mode": "move_only", "iterations": args.iterations,
                "train_reward_mean": (round(train_reward, 4) if train_reward is not None
                                      else None),
                "eval_reward_mean": round(reward_mean, 4) if reward_mean is not None else None,
                "eval_command_sum_mean": metrics["command_sum_mean"],
                "command_sum_max_possible": 3 * dodge.max_episode_length,
                "thresholds": {"command_sum_mean": S1_COMMAND_MAX,
                               "reward_mean": S1_REWARD_MIN},
                "init_std": args.init_std, "entropy_coef": args.entropy_coef,
                "reward_timing": args.reward_timing,
                "action_stats_after_training": std_after,
            }))
            print(f"[S1] 학습 보상 {train_reward} | 평가 보상 {reward_mean} | 이동량 "
                  f"{metrics['command_sum_mean']} / {3 * dodge.max_episode_length} | "
                  f"학습 뒤 std {std_after['std']} -> "
                  f"{'통과' if passed else '불합격'}", flush=True)

        # ---------------- S2: 보상 회계 ----------------
        if "s2" in checks:
            dodge = make_env()
            runner, cfg = make_runner(dodge, "s2")
            runner.learn(num_learning_iterations=int(args.iterations),
                         init_at_random_ep_len=False)
            train_reward = (float(np.mean(runner.logger.rewbuffer))
                            if getattr(runner, "logger", None) and len(runner.logger.rewbuffer)
                            else None)
            # 같은 확률적 정책으로 평가 (학습 로그와 같은 조건)
            stochastic_records = []
            steps = int(args.eval_episodes) * dodge.max_episode_length
            with torch.inference_mode():
                obs, _ = dodge.reset()
                for _ in range(steps):
                    action = runner.alg.actor(obs, stochastic_output=True)
                    obs, _, _, extras = dodge.step(action)
                    ep = extras.get("episode_records")
                    if ep:
                        for i in range(len(ep["env_ids"])):
                            row = {k: ep[k][i] for k in ("has_ball", "hit", "fell",
                                                         "command_sum")}
                            row["reward"] = f3.reward(
                                bool(row["has_ball"]), bool(row["hit"]), bool(row["fell"]),
                                float(row["command_sum"]))
                            stochastic_records.append(row)
            stoch_reward = (float(np.mean([r["reward"] for r in stochastic_records]))
                            if stochastic_records else None)
            policy = runner.get_inference_policy(device=str(dodge.device))
            det_records = run_eval(dodge, policy)
            det_reward = (float(np.mean([r["reward"] for r in det_records]))
                          if det_records else None)
            gap = (abs(train_reward - stoch_reward)
                   if train_reward is not None and stoch_reward is not None else None)
            same_sign = (train_reward is not None and stoch_reward is not None
                         and (train_reward >= 0) == (stoch_reward >= 0))
            passed = gap is not None and gap <= S2_REWARD_TOLERANCE and same_sign
            obs_check = dodge.step(torch.zeros((dodge.num_envs, dodge.num_actions),
                                               device=dodge.device))
            results.append(verdict("S2", passed, {
                "train_reward_mean": round(train_reward, 4) if train_reward is not None else None,
                "stochastic_eval_reward_mean": (round(stoch_reward, 4)
                                                if stoch_reward is not None else None),
                "deterministic_eval_reward_mean": (round(det_reward, 4)
                                                   if det_reward is not None else None),
                "gap": round(gap, 4) if gap is not None else None,
                "tolerance": S2_REWARD_TOLERANCE, "same_sign": same_sign,
                "time_outs_in_extras": "time_outs" in obs_check[3],
                "extras_keys": sorted(obs_check[3].keys()),
                "note": "학습 로그는 확률적 정책의 에피소드 보상 합이다(rsl_rl rewbuffer). "
                        "결정적 정책 값은 다를 수 있고 참고로만 적는다. "
                        "`time_outs`가 없으면 PPO는 시간 초과를 **진짜 종료**로 보고 "
                        "bootstrap하지 않는다 - 이 과제는 고정 길이에서 에피소드가 "
                        "실제로 끝나므로 의도된 처리다",
            }))
            print(f"[S2] 학습 {train_reward} | 확률적 평가 {stoch_reward} | 결정적 평가 "
                  f"{det_reward} | 차이 {gap} -> {'통과' if passed else '불합격'}", flush=True)

        payload = {"stage": "f3_sanity", "checks": results, "setup": setup,
                   "iterations": args.iterations, "num_envs": args.num_envs,
                   "steps_per_env": args.steps_per_env, "seed": args.seed,
                   "runtime_s": time.monotonic() - started,
                   "all_passed": all(r["passed"] for r in results) if results else None,
                   "note": "[확실] D137 S1~S3. 합격 기준은 실행 전에 커밋했다"}
        Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                             default=str) + "\n", encoding="utf-8")
        print(f"[sanity] 전체 {'통과' if payload['all_passed'] else '불합격'} -> {args.out}")
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
