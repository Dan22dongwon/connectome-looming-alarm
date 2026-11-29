"""후보 3 (D147, **진단 전용**): 사람 규칙을 모방해 "표현 못 함"과 "못 찾음"을 가른다.

관문 4차에서 정책은 시점을 배웠지만 늘 한쪽으로만 피했다(방위 부호별 0.932 대 0.067).
관측에는 맞을 쪽이 선형으로 완전히 들어 있으므로(S4, D146) 남은 가능성은 둘이다:

    (가) 이 신경망·행동 공간으로는 규칙을 **표현할 수 없다**
    (나) 표현은 되는데 RL이 **찾지 못한다**

여기서는 규칙(경보 → 방위 반대쪽 최대 횡속도)을 **지도학습으로 모방**해 (가)를 시험한다.
모방한 정책의 회피율이 사람 규칙 수준이면 (가)는 배제되고 원인은 (나)로 확정된다.

**본 비교에는 쓰지 않는다** - 진단 기록이다(D147).

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f3_imitate.py --collect-steps 320 --fit-steps 400
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def rule_targets(alarm, dir_y, torch):
    """규칙의 이산 행동 목표값. +1 = 좌 최대, −1 = 우 최대, 0 = 정지.

    일치 결합(D111)에서 맞을 쪽 = 방위 쪽이므로 **방위의 반대쪽**으로 간다.
    방향 칸(dir_y)은 sin(방위)이라 부호가 방위 부호와 같다 → 목표는 −sign(dir_y)다.
    """
    side = torch.sign(dir_y)
    side = torch.where(side == 0, torch.ones_like(side), side)
    return torch.where(alarm > 0, -side, torch.zeros_like(side))


def collect_rule_data(dodge, torch, steps: int):
    """규칙이 직접 환경을 돌려 (관측, 목표 행동)을 모은다. **입력의 자기 신호**를 쓴다."""
    obs_rows, target_rows = [], []
    with torch.inference_mode():
        obs, _ = dodge.reset()
        for _ in range(int(steps)):
            flat = obs["policy"]
            target = rule_targets(flat[:, 0], flat[:, 2], torch)
            obs_rows.append(flat.detach().clone())
            target_rows.append(target.detach().clone())
            dodge.step(target.unsqueeze(-1))
            obs = dodge.get_observations()
    X = torch.cat(obs_rows, dim=0)
    Y = torch.cat(target_rows, dim=0).unsqueeze(-1)
    return X, Y


def fit_actor_to_targets(actor, X, Y, torch, *, steps: int, learning_rate: float,
                         batch: int = 4096, log_every: int = 200) -> list[float]:
    """행동 평균을 목표에 MSE로 맞춘다 (지도학습). 정책 구조는 그대로 둔다."""
    from tensordict import TensorDict

    optimiser = torch.optim.Adam(actor.parameters(), lr=float(learning_rate))
    losses = []
    for step in range(int(steps)):
        pick = torch.randint(0, X.shape[0], (min(batch, X.shape[0]),), device=X.device)
        obs_batch = TensorDict({"policy": X[pick]}, batch_size=[pick.shape[0]])
        prediction = actor(obs_batch, stochastic_output=False)
        loss = torch.nn.functional.mse_loss(prediction, Y[pick])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(float(loss))
        if log_every and (step + 1) % log_every == 0:
            print(f"  [모방] {step + 1} 스텝: MSE {losses[-1]:.5f}", flush=True)
    return losses


def discrete_agreement(actor, X, Y, torch, f3, *, sample: int = 20000) -> float:
    """모방한 정책이 규칙과 **같은 이산 행동**을 내는 비율."""
    from tensordict import TensorDict

    with torch.inference_mode():
        pick = torch.randint(0, X.shape[0], (min(sample, X.shape[0]),), device=X.device)
        obs_batch = TensorDict({"policy": X[pick]}, batch_size=[pick.shape[0]])
        prediction = actor(obs_batch, stochastic_output=False)[:, 0]
        out = torch.zeros_like(prediction)
        out[prediction > f3.DISCRETE3_THRESHOLD] = 1.0
        out[prediction < -f3.DISCRETE3_THRESHOLD] = -1.0
        return float((out == Y[pick][:, 0]).float().mean())


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="사람 규칙 모방 진단 (D147 후보 3)")
    parser.add_argument("--collect-steps", dest="collect_steps", type=int, default=320)
    parser.add_argument("--fit-steps", dest="fit_steps", type=int, default=400)
    parser.add_argument("--eval_episodes", type=int, default=4)
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--learning-rate", dest="learning_rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20271101)
    parser.add_argument("--speed", type=float, default=None)
    parser.add_argument("--distance", type=float, default=None)
    parser.add_argument("--env_spacing", type=float, default=None)
    parser.add_argument("--textured_floor", action="store_true")
    parser.add_argument("--policy", default="rough")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--controller", default=None,
                        help="하위 제어기 이름 - 회피 명령을 설정의 그 제어기 값으로 읽는다")
    parser.add_argument("--paired", action="store_true",
                        help="2차: 에피소드 계획을 (시드, 환경, 에피소드)로 뽑는다 (D263)")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--seconds", type=float, default=1000.0)
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--with_camera", action="store_true")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_imitate.json"))
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    args.plain_floor = not args.textured_floor

    from scripts import f1_logic as f1
    from scripts import f3_logic as f3
    from scripts import p1_logic as p1
    from scripts.f3_smoke import build
    from scripts.p1_env_check import POLICIES

    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
    started = time.monotonic()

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
        from scripts.f3_train import UPPER_POLICY_HIDDEN, aggregate, behaviour, evaluate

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

        dodge = DodgeVecEnv(wrapped, low_level, SIGNALS["oracle"], seed=args.seed,
                            speed_m_s=args.speed or f3.TRAIN_SPEED_M_S,
                            distance_m=args.distance or f3.LAUNCH_DISTANCE_M,
                            aim_lateral=True, coupling=f3.MAIN_COUPLING,
                            lead_aim=True, action_mode="discrete3",
                            controller=args.controller,
                            paired_episodes=bool(args.paired))

        # 관문과 **같은 신경망**을 쓴다 (표현력 질문이므로 구조가 같아야 한다)
        cfg = copy.deepcopy(agent_cfg.to_dict() if hasattr(agent_cfg, "to_dict")
                            else dict(agent_cfg))
        cfg["num_steps_per_env"] = 160
        cfg["max_iterations"] = 1
        cfg["experiment_name"] = "f3_imitate"
        cfg["run_name"] = f"seed{args.seed}"
        cfg["seed"] = int(args.seed)
        for part in ("actor", "critic"):
            if isinstance(cfg.get(part), dict):
                cfg[part]["hidden_dims"] = list(UPPER_POLICY_HIDDEN)
                cfg[part]["obs_normalization"] = True
        dist = (cfg.get("actor") or {}).get("distribution_cfg")
        if isinstance(dist, dict):
            dist["init_std"] = 0.3
        log_dir = PROJECT_ROOT / "runs" / "f3_imitate"
        log_dir.mkdir(parents=True, exist_ok=True)
        runner = OnPolicyRunner(dodge, cfg, str(log_dir), device=str(dodge.device))
        actor = runner.alg.actor

        # ---- 1) 규칙 자료 모으기 (규칙이 직접 환경을 돌린다) ----
        X, Y = collect_rule_data(dodge, torch, int(args.collect_steps))
        share_move = float((Y.abs() > 0).float().mean())
        print(f"[모방] 자료 {X.shape[0]}개 (움직이는 목표 {share_move:.3f})", flush=True)

        # ---- 2) 행동 평균을 목표에 맞춘다 (MSE) ----
        losses = fit_actor_to_targets(actor, X, Y, torch, steps=int(args.fit_steps),
                                      learning_rate=float(args.learning_rate),
                                      log_every=100)

        # 모방 정확도: 목표와 **같은 이산 행동**을 내는 비율
        agreement = discrete_agreement(actor, X, Y, torch, f3)
        print(f"[모방] 이산 행동 일치율 {agreement:.4f} | 마지막 MSE {losses[-1]:.5f}",
              flush=True)

        # ---- 3) 모방한 정책을 평가한다 ----
        policy = runner.get_inference_policy(device=str(dodge.device))
        records = evaluate(dodge, policy, int(args.eval_episodes), torch=torch, f3=f3)
        metrics = aggregate(records)
        traces = behaviour(records)
        ball = [r for r in records if r["has_ball"]]
        left = [r for r in ball if r["bearing_deg"] > 0]
        right = [r for r in ball if r["bearing_deg"] < 0]
        by_side = {
            "bearing_plus": (round(float(np.mean([not r["hit"] for r in left])), 4)
                             if left else None),
            "bearing_minus": (round(float(np.mean([not r["hit"] for r in right])), 4)
                              if right else None),
        }
        reward_mean = round(float(np.mean([r["reward"] for r in records])), 4) if records else None
        print(f"[모방] 평가 회피 {metrics['avoid_rate']} (방위 + {by_side['bearing_plus']} / "
              f"− {by_side['bearing_minus']}) | 보상 {reward_mean} | 이동량 "
              f"{metrics['command_sum_mean']}", flush=True)

        payload = {"stage": "f3_imitate", "purpose": "진단 (D147 후보 3) - 본 비교에 쓰지 않는다",
                   "n_samples": int(X.shape[0]), "share_moving_target": round(share_move, 4),
                   "fit_steps": int(args.fit_steps), "final_mse": round(losses[-1], 6),
                   "discrete_agreement": round(agreement, 4),
                   "eval": metrics, "eval_reward_mean": reward_mean,
                   "avoid_by_bearing_sign": by_side, "behaviour": traces,
                   "rule_reference": {"avoid_rate": 0.925, "reward_mean": 0.370},
                   "setup": setup, "runtime_s": time.monotonic() - started,
                   "note": "[확실] 지도학습(MSE)으로 규칙의 이산 행동을 모방했다. RL은 "
                           "쓰지 않았다. 회피율이 규칙 수준이면 '표현 못 함'은 배제된다"}
        Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                             default=str) + "\n", encoding="utf-8")
        print(f"[모방] -> {args.out}")
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
