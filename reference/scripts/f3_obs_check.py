"""S4 (D146): 방향 문제를 알고리즘 전에 **관측 건전성**부터 본다.

관문 4차에서 정책은 시점을 배웠지만 **늘 한쪽으로만** 피했다(방위 부호별 0.932 대 0.067).
알고리즘을 건드리기 전에 관측이 방향을 **실제로 담고 있는지** 확인한다.

    S4-a  방향 칸의 값 분포: 방위 부호별 · 경보 전/후 · 이력 스택 각 칸, 정규화 전후
    S4-b  관측만으로 "맞는 쪽(좌/우)"을 맞히는 **선형 분류기** 정확도
          정답 입력이면 ~1.0이어야 한다. 낮으면 배선·부호·정규화 결함이다
    S4-c  부호 규약(D119)과 행동 ↔ 횡방향 대응은 시험으로 고정했다
          (`tests/test_f3_logic.py`)

합격 기준 (실행 전 등록, D146):
    - 경보가 켜진 뒤 방향 칸(dir_y)의 **부호가 방위 부호와 100 % 일치**
    - 선형 분류기(경보 켜진 프레임, 관측 전체)의 **교차검증 정확도 >= 0.95**
    - 정규화 후에도 방향 칸의 두 집단(방위 + / −) 평균 차이가 **>= 1.0 (표준화 단위)**

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f3_obs_check.py --num_envs 64 --episodes 3
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: 합격 기준 (D146)
SIGN_AGREEMENT_MIN = 1.0
CLASSIFIER_ACCURACY_MIN = 0.95
NORMALISED_SEPARATION_MIN = 1.0


def channel_report(values, bearings, *, label: str) -> dict:
    """한 관측 칸의 분포를 방위 부호별로 적는다."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    b = np.asarray(bearings, dtype=float)
    left, right = v[b > 0], v[b < 0]
    out = {
        "channel": label,
        "n": int(v.size),
        "mean": round(float(v.mean()), 5) if v.size else None,
        "std": round(float(v.std()), 5) if v.size else None,
        "mean_bearing_plus": round(float(left.mean()), 5) if left.size else None,
        "mean_bearing_minus": round(float(right.mean()), 5) if right.size else None,
    }
    if v.std() > 1e-12:
        out["separation_in_std_units"] = round(
            float(abs(left.mean() - right.mean()) / v.std()), 4) if left.size and right.size else None
    else:
        out["separation_in_std_units"] = 0.0
    if left.size and right.size:
        out["sign_agreement_with_bearing"] = round(
            float(np.mean(np.sign(v) == np.sign(b))), 4)
    return out


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="관측 건전성 S4 (D146)")
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--signal", default="oracle")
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
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "f3_obs_check.json"))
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

        from src import manifest as mf
        from src.eval import decoder as dec
        from scripts.f3_env import SIGNALS, DodgeVecEnv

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

        dodge = DodgeVecEnv(wrapped, low_level, SIGNALS[args.signal], seed=args.seed,
                            speed_m_s=args.speed or f3.TRAIN_SPEED_M_S,
                            distance_m=args.distance or f3.LAUNCH_DISTANCE_M,
                            aim_lateral=True, coupling=f3.MAIN_COUPLING,
                            lead_aim=True, action_mode="discrete3")

        rows: list[dict] = []
        steps = int(args.episodes) * dodge.max_episode_length
        with torch.inference_mode():
            obs, _ = dodge.reset()
            for _ in range(steps):
                flat = obs["policy"].detach().cpu().numpy()
                alarm = flat[:, 0]
                bearing = dodge.bearing.detach().cpu().numpy().copy()
                aim_dy = dodge.aim_dy.detach().cpu().numpy().copy()
                has_ball = dodge.has_ball.detach().cpu().numpy().copy()
                for e in range(dodge.num_envs):
                    rows.append({"obs": flat[e].tolist(), "alarm": float(alarm[e]),
                                 "bearing_deg": float(bearing[e]),
                                 "aim_dy": float(aim_dy[e]),
                                 "has_ball": bool(has_ball[e])})
                # 가만히 두고 관측만 본다 (행동이 관측을 흔들지 않게)
                action = torch.zeros((dodge.num_envs, dodge.num_actions),
                                     device=dodge.device)
                obs, _, _, _ = dodge.step(action)

        obs_all = np.array([r["obs"] for r in rows], dtype=float)
        alarm_on = np.array([r["alarm"] > 0 for r in rows])
        bearings = np.array([r["bearing_deg"] for r in rows])
        aim = np.array([r["aim_dy"] for r in rows])
        ball = np.array([r["has_ball"] for r in rows])

        # ---- S4-a: 방향 칸 분포 (경보 전/후, 이력 칸별, 정규화 전후) ----
        base, sig_dim = f3.BASE_OBS_DIM, f3.SIGNAL_DIM
        channels = {"dir_x(현재)": 1, "dir_y(현재)": 2}
        for k in range(f3.signal_history_steps() - 1):
            channels[f"dir_y(이력 {k})"] = base + k * sig_dim + 2
        after = alarm_on & ball
        before = (~alarm_on) & ball
        dist = {"경보 후": [], "경보 전": []}
        for label, index in channels.items():
            dist["경보 후"].append(channel_report(obs_all[after, index],
                                                bearings[after], label=label))
            dist["경보 전"].append(channel_report(obs_all[before, index],
                                                bearings[before], label=label))
        # 정규화 후 (EmpiricalNormalization과 같은 z 점수)
        mean, std = obs_all.mean(axis=0), obs_all.std(axis=0)
        std_safe = np.where(std < 1e-8, 1.0, std)
        z = (obs_all - mean) / std_safe
        dist["경보 후 (정규화)"] = [channel_report(z[after, i], bearings[after], label=lbl)
                               for lbl, i in channels.items()]

        # ---- S4-b: 관측만으로 맞는 쪽 맞히기 (선형) ----
        # **정면 띠는 제외한다**(D112): 그 안에서는 맞을 쪽이 방위와 **독립으로** 뽑히므로
        # 어떤 관측으로도 맞힐 수 없다 - 섞으면 상한이 1 − 0.5·P(정면)로 내려간다.
        frontal = np.abs(bearings) < f3.FRONTAL_BEARING_DEG
        # 신호 칸 전부(현재 + 이력)를 추려 둔다: "방향 칸 제외" 대조에 쓴다
        signal_columns = [1, 2] + [base + k * sig_dim + j
                                   for k in range(f3.signal_history_steps() - 1)
                                   for j in (1, 2)]
        fits = {}
        for subset, mask in (("주 결과 (정면 띠 제외)", after & ~frontal),
                             ("정면 띠", after & frontal),
                             ("전체 (정면 포함)", after)):
            idx = np.where(mask)[0]
            if idx.size < 50:
                continue
            y = (aim[idx] > 0).astype(float)         # 맞을 쪽 = 조준 오프셋 부호
            if len(set(y)) < 2:
                continue
            groups = [f"env{i % dodge.num_envs}" for i in idx]
            for name, columns in (("관측 전체", list(range(obs_all.shape[1]))),
                                  ("방향 칸만", [1, 2]),
                                  ("신호 칸 제외", [i for i in range(obs_all.shape[1])
                                               if i not in signal_columns])):
                X = obs_all[np.ix_(idx, columns)]
                model = dec.fit_logistic(X, y, seed=args.seed)
                report = dec.group_cv_report(X, y, groups, k=5, seed=args.seed)
                key = f"{subset} / {name}"
                fits[key] = {"n_features": len(columns), "n_samples": int(len(y)),
                             "fit_accuracy": dec.accuracy(model, X, y),
                             "cv_accuracy": report["accuracy"],
                             "majority": round(float(max(y.mean(), 1 - y.mean())), 4)}
                print(f"[S4-b] {key:<34}: 적합 {fits[key]['fit_accuracy']:.4f} | "
                      f"교차검증 {fits[key]['cv_accuracy']:.4f} "
                      f"(다수 {fits[key]['majority']}, n={len(y)})", flush=True)

        sign_ok = min((r["sign_agreement_with_bearing"] or 0.0)
                      for r in dist["경보 후"] if r["channel"] == "dir_y(현재)")
        sep = max((r["separation_in_std_units"] or 0.0)
                  for r in dist["경보 후 (정규화)"] if r["channel"] == "dir_y(현재)")
        # 합격 판정은 **주 결과(정면 띠 제외)**의 최고 교차검증으로 한다 (D146 정정)
        best_cv = max((f["cv_accuracy"] for k, f in fits.items()
                       if k.startswith("주 결과")), default=0.0)
        passed = (sign_ok >= SIGN_AGREEMENT_MIN
                  and best_cv >= CLASSIFIER_ACCURACY_MIN
                  and sep >= NORMALISED_SEPARATION_MIN)
        print(f"[S4] dir_y 부호 일치 {sign_ok} | 정규화 분리 {sep} | 최고 교차검증 "
              f"{best_cv} -> {'통과' if passed else '불합격'}", flush=True)

        payload = {"stage": "f3_obs_check", "passed": bool(passed),
                   "thresholds": {"sign_agreement": SIGN_AGREEMENT_MIN,
                                  "cv_accuracy": CLASSIFIER_ACCURACY_MIN,
                                  "normalised_separation": NORMALISED_SEPARATION_MIN},
                   "sign_agreement_dir_y": sign_ok,
                   "normalised_separation_dir_y": sep,
                   "classifiers": fits, "distributions": dist,
                   "frontal_band_deg": f3.FRONTAL_BEARING_DEG,
                   "frontal_share": round(float(np.mean(frontal[after])), 4),
                   "n_frames": len(rows), "n_alarm_frames": int(after.sum()),
                   "signal": args.signal, "setup": setup,
                   "runtime_s": time.monotonic() - started,
                   "note": "[확실] 정책을 돌리지 않고(행동 0) 관측만 봤다. 분류기는 "
                           "'맞을 쪽 = 조준 오프셋 부호'를 라벨로 쓴다. 판정은 "
                           "**정면 띠를 뺀 주 결과**로 한다(D112: 띠 안에서는 맞을 쪽이 "
                           "방위와 독립으로 뽑혀 원리적으로 맞힐 수 없다)"}
        Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                             default=str) + "\n", encoding="utf-8")
        print(f"[obs] -> {args.out}")
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
