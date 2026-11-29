"""F-3 상위층 학습 - 예비 학습 관문 (D128).

하위 제어기(D84)는 **동결**이고 상위층만 배운다. 감지기 신호는 `--signal`로 끼운다:

    oracle           ① 정답 (상한)
    constant_alarm   ⑤a 항상 경보
    constant_silent  ⑤b 항상 경보 없음

관문에서는 이 셋만 **시드 1개**로 돌린다(D128). 감지기 입력(②③④⑥)은 돌리지 않는다.
카메라가 필요 없으므로(신호가 정답·상수) 렌더러를 켜지 않는다.

학습 뒤 같은 정책을 **결정적으로** 평가해 회피율·넘어짐·이동량을 적는다. 하한은
⑤a·⑤b 중 **높은 쪽**이다(D99).

    OMNI_KIT_ACCEPT_EULA=yes python scripts/f3_train.py --signal oracle \
        --iterations 300 --num_envs 256
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: 상위층 PPO 설정 중 우리가 정하는 값 [추정] - 나머지는 과제 설정을 그대로 쓴다
UPPER_POLICY_HIDDEN = [128, 128]
UPPER_STEPS_PER_ENV = 32
#: 초기 행동 노이즈 std (D138). 과제 설정값 1.0은 **명령 범위 폭(2.0)의 50 %**여서
#: 표집 행동의 33 %가 잘려 나갔고(S3), 롤아웃이 항상 포화 명령을 실행해 정책이 "정지"를
#: 표현할 수 없었다(S1 불합격). 0.3이면 클리핑이 0.1 % 아래로 떨어진다.
UPPER_INIT_STD = 0.3
#: 엔트로피 계수 (D139). 과제 설정값 0.008은 **이동 벌점의 6배**짜리 보너스여서
#: "노이즈를 키우는 것"이 목적 함수상 이득이 된다(σ 0.3 → 1.0에서 스텝당 0.0289 대
#: 0.0048). 0.0005면 스텝당 0.0018로 이동 벌점 아래로 내려간다.
UPPER_ENTROPY_COEF = 0.0005


def checkpoint_iteration(path) -> int:
    """`model_599.pt` -> 599. 이름이 다르면 -1 (가장 오래된 것으로 취급)."""
    import re

    match = re.search(r"model_(\d+)\.pt$", str(path))
    return int(match.group(1)) if match else -1


def latest_checkpoint(log_dir) -> Path | None:
    """그 실행 폴더에서 iteration이 가장 큰 체크포인트 (없으면 None)."""
    files = [path for path in Path(log_dir).glob("model_*.pt") if path.is_file()]
    return max(files, key=checkpoint_iteration) if files else None


def resume_done_iterations(checkpoint_index: int, previous_curve=None) -> dict:
    """끝낸 **학습 iteration 수**. 곡선의 마지막 `iteration`이 권위다 (D154).

    왜 체크포인트 이름을 믿지 않는가 `[확실]`: rsl_rl의 `learn()`은
    `start_it = current_learning_iteration`에서 시작하므로 **조각마다 색인 하나가
    겹친다**. 600 it를 20 it씩 30조각으로 돌린 실제 실행에서 마지막 체크포인트는
    `model_570.pt`였다(600 − 1 − 29). 갱신 횟수는 600번 맞지만 **색인은 29만큼 작다**.
    따라서 우리 곡선 카운터(조각 × 조각 크기)를 쓰고, 곡선이 없을 때만 색인 + 1로
    떨어진다(그때는 남은 it를 조금 많이 돌 수 있다).
    """
    from_index = max(0, int(checkpoint_index) + 1)
    from_curve = max((int(point.get("iteration", 0)) for point in (previous_curve or [])),
                     default=None)
    return {"done": from_curve if from_curve is not None else from_index,
            "from_curve": from_curve, "from_checkpoint_index": from_index}


def validation_stream(dodge, seed: int, offset: int):
    """검증 에피소드용 난수 흐름을 **잠깐** 끼운다 (평가 집합과 겹치지 않게, D171).

    끝나면 원래 생성기 객체를 되돌려 놓으므로 주 평가의 흐름은 건드리지 않는다.
    test 분할과는 무관하다 (규칙 11).
    """
    import contextlib

    import numpy as np

    @contextlib.contextmanager
    def _swap():
        saved = dodge.rng
        dodge.rng = np.random.default_rng(int(seed) + int(offset))
        try:
            yield
        finally:
            dodge.rng = saved

    return _swap()


def validation_row(label, records, torch=None) -> dict:
    """검증 한 점: 보상과 방위 ± 구간 (선택 규칙 `f3_select.pick`의 입력 꼴)."""
    import numpy as np

    from scripts import f3_select as sel
    from scripts.f3_bearing_sides import bearing_sides

    sides = bearing_sides(records)
    reward = (round(float(np.mean([r["reward"] for r in records])), 4)
              if records else None)
    row = {"label": str(label), "reward": reward,
           "ci_plus": sides["plus"]["ci95"], "ci_minus": sides["minus"]["ci95"],
           "avoid_rate": sides.get("avoid_rate"), "balanced": sides["balanced"],
           "gap": sides["gap"], "n_ball": sides["n_ball"]}
    # 선택 1단계를 줄에 **그대로 적는다**(D171 균형 + D184 퇴화 제외) - 기록만 보고도
    # 왜 후보가 됐는지/안 됐는지 알 수 있어야 한다
    row["above_floor"] = sel.above_floor(row)
    row["qualifies"] = sel.qualifies(row)
    return row


def partial_curve(out) -> Path:
    """조각마다 쓰는 부분 곡선 파일. 결과 JSON은 끝에만 쓰이므로 재개의 근거가 된다."""
    return Path(str(out) + ".partial.json")


def policy_action_std(actor) -> list[float] | None:
    """행동 분포의 std를 **표집 없이** 읽는다 (D154 조건 3: 각 회 모방 직후 기록).

    왜 표집하지 않는가 `[확실]`: `actor(obs, stochastic_output=True)`는 난수를 뽑으므로
    그 뒤 롤아웃의 난수 흐름이 달라진다. "관문 통과 설정 그대로"를 지키려면 학습에
    영향이 없는 쪽을 써야 한다 - rsl_rl의 가우시안 분포는 std를 **학습 파라미터**로
    들고 있어(`std_param` 또는 `log_std_param`) 그 값을 그대로 읽으면 된다.
    """
    import math

    distribution = getattr(actor, "distribution", None)
    if distribution is None:
        return None
    parameter = getattr(distribution, "std_param", None)
    if parameter is not None:
        low, high = list(getattr(distribution, "std_range", (1e-6, 1e6)))[:2]
        values = parameter.detach().clamp(float(low), float(high)).cpu().tolist()
        return [round(float(v), 4) for v in values]
    parameter = getattr(distribution, "log_std_param", None)
    if parameter is not None:
        low, high = list(getattr(distribution, "log_std_range",
                                 (math.log(1e-6), math.log(1e6))))[:2]
        values = parameter.detach().clamp(float(low), float(high)).cpu().tolist()
        return [round(float(math.exp(v)), 4) for v in values]
    return None


def action_mean_abs(actor, env, torch) -> list[float] | None:
    """지금 관측에서 행동 평균의 **크기**(|μ|)의 평균. 표집하지 않는다.

    왜 재는가 `[확실: 계산]`: 환경이 ±1/3로 자르므로 유도 범주분포는 |μ|가 임계보다
    **3σ 이상** 커지면 포화한다(확률이 0/1에 붙는다). 포화하면 **이산 KL 대칭 손실의
    기울기가 사라진다** - 한쪽으로 확신한 정책을 되돌릴 힘이 없어진다(D181). 연속식
    MSE는 μ에 직접 걸리므로 그 구간에서도 기울기가 남는다. 이 열이 그 조건을 본다.
    """
    try:
        with torch.inference_mode():
            mean = actor(env.get_observations(), stochastic_output=False)
        return [round(float(v), 4) for v in mean.abs().float().mean(dim=0).cpu().tolist()]
    except Exception:                                       # noqa: BLE001
        return None


def action_mean_spread(actor, env, torch) -> list[float] | None:
    """지금 관측에서 **환경 사이** 행동 평균의 표준편차 (표집하지 않는다).

    왜 따로 재는가 `[확실]`: 곡선의 `action_std` 열은 `stochastic_output=True`로 뽑은
    표본의 표준편차여서 **탐색 잡음과 환경 간 차이가 섞여 있다**. 이산 행동(±1 쪽으로
    가는 스칼라)에서는 정책이 환경마다 다른 명령을 내기만 해도 그 값이 0.8~0.9가 된다.
    여기서는 결정적 출력(평균)의 환경 간 퍼짐만 재서 두 성분을 가른다.
    """
    try:
        with torch.inference_mode():
            mean = actor(env.get_observations(), stochastic_output=False)
        return [round(float(v), 4) for v in mean.float().std(dim=0).cpu().tolist()]
    except Exception:                                       # noqa: BLE001
        return None


def symmetry_diagnostics(actor, env, torch) -> dict:
    """대칭이 실제로 이뤄졌는지 **잰다** (손실이 아니다, D182). 표집하지 않는다.

    두 열을 적는다 `[확실]`:

    - `symmetry_mirror_gap` = 평균 |μ(s) + μ(M(s))| - 연속식 손실이 줄이는 바로 그 양
    - `symmetry_discrete_kl` = 유도 범주분포의 대칭 KL 평균 - **행동 분포**에서도
      대칭이 됐는지. KL은 손실에서 뺐지만(D181) 측정으로는 그대로 쓴다

    둘을 같이 보는 이유: 연속식은 **충분조건**이므로 간격이 0으로 가면 KL도 0으로
    가야 한다. 간격이 큰데 KL이 0이면 포화 구간(D181)에 있다는 뜻이다.
    """
    try:
        import numpy as np

        from scripts.f3_mirror import mirror_observation
        from scripts.f3_symmetry import symmetry_penalty

        obs = env.get_observations()
        flat = obs["policy"] if hasattr(obs, "keys") and not hasattr(obs, "shape") else obs
        with torch.inference_mode():
            direct = actor(obs, stochastic_output=False)
            mirrored_obs = mirror_observation(flat, torch=torch)
            if hasattr(obs, "keys") and not hasattr(obs, "shape"):
                from tensordict import TensorDict

                mirrored_obs = TensorDict({"policy": mirrored_obs},
                                          batch_size=[int(flat.shape[0])])
            mirrored = actor(mirrored_obs, stochastic_output=False)
        mu = direct.float().cpu().numpy()
        mu_mirror = mirrored.float().cpu().numpy()
        std = policy_action_std(actor) or [0.3]
        gap = float(np.mean(np.abs(mu + mu_mirror)))
        kl = float(np.mean(symmetry_penalty(mu, mu_mirror, std[0], form="kl")))
        return {"symmetry_mirror_gap": round(gap, 4),
                "symmetry_discrete_kl": round(kl, 4)}
    except Exception:                                       # noqa: BLE001
        return {"symmetry_mirror_gap": None, "symmetry_discrete_kl": None}


def resume_plan(total: int, done: int, previous_curve=None) -> dict:
    """재개 계획 (D154): 남은 it와 **이어 붙일 곡선**을 정한다.

    `done`은 **끝낸 iteration 수**다(체크포인트의 `iter` + 1). 이미 끝난 예산이면
    남은 it는 0이고, 그때는 학습하지 않고 평가만 한다.
    앞선 곡선 중 `iteration <= done`인 점만 남긴다 - 뒤의 점은 지금부터 다시 찍는다.
    """
    done = max(0, int(done))
    kept = [point for point in (previous_curve or [])
            if int(point.get("iteration", 0)) <= done]
    return {"done": done, "remaining": max(0, int(total) - done), "curve": kept,
            "curve_points_kept": len(kept)}


def behaviour(records: list[dict]) -> dict:
    """롤아웃 행동 요약 (지시 ⑤: 하한이 새 꼼수를 찾는지 본다).

    - `vy_sign_flips`: 에피소드 안 좌우 전환 횟수 (주기적 왕복을 잡는다)
    - `vy_abs_before/after_launch`: 발사 전후 평균 횡속도 명령 (반응인지 습관인지)
    - `first_move_rel_launch_steps`: 첫 큰 움직임이 발사 **뒤**면 양수 (반응)
    """
    import numpy as np

    def mean_of(key):
        values = [r[key] for r in records if r.get(key) is not None]
        return round(float(np.mean(values)), 3) if values else None

    ball = [r for r in records if r["has_ball"]]
    return {
        "vy_sign_flips_mean": mean_of("vy_sign_flips"),
        "vy_abs_before_launch_mean": mean_of("vy_abs_before_launch"),
        "vy_abs_after_launch_mean": mean_of("vy_abs_after_launch"),
        "first_move_rel_launch_steps_median": (
            round(float(np.median([r["first_move_rel_launch_steps"] for r in ball
                                   if r.get("first_move_rel_launch_steps") is not None])), 1)
            if any(r.get("first_move_rel_launch_steps") is not None for r in ball) else None),
        # 공 에피소드만 센다. 공 없는 에피소드는 발사가 없어 기준 시각이 없으므로
        # "안 움직였다"와 구별되지 않는다 - 둘을 섞으면 숫자가 뜻을 잃는다.
        "n_never_moved_ball": sum(1 for r in ball
                                  if r.get("first_move_rel_launch_steps") is None),
        "n_ball": len(ball),
        "fraction_started_after_launch": (
            round(float(np.mean([r["first_move_rel_launch_steps"] >= 0 for r in ball
                                 if r.get("first_move_rel_launch_steps") is not None])), 4)
            if any(r.get("first_move_rel_launch_steps") is not None for r in ball) else None),
    }


def upper_policy_cfg(args, agent_cfg) -> tuple[dict, dict]:
    """상위층 PPO 설정을 만든다. **학습과 폐루프 평가가 같은 것을 쓴다.**

    왜 함수로 빼나 `[확실]`: 학습된 정책을 폐루프에서 돌리려면 체크포인트를 읽을
    신경망이 **학습 때와 똑같아야** 한다. 설정이 두 군데에 적혀 있으면 한쪽만
    고쳐져 조용히 어긋난다 - 그러면 읽기가 실패하거나 더 나쁘게는 엉뚱한 가중치가
    실린다.

    과제 설정을 틀로 쓰고 우리가 정한 값만 덮어쓴다. 호출자의 설정은 건드리지
    않는다(깊은 사본).
    """
    cfg = copy.deepcopy(agent_cfg.to_dict() if hasattr(agent_cfg, "to_dict")
                        else dict(agent_cfg))
    cfg["num_steps_per_env"] = int(args.steps_per_env)
    cfg["max_iterations"] = int(args.iterations)
    # 중간 저장 (D151): 100 it마다 남겨 두면 끊겨도 이어서 돌릴 수 있다
    cfg["save_interval"] = min(100, max(1, int(args.iterations)))
    cfg["experiment_name"] = f"f3_{args.signal}"
    cfg["run_name"] = f"seed{args.seed}"
    cfg["seed"] = int(args.seed)
    for key in ("actor_hidden_dims", "critic_hidden_dims"):
        if key in cfg.get("policy", {}):
            cfg["policy"][key] = list(UPPER_POLICY_HIDDEN)
    # 상위층 신경망과 **관측 정규화** (D135). 과제 설정은 둘 다 꺼져 있었다
    # (`obs_normalization=False`) - 관측에 경보 0/1과 속도가 섞여 있으므로 켠다.
    for part in ("actor", "critic"):
        if isinstance(cfg.get(part), dict):
            cfg[part]["hidden_dims"] = list(UPPER_POLICY_HIDDEN)
            cfg[part]["obs_normalization"] = bool(args.obs_normalization)
    # 초기 노이즈 std (D138): 명령 범위 대비 너무 크면 롤아웃이 포화된다
    dist = (cfg.get("actor") or {}).get("distribution_cfg")
    if isinstance(dist, dict):
        dist["init_std"] = float(args.init_std)
    if isinstance(cfg.get("algorithm"), dict) and args.entropy_coef is not None:
        cfg["algorithm"]["entropy_coef"] = float(args.entropy_coef)
    # 좌우 대칭 손실 (D171). **데이터 증강은 끈다** - 거울 표본을 버퍼에 넣으면
    # 저장된 로그확률이 뒤집기 전 것이어서 off-policy 편향이 생긴다(D147).
    if float(args.symmetry_weight) > 0.0 and isinstance(cfg.get("algorithm"), dict):
        cfg["algorithm"]["symmetry_cfg"] = {
            "data_augmentation_func": "scripts.f3_symmetry:mirror_augmentation",
            "use_data_augmentation": False,
            "use_mirror_loss": True,
            "mirror_loss_coeff": float(args.symmetry_weight)}
    setup = {"symmetry": {"weight": float(args.symmetry_weight),
                          "form": str(args.symmetry_form),
                          "data_augmentation": False,
                          "mirror_imitation": str(args.mirror_imitation)},
             "obs_normalization": bool(args.obs_normalization),
             "init_std": float(args.init_std),
             "entropy_coef": float(args.entropy_coef)}
    return cfg, setup


def evaluate(dodge, policy, episodes: int, *, torch, f3, on_step=None) -> list[dict]:
    """결정적 정책을 돌려 에피소드 기록을 모은다 (행동 흔적 포함).

    평가 전체를 `inference_mode` 안에서 돈다: 학습이 남긴 추론 텐서(last_action)를
    환경이 제자리에서 지우므로, 바깥에서 돌리면 파이토치가 막는다.
    """
    records: list[dict] = []
    steps = int(episodes) * dodge.max_episode_length
    n_envs = dodge.num_envs

    def zeros():
        return torch.zeros(n_envs, device=dodge.device)

    flips, pre_sum, pre_n, post_sum, post_n = (zeros(), zeros(), zeros(), zeros(), zeros())
    first_move = torch.full((n_envs,), -1.0, device=dodge.device)
    prev_sign = zeros()
    with torch.inference_mode():
        obs, _ = dodge.reset()
        for _ in range(steps):
            # 추론 정책은 관측 **묶음**(obs 그룹 딕셔너리)을 받는다
            action = policy(obs)
            # 행동 흔적 (지시 ⑤: 하한이 새 꼼수를 찾는지 본다). 환경마다 에피소드
            # 시각이 다르므로(D142) 발사 여부도 환경별 시각으로 본다.
            step_now = dodge.episode_length_buf
            command = getattr(dodge, "dodge_command", f3.DEFAULT_DODGE_COMMAND_M_S)
            if action.shape[-1] == 1:        # discrete3: 스칼라를 같은 규칙으로 읽는다
                raw = action[:, 0]
                vy = torch.zeros_like(raw)
                vy[raw > f3.DISCRETE3_THRESHOLD] = command
                vy[raw < -f3.DISCRETE3_THRESHOLD] = -command
            else:
                vy = action[:, 1].clamp(*f3.vy_range_for(command))
            sign = torch.sign(vy)
            flips += ((sign != 0) & (prev_sign != 0) & (sign != prev_sign)).float()
            prev_sign = torch.where(sign != 0, sign, prev_sign)
            launched = (dodge.launch_step >= 0) & (step_now >= dodge.launch_step)
            pre_sum += vy.abs() * (~launched).float()
            pre_n += (~launched).float()
            post_sum += vy.abs() * launched.float()
            post_n += launched.float()
            moving = vy.abs() > 0.5
            first_move = torch.where((first_move < 0) & moving,
                                     step_now.float(), first_move)
            launch_at = dodge.launch_step.clone().float()
            obs, _, _, extras = dodge.step(action)
            # 녹화 훅 (D179). 기본값 None이므로 다른 호출자에게는 변화가 없다.
            if on_step is not None:
                on_step(step_now, vy, extras)
            episode = extras.get("episode_records")
            if episode:
                for i, env_id in enumerate(episode["env_ids"]):
                    row = {k: episode[k][i] for k in
                           ("has_ball", "hit", "fell", "command_sum", "aim_dy",
                            "bearing_deg", "episode_steps")}
                    # 실험 A (D272)가 켜져 있으면 경보 → 비움도 들고 간다
                    for extra_key in ("alarm_step", "clear_step", "clear_time_s",
                                      "moved_dy_m", "hit_body",
                                      "first_cmd_step", "move2cm_step"):
                        if extra_key in episode:
                            row[extra_key] = episode[extra_key][i]
                    row["reward"] = round(f3.reward(
                        bool(row["has_ball"]), bool(row["hit"]), bool(row["fell"]),
                        float(row["command_sum"])), 4)
                    row["vy_sign_flips"] = int(flips[env_id])
                    row["vy_abs_before_launch"] = (
                        round(float(pre_sum[env_id] / pre_n[env_id]), 3)
                        if float(pre_n[env_id]) else None)
                    row["vy_abs_after_launch"] = (
                        round(float(post_sum[env_id] / post_n[env_id]), 3)
                        if float(post_n[env_id]) else None)
                    fm, la = float(first_move[env_id]), float(launch_at[env_id])
                    row["first_move_rel_launch_steps"] = (
                        round(fm - la, 1) if fm >= 0 and la >= 0 else None)
                    records.append(row)
                    for buf in (flips, pre_sum, pre_n, post_sum, post_n, prev_sign):
                        buf[env_id] = 0.0
                    first_move[env_id] = -1.0
    return records


def aggregate(records: list[dict]) -> dict:
    """에피소드 기록(`extras["episode_records"]`)을 모아 지표를 낸다. 실패는 분모에 남긴다."""
    ball = [r for r in records if r["has_ball"]]
    null = [r for r in records if not r["has_ball"]]
    n_ball = len(ball)
    return {
        "n_episodes": len(records),
        "n_ball": n_ball,
        "n_null": len(null),
        "avoid_rate": round(sum(1 for r in ball if not r["hit"]) / n_ball, 4) if n_ball else None,
        "hit_rate": round(sum(1 for r in ball if r["hit"]) / n_ball, 4) if n_ball else None,
        "fall_rate": round(sum(1 for r in records if r["fell"]) / len(records), 4) if records else None,
        "command_sum_mean": (round(sum(r["command_sum"] for r in records) / len(records), 3)
                             if records else None),
        "command_sum_mean_null": (round(sum(r["command_sum"] for r in null) / len(null), 3)
                                  if null else None),
    }


def main(argv=None) -> int:                 # noqa: C901
    import argparse

    import numpy as np

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="F-3 상위층 학습 (D128)")
    # `choices`를 쓰지 않는 이유 `[확실]`: ②③④⑥⑦는 `surrogate_<감지기>` 꼴로 오고
    # (D90·D164, 본문에 그 경로가 이미 있다) 감지기 목록은 대리 표가 정한다.
    # 모르는 이름은 아래 `SIGNALS` 검사에서 **무엇이 있는지 적어** 멈춘다.
    parser.add_argument("--signal", default="oracle",
                        help="oracle · constant_alarm · constant_silent 또는 "
                             "surrogate_<감지기> (예: surrogate_circuit_gf)")
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--steps_per_env", type=int, default=UPPER_STEPS_PER_ENV)
    parser.add_argument("--eval_episodes", type=int, default=4,
                        help="평가에서 환경마다 돌릴 에피소드 수")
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
                        help="2차: 에피소드 계획을 (시드, 환경, 에피소드)로 뽑고 L·발사 "
                             "창을 설정에서 받는다 (D263)")
    parser.add_argument("--mass_randomisation", default="on")
    parser.add_argument("--heading", default="off")
    parser.add_argument("--stage", default="stand")
    parser.add_argument("--init-std", dest="init_std", type=float, default=UPPER_INIT_STD,
                        help="초기 행동 노이즈 std (D138 확정값)")
    parser.add_argument("--entropy-coef", dest="entropy_coef", type=float,
                        default=UPPER_ENTROPY_COEF,
                        help="엔트로피 계수 (D139 확정값)")
    parser.add_argument("--action-mode", dest="action_mode", default="continuous",
                        choices=("continuous", "discrete3"),
                        help="상위층 행동 공간 (D144). discrete3 = 정지/좌 최대/우 최대")
    parser.add_argument("--imitate", dest="imitate", default="off",
                        choices=("on", "off"),
                        help="사람 규칙 모방으로 정책을 초기화한 뒤 RL (D153)")
    parser.add_argument("--imitate-collect", dest="imitate_collect", type=int, default=320)
    parser.add_argument("--imitate-fit", dest="imitate_fit", type=int, default=600)
    parser.add_argument("--shaping", dest="shaping", default="off",
                        choices=("on", "off"),
                        help="밀집 보상(potential-based shaping, D149)")
    parser.add_argument("--epsilon-side", dest="epsilon_side", type=float,
                        default=None,
                        help="좌/우 선택에만 섞는 ε 시작값 (D147, 기본은 f3_logic 값)")
    parser.add_argument("--action-hold", dest="action_hold", type=int, default=1,
                        help="선택한 행동을 몇 정책 스텝 유지할지 (1 = 매 스텝 새로)")
    parser.add_argument("--curve-every", dest="curve_every", type=int, default=20,
                        help="학습 곡선을 적는 간격 (iteration)")
    parser.add_argument("--reward-timing", dest="reward_timing", default="per_step",
                        choices=("terminal", "per_step"),
                        help="보상 지급 시점 (D140 기본값 per_step). 총액은 같다")
    parser.add_argument("--no-obs-normalization", dest="obs_normalization",
                        action="store_false",
                        help="관측 정규화를 끈다 (기본은 켬, D135)")
    parser.add_argument("--lead-aim", dest="lead_aim", default="on",
                        help="투수 선행 조준 on/off (D131, 기본 on)")
    parser.add_argument("--aim-noise", dest="aim_noise", type=float, default=None,
                        help="조준 노이즈 표준편차 (기본은 f3_logic의 D133 확정값)")
    parser.add_argument("--seconds", type=float, default=1000.0,
                        help="환경 쪽 에피소드 길이 (F-3 환경이 직접 관리하므로 크게 둔다)")
    parser.add_argument("--with_camera", action="store_true",
                        help="신호가 정답·상수이므로 기본은 렌더러 없이 돈다")
    parser.add_argument("--resume", default=None,
                        help="체크포인트에서 이어서 돌린다 (경로, 또는 auto = 그 실행 "
                             "폴더의 최신 체크포인트). 모방 초기화는 건너뛴다 (D154)")
    parser.add_argument("--resume-curve", dest="resume_curve", default=None,
                        help="이어 붙일 곡선이 있는 앞선 결과 JSON (기본값: --out 파일)")
    parser.add_argument("--clip-records", dest="clip_records",
                        default=str(PROJECT_ROOT / "reports" / "f3_clip_records.json"),
                        help="대리 신호(D164)의 재료 - `--signal surrogate_<감지기>`일 때 쓴다")
    parser.add_argument("--symmetry-weight", dest="symmetry_weight", type=float,
                        default=0.0,
                        help="좌우 대칭 손실의 가중치 (0 = 끔). D182: 연속식 평균 반대칭")
    parser.add_argument("--symmetry-form", dest="symmetry_form", default="mse",
                        help="mse = ‖μ(s) + μ(M(s))‖² (등록된 꼴, D182). KL 꼴은 "
                             "포화에서 기울기를 잃어 손실에서 뺐다 (D181) - "
                             "측정으로만 남아 곡선의 symmetry_discrete_kl에 적힌다")
    parser.add_argument("--mirror-imitation", dest="mirror_imitation", default="off",
                        help="모방 단계 자료를 거울로 2배 늘린다 (D168 (a2))")
    parser.add_argument("--validate-every", dest="validate_every", type=int, default=0,
                        help="N it마다 **검증 에피소드**로 평가하고 체크포인트를 "
                             "남긴다 (0 = 끔). D171의 체크포인트 선택 규칙")
    parser.add_argument("--validate-episodes", dest="validate_episodes", type=int,
                        default=2, help="검증 평가의 에피소드 창 수")
    parser.add_argument("--log-suffix", dest="log_suffix", default="",
                        help="실행 폴더 이름 뒤에 붙일 꼬리표 - 관문 실행과 "
                             "섞이면 `--resume auto`가 남의 체크포인트를 집는다")
    parser.add_argument("--out", default=None)
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    args.plain_floor = not args.textured_floor
    out = Path(args.out) if args.out else (PROJECT_ROOT / "reports" /
                                           f"f3_train_{args.signal}.json")

    from scripts import f1_logic as f1
    from scripts import f3_logic as f3
    from scripts import p1_logic as p1
    from scripts.f3_smoke import build
    from scripts.p1_env_check import POLICIES

    if str(args.symmetry_form) != "mse":
        raise SystemExit(
            f"등록된 대칭 손실 꼴은 mse(연속식)뿐이다: {args.symmetry_form!r} "
            "- 이산 KL 꼴은 포화에서 기울기를 잃어 손실에서 뺐다 (D181·D182). "
            "다시 쓰려면 새 결정이 필요하다")
    task, env_cfg, agent_cfg, setup = build(args, f1, f3, p1)
    started = time.monotonic()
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
        from rsl_rl.runners import OnPolicyRunner

        from scripts.f3_env import SIGNALS, DodgeVecEnv

        env = gym.make(task, cfg=env_cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        # 동결 하위 제어기 (D84)
        low_runner = create_rsl_rl_runner(wrapped, agent_cfg)
        # 기본 체크포인트는 **설정이 적은 D84 체크포인트**다. 과제 기본값
        # (`POLICIES[...]`)은 재학습 전 제어기이므로 F-3에서 쓰면 안 된다 (D84·D125).
        from src import manifest as mf

        f3_config = mf.load_config(PROJECT_ROOT / "configs" / "F3_connectome.yaml")
        configured = ((f3_config.get("extensions") or {}).get("control_detail") or {}
                      ).get("low_level_checkpoint")
        checkpoint = p1.resolve_checkpoint(
            args.checkpoint, configured or POLICIES[args.policy]["checkpoint"])
        low_runner.load(str(checkpoint))
        low_level = low_runner.get_inference_policy(device=wrapped.unwrapped.device)
        setup["checkpoint"] = str(checkpoint)
        # 설정에 적어 둔 하위 제어기 해시(D125)와 실제 파일이 같은지 확인한다
        setup["checkpoint_sha256"] = mf.sha256_file(Path(checkpoint))
        # 제어기를 지정했으면 **그 제어기의** 해시와 대조한다 (D263: 2차는 v5다)
        detail = (f3_config.get("extensions") or {}).get("control_detail") or {}
        if args.controller:
            expected = (detail.get("controller_hashes") or {}).get(args.controller) or ""
            if not expected:
                raise SystemExit(
                    f"설정에 {args.controller}의 controller_hashes가 없다 - "
                    "어느 제어기로 학습했는지 기록할 수 없다")
        else:
            expected = (f3_config.get("control") or {}).get("controller_hash") or ""
        setup["controller"] = args.controller or detail.get("low_level_controller")
        setup["controller_hash_expected"] = expected
        if expected and expected.split(":")[-1] != setup["checkpoint_sha256"]:
            raise SystemExit(
                f"controller_hash 불일치: 설정 {expected}, 파일 "
                f"{setup['checkpoint_sha256']} - 어느 제어기로 학습했는지 알 수 없다")

        # ②③④⑥⑦는 **대리 신호**로 학습한다 (D90·D164). `--signal surrogate_<감지기>`
        # 꼴이면 클립별 기록에서 표를 만들어 끼운다 - 회로를 매 스텝 돌리지 않는다.
        if str(args.signal).startswith("surrogate_"):
            from scripts import f3_surrogate as sur

            detector = str(args.signal)[len("surrogate_"):]
            table = sur.load_table(args.clip_records, detector)
            signal_fn = sur.surrogate_signal(table, seed=args.seed,
                                             fps=round(1.0 / f3.POLICY_DT_S, 1))
            setup["surrogate"] = {
                "detector": detector, "records": str(args.clip_records),
                "false_alarm_rate": table["false_alarm_rate"],
                "hazard": table["hazard"],
                "n_ball_clips": {k: len(v) for k, v in table["ball"].items()},
                "rule": "클립 묶음 표집 (D164)"}
            print(f"[대리] {detector}: 묶음 "
                  f"{setup['surrogate']['n_ball_clips']} · 헛경보 "
                  f"{table['false_alarm_rate']}", flush=True)
        elif str(args.signal) in SIGNALS:
            signal_fn = SIGNALS[str(args.signal)]
        else:
            raise SystemExit(
                f"모르는 신호: {args.signal} (있는 것: {sorted(SIGNALS)} 또는 "
                f"surrogate_<감지기>)")
        dodge = DodgeVecEnv(wrapped, low_level, signal_fn, seed=args.seed,
                            speed_m_s=args.speed or f3.TRAIN_SPEED_M_S,
                            distance_m=args.distance or f3.LAUNCH_DISTANCE_M,
                            aim_lateral=True, coupling=f3.MAIN_COUPLING,
                            lead_aim=str(args.lead_aim).lower() == "on",
                            aim_noise_m=args.aim_noise,
                            reward_timing=args.reward_timing,
                            action_mode=args.action_mode,
                            action_hold=args.action_hold,
                            epsilon_side=0.0,
                            shaping=str(args.shaping).lower() == "on",
                            controller=args.controller,
                            paired_episodes=bool(args.paired))

        # 상위층 PPO 설정 (학습과 폐루프 평가가 **같은 함수**를 쓴다 - 다르면
        # 체크포인트의 신경망이 안 맞는다)
        cfg, cfg_setup = upper_policy_cfg(args, agent_cfg)
        setup.update(cfg_setup)
        setup["reward_timing"] = str(args.reward_timing)
        setup["action_mode"] = str(args.action_mode)
        setup["shaping"] = str(args.shaping)
        setup["action_hold"] = int(args.action_hold)
        log_dir = (PROJECT_ROOT / "runs" /
                   f"f3_{args.signal}_seed{args.seed}{args.log_suffix}")
        log_dir.mkdir(parents=True, exist_ok=True)

        runner = OnPolicyRunner(dodge, cfg, str(log_dir), device=str(dodge.device))
        if float(args.symmetry_weight) > 0.0:
            # 상류 `Symmetry.compute_loss`가 **이미 연속식**이다 (D182):
            # mse(μ(M(s)), mirror_action(μ(s)).detach())이고 거울이 부호를 뒤집으므로
            # 평균 (μ(s) + μ(M(s)))²과 같다. 그래서 손실을 갈아 끼우지 않는다 -
            # 거울 함수만 주고 상류 코드를 그대로 쓴다.
            symmetry = getattr(runner.alg, "symmetry", None)
            if symmetry is None or not getattr(symmetry, "use_mirror_loss", False):
                raise SystemExit("대칭 손실을 켰는데 상류 확장이 붙지 않았다 "
                                 "(symmetry_cfg 확인)")
            print(f"[대칭] 연속식 ‖μ(s)+μ(M(s))‖² 가중치 {args.symmetry_weight} "
                  f"(데이터 증강 끔, D182)", flush=True)
        print(f"[train] {args.signal}: {args.iterations} it × {args.steps_per_env} 스텝 "
              f"× {dodge.num_envs} 환경 (에피소드 {dodge.max_episode_length} 스텝)",
              flush=True)
        train_started = time.monotonic()
        # ---- 재개 (D154): 체크포인트를 읽고 **남은 it만** 돌린다 ----
        resume = None
        if args.resume:
            wanted = (latest_checkpoint(log_dir) if str(args.resume).lower() == "auto"
                      else Path(args.resume))
            if wanted is None or not Path(wanted).is_file():
                raise SystemExit(f"재개할 체크포인트가 없다: {args.resume} (폴더 {log_dir})")
            runner.load(str(wanted))
            # 곡선 출처 순서: 지정한 파일 → 완성된 결과 JSON → **부분 곡선**
            curve_path = (Path(args.resume_curve) if args.resume_curve
                          else (out if Path(out).is_file() else partial_curve(out)))
            previous_curve = None
            if curve_path and Path(curve_path).is_file():
                previous_curve = (json.loads(Path(curve_path).read_text(encoding="utf-8"))
                                  .get("curve"))
            # 끝낸 it 수는 곡선 카운터가 권위다 (체크포인트 색인은 조각마다 1씩 뒤처진다)
            counted = resume_done_iterations(int(runner.current_learning_iteration),
                                             previous_curve)
            plan = resume_plan(int(args.iterations), counted["done"], previous_curve)
            resume = {"checkpoint": str(wanted), "done_iterations": plan["done"],
                      "done_from_curve": counted["from_curve"],
                      "done_from_checkpoint_index": counted["from_checkpoint_index"],
                      "remaining_iterations": plan["remaining"],
                      "curve_points_kept": plan["curve_points_kept"],
                      "curve_from": str(curve_path) if previous_curve else None,
                      "imitation_skipped": str(args.imitate).lower() == "on"}
            print(f"[재개] {wanted.name}: 끝낸 it {plan['done']} / 예산 {args.iterations}"
                  f" → 남은 it {plan['remaining']}"
                  f" | 이어 붙일 곡선 점 {plan['curve_points_kept']}개", flush=True)
        setup["resume"] = resume
        validation: list[dict] = []
        # ---- (A) 모방 초기화 (D153): 각 입력이 **자기 신호**로 규칙을 모방한다 ----
        # 재개할 때는 **건너뛴다** - 체크포인트가 이미 모방을 거친 정책이다
        imitation = None
        if str(args.imitate).lower() == "on" and resume is None:
            from scripts.f3_imitate import (collect_rule_data, discrete_agreement,
                                            fit_actor_to_targets)

            X, Y = collect_rule_data(dodge, torch, int(args.imitate_collect))
            if str(args.mirror_imitation).lower() == "on":
                # (a2) 지도학습이므로 거울 증강에 off-policy 문제가 없다 (D168)
                from scripts.f3_symmetry import mirror_augmentation

                X, Y = mirror_augmentation(obs=X, actions=Y)
                print(f"[모방] 거울 증강: 표본 {X.shape[0]}개", flush=True)
            losses = fit_actor_to_targets(runner.alg.actor, X, Y, torch,
                                          steps=int(args.imitate_fit),
                                          learning_rate=1e-3, log_every=200)
            agreement = discrete_agreement(runner.alg.actor, X, Y, torch, f3)
            before = evaluate(dodge, runner.get_inference_policy(
                device=str(dodge.device)), 1, torch=torch, f3=f3)
            before_metrics = aggregate(before)
            imitation = {"n_samples": int(X.shape[0]),
                         "share_moving_target": round(float((Y.abs() > 0).float().mean()), 4),
                         "fit_steps": int(args.imitate_fit),
                         "final_mse": round(losses[-1], 6),
                         "discrete_agreement": round(agreement, 4),
                         "avoid_rate_after_imitation": before_metrics["avoid_rate"],
                         "command_sum_after_imitation": before_metrics["command_sum_mean"],
                         # D154 조건 3: 모방 직후 행동 std를 **고치지 않고 기록한다**.
                         # 두 가지를 따로 적는다 (D157에서 둘이 섞여 있었다):
                         #   - 분포 std = 탐색 잡음 파라미터 (표집 없이 읽는다)
                         #   - 환경 간 평균 퍼짐 = 정책이 환경마다 다른 명령을 내는 폭
                         "action_std_after_imitation":
                             policy_action_std(runner.alg.actor),
                         "action_mean_spread_after_imitation":
                             action_mean_spread(runner.alg.actor, dodge, torch)}
            print(f"[모방 초기화] 일치율 {agreement:.4f} | MSE {losses[-1]:.5f} | "
                  f"회피 {before_metrics['avoid_rate']} | 이동량 "
                  f"{before_metrics['command_sum_mean']} | 분포 std "
                  f"{imitation['action_std_after_imitation']} | 환경 간 평균 퍼짐 "
                  f"{imitation['action_mean_spread_after_imitation']}", flush=True)
            # D180: **모방만 한 정책(it 0)**도 같은 검증으로 재고 선택 후보에 넣는다.
            # 그러면 "RL 미세조정의 기여 = 고른 정책 − 모방 정책"을 **같은 에피소드**에서
            # 쌍으로 비교할 수 있다. 검증 흐름은 따로 끼우므로 주 흐름을 건드리지 않는다.
            if int(args.validate_every) > 0:
                from scripts.f3_select import VALIDATION_SEED_OFFSET

                checkpoint_zero = log_dir / "valid_0.pt"
                runner.save(str(checkpoint_zero))
                with validation_stream(dodge, args.seed, VALIDATION_SEED_OFFSET):
                    zero_records = evaluate(
                        dodge, runner.get_inference_policy(device=str(dodge.device)),
                        int(args.validate_episodes), torch=torch, f3=f3)
                zero_row = validation_row(0, zero_records)
                zero_row["checkpoint"] = str(checkpoint_zero)
                zero_row["note"] = "모방만 한 정책 (RL 미세조정 전)"
                validation.append(zero_row)
                print(f"  [검증] it    0: 보상 {zero_row['reward']} | 방위 + "
                      f"{zero_row['ci_plus']} / − {zero_row['ci_minus']} | 균형 "
                      f"{zero_row['balanced']} | 후보 {zero_row['qualifies']}"
                      f"  (모방만)", flush=True)
            runner.alg.train_mode()
        setup["imitate"] = str(args.imitate)
        # 학습 곡선을 남기려고 조각으로 돌린다 (rsl_rl은 호출마다 이어서 학습한다).
        # 조각마다 보상·회피율·행동 std·"발사 뒤 시작 비율"을 적는다.
        eps_start = (f3.EPSILON_SIDE_START if args.epsilon_side is None
                     else float(args.epsilon_side))
        setup["epsilon_side_start"] = eps_start
        setup["epsilon_side_decay_fraction"] = f3.EPSILON_SIDE_DECAY_FRACTION
        if resume is None:
            curve, done_it, remaining = [], 0, int(args.iterations)
        else:
            # 재개: 앞선 곡선을 이어 붙이고 끝낸 it 다음부터 센다
            previous = (json.loads(Path(resume["curve_from"]).read_text(encoding="utf-8"))
                        .get("curve") if resume["curve_from"] else None)
            plan = resume_plan(int(args.iterations), resume["done_iterations"], previous)
            curve, done_it, remaining = plan["curve"], plan["done"], plan["remaining"]
        while remaining > 0:
            chunk = min(int(args.curve_every), remaining)
            # ε 갱신 (D147): 조각 시작 시점의 **절대** iteration으로 선형 감쇠
            dodge.epsilon_side = f3.epsilon_side(done_it, int(args.iterations),
                                                 start=eps_start)
            runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=False)
            remaining -= chunk
            done_it += chunk
            epsilon_used = float(dodge.epsilon_side)
            dodge.epsilon_side = 0.0            # 평가는 ε = 0
            buf = getattr(getattr(runner, "logger", None), "rewbuffer", None)
            train_reward = float(np.mean(buf)) if buf else None
            obs_now = dodge.get_observations()
            with torch.inference_mode():
                sampled = torch.cat([runner.alg.actor(obs_now, stochastic_output=True)
                                     .detach().cpu() for _ in range(4)], dim=0).numpy()
            curve_records = evaluate(dodge, runner.get_inference_policy(
                device=str(dodge.device)), 1, torch=torch, f3=f3)
            cm = aggregate(curve_records)
            cb = behaviour(curve_records)
            # 방위 부호별 회피율 (D151: 곡선에도 둘 다 적는다)
            cball = [r for r in curve_records if r["has_ball"]]
            cleft = [r for r in cball if r["bearing_deg"] > 0]
            cright = [r for r in cball if r["bearing_deg"] < 0]
            avoid_plus = (round(float(np.mean([not r["hit"] for r in cleft])), 4)
                          if cleft else None)
            avoid_minus = (round(float(np.mean([not r["hit"] for r in cright])), 4)
                           if cright else None)
            curve.append({
                "iteration": done_it, "epsilon_side": round(epsilon_used, 4),
                "train_reward_mean": round(train_reward, 4) if train_reward is not None else None,
                "eval_reward_mean": (round(float(np.mean([r["reward"] for r in curve_records])), 4)
                                     if curve_records else None),
                "avoid_rate": cm["avoid_rate"], "n_ball": cm["n_ball"],
                "avoid_rate_bearing_plus": avoid_plus,
                "avoid_rate_bearing_minus": avoid_minus,
                "command_sum_mean": cm["command_sum_mean"],
                "action_std": [round(float(v), 4) for v in sampled.std(axis=0)],
                # |μ|의 평균: 포화 여부를 본다 (D181). 표집하지 않는다.
                "action_mean_abs": action_mean_abs(runner.alg.actor, dodge, torch),
                # 대칭이 실제로 이뤄졌는지 (손실이 아니라 **측정**이다, D182)
                **symmetry_diagnostics(runner.alg.actor, dodge, torch),
                "fraction_started_after_launch": cb["fraction_started_after_launch"],
                "vy_sign_flips_mean": cb["vy_sign_flips_mean"],
            })
            # 끊겨도 **곡선 카운터**로 재개할 수 있게 조각마다 부분 곡선을 남긴다
            # (결과 JSON은 끝에만 쓰이고, 체크포인트 색인은 조각마다 1씩 뒤처진다)
            partial_curve(out).write_text(
                json.dumps({"stage": "f3_train_partial", "signal": args.signal,
                            "seed": args.seed, "iterations": int(args.iterations),
                            "curve": curve}, ensure_ascii=False) + "\n",
                encoding="utf-8")
            print(f"  [곡선] it {done_it:>4}: 학습 보상 {curve[-1]['train_reward_mean']} "
                  f"| 평가 회피 {cm['avoid_rate']} (방위 + {avoid_plus} / − {avoid_minus}) "
                  f"| 보상 {curve[-1]['eval_reward_mean']} "
                  f"| 이동량 {cm['command_sum_mean']} | std {curve[-1]['action_std']} "
                  f"| 발사 뒤 시작 {cb['fraction_started_after_launch']}", flush=True)
            # ---- 검증 평가 + 체크포인트 (D171, `--validate-every`) ----
            if (int(args.validate_every) > 0
                    and done_it % int(args.validate_every) == 0):
                from scripts.f3_select import VALIDATION_SEED_OFFSET

                with validation_stream(dodge, args.seed, VALIDATION_SEED_OFFSET):
                    valid_records = evaluate(
                        dodge, runner.get_inference_policy(device=str(dodge.device)),
                        int(args.validate_episodes), torch=torch, f3=f3)
                row = validation_row(done_it, valid_records)
                checkpoint_path = log_dir / f"valid_{done_it}.pt"
                runner.save(str(checkpoint_path))
                row["checkpoint"] = str(checkpoint_path)
                validation.append(row)
                print(f"  [검증] it {done_it:>4}: 보상 {row['reward']} | 방위 + "
                      f"{row['ci_plus']} / − {row['ci_minus']} | 균형 "
                      f"{row['balanced']} | 후보 {row['qualifies']}", flush=True)
                runner.alg.train_mode()
            runner.alg.train_mode()
        train_s = time.monotonic() - train_started

        # ---- 체크포인트 선택 (D171: 균형 통과 → 검증 보상 최대) ----
        selection = None
        if validation:
            from scripts.f3_select import pick

            selection = pick(validation, what="체크포인트")
            print(f"[선택] {selection['chosen']} ({selection['reason']})", flush=True)
            if selection.get("chosen") is not None:
                chosen = next(r for r in validation
                              if r["label"] == selection["chosen"])
                runner.load(chosen["checkpoint"])
                selection["loaded"] = chosen["checkpoint"]
        print(f"[train] 학습 {train_s / 60:.1f}분", flush=True)

        # ---- 평가: 같은 정책을 결정적으로 돌린다 ----
        policy = runner.get_inference_policy(device=str(dodge.device))
        records = evaluate(dodge, policy, int(args.eval_episodes), torch=torch, f3=f3)
        metrics = aggregate(records)
        _np = np

        metrics["reward_mean"] = (round(float(_np.mean([r["reward"] for r in records])), 4)
                                  if records else None)
        metrics["reward_mean_ball"] = (
            round(float(_np.mean([r["reward"] for r in records if r["has_ball"]])), 4)
            if any(r["has_ball"] for r in records) else None)
        metrics["reward_mean_null"] = (
            round(float(_np.mean([r["reward"] for r in records if not r["has_ball"]])), 4)
            if any(not r["has_ball"] for r in records) else None)
        metrics["behaviour"] = behaviour(records)
        # 방위 부호별 회피율 + 균형 판정 (D171 기준 2의 재료). 에피소드 기록은
        # results/로 복사할 때 떼어내므로 요약을 payload에 남긴다.
        from scripts.f3_bearing_sides import bearing_sides

        metrics["bearing_sides"] = bearing_sides(records)
        print(f"[eval] {args.signal}: " + ", ".join(f"{k} {v}" for k, v in metrics.items()),
              flush=True)

        # D180: 고른 iteration과 **RL 미세조정의 기여**(고른 정책 − 모방 정책)를
        # 같은 검증 에피소드에서 쌍으로 비교해 적는다. 0에 가까우면 그대로 적는다.
        rl_contribution = None
        if validation:
            zero = next((r for r in validation if r["label"] == "0"), None)
            chosen_label = (selection or {}).get("chosen")
            picked = next((r for r in validation if r["label"] == str(chosen_label)),
                          None)
            if zero is not None and picked is not None:
                def _delta(key):
                    a, b = picked.get(key), zero.get(key)
                    return (round(float(a) - float(b), 4)
                            if a is not None and b is not None else None)

                rl_contribution = {
                    "selected_iteration": chosen_label,
                    "validation_reward_imitation": zero.get("reward"),
                    "validation_reward_selected": picked.get("reward"),
                    "validation_reward_delta": _delta("reward"),
                    "validation_avoid_imitation": zero.get("avoid_rate"),
                    "validation_avoid_selected": picked.get("avoid_rate"),
                    "validation_avoid_delta": _delta("avoid_rate"),
                    "paired": "같은 검증 에피소드(고정 흐름)에서 재서 쌍으로 비교한다",
                    "note": "기여가 0에 가까우면 그대로 적는다 (D180)"}
                print(f"[RL 기여] 고른 it {chosen_label}: 검증 보상 "
                      f"{zero.get('reward')} → {picked.get('reward')} "
                      f"(차이 {rl_contribution['validation_reward_delta']})", flush=True)
        payload = {"stage": "f3_train", "curve": curve, "imitation": imitation,
                   "validation": validation, "checkpoint_selection": selection,
                   "selected_iteration": (selection or {}).get("chosen"),
                   "rl_contribution": rl_contribution,
                   "resume": resume,
                   "signal": args.signal, "seed": args.seed,
                   "iterations": args.iterations, "steps_per_env": args.steps_per_env,
                   "num_envs": dodge.num_envs,
                   "episode_steps": dodge.max_episode_length,
                   "speed_m_s": dodge.speed, "distance_m": dodge.distance,
                   "coupling": dodge.coupling, "aim_lateral": dodge.aim_lateral,
                   "train_minutes": round(train_s / 60.0, 2),
                   "eval": metrics, "episodes": records,
                   "upper_policy_hidden": UPPER_POLICY_HIDDEN,
                   "log_dir": str(log_dir), "setup": setup,
                   "runtime_s": time.monotonic() - started,
                   "note": "[확실] 하위 제어기 동결(D84), 상위층만 학습. 평가는 학습한 "
                           "정책을 결정적으로 돌린 결과다. test 분할과 무관하다"}
        out.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str) + "\n",
                       encoding="utf-8")
        print(f"[train] -> {out}")
        env.close()
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "yes")
    raise SystemExit(main())
