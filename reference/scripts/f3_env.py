"""F-3 환경: 상위 판단층을 학습시키는 벡터 환경 (설계 `docs/f3_design.md`).

하위 제어기(D84)는 **동결**이고, 상위층은 `(vx, vy, yaw)` 이동 명령만 낸다. 관측은
**감지기 신호(경보 + 방향) + 자기 상태**뿐이고 공의 상태는 주지 않는다(D60).

- 물리 스텝 0.00125 s, 접촉 판정 (D102). 피격은 **공을 거른 접촉**이고(D67) **첫 착지
  전까지만** 센다(D73).
- 공은 **로봇 머리 방향 기준**으로 배치한다(D103). 학습 방향은 시야 안 연속 분포다.
- 에피소드의 절반은 **공이 없다**(D99) - 헛경보에 대가를 붙이기 위한 것이다.

감지기 신호는 `signal_fn(env, step)` 콜백으로 주입한다. 정답·상수·대리·폐루프를 모두
같은 자리에 끼울 수 있다.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f3_logic as f3                     # noqa: E402


class DodgeVecEnv:
    """rsl_rl이 학습할 수 있는 벡터 환경 (`rsl_rl.env.VecEnv` 규약)."""

    def __init__(self, wrapped, low_level_policy, signal_fn: Callable, seed: int,
                 speed_m_s: float = f3.TRAIN_SPEED_M_S, eval_bearings=None,
                 distance_m: float = f3.LAUNCH_DISTANCE_M,
                 aim_lateral: bool = False, coupling: str = f3.MAIN_COUPLING,
                 lead_aim: bool = True, aim_noise_m: float | None = None,
                 reward_mode: str = "default", reward_timing: str = "per_step",
                 action_mode: str = "continuous", action_hold: int = 1,
                 epsilon_side: float = 0.0, shaping: bool = False,
                 terminate_on_outcome: bool = True,
                 controller: str | None = None,
                 dodge_command_m_s: float | None = None,
                 paired_episodes: bool = False,
                 settle_s: float | None = None,
                 window_s: float | None = None,
                 fixed_aim_m: float | None = None,
                 oracle_lead_s: float | None = None,
                 clear_target_m: float | None = None,
                 post_reset_hook: Callable | None = None):
        import numpy as np
        import torch

        from scripts import f1_logic as f1

        self._torch = torch
        self.f1 = f1
        self.wrapped = wrapped
        self.u = wrapped.unwrapped
        self.low_level = low_level_policy
        self.signal_fn = signal_fn
        self.speed = float(speed_m_s)
        self.distance = float(distance_m)
        self.flight = f3.flight_time(self.speed, self.distance)
        self.aim_lateral = bool(aim_lateral)
        # 실험 A (D272): 조준을 **칸마다 고정**하고(필요 변위를 정하는 양이다),
        # 오라클 경보를 **충돌 전 L초**에 주고, 경보 → 필요 변위 비움을 잰다.
        self.fixed_aim_m = (None if fixed_aim_m is None else float(fixed_aim_m))
        self.oracle_lead_s = (None if oracle_lead_s is None else float(oracle_lead_s))
        self.clear_target_m = (None if clear_target_m is None else float(clear_target_m))
        self.coupling = str(coupling)       # D110: 방위와 맞을 쪽의 관계
        #: D439 V2: 전체 리셋 **직후 · 첫 스텝 전**에 부를 함수 (R0clip pose1 쓰기). 기본 None이면
        #: 기존 경로 그대로다 - D403 실험은 이것을 주지 않는다 `[확실]`
        self.post_reset_hook = post_reset_hook
        self.post_reset_records: list = []
        #: D142의 조기 종료. 기록용 캡처에서만 끈다 (학습·평가는 늘 켠다)
        self.terminate_on_outcome = bool(terminate_on_outcome)
        self.eval_bearings = eval_bearings          # None이면 연속 분포(학습)

        self.num_envs = int(self.u.num_envs)
        # 행동 공간 (D144): continuous는 (vx, vy, yaw) 3차원, discrete3은 스칼라 하나
        self.action_mode = str(action_mode)
        self.num_actions = f3.action_dim_for(self.action_mode)
        # 행동 유지 스텝 (D144 제안): 1이면 매 스텝 새로 고른다
        self.action_hold = max(1, int(action_hold))
        self.num_obs = f3.OBS_DIM
        self.device = self.u.device
        # 회피 명령은 **설정에서** 온다 (제어기별). 미확정 제어기는 여기서 막힌다.
        self.controller = str(controller or f3.configured_controller())
        self.dodge_command = (float(dodge_command_m_s) if dodge_command_m_s is not None
                              else f3.dodge_command_m_s(self.controller))
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        # D263: 2차는 L과 발사 창을 **설정에서** 받고, 에피소드 계획을 (시드, 환경,
        # 에피소드)로 뽑는다 - 같은 공이 모든 감지기·두 제어기에서 같은 t를 받는다.
        self.paired_episodes = bool(paired_episodes)
        if settle_s is not None and window_s is not None:
            timing = {"settle_s": float(settle_s), "launch_window_s": float(window_s),
                      "source": "인자"}
        elif self.paired_episodes:
            # 2차(짝 모드)에서만 설정을 읽는다 - 1차 재현은 모듈 상수 그대로다 (D263 충3)
            timing = f3.episode_timing()
        else:
            timing = {"settle_s": f3.SETTLE_S, "launch_window_s": f3.LAUNCH_WINDOW_S,
                      "source": "1차 상수"}
        self.settle_s = float(timing["settle_s"])
        self.window_s = float(timing["launch_window_s"])
        self.timing_source = timing["source"]
        self.cfg = f3.settings_dump()
        self.cfg["low_level_controller"] = self.controller
        self.cfg["dodge_command_applied_m_s"] = self.dodge_command
        self.cfg["settle_s"] = self.settle_s
        self.cfg["launch_window_s"] = self.window_s
        self.cfg["timing_source"] = self.timing_source
        self.cfg["paired_episodes"] = self.paired_episodes
        self.hold = f1.physics_steps_per_decision(f3.POLICY_DT_S, float(self.u.sim.cfg.dt))
        self.max_episode_length = f3.episode_steps(self.speed, self.distance,
                                                   self.settle_s, self.window_s)
        self.flight_steps = f3.flight_steps(self.speed, self.distance)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long,
                                              device=self.device)

        self.robot = self.u.scene["robot"]
        self.ball = self.u.scene["ball"]
        self.contact = self.u.scene["contact_forces"]
        self.ball_contact = self.u.scene["ball_contact"]
        names = list(self.ball_contact.body_names)
        self.hit_ids = f1.hit_body_ids(names, f1.HIT_BODIES_WHOLE_BODY)
        self.command = self.u.command_manager.get_term("base_velocity")

        # 투수 선행 조준 (D131): 최근 LEAD_WINDOW_S 동안의 루트 수평 속도를 들고 있다가
        # 발사 순간 그 **평균** × 비행 시간만큼 앞을 조준한다. 순간 속도를 쓰면 D69의
        # 실패(진동이 예측에 잡음을 더한다)를 되풀이한다.
        self.lead_aim = bool(lead_aim)
        self.aim_noise_m = (float(f3.AIM_NOISE_SIGMA_M) if aim_noise_m is None
                            else float(aim_noise_m))
        self.lead_steps = f3.lead_window_steps()
        # 감지기 신호 이력 (D135): 마지막 칸이 현재 묶음이다. 모든 입력에 똑같이 준다.
        self.signal_steps = f3.signal_history_steps()
        self.signal_history = torch.zeros((self.signal_steps, self.num_envs,
                                           f3.SIGNAL_DIM), device=self.device)
        self.vel_history = torch.zeros((self.lead_steps, self.num_envs, 2),
                                       device=self.device)
        # 환경마다 리셋 시점이 다르므로(D142) 유효 개수도 환경별로 센다
        self.history_filled = torch.zeros(self.num_envs, dtype=torch.long,
                                          device=self.device)
        self.cfg["lead_aim"] = self.lead_aim
        self.cfg["aim_noise_sigma_m"] = self.aim_noise_m
        self.cfg["signal_history_steps"] = self.signal_steps
        # 보상 배선 점검 모드 (D137 S1). 기본은 설계 보상이다.
        self.reward_mode = str(reward_mode)
        self.cfg["reward_mode"] = self.reward_mode
        # 보상 지급 시점 (D140). 총액은 같고 **언제 주는지만** 다르다.
        if str(reward_timing) not in f3.REWARD_TIMINGS:
            raise KeyError(f"모르는 보상 지급 시점: {reward_timing!r}")
        self.reward_timing = str(reward_timing)
        self.cfg["reward_timing"] = self.reward_timing
        self.cfg["action_mode"] = self.action_mode
        self.cfg["action_hold"] = self.action_hold
        self.cfg["action_dim"] = self.num_actions
        # 좌/우 선택에만 섞는 ε (D147). 학습 중 조각마다 바깥에서 갱신한다.
        self.epsilon_side = float(epsilon_side)
        self.cfg["epsilon_side_start"] = self.epsilon_side
        # 밀집 보상 (D149): potential-based shaping. 공 조준점은 **보상 계산에만** 쓰고
        # 관측에는 넣지 않는다 (CLAUDE.md 규칙 3).
        self.shaping = bool(shaping)
        self.cfg["shaping"] = self.shaping
        self.cfg["potential_scale"] = f3.POTENTIAL_SCALE
        self.cfg["potential_cap_m"] = f3.POTENTIAL_CAP_M
        self.cfg["shaping_gamma"] = f3.SHAPING_GAMMA

        self._low_obs = None
        self._low_action = None
        # 관측에는 **실행된 명령**(3칸)을 넣는다 - 행동 공간이 바뀌어도 관측 차원이
        # 유지되고 입력끼리 비교가 깨지지 않는다 (D144)
        self.last_action = torch.zeros((self.num_envs, 3), device=self.device)
        self._held_command = torch.zeros((self.num_envs, 3), device=self.device)
        self._hold_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._reset_episode(all_envs=True)

    # ------------------------------------------------------------------ #
    # 에피소드 관리
    # ------------------------------------------------------------------ #
    def _reset_episode(self, all_envs: bool = False, env_ids=None):
        torch = self._torch
        if all_envs:
            self.wrapped.reset()
            if self.post_reset_hook is not None:
                self.post_reset_records.append(self.post_reset_hook())
            self._low_obs = self.wrapped.get_observations()
            env_ids = list(range(self.num_envs))
        if self.paired_episodes:
            # 환경마다 **에피소드 번호**로 계획을 뽑는다 (호출 순서와 무관, D263 충4)
            if not hasattr(self, "episode_index"):
                self.episode_index = [0] * self.num_envs
            if not hasattr(self, "current_plan"):
                #: D314: 환경마다 **지금 에피소드의** 짝 계획 번호 (기록에 싣는다)
                self.current_plan = [-1] * self.num_envs
            per_env, env_rngs = [], {}
            for env_index in env_ids:
                number = self.episode_index[env_index]
                env_rngs[env_index] = f3.episode_rng(self.seed, env_index, number)
                per_env.append(f3.episode_plan_for(
                    self.seed, env_index, number, rng=env_rngs[env_index],
                    speed_m_s=self.speed, distance_m=self.distance,
                    settle_s=self.settle_s, window_s=self.window_s))
                self.current_plan[env_index] = number
                self.episode_index[env_index] = number + 1
            plan = {"has_ball": [row["has_ball"] for row in per_env],
                    "launch_step": [row["launch_step"] for row in per_env],
                    "bearing_deg": [row["bearing_deg"] for row in per_env],
                    "episode_steps": per_env[0]["episode_steps"] if per_env else 0}
        else:
            env_rngs = None
            plan = f3.episode_plan(self.rng, len(env_ids), speed_m_s=self.speed,
                                   distance_m=self.distance,
                                   settle_s=self.settle_s, window_s=self.window_s)
        if not hasattr(self, "has_ball"):
            zeros = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.has_ball = zeros.clone()
            self.launch_step = torch.full((self.num_envs,), -1, dtype=torch.long,
                                          device=self.device)
            self.bearing = torch.zeros(self.num_envs, device=self.device)
            self.hit = zeros.clone()
            self.fell = zeros.clone()
            self.grounded = zeros.clone()
            self.launched = zeros.clone()
            self.command_sum = torch.zeros(self.num_envs, device=self.device)
            self.aim_dy = torch.zeros(self.num_envs, device=self.device)
            # 실험 A 추적 (D272): 경보 걸음 · 그때의 횡 위치 · 비운 걸음
            self.alarm_step = torch.full((self.num_envs,), -1, dtype=torch.long,
                                         device=self.device)
            # D305: 경보 순간의 루트 위치와 **몸통 y축**을 들고 있는다
            self.alarm_pos = torch.zeros((self.num_envs, 2), device=self.device)
            self.alarm_axis = torch.zeros((self.num_envs, 2), device=self.device)
            self.alarm_axis[:, 1] = 1.0
            self.clear_step = torch.full((self.num_envs,), -1, dtype=torch.long,
                                         device=self.device)
            # D301: 움직인 쪽(횡 변위의 부호) · 마지막 변위 · 처음 맞은 몸 번호
            self.moved_dy = torch.zeros(self.num_envs, device=self.device)
            # D302 ②: 쓸기와의 0.27 s 차이를 가른다 - 경보 → 첫 명령 → 첫 2 cm
            self.first_cmd_step = torch.full((self.num_envs,), -1, dtype=torch.long,
                                            device=self.device)
            self.move2cm_step = torch.full((self.num_envs,), -1, dtype=torch.long,
                                           device=self.device)
            self.hit_body = torch.full((self.num_envs,), -1, dtype=torch.long,
                                       device=self.device)
            # 발사 때 실제로 쓴 선행·노이즈 (보고용)
            self.aim_lead_x = torch.zeros(self.num_envs, device=self.device)
            self.aim_lead_y = torch.zeros(self.num_envs, device=self.device)
            self.aim_noise_dy = torch.zeros(self.num_envs, device=self.device)
            # 조준점(세계 좌표)과 직전 Φ - shaping에만 쓴다 (D149)
            self.aim_x = torch.zeros(self.num_envs, device=self.device)
            self.aim_y = torch.zeros(self.num_envs, device=self.device)
            self.phi = torch.zeros(self.num_envs, device=self.device)
        idx = torch.tensor(env_ids, dtype=torch.long, device=self.device)
        self.has_ball[idx] = torch.tensor(plan["has_ball"], device=self.device)
        self.launch_step[idx] = torch.tensor(plan["launch_step"], dtype=torch.long,
                                             device=self.device)
        if self.eval_bearings is None:
            self.bearing[idx] = torch.tensor(plan["bearing_deg"], device=self.device,
                                             dtype=torch.float32)
        else:
            picks = ([env_rngs[e].choice(self.eval_bearings) for e in env_ids]
                     if env_rngs is not None
                     else self.rng.choice(self.eval_bearings, size=len(env_ids)))
            self.bearing[idx] = torch.tensor(picks, device=self.device, dtype=torch.float32)
        for buf in (self.hit, self.fell, self.grounded, self.launched):
            buf[idx] = False
        self.command_sum[idx] = 0.0
        if self.aim_lateral:
            if self.fixed_aim_m is not None:
                # 실험 A: 크기는 고정, 쪽은 아래 `couple_offset_to_bearing`이 정한다
                drawn = [self.fixed_aim_m for _ in env_ids]
            else:
                drawn = ([f3.sample_aim_lateral(env_rngs[e]) for e in env_ids]
                         if env_rngs is not None
                         else [f3.sample_aim_lateral(self.rng) for _ in env_ids])
            # D110: 일치 모드에서는 맞을 쪽을 방위와 같게 둔다
            bearings = [float(self.bearing[e]) for e in env_ids]
            self.aim_dy[idx] = torch.tensor(
                [f3.couple_offset_to_bearing(d, b, self.coupling)
                 for d, b in zip(drawn, bearings)],
                device=self.device, dtype=torch.float32)
        self.episode_length_buf[idx] = 0
        if hasattr(self, "alarm_step"):
            self.alarm_step[idx] = -1
            self.clear_step[idx] = -1
            self.alarm_pos[idx] = 0.0
            self.alarm_axis[idx] = 0.0
            self.alarm_axis[idx, 1] = 1.0
            self.moved_dy[idx] = 0.0
            self.hit_body[idx] = -1
            self.first_cmd_step[idx] = -1
            self.move2cm_step[idx] = -1
        self.last_action[idx] = 0.0
        if hasattr(self, "_hold_left"):
            self._hold_left[idx] = 0
            self._held_command[idx] = 0.0
        for buf in (self.aim_lead_x, self.aim_lead_y, self.aim_noise_dy,
                    self.aim_x, self.aim_y, self.phi):
            buf[idx] = 0.0
        # 속도·신호 이력도 비운다 (에피소드가 모두 같은 위상으로 돌아 한 번에 리셋된다)
        self.vel_history[:, idx, :] = 0.0
        if hasattr(self, "signal_history"):
            self.signal_history[:, idx, :] = 0.0
        self.history_filled[idx] = 0
        self._park_ball(idx)

    def _park_ball(self, idx):
        """공을 멀리 치워 둔다 (발사 전·공 없는 에피소드)."""
        from scripts.f1_dodge import PARK_M

        state = self.ball.data.default_root_state.clone()
        state[:, 0] = PARK_M
        state[:, 1] = PARK_M
        state[:, 2] = 1.0
        state[:, 7:13] = 0.0
        self.ball.write_root_state_to_sim(state[idx], env_ids=idx)

    def _launch(self, idx):
        """해당 환경들의 공을 **머리 방향 기준**으로 배치해 발사한다 (D103)."""
        torch = self._torch
        f1 = self.f1
        from scripts.f1_dodge import _as_torch

        head = list(self.robot.body_names).index("head_link")
        quats = _as_torch(self.robot.data.body_quat_w)[:, head].tolist()
        root = _as_torch(self.robot.data.root_pos_w)
        flight = self.flight
        # 이 발사에 쓸 선행과 노이즈를 먼저 정해 기록한다 (보고에 그대로 나간다)
        for e in idx.tolist():
            filled = int(self.history_filled[e])
            if self.lead_aim and filled:
                window = self.vel_history[-filled:, e, :]
                mean_vx = float(window[:, 0].mean())
                mean_vy = float(window[:, 1].mean())
            else:
                mean_vx = mean_vy = 0.0
            lead_x, lead_y = f3.lead_aim_offset(mean_vx, mean_vy, flight)
            self.aim_lead_x[e] = lead_x
            self.aim_lead_y[e] = lead_y
            self.aim_noise_dy[e] = f3.aim_noise(self.rng, self.aim_noise_m)
        state = self.ball.data.default_root_state.clone()
        for e in idx.tolist():
            yaw = f1.yaw_from_quat(quats[e])
            bearing = float(self.bearing[e])
            lx, ly = f1.launch_offset_world(bearing, yaw, self.distance)
            vx, vy = f1.launch_velocity_world(bearing, self.speed, yaw)
            aim_z = float(root[e, 2]) + f1.HIT_COLLIDERS[0]["centre_z"]
            # 조준점 좌우 오프셋: 머리 방향 기준 좌우(+y)로 밀어 둔다 (지시 3).
            # 투수 정확도(D131): 좌우 오차를 같은 축에 더한다.
            dy = float(self.aim_dy[e]) + float(self.aim_noise_dy[e])
            ax = float(root[e, 0]) - dy * math.sin(yaw)
            ay = float(root[e, 1]) + dy * math.cos(yaw)
            # 선행 조준(D131): 비행 시간 뒤 있을 곳을 겨눈다 (최근 0.3 s 평균 속도)
            ax += float(self.aim_lead_x[e])
            ay += float(self.aim_lead_y[e])
            # 조준점을 보상 계산용으로 기록한다 (관측에는 넣지 않는다, D149)
            self.aim_x[e] = ax
            self.aim_y[e] = ay
            state[e, 0] = ax + lx
            state[e, 1] = ay + ly
            state[e, 2] = aim_z
            state[e, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
            state[e, 7] = vx
            state[e, 8] = vy
            state[e, 9] = 0.5 * 9.81 * flight
            state[e, 10:13] = 0.0
        self.ball.write_root_state_to_sim(state[idx], env_ids=idx)
        self.launched[idx] = True
        self.grounded[idx] = False          # 발사 순간 피격 창을 연다 (D73)

    # ------------------------------------------------------------------ #
    # 관측
    # ------------------------------------------------------------------ #
    def _push_signal(self):
        """지금 신호를 이력 버퍼에 넣는다 (마지막 칸 = 현재). 스텝마다 한 번만 부른다."""
        torch = self._torch
        alarm, direction = self.signal_fn(self, int(self.episode_length_buf[0]))
        if self.clear_target_m is not None:
            self._track_clearing(alarm)
        vec = torch.cat([alarm.unsqueeze(-1), direction], dim=-1)
        self.signal_history = torch.roll(self.signal_history, shifts=-1, dims=0)
        self.signal_history[-1] = vec
        return vec

    def _track_clearing(self, alarm):
        """실험 A (D272): 경보 걸음과 **필요 변위를 비운 걸음**을 환경마다 적는다.

        횡 변위는 **몸통 y축 성분**이다: 경보 순간의 요(yaw)로 축
        `[-sin(yaw), cos(yaw)]`을 잡고 그 뒤 루트 이동을 그 축에 투영한다 - D236 ③과
        `f1_controller_eval`의 쓸기 측정과 **같은 정의**다(세계 y를 쓰면 요가 돌아간
        만큼 틀린다, D305). 못 비운 공은 `clear_step = -1`로 남는다 (규칙 5).
        """
        torch = self._torch

        from scripts.f1_dodge import _as_torch

        pos = _as_torch(self.robot.data.root_pos_w)[:, :2]
        fresh = (alarm > 0.5) & (self.alarm_step < 0)
        if bool(fresh.any()):
            # **순서는 (x, y, z, w)**다 (이 Isaac Lab 판의 `root_quat_w`,
            # `f1_logic.rotate`의 주석 참고). (w, x, y, z)로 읽으면 축이 틀려
            # 쪽 정보가 사라진다 - 2026-11-03에 그 결함을 잡았다 (D306).
            quats = _as_torch(self.robot.data.root_quat_w)
            qx, qy, qz, qw = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
            # 전방축(+X)을 돌린 수평 성분의 방위 = `f1.yaw_from_quat`과 같은 식
            fwd_x = 1.0 - 2.0 * (qy * qy + qz * qz)
            fwd_y = 2.0 * (qx * qy + qz * qw)
            yaw = torch.atan2(fwd_y, fwd_x)
            self.alarm_step[fresh] = self.episode_length_buf[fresh]
            self.alarm_pos[fresh] = pos[fresh]
            self.alarm_axis[fresh] = torch.stack(
                [-torch.sin(yaw), torch.cos(yaw)], dim=-1)[fresh]
        # 경보 순간 대비 **몸통 y축** 변위 (경보 전 환경은 축이 0이라 0이 나온다)
        lateral = ((pos - self.alarm_pos) * self.alarm_axis).sum(dim=-1)
        seen = self.alarm_step >= 0
        if bool(seen.any()):
            # 마지막 변위(부호 포함)를 늘 갱신한다 - 못 비운 공이 **얼마나** 못
            # 미쳤는지, 어느 쪽으로 움직였는지 적기 위한 것이다 (D300·D301)
            delta = lateral
            bigger = seen & (delta.abs() > self.moved_dy.abs())
            if bool(bigger.any()):
                self.moved_dy[bigger] = delta[bigger]
        if bool(seen.any()):
            # 첫 2 cm (명령 → 몸이 실제로 움직이기까지) - 쓸기와 같은 문턱이다
            small = seen & (self.move2cm_step < 0) & (lateral.abs() >= 0.02)
            if bool(small.any()):
                self.move2cm_step[small] = self.episode_length_buf[small]
        watching = seen & (self.clear_step < 0)
        if bool(watching.any()):
            moved = lateral.abs() >= float(self.clear_target_m)
            done = watching & moved
            if bool(done.any()):
                self.clear_step[done] = self.episode_length_buf[done]

    def _observation(self):
        torch = self._torch
        from tensordict import TensorDict

        from scripts.f1_dodge import _as_torch

        current = self.signal_history[-1]
        # 과거 묶음을 **오래된 것부터** 늘어놓는다 (D135: f3_logic.observation과 같은 순서)
        past = self.signal_history[:-1].permute(1, 0, 2).reshape(self.num_envs, -1)
        lin = _as_torch(self.robot.data.root_lin_vel_b)
        ang = _as_torch(self.robot.data.root_ang_vel_b)
        grav = _as_torch(self.robot.data.projected_gravity_b)
        obs = torch.cat([current, lin, ang, grav, self.last_action, past], dim=-1)
        return TensorDict({"policy": obs}, batch_size=[self.num_envs])

    def get_observations(self):
        return self._observation()

    def reset(self):
        self._reset_episode(all_envs=True)
        self._push_signal()
        return self._observation(), {}

    # ------------------------------------------------------------------ #
    # 한 스텝 = 정책 한 번 = hold 물리 스텝
    # ------------------------------------------------------------------ #
    def step(self, actions):
        torch = self._torch
        f1 = self.f1
        from scripts.f1_dodge import _as_torch, ball_force_norms

        if self.action_mode == "discrete3":
            # 스칼라 → {정지, 좌 최대, 우 최대} (D144). 움직이면 **최대로** 움직인다.
            raw = actions[:, 0]
            vy = torch.zeros_like(raw)
            vy[raw > f3.DISCRETE3_THRESHOLD] = self.dodge_command
            vy[raw < -f3.DISCRETE3_THRESHOLD] = -self.dodge_command
            if self.epsilon_side > 0.0:
                # 움직이기로 한 환경만 확률 ε로 **반대쪽**으로 뒤집는다. 정지 선택은
                # 그대로 둔다 (D147). 평가에서는 epsilon_side = 0이다.
                moving = vy != 0.0
                flip = (torch.rand(self.num_envs, device=self.device)
                        < self.epsilon_side) & moving
                vy = torch.where(flip, -vy, vy)
            scaled = torch.stack([torch.zeros_like(vy), vy, torch.zeros_like(vy)], dim=-1)
        else:
            scaled = torch.stack([
                actions[:, 0].clamp(*f3.VX_RANGE),
                actions[:, 1].clamp(*f3.vy_range_for(self.dodge_command)),
                actions[:, 2].clamp(*f3.YAW_RANGE)], dim=-1)
        if self.action_hold > 1:
            # 유지 중인 환경은 새 선택을 무시한다 (시간적으로 상관된 탐색)
            keep = (self._hold_left > 0).unsqueeze(-1)
            scaled = torch.where(keep, self._held_command, scaled)
            self._hold_left = torch.clamp(self._hold_left - 1, min=0)
            fresh = (self._hold_left == 0)
            self._held_command = scaled.clone()
            self._hold_left[fresh] = self.action_hold - 1
        if self.clear_target_m is not None:
            # D302 ②: **경보 뒤 첫 명령**이 언제 나갔나 (경보 → 명령 지연)
            fresh_cmd = ((self.first_cmd_step < 0) & (self.alarm_step >= 0)
                         & (scaled[:, 1].abs() > 1e-6))
            if bool(fresh_cmd.any()):
                self.first_cmd_step[fresh_cmd] = self.episode_length_buf[fresh_cmd]
        self.last_action = scaled.detach().clone()
        self.command_sum += scaled.abs().sum(dim=-1)

        # 속도 이력 적재 (D131): 세계 좌표 수평 속도를 **이동 버퍼**에 넣는다.
        # 환경마다 에피소드 시각이 다르므로(D142) 링 색인 대신 한 칸씩 밀어 넣는다 -
        # 그러면 뒤쪽이 항상 최신이고 환경별 리셋으로 순서가 어긋나지 않는다.
        from scripts.f1_dodge import _as_torch as _as_t

        self.vel_history = torch.roll(self.vel_history, shifts=-1, dims=0)
        self.vel_history[-1] = _as_t(self.robot.data.root_lin_vel_w)[:, :2]
        self.history_filled = torch.clamp(self.history_filled + 1, max=self.lead_steps)

        # 발사 판정도 **환경별 시각**으로 한다 (예전에는 환경 0의 시각을 모두에 썼다)
        due = ((self.launch_step == self.episode_length_buf) & self.has_ball
               & ~self.launched)
        if bool(due.any()):
            self._launch(due.nonzero(as_tuple=False).flatten())

        with torch.inference_mode():
            self._low_action = self.low_level(self._low_obs)
        for _ in range(self.hold):
            self.command.vel_command_b[:, 0] = scaled[:, 0]
            self.command.vel_command_b[:, 1] = scaled[:, 1]
            self.command.vel_command_b[:, 2] = scaled[:, 2]
            with torch.inference_mode():
                self._low_obs, _, _, _ = self.wrapped.step(self._low_action)
            # 피격: 공을 거른 접촉, **첫 착지 전까지만** (D67·D73)
            ball_z = _as_torch(self.ball.data.root_pos_w)[:, 2]
            # 치워 둔 공도 바닥으로 떨어지므로 **발사한 환경에서만** 착지를 센다.
            self.grounded |= (ball_z <= (f1.BALL_RADIUS_M + f1.GROUND_MARGIN_M)) & self.launched
            forces = ball_force_norms(self.ball_contact, torch)
            touched = (forces[:, self.hit_ids] > f1.FALL_FORCE_N).any(dim=1)
            fresh_hit = touched & ~self.grounded & self.launched & ~self.hit
            if self.clear_target_m is not None and bool(fresh_hit.any()):
                # D301: **어디에** 맞았나 - 처음 맞은 순간의 가장 센 몸 번호를 적는다
                strongest = forces[:, self.hit_ids].argmax(dim=1)
                self.hit_body[fresh_hit] = strongest[fresh_hit].to(self.hit_body.dtype)
            self.hit |= touched & ~self.grounded & self.launched
            # 넘어짐: 기울기 45° (D78, 접촉 센서를 쓰지 않는다)
            tilt = torch.rad2deg(torch.arccos(
                (-_as_torch(self.robot.data.projected_gravity_b)[:, 2]).clamp(-1.0, 1.0)))
            self.fell |= tilt > f1.FALL_TILT_DEG

        self.episode_length_buf += 1
        # D142: 피격 여부가 정해지는 순간(맞음 또는 공 착지/통과) 끝낸다. 공 없는
        # 에피소드는 같은 명목 시각에 끊어 길이 분포를 맞춘다.
        if self.terminate_on_outcome:
            done = f3.episode_done(
                launched=self.launched, hit=self.hit, grounded=self.grounded,
                has_ball=self.has_ball, step=self.episode_length_buf,
                launch_step=self.launch_step, flight_steps=self.flight_steps,
                max_steps=self.max_episode_length)
        else:
            # **기록용**(f3_capture): 조기 종료를 끄면 창이 에피소드를 벗어나지 않는다.
            # 학습·평가는 늘 True로 둔다 (D142) - 이 분기는 녹화·캡처 전용이다.
            done = self.episode_length_buf >= int(self.max_episode_length)
        rewards = torch.zeros(self.num_envs, device=self.device)
        if self.reward_timing == "per_step":
            # 스텝마다 생기는 비용은 그 스텝에 지급한다 (총액은 terminal과 같다)
            rewards -= f3.MOVE_PENALTY * scaled.abs().sum(dim=-1)
        if self.shaping:
            # Φ = 배율 × min(몸통 ↔ 조준점 수평 거리, 상한), 비행 중에만 (D149)
            root_xy = _as_torch(self.robot.data.root_pos_w)[:, :2]
            dist = torch.sqrt((root_xy[:, 0] - self.aim_x) ** 2
                              + (root_xy[:, 1] - self.aim_y) ** 2)
            active = self.launched & self.has_ball & ~self.grounded
            phi_next = torch.where(
                active, f3.POTENTIAL_SCALE * dist.clamp(max=f3.POTENTIAL_CAP_M),
                torch.zeros_like(dist))
            rewards += f3.SHAPING_GAMMA * phi_next - self.phi
            self.phi = phi_next
        extras: dict = {"log": {}}
        if bool(done.any()):
            idx = done.nonzero(as_tuple=False).flatten()
            if self.reward_timing == "per_step":
                # 이동 비용은 이미 스텝마다 줬으므로 결과 항만 더한다
                rewards[idx] += torch.tensor(
                    [f3.outcome_reward(bool(self.has_ball[e]), bool(self.hit[e]),
                                       bool(self.fell[e]), mode=self.reward_mode)
                     for e in idx.tolist()], device=self.device)
            else:
                rewards[idx] = torch.tensor(
                    [f3.reward(bool(self.has_ball[e]), bool(self.hit[e]), bool(self.fell[e]),
                               float(self.command_sum[e]), mode=self.reward_mode)
                     for e in idx.tolist()],
                    device=self.device)
            with_ball = self.has_ball[idx]
            extras["log"] = {
                "episode/avoid_rate": (float((~self.hit[idx] & with_ball).sum())
                                       / max(1, int(with_ball.sum()))),
                "episode/hit_rate": (float((self.hit[idx] & with_ball).sum())
                                     / max(1, int(with_ball.sum()))),
                "episode/fall_rate": float(self.fell[idx].float().mean()),
                "episode/null_share": float((~with_ball).float().mean()),
                "episode/command_sum": float(self.command_sum[idx].mean()),
            }
            # **리셋 전에** 결과를 내보낸다 - 리셋이 버퍼를 지우므로 호출 뒤에는 읽을 수 없다.
            # 키 이름이 `episode`가 아니라 `episode_records`인 이유 (D137 S2): rsl_rl의
            # 로거는 `extras["episode"]`가 있으면 그것을 **스칼라 지표로** 평균해 기록하고
            # `extras["log"]`를 무시한다(elif). 에피소드별 목록을 그 자리에 두면 학습 로그의
            # 지표(avoid_rate 등)가 사라진다 - 그래서 자리를 비켜 준다.
            extras["episode_records"] = {
                "env_ids": idx.tolist(),
                "has_ball": self.has_ball[idx].tolist(),
                "hit": self.hit[idx].tolist(),
                "fell": self.fell[idx].tolist(),
                "command_sum": [round(float(v), 3) for v in self.command_sum[idx]],
                "aim_dy": [round(float(v), 4) for v in self.aim_dy[idx]],
                "bearing_deg": [round(float(v), 2) for v in self.bearing[idx]],
                "aim_lead_x": [round(float(v), 4) for v in self.aim_lead_x[idx]],
                "aim_lead_y": [round(float(v), 4) for v in self.aim_lead_y[idx]],
                "aim_noise_dy": [round(float(v), 4) for v in self.aim_noise_dy[idx]],
                "episode_steps": [int(v) for v in self.episode_length_buf[idx]],
            }
            if self.clear_target_m is not None:
                # 실험 A (D272): 경보 → 비움. 못 비우면 `clear_time_s`가 None이다
                alarms = [int(v) for v in self.alarm_step[idx]]
                clears = [int(v) for v in self.clear_step[idx]]
                extras["episode_records"]["alarm_step"] = alarms
                extras["episode_records"]["clear_step"] = clears
                extras["episode_records"]["clear_target_m"] = float(self.clear_target_m)
                extras["episode_records"]["first_cmd_step"] = [
                    int(v) for v in self.first_cmd_step[idx]]
                extras["episode_records"]["move2cm_step"] = [
                    int(v) for v in self.move2cm_step[idx]]
                extras["episode_records"]["moved_dy_m"] = [
                    round(float(v), 4) for v in self.moved_dy[idx]]
                extras["episode_records"]["hit_body"] = [
                    int(v) for v in self.hit_body[idx]]
                extras["episode_records"]["clear_time_s"] = [
                    (round((c - a) * f3.POLICY_DT_S, 4)
                     if (a >= 0 and c >= a) else None)
                    for a, c in zip(alarms, clears)]
            self._reset_episode(env_ids=idx.tolist())
        self._push_signal()
        return self._observation(), rewards, done, extras


# ---------------------------------------------------------------------- #
# 감지기 신호 콜백 (비교 입력, D60)
# ---------------------------------------------------------------------- #
def oracle_signal(env, step: int):
    """① 정답: 공이 발사된 순간부터 경보 + 참 방향 (상한)."""
    torch = env._torch
    alarm = (env.launched & env.has_ball).float()
    rad = torch.deg2rad(env.bearing)
    direction = torch.stack([torch.cos(rad), torch.sin(rad)], dim=-1) * alarm.unsqueeze(-1)
    return alarm, direction


def oracle_lead_signal(env, step: int):
    """실험 A (D272): 오라클 경보를 **충돌 전 `env.oracle_lead_s` 초**에 준다.

    `oracle_signal`은 **발사 순간부터** 울린다(상한). 여기서는 선행시간을 칸으로
    두고 **몸 한계**를 재므로 경보 시점을 정확히 정해야 한다.
    """
    torch = env._torch
    if env.oracle_lead_s is None:
        raise SystemExit("oracle_lead 신호는 `oracle_lead_s`가 있어야 한다 (D272)")
    lead_steps = int(round(float(env.oracle_lead_s) / f3.POLICY_DT_S))
    arrival = env.launch_step + int(env.flight_steps)
    due = (env.episode_length_buf >= (arrival - lead_steps))
    alarm = (env.launched & env.has_ball & due).float()
    rad = torch.deg2rad(env.bearing)
    direction = torch.stack([torch.cos(rad), torch.sin(rad)], dim=-1) * alarm.unsqueeze(-1)
    return alarm, direction


def constant_alarm_signal(env, step: int):
    """⑤a 상수: 항상 경보, 방향은 정면 고정."""
    torch = env._torch
    alarm = torch.ones(env.num_envs, device=env.device)
    direction = torch.zeros((env.num_envs, 2), device=env.device)
    direction[:, 0] = 1.0
    return alarm, direction


def constant_silent_signal(env, step: int):
    """⑤b 상수: 항상 경보 없음 (하한)."""
    torch = env._torch
    return (torch.zeros(env.num_envs, device=env.device),
            torch.zeros((env.num_envs, 2), device=env.device))


SIGNALS = {"oracle": oracle_signal, "oracle_lead": oracle_lead_signal,
           "constant_alarm": constant_alarm_signal,
           "constant_silent": constant_silent_signal}
