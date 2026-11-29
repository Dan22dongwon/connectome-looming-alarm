"""A1 보상 항 — `joint_target_outside_limits` (D412). 텐서 구현.

무엇을 재는가 `[확실]`: **정책이 만든 목표각**이 관절 허용 범위를 벗어난 양이다.
실제 관절각이 아니다 - 재고 `dof_pos_limits`는 `asset.data.joint_pos`, 곧 물리에서
잡힌 각을 쓰기 때문에 목표가 −10 rad이든 −1000 rad이든 벌점이 자라지 않는다
(`isaaclab/envs/mdp/rewards.py:227`, 실측 −0.0024).

어디서 목표각을 읽는가 `[확실]`: 행동 항의 `processed_actions`다. 이것이
`기본 자세 + 저울 × 행동`이고 `apply_actions`가 **그대로**
`set_joint_position_target`에 넣는 값이다(`envs/mdp/actions/joint_actions.py:196-198`).
`cfg.clip`이 `None`이므로 자르는 단계가 없다 - 즉 이 값이 **PD 제어기가 받는 목표각**
그 자체다.

**`cfg.clip`을 켜면 달라진다** `[확실]` (D415 §5): 자르기가 켜지면
`processed_actions`는 이미 범위 안이라 초과량이 **항등적으로 0**이 되어 아무것도
재지 못한다. 그래서 자르기와 함께 쓸 때는 `target_source="pre_clip"`을 주어
`raw_actions × 저울 + 기본각`을 직접 셈한다 - 이것이 `clamp_` **전**의 목표각이고
원래 지시서가 요구한 값이다. 기본값은 `"processed"`라 **D412에 등록된 P0~P5의
조건은 바뀌지 않는다**. D411 검산: `right_six_joint`에서 목표 −10.8408 · 실제 −0.0300 ·
40 × 오차 = −432.43 → 상한 300으로 잘려 **−300.00** N·m이고 실측과 0.00 차다.

두 가지 한계를 **가른다** (지시서 §3):

- `physical`: 자산의 단단한 관절 한계(`joint_pos_limits`). 기본값이다.
- `reward`:   벌점을 매기는 범위. 주지 않으면 `physical`과 같다. 연한 한계를 쓰면
              **기본 자세 자체가 벌점을 받는다** - `left/right_{four,six}_joint`의
              기본값 0.0이 연한 범위 밖이기 때문이다(D412 자산 감사). 그래서
              기본은 단단한 한계이고, 좁히려면 명시해야 한다.

쓰는 법 (학습 설정에서):

    env_cfg.rewards.joint_target_outside_limits = RewTerm(
        func=f4_rewards2.make_target_outside_limits_cls(),
        weight=-0.5,
        params={"action_term": "joint_pos"})
"""

from __future__ import annotations

#: `[확실]` 벌점의 꼴. 선형이 기본이다 - 제곱을 쓰면 실측 초과량 10.84 rad가
#: 117이 되어 다른 모든 항(합 약 2.5)을 삼킨다.
POWER_LINEAR = 1.0
#: `[확실]` 행동에 NaN/Inf가 섞이면 벌점을 이 값으로 **고정**한다. 0으로 두면
#: 고장이 보상으로 보이고, 무한대로 두면 학습이 터진다 (규칙 5).
NON_FINITE_PENALTY_RAD = 10.0


def target_excess_torch(target, lower, upper, *, power: float = POWER_LINEAR,
                        non_finite_penalty: float = NON_FINITE_PENALTY_RAD):
    """목표각이 [`lower`, `upper`] 밖으로 나간 양. **커널**이고 torch만 쓴다.

    시뮬레이터 없이 시험할 수 있도록 클래스 밖에 둔다 - 이 저장소의 Isaac 환경에는
    pytest가 없으므로 `scripts/f4_check_rewards2.py`가 이 함수를 직접 부른다.

    돌려주는 것은 `(초과량 합, 관절별 초과량, 비유한 개수)`다. NaN/Inf는 0으로
    바꾸지 않고 **고정 벌점**으로 바꾼다 - 0으로 두면 고장이 보상으로 보인다 (규칙 5).
    """
    import torch

    finite = torch.isfinite(target)
    safe = torch.where(finite, target, torch.zeros_like(target))
    below = (lower - safe).clamp(min=0.0)
    above = (safe - upper).clamp(min=0.0)
    excess = below + above
    excess = torch.where(finite, excess,
                         torch.full_like(excess, float(non_finite_penalty)))
    if power != 1.0:
        excess = excess.pow(power)
    return excess.sum(dim=1), excess, (~finite).float().sum(dim=1)


def make_target_outside_limits_cls():
    """`ManagerTermBase` 자손을 만들어 돌려준다. torch는 이 안에서만 쓴다."""
    import torch
    from isaaclab.managers import ManagerTermBase, SceneEntityCfg

    class JointTargetOutsideLimits(ManagerTermBase):
        """목표각이 관절 한계 밖으로 나간 양의 합 (rad). 안이면 0.0.

        돌려주는 값은 **양수 크기**다 - 저울에 음수를 준다.
        """

        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            params = cfg.params or {}
            self._term_name = params.get("action_term", "joint_pos")
            asset_cfg = params.get("asset_cfg", SceneEntityCfg("robot"))
            self._asset = env.scene[asset_cfg.name]
            self._power = float(params.get("power", POWER_LINEAR))
            self._term = env.action_manager.get_term(self._term_name)
            joint_ids = getattr(self._term, "_joint_ids", slice(None))
            self._joint_ids = joint_ids
            limits = self._asset.data.joint_pos_limits
            limits = limits.torch if hasattr(limits, "torch") else limits
            limits = limits.clone()
            if limits.dim() == 2:                # (관절, 2) → 환경 축을 붙인다
                limits = limits.unsqueeze(0)
            self._lower = limits[..., 0]
            self._upper = limits[..., 1]
            override = params.get("reward_limits")
            if override:
                # 보상용 한계를 따로 준 경우. {관절이름: (하한, 상한)}
                names = list(self._asset.joint_names)
                for name, (low, high) in override.items():
                    if name not in names:
                        raise KeyError(f"모르는 관절이다: {name}")
                    index = names.index(name)
                    self._lower[:, index] = float(low)
                    self._upper[:, index] = float(high)
            self._limit_source = "reward_limits" if override else "joint_pos_limits"
            # `[확실]` 자르기 전/후 어느 목표를 읽는가. 기본은 예전과 같다.
            source = str(params.get("target_source", "processed"))
            if source not in ("processed", "pre_clip"):
                raise ValueError(
                    f"모르는 목표 출처다: {source} "
                    f"('processed' 또는 'pre_clip')")
            self._target_source = source
            if source == "pre_clip":
                for attr in ("_scale", "_offset"):
                    if not hasattr(self._term, attr):
                        raise AttributeError(
                            f"행동 항에 {attr}가 없다 - 'pre_clip'을 쓸 수 없다")
            # `[확실]` A1이 **어느 관절을 셀지**. 주지 않으면 행동 항의 관절 전부다
            # (D412의 P1~P5가 그랬다). D416의 R2·R4·R5는 손 14개만 센다.
            self._subset = None
            self._subset_names: list[str] = []
            patterns = params.get("joint_names")
            if patterns:
                import re as _re
                term_names = list(getattr(self._term, "_joint_names",
                                          self._asset.joint_names))
                hit = [i for i, nm in enumerate(term_names)
                       if any(_re.fullmatch(p, nm) for p in patterns)]
                if not hit:
                    raise KeyError(f"어느 관절도 잡지 못하는 정규식이다: {patterns}")
                self._subset = torch.tensor(hit, dtype=torch.long,
                                            device=env.device)
                self._subset_names = [term_names[i] for i in hit]
            # 진단 - 보상에는 쓰지 않고 보고에만 쓴다
            self.last_non_finite = torch.zeros(env.num_envs, device=env.device)
            self.last_max_excess = torch.zeros(env.num_envs, device=env.device)

        @property
        def limit_source(self) -> str:
            return self._limit_source

        @property
        def target_source(self) -> str:
            return self._target_source

        @property
        def subset_names(self) -> list[str]:
            """A1이 세는 관절 이름. 빈 목록이면 행동 항의 관절 전부다."""
            return list(self._subset_names)

        def _target(self):
            """PD가 받을 목표각. `pre_clip`이면 **자르기 전** 값을 셈한다.

            셈은 `JointAction.process_actions`의 ②③단계와 같다
            (`joint_actions.py:173-174`): `raw × scale + offset`. ④단계의
            `clamp_`만 **빼놓는다**.
            """
            if self._target_source == "processed":
                return self._term.processed_actions
            raw = self._term.raw_actions
            raw = raw.torch if hasattr(raw, "torch") else raw
            return raw * self._term._scale + self._term._offset

        def __call__(self, env, action_term: str = "joint_pos",
                     asset_cfg=None, power: float = POWER_LINEAR,
                     reward_limits=None,
                     target_source: str = "processed",
                     joint_names=None) -> "torch.Tensor":       # noqa: ARG002
            target = self._target()
            target = target.torch if hasattr(target, "torch") else target
            lower = self._lower[:, self._joint_ids]
            upper = self._upper[:, self._joint_ids]
            if self._subset is not None:
                target = target[:, self._subset]
                lower = lower[:, self._subset]
                upper = upper[:, self._subset]
            total, excess, non_finite = target_excess_torch(
                target, lower, upper, power=self._power)
            self.last_non_finite = non_finite
            self.last_max_excess = excess.amax(dim=1)
            return total

    return JointTargetOutsideLimits


# --------------------------------------------------------------------------- #
# A2 · B · C · D · E — D412의 등록 저울로 쓰는 항들
# --------------------------------------------------------------------------- #

def balance_torque_margin(env, asset_cfg, *, fraction: float = 0.9):
    """A2 — **균형 관절**의 토크가 자기 상한의 `fraction`을 넘은 비율의 합.

    관절마다 **자기 상한으로 나눈다** `[확실]`: 발목 상한은 20 N·m이고 나머지 33개는
    300이다(D412 자산 감사). 절대 토크를 벌하면 발목이 상한에 붙어도 벌점이 거의
    없고 무릎이 조금 쓰면 크게 벌하는, 거꾸로 된 저울이 된다.

    `asset_cfg.joint_ids`로 **어느 관절을 셀지** 밖에서 정한다 - 손 관절을 넣지
    않는다(균형과 무관하고, 자산 결함이 그쪽에 있으므로 A1이 맡는다).

    규칙은 `f4_reward_plan2.torque_margin_excess`다.
    """
    import torch

    from scripts.f1_dodge import _as_torch

    asset = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    torque = _as_torch(asset.data.applied_torque)[:, joint_ids].abs().float()
    limit = _as_torch(asset.data.joint_effort_limits).float()
    if limit.dim() == 1:
        limit = limit.unsqueeze(0).expand(torque.shape[0], -1)
    limit = limit[:, joint_ids]
    safe = torch.where(limit > 0.0, limit, torch.ones_like(limit))
    ratio = torque / safe
    excess = (ratio - float(fraction)).clamp(min=0.0)
    # 상한을 모르는(≤0) 관절은 벌하지 않는다 - 모르는 것을 벌하지 않는다 (규칙 5)
    excess = torch.where(limit > 0.0, excess, torch.zeros_like(excess))
    return excess.sum(dim=1)


def make_leg_target_rate_cls():
    """B — 다리 관절 목표각의 **스텝 간 변화가 허용량을 넘은** 양의 합.

    허용량을 두는 까닭 `[확실]`: 재고 `action_rate_l2`는 모든 관절의 변화를 고르게
    벌해서 회피 출발 자체를 누른다(실측 −0.315, 가장 큰 벌점). 여기서는 보통의
    회피(v5의 회피 중 중앙값 0.311 rad)를 **무료로** 두고 전환 순간의 급변
    (실측 0.747~0.912 rad)만 벌한다.

    규칙은 `f4_reward_plan2.leg_target_rate_excess`다.
    """
    import torch
    from isaaclab.managers import ManagerTermBase

    class LegTargetRate(ManagerTermBase):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            params = cfg.params or {}
            self._term_name = params.get("action_term", "joint_pos")
            self._free = float(params.get("free_rad", 0.40))
            self._term = env.action_manager.get_term(self._term_name)
            names = list(env.scene["robot"].joint_names)
            self._ids = [i for i, nm in enumerate(names)
                         if any(k in nm for k in ("hip", "knee", "ankle"))]
            if not self._ids:
                raise RuntimeError("다리 관절을 찾지 못했다")
            self._previous = None

        def reset(self, env_ids=None):
            # 에피소드가 끊기면 '지난 목표'가 뜻을 잃는다 - 다음 스텝은 0으로 센다
            if self._previous is None:
                return
            index = slice(None) if env_ids is None else env_ids
            self._previous[index] = float("nan")

        def __call__(self, env, action_term: str = "joint_pos",
                     free_rad: float = 0.40):                   # noqa: ARG002
            target = self._term.processed_actions
            target = target.torch if hasattr(target, "torch") else target
            legs = target[:, self._ids]
            if self._previous is None:
                self._previous = legs.clone()
                return torch.zeros(legs.shape[0], device=legs.device)
            delta = (legs - self._previous).abs()
            self._previous = legs.clone()
            # 리셋 직후(NaN)와 비유한 값은 0으로 센다 - 끊긴 자리를 벌하지 않는다
            delta = torch.where(torch.isfinite(delta), delta,
                                torch.zeros_like(delta))
            return (delta - self._free).clamp(min=0.0).sum(dim=1)

    return LegTargetRate


def _time_shaped(steps, reference_steps):
    """`1 − 걸린 스텝 / 기준 스텝`을 0 아래로 자르지 않고 돌려준다."""
    import torch

    share = 1.0 - steps.float() / float(reference_steps)
    return share.clamp(min=0.0)


def make_dodge_reach_time_shaped_cls():
    """D — 0.22 m에 **빠를수록 큰** 한 번 보상. `dodge_reach`를 대신한다.

    지금의 `dodge_reach`는 닿으면 1.0인 희소 보상이라 **언제** 닿는지에 기울기가
    없다 - 실측에서 회피 시간이 0.3887 → 0.3848 s로 거의 움직이지 않은 까닭으로
    본다 `[추정]`. 기준축은 D236 ③·`f3_env._track_clearing`과 같은 정의다.

    규칙은 `f4_reward_plan2.time_shaped_reach`다.
    """
    import torch
    from isaaclab.managers import ManagerTermBase

    from scripts.f1_dodge import _as_torch

    class DodgeReachTimeShaped(ManagerTermBase):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            params = cfg.params or {}
            self._target = float(params.get("target_m", 0.22))
            self._threshold = float(params.get("threshold", 0.1))
            self._reference_s = float(params.get("reference_s", 0.50))
            self._sign_change_only = bool(params.get("sign_change_only", False))
            self._reference_steps = max(1, int(round(self._reference_s / env.step_dt)))
            n, dev = env.num_envs, env.device
            self._base = torch.zeros((n, 2), device=dev)
            self._axis = torch.zeros((n, 2), device=dev)
            self._axis[:, 1] = 1.0
            self._paid = torch.zeros(n, dtype=torch.bool, device=dev)
            self._armed = torch.zeros(n, dtype=torch.bool, device=dev)
            self._steps = torch.zeros(n, device=dev)
            self._previous = torch.zeros(n, device=dev)

        @property
        def reference_steps(self) -> int:
            return self._reference_steps

        def reset(self, env_ids=None):
            index = slice(None) if env_ids is None else env_ids
            self._paid[index] = False
            self._armed[index] = False
            self._steps[index] = 0.0
            self._previous[index] = 0.0
            self._base[index] = 0.0
            self._axis[index] = 0.0
            self._axis[index, 1] = 1.0

        def __call__(self, env, target_m: float = 0.22,
                     reference_s: float = 0.50, threshold: float = 0.1,
                     sign_change_only: bool = False):           # noqa: ARG002
            command_y = env.command_manager.get_command("base_velocity")[:, 1]
            moving = command_y.abs() >= self._threshold
            if self._sign_change_only:
                # E - **부호가 뒤집힌** 때만 센다 (정지 → 회피는 반전이 아니다)
                was_moving = self._previous.abs() >= self._threshold
                changed = (was_moving & moving
                           & (torch.sign(command_y) != torch.sign(self._previous)))
            else:
                changed = ((command_y - self._previous).abs() > 1e-4) & moving
            self._previous = command_y.clone()
            position = _as_torch(env.scene["robot"].data.root_pos_w)[:, :2]
            if bool(changed.any()):
                quats = _as_torch(env.scene["robot"].data.root_quat_w)
                qx, qy, qz, qw = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
                yaw = torch.atan2(2.0 * (qx * qy + qz * qw),
                                  1.0 - 2.0 * (qy * qy + qz * qz))
                axis = torch.stack([-torch.sin(yaw), torch.cos(yaw)], dim=-1)
                self._base[changed] = position[changed]
                self._axis[changed] = axis[changed]
                self._paid[changed] = False
                self._armed[changed] = True
                self._steps[changed] = 0.0
            self._steps = torch.where(self._armed, self._steps + 1.0, self._steps)
            lateral = ((position - self._base) * self._axis).sum(dim=-1)
            towards = lateral * torch.sign(command_y)
            reached = (self._armed & moving & ~self._paid
                       & (towards >= self._target))
            self._paid |= reached
            return reached.float() * _time_shaped(self._steps, self._reference_steps)

    return DodgeReachTimeShaped


def make_recover_settle_cls():
    """C — 명령을 끊은 뒤 **정지로 돌아오면** 빠를수록 큰 한 번 보상.

    왜 필요한가 `[확실]`: 복귀를 보상하는 항이 **하나도 없다**. D409의 1.77 → 1.50 s
    는 아무 항도 그것을 보상하지 않은 채 일어난 부수 효과였다.

    **무엇을 정지로 보는가 — 대리 지표임을 밝힌다** `[확실]`: 등록된 정지 판정은
    0.5 s 창의 **발 이동**까지 보는 네 조건(D254)인데, 발 이동은 창 단위 상태가
    필요해 보상 항에서 매 스텝 계산하기 어렵다. 그래서 여기서는 **몸통 속도 ·
    양발 접지 · 머리 각속도** 셋을 그 순간 값으로 본다. 이것은 **보상용 대리
    지표**이고, 평가의 판정은 그대로 네 조건 전부를 쓴다(`f1_logic`). 둘을 섞지
    않는다.

    회피를 거부해서는 받을 수 없다 - **회피 명령이 있었다가 끊긴 뒤에만** 켜진다.
    """
    import torch
    from isaaclab.managers import ManagerTermBase

    from scripts.f1_dodge import _as_torch

    class RecoverSettle(ManagerTermBase):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            params = cfg.params or {}
            self._threshold = float(params.get("threshold", 0.1))
            self._reference_s = float(params.get("reference_s", 1.5))
            self._base_speed = float(params.get("base_speed_m_s", 0.03))
            self._head_rate = float(params.get("head_rate_rad_s", 0.148))
            self._contact_tol = float(params.get("contact_tol_n", 1.0))
            self._reference_steps = max(1, int(round(self._reference_s / env.step_dt)))
            self._sensor_cfg = params["sensor_cfg"]
            self._head_cfg = params["head_cfg"]
            n, dev = env.num_envs, env.device
            self._armed = torch.zeros(n, dtype=torch.bool, device=dev)
            self._paid = torch.zeros(n, dtype=torch.bool, device=dev)
            self._steps = torch.zeros(n, device=dev)
            self._previous = torch.zeros(n, device=dev)

        @property
        def reference_steps(self) -> int:
            return self._reference_steps

        def reset(self, env_ids=None):
            index = slice(None) if env_ids is None else env_ids
            self._armed[index] = False
            self._paid[index] = False
            self._steps[index] = 0.0
            self._previous[index] = 0.0

        def __call__(self, env, sensor_cfg=None, head_cfg=None,
                     reference_s: float = 1.5, base_speed_m_s: float = 0.03,
                     head_rate_rad_s: float = 0.148, threshold: float = 0.1,
                     contact_tol_n: float = 1.0):               # noqa: ARG002
            command_y = env.command_manager.get_command("base_velocity")[:, :2]
            magnitude = command_y.norm(dim=-1)
            moving = magnitude >= self._threshold
            released = (~moving) & (self._previous >= self._threshold)
            self._previous = magnitude.clone()
            if bool(released.any()):
                self._armed[released] = True
                self._paid[released] = False
                self._steps[released] = 0.0
            # 다시 회피 명령이 오면 복귀 창을 닫는다
            self._armed &= ~moving
            self._steps = torch.where(self._armed, self._steps + 1.0, self._steps)

            robot = env.scene["robot"]
            speed = _as_torch(robot.data.root_lin_vel_b)[:, :2].norm(dim=-1)
            head = torch.linalg.norm(
                _as_torch(robot.data.body_ang_vel_w)[:, self._head_cfg.body_ids, :],
                dim=-1).amax(dim=1)
            sensor = env.scene.sensors[self._sensor_cfg.name]
            forces = sensor.data.net_normal_forces_w_history.torch[
                :, :, self._sensor_cfg.body_ids, :].norm(dim=-1).amax(dim=1)
            both = (forces > self._contact_tol).all(dim=1)
            settled = (speed <= self._base_speed) & (head <= self._head_rate) & both
            paying = self._armed & settled & ~self._paid
            self._paid |= paying
            return paying.float() * _time_shaped(self._steps, self._reference_steps)

    return RecoverSettle
