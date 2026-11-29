"""B안(통합 Stand-to-Dodge PPO)에 **새로 넣는** 보상 항 (D406). 저울은 D406에 등록한다.

무엇이 새것인가 `[확실]`: 정지 쪽 네 항(발 이동 · 공중 · 무릎 · 몸높이)과 민첩성 쪽
한 항(출발 가속)은 **`f1_rewards_v2`에 이미 있는 것을 그대로 쓴다** - 저울까지 같다.
여기에 둘을 더한다.

1. `stand_still_head_rate` — 정지 중 **머리 각속도**. 정지 네 조건의 하나가 머리 각속도
   RMS(≤ 0.148 rad/s)인데 v1은 1.08 rad/s로 돈다. 그 양을 보상에 직접 넣는다.
2. `stand_still_both_feet_contact` — 정지 중 **양발 접지에 작은 양 보상**. 벌점이 아니다
   (발을 떼면 0을 받을 뿐) - 외란·회피에 필요한 스텝을 막지 않는다 (지시서 4절).
3. `dodge_reach` — 명령 방향 변위가 목표에 닿으면 **에피소드에 한 번** 준다. 상태가
   필요하므로 `ManagerTermBase`를 상속하고, 그 상속은 **부를 때** 한다(이 모듈이
   isaaclab 없이도 읽혀야 한다 - .venv의 시험이 규칙만 보고 돈다).

규칙은 전부 `f4_logic`에 순수 함수로 있고, 이 파일의 텐서 구현이 **같은 값을 내는지**
`tests/test_f4_rewards.py`가 맞대 본다.

IsaacLab 저장소는 건드리지 않는다 - 항은 이 저장소에 두고 설정에서 가리킨다.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_logic as f4            # noqa: E402

#: `[확실]` 머리 링크 이름. `f1_settle_length.py`·`f1_controller_eval.py`가 머리 각속도를
#: 재는 그 링크다.
HEAD_BODY = "head_link"


def stand_still_head_rate(env: Any, asset_cfg: Any,
                          command_name: str = "base_velocity",
                          threshold: float = f4.STAND_COMMAND_THRESHOLD):
    """정지 명령일 때 머리 각속도의 크기 합. 명령이 있으면 0이다 (D406).

    규칙은 `f4_logic.standing_head_rate_penalty`다.
    """
    import torch

    from scripts.f1_dodge import _as_torch

    asset = env.scene[asset_cfg.name]
    rate = torch.linalg.norm(
        _as_torch(asset.data.body_ang_vel_w)[:, asset_cfg.body_ids, :], dim=-1).sum(dim=1)
    command = env.command_manager.get_command(command_name)[:, :2].norm(dim=-1)
    return rate * (command < float(threshold)).float()


def stand_still_both_feet_contact(env: Any, sensor_cfg: Any,
                                  command_name: str = "base_velocity",
                                  threshold: float = f4.STAND_COMMAND_THRESHOLD):
    """정지 명령일 때 **두 발이 다 닿아 있으면** 1, 아니면 0 (D406).

    저울이 **양수**여야 한다 - 음수로 걸면 접지가 절대 제약이 되어 외란·회피에 필요한
    스텝을 막는다(`f4_logic.reward_plan_problems`가 그것을 잡는다).
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    contacts = (
        contact_sensor.data.net_normal_forces_w_history.torch[
            :, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    )
    command = env.command_manager.get_command(command_name)[:, :2].norm(dim=-1)
    return contacts.all(dim=1).float() * (command < float(threshold)).float()


def make_dodge_reach_cls():
    """명령 방향 변위가 목표에 닿으면 **에피소드에 한 번** 주는 보상 항 (D406).

    상태가 둘 필요하다: 명령이 바뀐 **그 순간의 위치와 몸체 y축**(변위의 기준점) · 이미
    줬는지. 기준축은 D236 ③·`f3_env._track_clearing`과 **같은 정의**다 - 세계 y를 쓰면
    요가 돌아간 만큼 틀린다.

    규칙은 `f4_logic.dodge_reach_reward`다.
    """
    import torch
    from isaaclab.managers import ManagerTermBase

    from scripts.f1_dodge import _as_torch

    class DodgeReach(ManagerTermBase):
        """명령 전환 → 기준점 저장 → 목표 도달 때 한 번 1.0."""

        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self._base = torch.zeros((env.num_envs, 2), device=env.device)
            self._axis = torch.zeros((env.num_envs, 2), device=env.device)
            self._axis[:, 1] = 1.0
            self._paid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            self._previous = torch.zeros(env.num_envs, device=env.device)
            self._armed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

        def reset(self, env_ids=None):
            index = slice(None) if env_ids is None else env_ids
            self._paid[index] = False
            self._armed[index] = False
            self._previous[index] = 0.0
            self._base[index] = 0.0
            self._axis[index] = 0.0
            self._axis[index, 1] = 1.0

        def __call__(self, env, command_name: str = "base_velocity",
                     target_m: float = f4.CLEAR_DISTANCES_M[0],
                     threshold: float = f4.STAND_COMMAND_THRESHOLD):
            command_y = env.command_manager.get_command(command_name)[:, 1]
            moving = command_y.abs() >= float(threshold)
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
            lateral = ((position - self._base) * self._axis).sum(dim=-1)
            towards = lateral * torch.sign(command_y)
            reached = self._armed & moving & ~self._paid & (towards >= float(target_m))
            self._paid |= reached
            return reached.float()

    return DodgeReach
