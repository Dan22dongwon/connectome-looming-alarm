"""v2·v3 학습에 **새로 넣는** 보상 항 (D235 · D245). 저울은 D240·D245에 등록한다.

왜 새 항이 필요한가 `[확실]`: 재고 `feet_air_time`은 `|cmd| > 0.1`에서만 발 들기를
보상하므로 **정지 중 걸음을 보상하지는 않지만 벌하지도 않는다**(D235에서 커널 확인). 그
결과 v1의 "정지"는 제자리걸음이고, 30초 동안 발이 시작 위치에서 **2.71 m** 벗어난다
(`reports/f1_controller_eval_v1.json`). 기준 ③(상한 0.05 m)은 그래서 세워졌다.

규칙 자체는 `f1_logic.standing_foot_penalty`에 순수 함수로 있고(시험 4건), 이 파일의
텐서 구현이 그 규칙과 **같은 값을 내는지** `tests/test_f1_rewards_v2.py`가 맞대 본다
(.venv에 torch가 없어 그 시험은 Isaac 파이썬에서만 돈다).

IsaacLab 쪽은 건드리지 않는다 - 항은 우리 저장소에 두고 설정에서 가리킨다.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f1_logic as f1            # noqa: E402


def stand_still_foot_travel(env: Any, sensor_cfg: Any, asset_cfg: Any,
                            command_name: str = "base_velocity",
                            threshold: float = f1.STAND_COMMAND_THRESHOLD):
    """정지 명령일 때 **접지 중인 발의 이동 속도 합**. 명령이 있으면 0이다.

    꼴은 재고 `feet_slide`와 같고(접촉 × 발 속도) 다른 점은 **명령 게이트**뿐이다 -
    그래서 회피 동작 중에는 이 벌점이 0이고 동작을 늦출 수 없다.
    """
    import torch

    contact_sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    contacts = (
        contact_sensor.data.net_normal_forces_w_history.torch[
            :, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    )
    speeds = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2].norm(dim=-1)
    command = env.command_manager.get_command(command_name)[:, :2].norm(dim=-1)
    standing = (command < float(threshold)).float()
    return torch.sum(speeds * contacts, dim=1) * standing


def stand_still_feet_air(env: Any, sensor_cfg: Any,
                         command_name: str = "base_velocity",
                         threshold: float = f1.STAND_COMMAND_THRESHOLD):
    """정지 명령일 때 **공중인 발의 수** (D245 ㉮). 명령이 있으면 0이다.

    v2의 벌점이 `feet_slide` 꼴이라 **접지 중** 발만 세는 바람에 정지 중 발을 드는 쪽으로
    피해 갔다(D242). 세는 양을 넓혀 그 길을 막는다. 규칙은
    `f1_logic.standing_air_penalty`에 있고 시험이 붙어 있다.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    contacts = (
        contact_sensor.data.net_normal_forces_w_history.torch[
            :, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    )
    command = env.command_manager.get_command(command_name)[:, :2].norm(dim=-1)
    standing = (command < float(threshold)).float()
    return (~contacts).float().sum(dim=1) * standing


def stand_still_knee_deviation(env: Any, asset_cfg: Any,
                               command_name: str = "base_velocity",
                               nominal: float = f1.NOMINAL_KNEE_RAD,
                               threshold: float = f1.STAND_COMMAND_THRESHOLD):
    """정지 명령일 때 무릎이 기본값에서 벗어난 양 (D247). 명령이 있으면 0이다.

    v3는 `joint_deviation_l1`을 **게이트 없이** 걸어 걸음까지 벌했고, 정책이 서 있기를
    골랐다(D246). 규칙은 `f1_logic.standing_knee_penalty`에 있다.
    """
    from scripts.f1_dodge import _as_torch

    asset = env.scene[asset_cfg.name]
    angles = _as_torch(asset.data.joint_pos)[:, asset_cfg.joint_ids]
    deviation = (angles - float(nominal)).abs().sum(dim=1)
    command = env.command_manager.get_command(command_name)[:, :2].norm(dim=-1)
    return deviation * (command < float(threshold)).float()


def stand_still_base_height(env: Any, target_height: float,
                            command_name: str = "base_velocity",
                            threshold: float = f1.STAND_COMMAND_THRESHOLD):
    """정지 명령일 때 몸통 높이의 제곱 오차 (D247). 명령이 있으면 0이다.

    걸음의 상하 진동을 벌하지 않는다 - v3에서 그것이 걷기와 정면으로 싸웠다(D246).
    규칙은 `f1_logic.standing_height_penalty`에 있다.
    """
    from scripts.f1_dodge import _as_torch

    height = _as_torch(env.scene["robot"].data.root_pos_w)[:, 2]
    command = env.command_manager.get_command(command_name)[:, :2].norm(dim=-1)
    return (height - float(target_height)) ** 2 * (command < float(threshold)).float()


def make_launch_acceleration_cls():
    """명령 전환 뒤 **첫 0.3 s**의 명령 방향 횡속도를 주는 보상 항 (D245 ㉰).

    상태가 필요하다(언제 명령이 바뀌었는가) → `ManagerTermBase`를 상속한다. 그 상속을
    **부를 때** 하는 이유 `[확실]`: 이 모듈은 isaaclab 없이도 읽혀야 한다(.venv의 시험이
    규칙만 보고 돈다). 학습 진입점이 설정을 지을 때 이 함수를 불러 클래스를 얻는다.

    규칙은 `f1_logic.launch_accel_reward`에 있고 시험이 붙어 있다 - 창 밖은 0, 명령과
    반대 방향은 0으로 자르기, 정지 명령은 0.
    """
    import torch
    from isaaclab.managers import ManagerTermBase

    from scripts.f1_dodge import _as_torch

    class LaunchAcceleration(ManagerTermBase):
        """창 안에서 `max(0, 횡속도 · 명령부호)`. 창은 정책 스텝으로 센다."""

        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self._window = f1.launch_window_steps(float(env.step_dt))
            self._since = torch.zeros(env.num_envs, dtype=torch.long,
                                      device=env.device)
            self._previous = torch.zeros(env.num_envs, device=env.device)

        def reset(self, env_ids=None):
            if env_ids is None:
                self._since[:] = 0
                self._previous[:] = 0.0
            else:
                self._since[env_ids] = 0
                self._previous[env_ids] = 0.0

        def __call__(self, env, command_name: str = "base_velocity",
                     threshold: float = f1.STAND_COMMAND_THRESHOLD):
            command_y = env.command_manager.get_command(command_name)[:, 1]
            changed = (command_y - self._previous).abs() > 1e-4
            self._since = torch.where(changed, torch.ones_like(self._since),
                                      self._since + 1)
            self._previous = command_y.clone()
            in_window = (self._since >= 1) & (self._since <= self._window)
            moving = command_y.abs() >= float(threshold)
            lateral = _as_torch(env.scene["robot"].data.root_lin_vel_b)[:, 1]
            towards = lateral * torch.sign(command_y)
            return towards.clamp(min=0.0) * (in_window & moving).float()

    return LaunchAcceleration
