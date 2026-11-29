"""환경에 켜져 있는 **무작위화·이벤트 항** 전부를 표로 뽑는다 (시뮬레이터를 띄우지 않는다).

`resolve_task_config`는 Kit 실행 전에도 안전하므로(설정 해석만 한다) 돌고 있는 작업을
건드리지 않는다. 학습 설정과 play 설정을 **둘 다** 해석해 play 모드에서 무엇이 꺼지는지
그대로 비교한다.

    <LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python scripts/dump_events.py
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASK = "Isaac-Velocity-Flat-G1"


def _value(obj):
    """설정 값을 JSON으로 옮길 수 있게 평탄화한다."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_value(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _value(v) for k, v in obj.items()}
    for attr in ("name", "body_names", "joint_names"):
        if hasattr(obj, attr):
            return {a: _value(getattr(obj, a, None))
                    for a in ("name", "body_names", "joint_names") if hasattr(obj, a)}
    return str(obj)


def events_of(env_cfg) -> dict:
    out = {}
    events = env_cfg.events
    for name in dir(events):
        if name.startswith("_"):
            continue
        term = getattr(events, name)
        if term is None:
            out[name] = {"enabled": False, "note": "None (꺼짐)"}
            continue
        if not hasattr(term, "func"):
            continue
        params = dict(getattr(term, "params", {}) or {})
        out[name] = {
            "enabled": True,
            "func": getattr(term.func, "__name__", str(term.func)),
            "mode": getattr(term, "mode", None),
            "interval_range_s": _value(getattr(term, "interval_range_s", None)),
            "params": {k: _value(v) for k, v in params.items()},
        }
    return out


def main() -> int:
    from isaaclab_tasks.utils import resolve_task_config

    train_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=False,
                                       overrides=[])
    play_cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=True,
                                      overrides=[])
    payload = {
        "task": TASK,
        "note": "[확실] 설정 해석만 했다. 시뮬레이터를 띄우지 않았고 아무것도 돌리지 않았다.",
        "train_mode": events_of(train_cfg),
        "play_mode": events_of(play_cfg),
        "episode_length_s": {"train": float(train_cfg.episode_length_s),
                             "play": float(play_cfg.episode_length_s)},
        "commands": {
            "resampling_time_range": _value(play_cfg.commands.base_velocity.resampling_time_range),
            "rel_standing_envs": play_cfg.commands.base_velocity.rel_standing_envs,
        },
        "observation_noise": {},
    }
    # 관측 잡음(corruption)도 무작위화다 - 항별로 적는다
    payload["observation_corruption"] = {
        "train": bool(getattr(train_cfg.observations.policy, "enable_corruption", False)),
        "play": bool(getattr(play_cfg.observations.policy, "enable_corruption", False)),
    }
    for group in ("policy",):
        terms = getattr(play_cfg.observations, group)
        rows = {}
        for name in dir(terms):
            if name.startswith("_"):
                continue
            term = getattr(terms, name)
            if term is None or not hasattr(term, "func"):
                continue
            rows[name] = {"noise": _value(getattr(term, "noise", None)),
                          "scale": _value(getattr(term, "scale", None))}
        payload["observation_noise"][group] = rows
        payload["observation_noise"][f"{group}_enable_corruption"] = bool(
            getattr(terms, "enable_corruption", False))

    out = PROJECT_ROOT / "reports" / "p1_events.json"
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[events] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
