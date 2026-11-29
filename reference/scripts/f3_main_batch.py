"""본 학습 배치 실행기 (D156) - ①·⑤를 **세션과 무관하게** 끝까지 돌린다.

사용자 지시(2026-10-22): 학습이 Claude Code 세션·사용량 한도에 매이지 않도록 **하나의
배치 스크립트**로 띄우고, 순서·체크포인트·재개·중간 일시정지를 **스크립트 안에서** 처리한다.
진행 상황은 상태 파일(`runs/f3_main/state.json`)과 `docs/progress.md`에 남긴다.

명부 (D156, 11회 = 3 + 2 × 4):

    시드 1 (20271101) : ① 정답 · ⑤a 항상 경보 · ⑤b 경보 없음   ← 끝나면 **자동 일시정지**
    시드 2~5          : ① 정답 · ⑤b 경보 없음

⑤b만 뒤 시드로 가는 근거는 **D99**다("하한은 ⑤ 중 **높은 쪽**"). 관문 8차에서 ⑤b가
0.0018, ⑤a가 0.0000이었으므로 높은 쪽은 ⑤b다. 시드 1에서 순위가 뒤집히면 **그 자체를
중간 관문 보고에 적고** 사용자 결정을 받는다 (임의로 명부를 바꾸지 않는다).

설정은 **관문 8차 그대로**다(D154 조건 3: 여섯 입력 동일). 한 회 = 모방 초기화 +
600 it 미세조정 ≈ 77분, 체크포인트 100 it마다, 끊기면 `--resume auto`로 이어 돌린다.

    # 띄우기 (세션이 끊겨도 계속 돈다)
    setsid nohup env -u PYTHONPATH .venv/bin/python scripts/f3_main_batch.py --start \
        >> runs/f3_main/batch.log 2>&1 &

    # 상태 보기 / 멈추기 / 이어 돌리기
    env -u PYTHONPATH .venv/bin/python scripts/f3_main_batch.py --status
    env -u PYTHONPATH .venv/bin/python scripts/f3_main_batch.py --stop
    setsid nohup env -u PYTHONPATH .venv/bin/python scripts/f3_main_batch.py --continue \
        >> runs/f3_main/batch.log 2>&1 &

**test 분할은 열지 않는다** (규칙 11).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#: Isaac이 있는 해석기 (이 저장소의 .venv에는 Isaac이 없다)
ISAAC_PYTHON = "<LOCAL_HOME>/miniforge3/envs/isaac_env/bin/python"
#: 명부 이름 → 상태 폴더. `main`이 본 학습 1단계이고, 교정 단계는 따로 쓴다(D171).
#: `sweep`은 **KL 꼴** 쓸기(D171, 기록용으로만 남긴다), `sweepmse`가 등록된
#: 연속식 꼴의 쓸기다(D182). 둘의 실행 폴더·결과 파일은 겹치지 않는다
ROSTER_NAMES = ("main", "sweep", "sweepmse", "rejudge", "stage2")
STATE_DIR = PROJECT_ROOT / "runs" / "f3_main"
STATE_PATH = STATE_DIR / "state.json"
MIDGATE_PATH = STATE_DIR / "midgate.json"
STOP_PATH = STATE_DIR / "STOP"
PROGRESS_PATH = PROJECT_ROOT / "docs" / "progress.md"


def use_roster(name: str) -> None:
    """상태 파일 경로를 그 명부 쪽으로 돌린다 (`main`은 지금까지의 경로 그대로)."""
    global STATE_DIR, STATE_PATH, MIDGATE_PATH, STOP_PATH, LOG_SUFFIX
    if name not in ROSTER_NAMES:
        raise SystemExit(f"모르는 명부: {name} (쓸 수 있는 것: {ROSTER_NAMES})")
    STATE_DIR = PROJECT_ROOT / "runs" / f"f3_{name}"
    STATE_PATH = STATE_DIR / "state.json"
    MIDGATE_PATH = STATE_DIR / "midgate.json"
    STOP_PATH = STATE_DIR / "STOP"
    LOG_SUFFIX = f"_{name}"

#: 시드 5개 (D93)
SEEDS = (20271101, 20261019, 20250615, 20240312, 20230907)
#: 시드 1 묶음 - ①과 ⑤ 둘 다 (중간 관문이 세 회를 본다)
FIRST_BUNDLE = ("oracle", "constant_alarm", "constant_silent")
#: 시드 2~5 묶음 - ①과 **높은 쪽 하한**(D99: 관문 8차에서 ⑤b 0.0018 > ⑤a 0.0000)
LATER_BUNDLE = ("oracle", "constant_silent")
#: 사람 규칙 기준점 (D135, `results/f3_design/f3_rule_baseline.json`)
RULE_AVOID = 0.925
RULE_CI = (0.907, 0.940)
#: 관문 8차에서 측정한 하한 (`results/f3_gate/f3_gate8_constant_*.json`)
GATE_FLOOR_CI = {"constant_alarm": (0.0000, 0.0017),
                 "constant_silent": (0.0007, 0.0045)}
#: 학습 설정 - **관문 8차와 같은 깃발**(D154 조건 3). 나머지는 f3_train.py 기본값이고
#: 그 기본값이 관문 8차의 setup과 같다(init_std 0.3 · 관측 정규화 on · per_step ·
#: 선행 조준 on · σ=0.05 · curve_every 20 · eval_episodes 4).
TRAIN_FLAGS = ("--iterations", "600", "--steps_per_env", "160", "--num_envs", "256",
               "--action-mode", "discrete3", "--shaping", "on", "--imitate", "on",
               "--entropy-coef", "0.002")
#: 관문 실행 폴더(`runs/f3_<signal>_seed<seed>`)와 섞이지 않게 꼬리표를 붙인다 -
#: 그러지 않으면 재개가 **관문 8차 체크포인트**를 집는다.
LOG_SUFFIX = "_main"
#: 한 회가 실패하면 `--resume auto`로 한 번만 더 시도하고, 또 실패하면 멈추고 보고한다
MAX_ATTEMPTS = 2


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_id(signal: str, seed: int) -> str:
    return f"{signal}_seed{seed}"


def build_roster(seeds=SEEDS, first=FIRST_BUNDLE, later=LATER_BUNDLE) -> list[dict]:
    """명부 (실행 순서 그대로). 시드 1 묶음이 먼저, 그 뒤 시드마다 ①+하한."""
    roster = []
    for index, seed in enumerate(seeds):
        signals = first if index == 0 else later
        for signal in signals:
            roster.append({
                "run": run_id(signal, seed), "signal": signal, "seed": int(seed),
                "bundle": index + 1, "status": "pending", "attempts": 0,
                "out": f"reports/f3_main_{signal}_seed{seed}.json",
                "log": f"runs/f3_main/logs/{run_id(signal, seed)}.log",
            })
    return roster


#: 교정 설정 (D168 (a2)+(c), 가중치만 회마다 다르다). 일곱 입력 동일 적용 예정이다.
#: 대칭 손실 꼴은 **연속식 하나**다 (D182: KL 꼴은 포화에서 기울기를 잃는다, D181).
CORRECTION_FLAGS = ("--mirror-imitation", "on", "--validate-every", "100",
                    "--validate-episodes", "2", "--symmetry-form", "mse")
#: (a1) 대칭 손실 가중치 쓸기 (D171, 사용자 승인)
SWEEP_WEIGHTS = (0.01, 0.1, 1.0)


def build_sweep_roster(weights=SWEEP_WEIGHTS, seed: int = SEEDS[0],
                       tag: str = "sweepmse") -> list[dict]:
    """가중치 쓸기 (D171·D182): ① 정답 × 가중치 {0.01 · 0.1 · 1.0} × 시드 1개.

    `tag`가 꼬리표·결과 파일·기록 폴더를 가른다. `sweep`은 **KL 꼴**로 돌린 쓸기이고
    (기록용, 본 결과에 쓰지 않는다), `sweepmse`가 등록된 연속식 꼴의 쓸기다(D182).
    """
    roster = []
    for weight in weights:
        label = f"oracle_w{weight:g}_seed{seed}"
        roster.append({
            "run": label, "signal": "oracle", "seed": int(seed), "bundle": 1,
            "status": "pending", "attempts": 0,
            "symmetry_weight": float(weight),
            # **꼬리표에 가중치를 넣는다**: 신호·시드가 같으므로 넣지 않으면 세 회가
            # 같은 실행 폴더를 쓰고 두 번째 회부터 **앞 회의 체크포인트로 재개**한다
            # (2026-10-22에 실제로 그렇게 됐다, D177). 꼴(`tag`)도 넣는다 - 그러지
            # 않으면 새 쓸기가 KL 쓸기의 체크포인트를 집는다
            "log_suffix": f"_{tag}_w{weight:g}",
            "out": f"reports/f3_{tag}_{label}.json",
            "log": f"runs/f3_{tag}/logs/{label}.log"})
    return roster


def build_rejudge_roster(weight: float, seeds=SEEDS[:3]) -> list[dict]:
    """재판정 (D168·D171): 고른 가중치로 ⑤b 1회 + ① 시드 3개.

    시드 1의 ①은 쓸기에서 **이미 그 설정으로** 돌았으므로 다시 돌리지 않는다 -
    명부에는 ⑤b와 남은 시드만 넣는다(경위를 상태 파일에 적는다).
    """
    roster = [{"run": f"constant_silent_w{weight:g}_seed{seeds[0]}",
               "signal": "constant_silent", "seed": int(seeds[0]), "bundle": 1,
               "status": "pending", "attempts": 0, "symmetry_weight": float(weight),
               "log_suffix": f"_rejudge_w{weight:g}",
               "out": f"reports/f3_rejudge_floor_w{weight:g}.json",
               "log": f"runs/f3_rejudge/logs/floor_w{weight:g}.log"}]
    for index, seed in enumerate(seeds[1:], start=2):
        label = f"oracle_w{weight:g}_seed{seed}"
        roster.append({"run": label, "signal": "oracle", "seed": int(seed),
                       "bundle": index, "status": "pending", "attempts": 0,
                       "symmetry_weight": float(weight),
                       "log_suffix": f"_rejudge_w{weight:g}",
                       "out": f"reports/f3_rejudge_{label}.json",
                       "log": f"runs/f3_rejudge/logs/{label}.log"})
    return roster



#: 2단계 비교 입력 (D192, 사용자 승인 2026-10-23). 대리 신호로 학습한다
STAGE2_DETECTORS = ("circuit_gf", "circuit_pattern", "engineered",
                    "circuit_shuffled", "ttc_integrator")
#: 대리 표의 출처 — **폐루프 기록**이다(기준 (나)를 통과한 쪽, D173·D192)
STAGE2_RECORDS = "reports/f3_closed_loop_records.json"
#: 새 설정으로 이미 끝난 회 (다시 돌리지 않는다)
STAGE2_DONE = {("oracle", 20271101), ("oracle", 20261019), ("oracle", 20250615),
               ("constant_silent", 20271101)}


def build_stage2_roster(weight: float = 0.01, seeds=SEEDS) -> list[dict]:
    """2단계 명부 (D192): ②③④⑥⑦ × 시드 5 + ① · ⑤b 남은 시드 + ⑤a 1회.

    시드 단위로 묶는다 `[확실]`: 중간에 멈춰도 **모든 입력이 같은 시드 수**를 갖는다
    (D156과 같은 근거). 이미 끝난 회(`STAGE2_DONE`)는 넣지 않는다 - 같은 설정으로
    돌았고 다시 돌리면 결과가 바뀔 수 있다(규칙 4).

    ⑤a는 **묶음 1에 한 회만** 넣는다(사용자 결정 2026-10-23): D99가 "하한은 ⑤ 중
    높은 쪽"이라 새 설정에서 ⑤b > ⑤a가 유지되는지 확인해야 한다.
    """
    roster: list[dict] = []
    for index, seed in enumerate(seeds, start=1):
        bundle = []
        for detector in STAGE2_DETECTORS:
            bundle.append({"signal": f"surrogate_{detector}", "seed": int(seed),
                           "clip_records": STAGE2_RECORDS})
        if ("oracle", int(seed)) not in STAGE2_DONE:
            bundle.append({"signal": "oracle", "seed": int(seed)})
        if ("constant_silent", int(seed)) not in STAGE2_DONE:
            bundle.append({"signal": "constant_silent", "seed": int(seed)})
        if index == 1:
            bundle.append({"signal": "constant_alarm", "seed": int(seed)})
        for item in bundle:
            label = f"{item['signal']}_seed{item['seed']}"
            roster.append({"run": label, "signal": item["signal"],
                           "seed": int(item["seed"]), "bundle": index,
                           "status": "pending", "attempts": 0,
                           "symmetry_weight": float(weight),
                           "clip_records": item.get("clip_records"),
                           "log_suffix": "_stage2",
                           "out": f"reports/f3_stage2_{label}.json",
                           "log": f"runs/f3_stage2/logs/{label}.log"})
    return roster


def train_command(run: dict, *, resume: bool) -> list[str]:
    """한 회의 명령줄. 재개할 때만 `--resume auto`를 붙인다."""
    cmd = [ISAAC_PYTHON, "scripts/f3_train.py",
           "--signal", run["signal"], "--seed", str(run["seed"]),
           "--out", run["out"],
           "--log-suffix", str(run.get("log_suffix") or LOG_SUFFIX), *TRAIN_FLAGS]
    if run.get("clip_records"):
        # 대리 표의 출처를 **명령줄에 박는다** - 어느 표로 학습했는지 기록에 남는다
        cmd += ["--clip-records", str(run["clip_records"])]
    if run.get("symmetry_weight") is not None:
        # 교정 설정은 **회마다 가중치만** 다르다 (D171)
        cmd += [*CORRECTION_FLAGS, "--symmetry-weight",
                f"{float(run['symmetry_weight']):g}"]
    if resume:
        cmd += ["--resume", "auto"]
    return cmd


def wilson(avoid_rate: float, n: int) -> tuple[float, float]:
    from scripts.f1_logic import _wilson

    hits = int(round(float(avoid_rate) * int(n)))
    return _wilson(hits, int(n))


def read_metrics(out_path) -> dict | None:
    """끝난 회의 결과에서 보고에 쓰는 칸만 뽑는다 (없으면 None)."""
    path = Path(out_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    ev = payload.get("eval") or {}
    imitation = payload.get("imitation") or {}
    n_ball = int(ev.get("n_ball") or 0)
    avoid = ev.get("avoid_rate")
    ci = [round(v, 4) for v in wilson(avoid, n_ball)] if (avoid is not None and n_ball) else None
    return {"avoid_rate": avoid, "n_ball": n_ball, "ci95": ci,
            "reward_mean": ev.get("reward_mean"),
            "command_sum_mean": ev.get("command_sum_mean"),
            "train_minutes": payload.get("train_minutes"),
            # D154 조건 3: 각 회 **모방 직후 std**를 기록한다
            "action_std_after_imitation": imitation.get("action_std_after_imitation"),
            "action_mean_spread_after_imitation":
                imitation.get("action_mean_spread_after_imitation"),
            "avoid_rate_after_imitation": imitation.get("avoid_rate_after_imitation"),
            "discrete_agreement": imitation.get("discrete_agreement")}


def midgate_verdict(rows: list[dict]) -> dict:
    """중간 관문 (D156, 실행 전 커밋) - 시드 1의 ①·⑤a·⑤b 세 회를 본다.

    계속하지 **않는** 조건 둘:

    1. ①(정답)의 95 % 구간이 사람 규칙 구간 [0.907, 0.940]보다 **아래로 비중첩**이다.
    2. ⑤ 어느 쪽이든 95 % 구간이 그 하한의 관문 값보다 **위로 비중첩**이다.

    둘 중 하나라도 걸리면 `continue=False`이고, 그때 배치는 멈춘 채로 보고만 한다.
    """
    by_signal = {row["signal"]: row for row in rows}
    stops, notes = [], []
    oracle = by_signal.get("oracle")
    if oracle is None or not oracle.get("ci95"):
        stops.append("①(정답) 결과가 없다 - 판정할 수 없다")
    else:
        lo, hi = oracle["ci95"]
        if hi < RULE_CI[0]:
            stops.append(f"① {oracle['avoid_rate']} [{lo}, {hi}]이 사람 규칙 "
                         f"[{RULE_CI[0]}, {RULE_CI[1]}]보다 **아래로 비중첩**이다")
        elif lo > RULE_CI[1]:
            notes.append(f"① [{lo}, {hi}]이 사람 규칙보다 위로 비중첩이다 (중단 조건은 아니다)")
        else:
            notes.append(f"① [{lo}, {hi}]이 사람 규칙 구간과 겹친다")
    for signal, gate_ci in GATE_FLOOR_CI.items():
        row = by_signal.get(signal)
        if row is None or not row.get("ci95"):
            continue
        lo, hi = row["ci95"]
        if lo > gate_ci[1]:
            stops.append(f"{signal} {row['avoid_rate']} [{lo}, {hi}]이 관문 하한 "
                         f"[{gate_ci[0]}, {gate_ci[1]}]보다 **위로 비중첩**이다")
        else:
            notes.append(f"{signal} [{lo}, {hi}]은 관문 하한 구간과 겹친다")
    # D99 순위 확인: 높은 쪽 하한이 바뀌면 명부 가정이 흔들린다 - 보고에 적는다
    alarm, silent = by_signal.get("constant_alarm"), by_signal.get("constant_silent")
    higher = None
    if alarm and silent and alarm.get("avoid_rate") is not None \
            and silent.get("avoid_rate") is not None:
        higher = ("constant_alarm" if alarm["avoid_rate"] > silent["avoid_rate"]
                  else "constant_silent")
        if higher != "constant_silent":
            notes.append("D99의 '높은 쪽 하한'이 ⑤a로 뒤집혔다 - 뒤 시드의 하한 선택을 "
                         "사용자가 결정해야 한다 (명부를 임의로 바꾸지 않는다)")
    return {"continue": not stops, "stops": stops, "notes": notes,
            "higher_floor": higher, "rule_ci": list(RULE_CI),
            "gate_floor_ci": {k: list(v) for k, v in GATE_FLOOR_CI.items()},
            "rows": rows, "checked_at": now()}


# ------------------------------------------------------------------ #
# 상태 파일
# ------------------------------------------------------------------ #
def load_state() -> dict | None:
    if not STATE_PATH.is_file():
        return None
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = now()
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    tmp.replace(STATE_PATH)




def _selection_fields(out_path) -> dict:
    """보고서에서 체크포인트 선택·RL 기여를 읽는다 (붕괴 판정의 재료, D191).

    파일이 없으면 **비워 둔다** - 0으로 메우면 붕괴가 아닌 회를 붕괴로 셀 수 있다.
    """
    from pathlib import Path as _P

    if not out_path or not _P(out_path).is_file():
        return {}
    from scripts import f3_seed_table as st

    row = st.seed_row(json.loads(_P(out_path).read_text(encoding="utf-8")))
    return {k: row[k] for k in ("selected_iteration", "collapsed", "rl_reward_delta")}


def stage2_midgate_verdict(rows: list[dict], *,
                           floor_ci=GATE_FLOOR_CI["constant_silent"]) -> dict:
    """2단계 중간 관문 (D192, 43절에 등록한 조건 **둘**).

    `midgate_verdict`를 쓰면 안 되는 이유 `[확실]` (2026-10-23 결함): 그것은 본 학습
    1단계용이라 **①(정답) 줄을 요구**한다. 2단계 묶음 1에는 ①이 없다 - 시드 1의 ①은
    재판정에서 같은 설정으로 이미 돌아 명부에서 제외했기 때문이다(규칙 4). 그래서
    "판정할 수 없다"가 멈춤 사유로 올라가 `continue=False`가 됐다 - **등록한 조건과
    무관한 결과**다.

    등록한 조건 (둘 중 하나라도 걸리면 `continue=False`):

    1. **⑥의 회피율 구간이 ⑤b 하한 구간과 겹친다** → 신호가 아무것도 주지 못한다.
    2. **붕괴율이 5회 중 3회 이상** → 분산이 결론을 만들지 못한다.

    어느 쪽도 설정을 바꾸지 않고 사용자 결정을 받는다.
    """
    from scripts import f3_seed_table as st

    surrogate = [r for r in rows if str(r.get("signal", "")).startswith("surrogate_")]
    stops, notes = [], []
    gf = next((r for r in surrogate if r.get("signal") == "surrogate_circuit_gf"), None)
    if gf is None or not gf.get("ci95"):
        stops.append("⑥(GF) 결과가 없다 - 조건 1을 판정할 수 없다")
    else:
        lo, hi = gf["ci95"]
        if not (floor_ci[0] > hi or lo > floor_ci[1]):
            stops.append(f"⑥ {gf['avoid_rate']} [{lo}, {hi}]이 ⑤b 하한 "
                         f"[{floor_ci[0]}, {floor_ci[1]}]과 **겹친다**")
        else:
            notes.append(f"⑥ [{lo}, {hi}]은 ⑤b 하한과 비중첩이다 (조건 1 통과)")
    collapse = st.collapse_rate(surrogate)
    if collapse["n_seeds"] and collapse["n_collapsed"] >= 3:
        stops.append(f"붕괴율 {collapse['n_collapsed']}/{collapse['n_seeds']} "
                     f"(3 이상) - 분산이 결론을 만들지 못한다")
    else:
        notes.append(f"붕괴율 {collapse['n_collapsed']}/{collapse['n_seeds']} "
                     f"(3 미만, 조건 2 통과)")
    return {"registered": "D192", "continue": not stops, "stops": stops,
            "notes": notes, "collapse": collapse,
            "rows": [{k: r.get(k) for k in ("signal", "seed", "avoid_rate", "ci95",
                                            "selected_iteration", "collapsed",
                                            "rl_reward_delta")} for r in rows],
            "floor_ci95": list(floor_ci),
            "note": "조건 둘은 43절에 **실행 전** 등록했다. 멈추면 설정을 바꾸지 않는다"}


def new_state(roster_name: str = "main", **kwargs) -> dict:
    """명부별 상태 파일의 초기값. `main`은 지금까지와 같다."""
    if roster_name in ("sweep", "sweepmse"):
        chosen = kwargs.get("weights")
        weights = ([float(x) for x in str(chosen).split(",") if x] if chosen
                   else SWEEP_WEIGHTS)
        roster = build_sweep_roster(weights, tag=roster_name)
        form = "연속식 ‖μ(s)+μ(M(s))‖²" if roster_name == "sweepmse" else "이산 KL"
        note = (f"D171·D182 가중치 쓸기 ({form}): ① × 대칭 손실 "
                "{0.01·0.1·1.0} × 시드 1. 고르는 규칙은 `f3_select.pick`"
                "(검증 균형 → 보상)이고 통과가 없으면 고르지 않는다")
        registered = "D182" if roster_name == "sweepmse" else "D171"
    elif roster_name == "stage2":
        roster = build_stage2_roster(float(kwargs.get("weight") or 0.01))
        note = ("D192 본 실험 2단계 (사용자 승인 2026-10-23): ②③④⑥⑦ × 시드 5 + "
                "① · ⑤b 남은 시드 + ⑤a 1회. 대리 표는 폐루프 기록"
                f"({STAGE2_RECORDS})이고 가중치는 0.01 고정(D186). 주 분석은 "
                "시드 단위(D191)다. 묶음 1 뒤 자동 일시정지한다")
        registered = "D192"
    elif roster_name == "rejudge":
        roster = build_rejudge_roster(float(kwargs["weight"]))
        note = ("D168·D171 재판정: 고른 가중치로 ⑤b 1회 + ① 남은 시드 2개 "
                "(시드 1의 ①은 쓸기에서 같은 설정으로 이미 돌았다)")
        registered = "D168"
    else:
        roster = build_roster()
        note = "설정은 관문 8차 그대로. test 분할은 열지 않는다"
        registered = "D156"
    return {"stage": f"f3_{roster_name}_batch", "registered": registered,
            "roster_name": roster_name, "created_at": now(),
            "train_flags": list(TRAIN_FLAGS), "log_suffix": LOG_SUFFIX,
            "roster": roster, "paused": None, "midgate_approved": None,
            "correction_flags": (list(CORRECTION_FLAGS) if roster_name != "main"
                                 else None),
            "note": note}


#: 더 돌리지 않는 상태 - `done`은 끝난 것, `cancelled`는 **쓰지 않기로 한 것**이다
FINISHED = ("done", "cancelled")


def next_run(state: dict) -> dict | None:
    for run in state["roster"]:
        if run["status"] not in FINISHED:
            return run
    return None


def cancel_runs(state: dict, names, reason: str) -> list[str]:
    """그 회들을 **취소**로 표시한다 (지우지 않는다 - 규칙 5: 경위를 남긴다).

    취소된 회는 `--continue`에서도 다시 돌지 않는다. 이미 남은 체크포인트·부분 곡선은
    지우지 않고 `[탐색]`으로 남긴다.
    """
    wanted = {str(n) for n in names}
    touched = []
    for run in state["roster"]:
        if run["run"] in wanted:
            run["status"] = "cancelled"
            run["cancelled_reason"] = str(reason)
            run["cancelled_at"] = now()
            touched.append(run["run"])
    return touched


def append_progress(line: str) -> None:
    """`docs/progress.md`에 한 줄 (실패해도 학습을 멈추지 않는다)."""
    try:
        with PROGRESS_PATH.open("a", encoding="utf-8") as handle:
            handle.write(line.rstrip() + "\n")
    except Exception as error:                              # noqa: BLE001
        print(f"[batch] progress.md 기록 실패: {error}", flush=True)


def progress_row(what: str, detail: str) -> str:
    today = datetime.now().strftime("%Y-%m-%d")
    return f"| {today} | {what} | (배치 실행 중) | {detail} |"


# ------------------------------------------------------------------ #
# 실행
# ------------------------------------------------------------------ #
def execute(run: dict, state: dict) -> bool:
    """한 회를 돌린다. 끝나면 True (성공), 실패면 False."""
    log_path = PROJECT_ROOT / run["log"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = str(run.get("log_suffix") or LOG_SUFFIX)
    log_dir = PROJECT_ROOT / "runs" / f"f3_{run['signal']}_seed{run['seed']}{suffix}"
    has_checkpoint = any(log_dir.glob("model_*.pt")) if log_dir.is_dir() else False
    cmd = train_command(run, resume=has_checkpoint)
    run["status"] = "running"
    run["attempts"] = int(run["attempts"]) + 1
    run["started_at"] = now()
    run["command"] = " ".join(cmd)
    run["resumed"] = has_checkpoint
    save_state(state)
    print(f"[batch] {run['run']} 시작 (시도 {run['attempts']}"
          + (", 재개" if has_checkpoint else "") + f") -> {run['log']}", flush=True)
    environment = dict(os.environ)
    environment["OMNI_KIT_ACCEPT_EULA"] = "yes"
    environment.pop("PYTHONPATH", None)
    started = time.monotonic()
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n=== {run['run']} 시도 {run['attempts']} {now()}\n")
        handle.write(f"$ {' '.join(cmd)}\n")
        handle.flush()
        code = subprocess.call(cmd, cwd=str(PROJECT_ROOT), stdout=handle,
                               stderr=subprocess.STDOUT, env=environment)
    run["exit_code"] = int(code)
    run["ended_at"] = now()
    run["wall_minutes"] = round((time.monotonic() - started) / 60.0, 2)
    metrics = read_metrics(run["out"])
    if code == 0 and metrics and metrics.get("avoid_rate") is not None:
        run["status"] = "done"
        run["metrics"] = metrics
        print(f"[batch] {run['run']} 끝: 회피 {metrics['avoid_rate']} "
              f"{metrics['ci95']} | 보상 {metrics['reward_mean']} | "
              f"모방 직후 분포 std {metrics['action_std_after_imitation']} / "
              f"환경 간 퍼짐 {metrics['action_mean_spread_after_imitation']} | "
              f"{run['wall_minutes']}분", flush=True)
        save_state(state)
        return True
    run["status"] = "failed"
    run["metrics"] = metrics
    print(f"[batch] {run['run']} 실패 (exit {code})", flush=True)
    save_state(state)
    return False


def pause(state: dict, why: str, detail: str = "") -> None:
    state["paused"] = {"why": why, "detail": detail, "at": now()}
    save_state(state)
    print(f"[batch] 일시정지: {why} {detail}", flush=True)


def loop(state: dict) -> int:                               # noqa: C901
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        if STOP_PATH.is_file():
            STOP_PATH.unlink()
            pause(state, "사용자 중지", "`--stop`을 보았다. `--continue`로 이어 돌린다")
            return 0
        run = next_run(state)
        if run is None:
            state["paused"] = None
            state["finished_at"] = now()
            save_state(state)
            done = [r for r in state["roster"] if r["status"] == "done"]
            append_progress(progress_row(
                "본 학습 ①·⑤ 배치 완료 (D156)",
                f"{len(done)}회 전부 완료. 결과는 `reports/f3_main_*.json`, "
                f"상태는 `runs/f3_main/state.json`"))
            print("[batch] 명부를 다 돌았다", flush=True)
            return 0
        # 중간 관문: 시드 1 묶음이 끝나야 bundle 2 이후로 간다
        if (state.get("roster_name", "main") in ("main", "stage2")
                and run["bundle"] >= 2
                and not (state.get("midgate_approved") or {}).get("at")):
            first = [r for r in state["roster"] if r["bundle"] == 1]
            if all(r["status"] == "done" for r in first):
                rows = [{"signal": r["signal"], "seed": r["seed"], **(r["metrics"] or {})}
                        for r in first]
                # 명부마다 **등록된 조건**이 다르다 (2026-10-23 결함: 2단계에
                # main의 판정이 적용돼 "①이 없다"가 멈춤 사유로 올라갔다)
                if state.get("roster_name") == "stage2":
                    rows = [{**(r.get("metrics") or {}), "signal": r["signal"],
                             "seed": r["seed"],
                             **_selection_fields(r.get("out"))} for r in first]
                    verdict = stage2_midgate_verdict(rows)
                else:
                    verdict = midgate_verdict(rows)
                MIDGATE_PATH.write_text(
                    json.dumps(verdict, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
                summary = " / ".join(f"{r['signal']} {r.get('avoid_rate')}" for r in rows)
                append_progress(progress_row(
                    "본 학습 중간 관문 - 시드 1 묶음 완료 (D156)",
                    f"{summary}. 판정 **{'계속 가능' if verdict['continue'] else '중단'}**"
                    f"{' - ' + '; '.join(verdict['stops']) if verdict['stops'] else ''}. "
                    f"보고: `runs/f3_main/midgate.json`. 계속은 사용자 승인 사항"))
                pause(state, "중간 관문",
                      f"판정 continue={verdict['continue']}. "
                      f"보고 runs/f3_main/midgate.json")
                return 0
            pause(state, "시드 1 묶음이 끝나지 않았다", "실패한 회를 고친 뒤 이어 돌린다")
            return 0
        if run["status"] == "failed" and int(run["attempts"]) >= MAX_ATTEMPTS:
            pause(state, f"{run['run']} 두 번 실패",
                  "원인을 고친 뒤 `--continue` (상태 파일에서 그 회를 pending으로 되돌린다)")
            return 1
        if not execute(run, state):
            if int(run["attempts"]) >= MAX_ATTEMPTS:
                pause(state, f"{run['run']} 두 번 실패", f"로그 {run['log']}")
                return 1
            print(f"[batch] {run['run']}을 재개로 한 번 더 시도한다", flush=True)
            continue
        bundle_runs = [r for r in state["roster"] if r["bundle"] == run["bundle"]]
        if all(r["status"] == "done" for r in bundle_runs) and run["bundle"] >= 2:
            summary = " / ".join(
                f"{r['signal']} {(r.get('metrics') or {}).get('avoid_rate')}"
                for r in bundle_runs)
            append_progress(progress_row(
                f"본 학습 시드 {run['bundle']} 묶음 완료 (D156)", summary))
    return 0


def print_status(state: dict) -> None:
    print(f"상태 파일 {STATE_PATH} (갱신 {state.get('updated_at')})")
    if state.get("paused"):
        print(f"**일시정지**: {state['paused']}")
    if state.get("midgate_approved"):
        print(f"중간 관문 승인: {state['midgate_approved']}")
    print(f"{'회':<28} {'묶음':>4} {'상태':<9} {'회피':>8} {'구간':>20} {'분':>7}")
    for run in state["roster"]:
        metrics = run.get("metrics") or {}
        ci = metrics.get("ci95")
        print(f"{run['run']:<28} {run['bundle']:>4} {run['status']:<9} "
              f"{str(metrics.get('avoid_rate', '-')):>8} "
              f"{str(ci if ci else '-'):>20} "
              f"{str(run.get('wall_minutes', '-')):>7}")
    done = sum(1 for r in state["roster"] if r["status"] == "done")
    print(f"완료 {done}/{len(state['roster'])}")


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="본 학습 배치 (①·⑤, D156)")
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--start", action="store_true", help="명부를 새로 만들고 띄운다")
    group.add_argument("--continue", dest="continue_", action="store_true",
                       help="멈춘 지점부터 이어 돌린다 (중간 관문 승인도 이것으로 한다)")
    group.add_argument("--status", action="store_true", help="상태만 출력")
    group.add_argument("--stop", action="store_true", help="이번 회가 끝나면 멈춘다")
    parser.add_argument("--force-continue", dest="force", default=None,
                        help="중간 관문이 '중단'인데도 계속할 때 **이유를 적는다**")
    parser.add_argument("--retry-failed", dest="retry_failed", action="store_true",
                        help="실패한 회를 pending으로 되돌린다")
    parser.add_argument("--cancel", default=None,
                        help="쉼표로 구분한 회 이름을 **취소**로 표시한다 "
                             "(다시 돌지 않는다). --reason을 함께 적는다")
    parser.add_argument("--reason", default=None, help="--cancel의 경위")
    parser.add_argument("--roster", default="main",
                        help=f"명부 {ROSTER_NAMES} (main = 본 학습 1단계)")
    parser.add_argument("--weight", type=float, default=None,
                        help="--roster rejudge에서 쓸 대칭 손실 가중치")
    parser.add_argument("--weights", default=None,
                        help="--roster sweep의 가중치 목록 (기본값은 D171의 셋)")
    args = parser.parse_args(argv)
    if not (args.start or args.continue_ or args.status or args.stop or args.cancel):
        parser.error("--start · --continue · --status · --stop · --cancel 중 하나가 필요하다")
    use_roster(str(args.roster))

    if args.stop:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        STOP_PATH.write_text(now() + "\n", encoding="utf-8")
        print(f"[batch] 중지 요청을 남겼다 ({STOP_PATH}). 돌고 있는 회가 끝나면 멈춘다.")
        print("        지금 당장 끊으려면: pkill -f 'f3_train.py --signal' "
              "(체크포인트에서 재개된다)")
        return 0

    state = load_state()
    if args.cancel:
        if state is None:
            print("상태 파일이 없다")
            return 1
        if not args.reason:
            print("--cancel에는 --reason이 필요하다 (경위를 남긴다)")
            return 2
        touched = cancel_runs(state, [x for x in args.cancel.split(",") if x],
                              args.reason)
        save_state(state)
        print(f"취소: {', '.join(touched) or '(해당 없음)'} — {args.reason}")
        return 0
    if args.status:
        if state is None:
            print("상태 파일이 없다 - 아직 띄우지 않았다")
            return 1
        print_status(state)
        return 0

    if args.start:
        if state is not None and next_run(state) is not None:
            print(f"이미 명부가 있다 ({STATE_PATH}). 이어 돌리려면 --continue")
            return 1
        if str(args.roster) == "rejudge" and args.weight is None:
            print("--roster rejudge에는 --weight가 필요하다 (쓸기에서 고른 가중치)")
            return 2
        state = new_state(str(args.roster), weight=args.weight,
                          weights=args.weights)
        save_state(state)
        append_progress(progress_row(
            "본 학습 ①·⑤ 배치 시작 (D156)",
            f"{len(state['roster'])}회(시드 1은 ①·⑤a·⑤b, 시드 2~5는 ①·⑤b) · 설정은 "
            f"관문 8차 그대로 · 체크포인트 100 it · 시드 1 묶음 뒤 **자동 일시정지**"))
    else:
        if state is None:
            print("상태 파일이 없다 - 먼저 --start")
            return 1
        if args.retry_failed:
            for run in state["roster"]:
                if run["status"] == "failed":
                    run["status"], run["attempts"] = "pending", 0
        paused = state.get("paused") or {}
        if paused.get("why") == "중간 관문":
            verdict = (json.loads(MIDGATE_PATH.read_text(encoding="utf-8"))
                       if MIDGATE_PATH.is_file() else {})
            if not verdict.get("continue") and not args.force:
                print("중간 관문 판정이 **중단**이다. 근거:")
                for stop in verdict.get("stops", []):
                    print(f"  - {stop}")
                print("계속하려면 --force-continue '<이유>'를 적어야 한다 "
                      "(이유는 상태 파일에 남는다)")
                return 2
            state["midgate_approved"] = {"at": now(), "by": "사용자 --continue",
                                         "verdict_continue": bool(verdict.get("continue")),
                                         "override_reason": args.force}
        state["paused"] = None
        save_state(state)
    return loop(state)


if __name__ == "__main__":
    raise SystemExit(main())
