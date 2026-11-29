"""등록된 규칙으로 체크포인트를 고른다 (D408 ㄹ). **검증 시드 자료만** 본다.

절차 `[확실]`:

1. 등록 파일(`reports/f4/f4_main_registration.json`)에서 비율·관문·점수 규칙을 읽는다.
2. 시드마다 `runs/f4_main_phase3_seed<시드>/rsl_rl/model_*.pt`에서 **60 %·80 %·100 %**
   자리의 후보를 고른다.
3. 후보마다 `reports/f4_stand_dodge_<label>.json`(검증 시드에서 돈 평가)을 읽어
   **관문 다섯**을 보고, 넘은 것들에 **점수**(네 비율의 합, 분모는 같은 검증 시드의 v5)를
   매긴다.
4. 점수 최소를 고르고 동점이면 더 이른 반복. 넘은 후보가 없으면 **선택 없음**이다.

평가 보고가 없는 후보는 **빠뜨리지 않고** "평가가 없다"로 적는다 (규칙 5).

    env -u PYTHONPATH .venv/bin/python scripts/f4_select.py --list     # 후보만 적는다
    env -u PYTHONPATH .venv/bin/python scripts/f4_select.py --write
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_logic as f4            # noqa: E402

REGISTRATION = PROJECT_ROOT / "reports" / "f4" / "f4_main_registration.json"
OUT = PROJECT_ROOT / "reports" / "f4" / "f4_selection.json"
STEP = re.compile(r"model_(\d+)\.pt$")


def registration() -> dict:
    if not REGISTRATION.is_file():
        raise SystemExit(f"등록 파일이 없다: {REGISTRATION}")
    return json.loads(REGISTRATION.read_text(encoding="utf-8"))


def saved_steps(run_dir: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    for path in (run_dir / "rsl_rl").glob("model_*.pt"):
        match = STEP.search(path.name)
        if match:
            found[int(match.group(1))] = path
    return found


def label_for(seed: int, iteration: int) -> str:
    """검증 평가 보고의 label. 최종 평가와 **이름이 다르다**(자료 분리)."""
    return f"f4m_s{seed}_it{iteration}_val"


def baseline_label(seed: int) -> str:
    return f"v5_val{seed}"


def final_label(seed: int) -> str:
    return f"f4m_s{seed}_final"


def metrics_of(label: str) -> dict | None:
    path = PROJECT_ROOT / "reports" / f"f4_stand_dodge_{label}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("metrics")


def candidates(seed: int, fractions) -> list[dict]:
    run_dir = PROJECT_ROOT / "runs" / f"f4_main_phase3_seed{seed}"
    if not (run_dir / "train.json").is_file():
        return [{"seed": seed, "error": f"학습 기록이 없다: {run_dir}/train.json"}]
    steps = saved_steps(run_dir)
    if not steps:
        return [{"seed": seed, "error": f"저장된 체크포인트가 없다: {run_dir}/rsl_rl"}]
    picked = f4.candidate_iterations(steps, fractions)
    return [{"seed": seed, "iteration": it, "checkpoint": str(steps[it]),
             "label": label_for(seed, it)} for it in picked]


def build(reg: dict) -> dict:
    seeds = [int(s) for s in reg["scope"]["seeds"]]
    fractions = reg["selection"]["candidate_fractions"]
    validation_seed = int(reg["evaluation"]["validation_seed"])
    base_metrics = metrics_of(baseline_label(validation_seed))
    per_seed = {}
    for seed in seeds:
        rows = []
        for entry in candidates(seed, fractions):
            if "error" in entry:
                rows.append(entry)
                continue
            metrics = metrics_of(entry["label"])
            if metrics is None:
                rows.append({**entry, "gates_broken": ["검증 평가가 없다"],
                             "score": None})
                continue
            broken = f4.selection_gates_broken(metrics)
            score = (f4.selection_score(metrics, base_metrics)
                     if base_metrics is not None
                     else {"score": None, "ratios": {},
                           "note": "검증 시드의 v5 기준선이 없다"})
            rows.append({**entry, "gates_broken": broken, "score": score["score"],
                         "ratios": score["ratios"]})
        usable = [r for r in rows if "iteration" in r]
        per_seed[str(seed)] = {
            "candidates": rows,
            "pick": (f4.pick_checkpoint(usable) if usable else
                     {"chosen_iteration": None, "n_candidates": 0, "n_eligible": 0,
                      "rejected": [], "rule": "후보가 없다"}),
        }
    chosen = {s: blk["pick"]["chosen_iteration"] for s, blk in per_seed.items()}
    return {
        "stage": "f4_selection",
        "registered": "D408 ㄹ (관문·점수·동점 규칙)",
        "validation_seed": validation_seed,
        "final_seed": int(reg["evaluation"]["final_seed"]),
        "baseline_label": baseline_label(validation_seed),
        "baseline_present": base_metrics is not None,
        "gates": reg["selection"]["gates"],
        "score_spec": reg["selection"]["score"],
        "per_seed": per_seed,
        "chosen": chosen,
        "n_seeds_with_a_choice": sum(1 for v in chosen.values() if v is not None),
        "final_labels": {s: final_label(int(s)) for s in chosen},
        "note": ("[확실] 선택은 **검증 시드 자료만** 봤다. 최종 보고는 평가 시드에서 "
                 "따로 잰다 (D408 ㄷ). 관문을 넘은 후보가 없는 시드는 '선택 없음'이고 "
                 "관문을 낮추지 않는다"),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="체크포인트 선택 (D408)")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--list", action="store_true",
                        help="후보와 그 평가 label만 적는다 (평가를 돌리기 전에 쓴다)")
    args = parser.parse_args(argv)
    reg = registration()
    if args.list:
        print(f"검증 시드 {reg['evaluation']['validation_seed']} · 기준선 label "
              f"{baseline_label(int(reg['evaluation']['validation_seed']))}")
        for seed in reg["scope"]["seeds"]:
            for entry in candidates(int(seed), reg["selection"]["candidate_fractions"]):
                if "error" in entry:
                    print(f"  시드 {seed}: {entry['error']}")
                else:
                    print(f"  {entry['label']}  <- {entry['checkpoint']}")
        return 0
    payload = build(reg)
    text = json.dumps(payload, indent=1, ensure_ascii=False) + "\n"
    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text, encoding="utf-8")
        print(f"[f4] 선택 -> {OUT}")
    for seed, block in payload["per_seed"].items():
        pick = block["pick"]
        if pick["chosen_iteration"] is None:
            print(f"  시드 {seed}: **선택 없음** (후보 {pick['n_candidates']}개 · "
                  f"관문 통과 {pick['n_eligible']}개)")
            for row in pick["rejected"]:
                print(f"      it{row['iteration']}: {row['gates_broken']}")
        else:
            print(f"  시드 {seed}: it{pick['chosen_iteration']} "
                  f"(점수 {pick['chosen_score']:.4f} · 통과 {pick['n_eligible']}/"
                  f"{pick['n_candidates']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
