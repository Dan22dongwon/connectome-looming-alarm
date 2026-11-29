"""그림 ③ E0 ROC/AUC: 여섯 모델의 ROC와 고정 헛경보 작동점. 입력은 results/e0/ 만."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAME = "fig03_e0_roc"
LABELS = {"connectome_pathB": "커넥톰 (경로 B)", "ttc": "TTC", "ttc_window": "TTC 중계",
          "ttc_integrator": "TTC 적분", "lplc2_functional": "LPLC2 기능 모사",
          "learned": "학습 기준선"}
COLOUR = {"connectome_pathB": common.COLOURS["circuit_pattern"], "ttc": "#8c564b",
          "ttc_window": "#ff7f0e", "ttc_integrator": "#2ca02c",
          "lplc2_functional": common.COLOURS["engineered"], "learned": "#7f7f7f"}


def main() -> int:
    common.style()
    import matplotlib.pyplot as plt

    inputs = common.Inputs()
    roc = inputs.json("e0/roc_dev.json")
    fixed = inputs.csv("e0/fixed_fa_dev.csv")
    fig, (ax_roc, ax_auc) = plt.subplots(
        1, 2, figsize=(7.8, 3.6), gridspec_kw={"width_ratios": [1.5, 1.0]},
        layout="constrained")
    if roc is None:
        for ax in (ax_roc, ax_auc):
            common.pending_panel(ax)
        common.save(fig, NAME, caption="E0 ROC (결과 대기)", inputs=inputs)
        return 0

    auc = roc["auc_envelope"]
    for model in sorted(auc, key=lambda m: -auc[m]):
        curve = roc["curves"].get(model) or []
        points = sorted(((p["false_alarm_rate"], p["hit_rate"]) for p in curve))
        if not points:
            continue
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        ax_roc.plot(xs, ys, color=COLOUR.get(model, "#333333"), lw=1.6,
                    label=f"{LABELS.get(model, model)} (AUC {auc[model]:.3f})")
    ax_roc.plot([0, 1], [0, 1], color="#cccccc", lw=0.8, ls="--")
    for target in roc.get("fa_targets", []):
        ax_roc.axvline(target, color="#dddddd", lw=0.8, zorder=0)
    ax_roc.set_xlabel("헛경보율 (비접근 클립)")
    ax_roc.set_ylabel("적중률 (접근 클립)")
    ax_roc.set_title(f"E0 ROC · dev {roc['split']} · 인코더 {roc['encoder_version']}")
    ax_roc.legend(loc="lower right")
    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1.02)

    order = sorted(auc, key=lambda m: auc[m])
    ax_auc.barh([LABELS.get(m, m) for m in order], [auc[m] for m in order],
                color=[COLOUR.get(m, "#333333") for m in order], height=0.6)
    ax_auc.axvline(0.5, color="#cccccc", lw=0.8, ls="--")
    ax_auc.set_xlim(0.5, 1.0)
    ax_auc.set_xlabel("AUC")
    ax_auc.set_title("AUC (dev)")
    for index, model in enumerate(order):
        ax_auc.text(auc[model] + 0.004, index, f"{auc[model]:.3f}", va="center", fontsize=8)

    note = ""
    if fixed:
        targets = sorted({row["fa_target"] for row in fixed})
        note = f"고정 헛경보 작동점 {', '.join(targets)} 은 results/e0/fixed_fa_dev.csv"
    common.save(fig, NAME,
                caption=("E0 dev ROC와 AUC. 커넥톰 경로 B가 최하위이고 적분 대조가 "
                         "가장 높다 (판정 없음, H2 부정적 결과의 근거)"),
                inputs=inputs, note=note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
