"""D450 E - 256쌍 설계 감사 (GPU 전, CPU): 궤적 다양성 · 장면 유형 반복 · 분포 · 옛 설계 대비 · 장면별 상관 · 유효 표본 · 군집 고려 검정력."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import f4_d443_plan as dp   # noqa: E402
import f4_d450_plan as cp   # noqa: E402
from d449_power import exact_power, pairs   # noqa: E402
from d449_repeat_structure import RUNS, avoid_by_env, icc_binary   # noqa: E402


def q(a):
    return np.quantile(a, [0, .25, .5, .75, 1]).round(3).tolist()


def main():
    plans = cp.all_plans()
    flat = [x for pl in plans for x in pl]
    traj = [cp.nominal_trajectory(x) for x in flat]
    out = {"problems": cp.plan_problems(plans)}
    # 1 · 2 서로 다른 궤적 · 유형 반복
    keys = {(x["bearing_deg"], x["aim_dy_m"], x["launch_step"]) for x in flat}
    types = {}
    for x in flat:
        types[x["type"]] = types.get(x["type"], 0) + 1
    out["1_distinct_trajectories"] = len(keys)
    out["1_distinct_bearings"] = len({x["bearing_deg"] for x in flat})
    out["1_distinct_launch_steps"] = len({x["launch_step"] for x in flat})
    out["2_types"] = dict(sorted(types.items()))
    out["2_n_types"] = len(types)
    # 3 분포
    out["3_distribution"] = {
        "bearing_abs_deg": q([abs(x["bearing_deg"]) for x in flat]),
        "start_y_m": q([t["start_xy"][1] for t in traj]), "start_x_m": q([t["start_xy"][0] for t in traj]),
        "approach_deg": q([t["approach_deg"] for t in traj]),
        "target_y_m": sorted({t["target_xy"][1] for t in traj}),
        "speed_m_s": sorted({round(float(np.hypot(*t["velocity_xy"])), 6) for t in traj}),
        "launch_s": q([t["launch_s"] for t in traj]),
        "left_right": [sum(x["side"] == "left" for x in flat), sum(x["side"] == "right" for x in flat)],
        "frontal": sum(x["frontal"] for x in flat)}
    # 4 옛 설계와 비교 (같은 씨로 옛 계획 8블록이면?)
    old = [x for _ in range(cp.N_BLOCKS) for x in dp.plan(0.15, 32, cp.SEED)]
    out["4_vs_old"] = {"old_distinct_trajectories_8_blocks_same_seed": len({(x["bearing_deg"], x["aim_dy_m"], x["launch_step"]) for x in old}),
                       "old_distinct_bearings": len({x["bearing_deg"] for x in old}),
                       "new_distinct_trajectories": len(keys), "new_distinct_bearings": out["1_distinct_bearings"],
                       "note": "물리 조건 중 거리 · 속도 · 조준 크기는 등록대로 고정 - 다양해지는 축은 접근 방위(연속) · 발사 시각 · 조준 부호다"}
    # 5 장면별 상관 (옛 고정 장면 · 탐색 실행) - G0 네 실행 · 유형 단위
    mats, types_old = [], []
    for run, path in RUNS.items():
        a, p = avoid_by_env(path, "gf_G0_0.15")
        mats.append([a[e] for e in range(32)])
        types_old = [f"{'L' if p[e]['bearing_deg'] > 0 else 'R'}{abs(p[e]['bearing_deg'])}{'+' if p[e]['aim_dy_m'] > 0 else '-'}" for e in range(32)]
    mat = np.array(mats, float).T
    by_type = {}
    for e, t in enumerate(types_old):
        by_type.setdefault(t, []).extend(mat[e].tolist())
    sizes = [len(v) for v in by_type.values()]
    tmat_mean = {t: float(np.mean(v)) for t, v in sorted(by_type.items())}
    # 유형 ICC (일원 분산분석, 불균형 → 평균 군집 크기)
    allv = np.concatenate([np.array(v) for v in by_type.values()])
    g = allv.mean()
    k0 = (len(allv) - sum(s * s for s in sizes) / len(allv)) / (len(sizes) - 1)
    msb = sum(len(v) * (np.mean(v) - g) ** 2 for v in by_type.values()) / (len(sizes) - 1)
    msw = sum(((np.array(v) - np.mean(v)) ** 2).sum() for v in by_type.values()) / (len(allv) - len(sizes))
    icc_type = (msb - msw) / (msb + (k0 - 1) * msw)
    out["5_scene_correlation"] = {"G0_icc_env_4runs": float(icc_binary(mat)), "G0_icc_type": float(icc_type),
                                  "G0_avoid_by_old_type": tmat_mean,
                                  "note": "G0의 회피는 쪽(좌우)과 방위에 강하게 묶인다 - 좌 접근은 거의 다 피하고 우 접근은 자주 맞는다(해독기 좌우 치우침, D442)"}
    # 6 · 7 표본 수와 검정력
    pr = pairs("reports/d447/diag_main.json") + pairs("reports/d448/diag_main.json")
    disc = sum(1 for g_, t in pr if g_ != t)
    n_types = out["2_n_types"]
    m = 256 / n_types
    de_type = 1 + (m - 1) * icc_type
    post = beta(disc + 1, len(pr) - disc + 1)
    grid = np.linspace(0.2, 0.85, 27)
    w = post.pdf(grid)
    w /= w.sum()
    pw = {pd_: exact_power(256, pd_, 0.15) for pd_ in grid}
    assurance = float(sum(wi * (pw[p_] or 0.0) for wi, p_ in zip(w, grid)))
    neff_type = 256 / de_type
    out["6_sample_size"] = {
        "nominal_pairs": 256, "independent_trajectory_draws": len(keys),
        "inference_target": "사전 정의한 궤적 분포(층화 연속 방위 × 발사 시각, 거리 6 m · 10 m/s · 조준 0.15 m 고정)",
        "within_target_effective_n": 256,
        "within_target_note": "층(유형)은 설계로 고정된 층화 변수이고 그 안에서 궤적을 독립 추출하므로, 이 분포에 대한 추론의 단위는 쌍이다. 남는 의존 원천은 블록(시간 순서 · 작업자 상태)과 환경 번호 - 민감도 분석으로 본다",
        "beyond_target_types_as_random": {"n_types": n_types, "mean_pairs_per_type": m, "icc_type_from_old": float(icc_type),
                                          "design_effect": float(de_type), "effective_n": float(neff_type),
                                          "note": "유형 자체를 더 넓은 모집단의 표본으로 보면(다른 방위 · 거리 · 속도로 일반화) 유효 표본은 이만큼으로 줄고 그런 주장은 하지 않는다"}}
    out["7_power"] = {"exploratory_discordance": {"pairs": len(pr), "discordant": disc, "cp95": [float(beta.ppf(.025, disc, len(pr) - disc + 1)), float(beta.ppf(.975, disc + 1, len(pr) - disc))]},
                      "exact_power_256_delta015": {f"{p_:.3f}": pw[p_] for p_ in grid if abs(round(p_ * 40) - p_ * 40) < 1e-9 or True},
                      "assurance_256_delta015": assurance,
                      "power_types_as_clusters_delta015_pd053": exact_power(int(neff_type), disc / len(pr), 0.15),
                      "power_256_delta010_pd053": exact_power(256, disc / len(pr), 0.10)}
    (ROOT / "reports/d450/design_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    show = {k: v for k, v in out.items() if k not in ("7_power",)}
    print(json.dumps(show, ensure_ascii=False, indent=0)[:3500])
    p7 = out["7_power"]
    print("assurance", round(assurance, 3), "types-as-clusters", p7["power_types_as_clusters_delta015_pd053"], "delta0.10", p7["power_256_delta010_pd053"])
    for p_ in (0.4, 0.5, 0.6, 0.7):
        print(p_, round(exact_power(256, p_, 0.15), 3))


if __name__ == "__main__":
    main()
