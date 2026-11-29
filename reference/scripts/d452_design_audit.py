"""D452 실행 전 감사 (CPU): 거울 짝 · 좌우 분포 동등 · 실행 전역값 · pose1 비대칭 · 거울 짝 설계 검정력(효과 ½ 기준)."""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import f4_d452_plan as mp   # noqa: E402
import f4_v3_plan as vp     # noqa: E402
from d451_h1h2_power import cells, shrink_delta   # noqa: E402


def power_mirror(pr, n_pairs=96, sims=20000, crit=2.277, seed=20261453):
    """D_m = δ_R − δ_L, 좌우 독립 추출(보수 - 거울 상관이 있으면 분산이 줄어 힘이 는다). 스튜던트화 ≈ t, Holm 첫 단계 α/2."""
    rng = np.random.default_rng(seed)
    vals = np.array([0, -1, 1, 0])
    dl = vals[rng.choice(4, (sims, n_pairs), p=pr["left"])]
    dr = vals[rng.choice(4, (sims, n_pairs), p=pr["right"])]
    D = dr - dl
    sd = D.std(1, ddof=1)
    t = np.where(sd > 0, D.mean(1) / (sd / np.sqrt(n_pairs)), 0)
    return float(np.mean(np.abs(t) >= crit))


def main():
    plans = mp.all_plans()
    flat = [x for pl in plans for x in pl]
    L = [x for x in flat if x["side"] == "left"]
    R = [x for x in flat if x["side"] == "right"]
    out = {"problems": mp.plan_problems(plans), "pairs": len({x["pair"] for x in flat}), "conditions": len(flat),
           "mirror_identity": {
               "abs_bearing_equal": sorted(abs(x["bearing_deg"]) for x in L) == sorted(abs(x["bearing_deg"]) for x in R),
               "launch_steps_equal": sorted(x["launch_step"] for x in L) == sorted(x["launch_step"] for x in R),
               "abs_aim_equal": {abs(x["aim_dy_m"]) for x in flat} == {mp.AIM_M},
               "strata_counts_left_right": [[sum(1 for x in S if x["stratum"] == s) for s in range(3)] for S in (L, R)]},
           "run_globals_same_both_sides": {"distance_m": vp.DISTANCE_M, "speed_m_s": vp.SPEED_M_S, "ball_radius_m": 0.12,
                                           "episode_s": vp.EPISODE_S, "init_pose": "pose1 (모든 환경 같은 관절 값)",
                                           "note": "실행 전역값이라 좌우가 정의상 같다"},
           "bearing_abs_quantiles": np.quantile([x["bearing_deg"] for x in L], [0, .25, .5, .75, 1]).round(3).tolist(),
           "launch_s_quantiles": np.quantile([x["launch_step"] * vp.POLICY_DT_S for x in L], [0, .5, 1]).tolist()}
    pose = json.loads((ROOT / "reports/f4/f4_init_pose_single_reset.json").read_text())["pose"]
    jp = pose["joint_pos"]
    q = pose["root_quat_yaw_dropped"]
    roll = np.degrees(np.arctan2(2 * (q[3] * q[0] + q[1] * q[2]), 1 - 2 * (q[0] ** 2 + q[1] ** 2)))
    cam = yaml.safe_load((ROOT / "configs/F4_gf_r0clip.yaml").read_text())["camera"]
    out["asymmetries_in_setup"] = {
        "torso_joint_yaw_deg": float(np.degrees(jp["torso_joint"])),
        "hip_yaw_left_right_rad": [jp["left_hip_yaw_joint"], jp["right_hip_yaw_joint"]],
        "hip_roll_left_right_rad": [jp["left_hip_roll_joint"], jp["right_hip_roll_joint"]],
        "ankle_roll_left_right_rad": [jp["left_ankle_roll_joint"], jp["right_ankle_roll_joint"]],
        "root_roll_deg": float(roll), "camera_offset_y_m": cam["offset_m"][1],
        "parked_ball_local": "(50, 50, 0.12) - 거리 70.7 m, 카메라 원거리 절단 60 m 밖",
        "note": ("[확실] 공 궤적은 발사 순간 머리 방향 기준으로 거울 대칭이지만, 몸(pose1)은 대칭이 아니다 - 머리가 골반보다 약 −2.95° "
                 "돌아 있고 엉덩이 · 발목 roll이 좌우 다르다. 이 비대칭은 세 감지기에 같으므로 '감지기 × 방향' 상호작용은 감지기 차이에서만 "
                 "생기지만, 몸 비대칭과 감지기 경보 시각의 상호작용(예: 한쪽 회피가 더 어려워 늦은 경보가 그쪽에서 더 손해)은 상호작용에 섞일 수 있다")}
    out["exchangeability"] = ("짝 안 좌우 라벨 교환(D_m 부호 뒤집기)만 쓴다 - 짝을 깨는 전체 순열은 쓰지 않는다. 귀무 '짝 안에서 δ(왼) · δ(오) 교환가능'은 "
                              "거울 궤적 · 같은 전역 조건 · 같은 계획을 세 감지기에 주는 설계로 뒷받침된다. 공통 몸 비대칭은 δ(감지기 차)에서 상쇄된다. "
                              "평균만 같은 약한 귀무에는 스튜던트화 통계량으로 점근 유효성을 확보한다")
    pw = {}
    for name, (a, b) in {"H1": ("G0", "TTC_d321"), "H2": ("G0", "G1sym")}.items():
        pr = cells(a, b)
        pw[name] = {lab: power_mirror(P) for lab, P in (("as_D450", pr), ("half", shrink_delta(pr, 0.5)), ("quarter", shrink_delta(pr, 0.25)))}
    out["power_96_pairs_holm_first_step"] = pw
    out["gpu_estimate_s"] = {"per_block": 67 + 67 + 40, "blocks": 6, "startup_gates": 100, "total": 6 * 174 + 100,
                             "total_h": (6 * 174 + 100) / 3600, "cap_h": 0.40}
    (ROOT / "reports/d452/design_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
