"""D451 D - 좌우 상호작용 확인 실험(H1 · H2) 검정력 모의 (CPU). 계획값만 D450에서 가져온다(확인 자료로 쓰지 않음).

검정 (사전등록 초안): 짝 불일치만으로 만든 2 × 2 [쪽 × 어느 감지기가 이겼나]에 Fisher 정확 양측.
  H1: 감지기 G0 · TTC, H2: G0 · G1sym. 정면 띠 밖(|방위| ≥ 5°) 짝만. Holm(2개) α 0.05.
모의: 쪽마다 D450 정면 밖 짝의 네 칸 확률(다항)을 쓰고, (가) 그대로 (나) 상호작용 효과를 절반으로 줄인 보수 시나리오."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from d451_mechanism import episodes   # noqa: E402


def cells(first, second):
    """D450 정면 밖, 쪽별 짝 네 칸 확률 (both, only_first, only_second, neither)."""
    d = json.loads((ROOT / "reports/d450/confirm_main.json").read_text())
    import f4_v3_plan as vp
    A = {}
    for b in d["blocks"]:
        if b.get("kind") != "gf":
            continue
        for r in b["episodes"]:
            for e, (hb, h, p) in enumerate(zip(r["episode_records"]["has_ball"], r["episode_records"]["hit"], r["plan"])):
                if hb and abs(p["bearing_deg"]) >= vp.FRONTAL_DEG:
                    A.setdefault(b["angle"], {})[(b["block"], e)] = (not h, "left" if p["bearing_deg"] > 0 else "right")
    out = {}
    for side in ("left", "right"):
        ks = [k for k in A[first] if A[first][k][1] == side]
        f = np.array([A[first][k][0] for k in ks]); s = np.array([A[second][k][0] for k in ks])
        c = np.array([(f & s).sum(), (f & ~s).sum(), (~f & s).sum(), (~f & ~s).sum()], float)
        out[side] = (c / c.sum()).tolist()
        out[side + "_counts"] = c.tolist()
    return out


def shrink(pr, k=0.5):
    """상호작용을 k배로: 두 쪽의 불일치 방향 몫(only_second / 불일치)을 쪽 평균 쪽으로 당긴다."""
    L, R = np.array(pr["left"]), np.array(pr["right"])
    def share(c):
        return c[2] / (c[1] + c[2])
    m = (share(L) + share(R)) / 2
    out = {}
    for side, c in (("left", L), ("right", R)):
        disc = c[1] + c[2]
        s_new = m + k * (share(c) - m)
        out[side] = [c[0], disc * (1 - s_new), disc * s_new, c[3]]
    return out


def power(pr, n_side, sims=4000, alpha=0.025, seed=20261451):
    from scipy.stats import fisher_exact
    rng = np.random.default_rng(seed)
    rej = 0
    for _ in range(sims):
        L = rng.multinomial(n_side, pr["left"]); R = rng.multinomial(n_side, pr["right"])
        tab = [[L[1], L[2]], [R[1], R[2]]]
        if min(sum(tab[0]), sum(tab[1])) == 0:
            continue
        rej += fisher_exact(tab)[1] < alpha                 # Holm 첫 단계 보수: α/2
    return rej / sims


def main():
    out = {}
    for name, (a, b) in {"H1_G0_vs_TTC": ("G0", "TTC_d321"), "H2_G0_vs_G1sym": ("G0", "G1sym")}.items():
        pr = cells(a, b)
        res = {"planning_cells_D450": pr}
        for label, P in (("as_D450", pr), ("half_interaction", shrink(pr, 0.5)), ("quarter_interaction", shrink(pr, 0.25))):
            res[label] = {n: power(P, n) for n in (32, 48, 64, 96)}
        out[name] = res
        print(name, {k: v for k, v in pr.items() if k.endswith("counts")})
        for label in ("as_D450", "half_interaction", "quarter_interaction"):
            print("  ", label, res[label])
    (ROOT / "reports/d451/h1h2_power.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


# ---- 개정: 상호작용 = 쪽별 짝 차의 차 Δ = mean(δ | 오른쪽) − mean(δ | 왼쪽), δ = 뒤 − 앞 ∈ {−1, 0, 1}.
#      검정 = 쪽 라벨 순열(몬테카를로 정확 근사). 불일치 Fisher는 천장 쪽 불일치가 적을 때 힘이 없다(H2).
def delta_power(pr, n_side, sims=2000, perms=2000, alpha=0.025, seed=20261452):
    rng = np.random.default_rng(seed)
    vals = np.array([0, -1, 1, 0])                          # both, only_first, only_second, neither → δ
    rej = 0
    for _ in range(sims):
        dl = vals[rng.choice(4, n_side, p=pr["left"])]
        dr = vals[rng.choice(4, n_side, p=pr["right"])]
        obs = abs(dr.mean() - dl.mean())
        allv = np.r_[dl, dr]
        cnt = 0
        for _ in range(perms // 10):                         # 몬테카를로 순열 (모의 안에서는 200회)
            rng.shuffle(allv)
            cnt += abs(allv[n_side:].mean() - allv[:n_side].mean()) >= obs - 1e-12
        rej += (cnt + 1) / (perms // 10 + 1) < alpha
    return rej / sims


def main2():
    out = json.loads((ROOT / "reports/d451/h1h2_power.json").read_text())
    for name, (a, b) in {"H1_G0_vs_TTC": ("G0", "TTC_d321"), "H2_G0_vs_G1sym": ("G0", "G1sym")}.items():
        pr = cells(a, b)
        vals = np.array([0, -1, 1, 0])
        eff = float(np.dot(pr["right"], vals) - np.dot(pr["left"], vals))
        res = {"planning_delta_D450": eff}
        for label, P in (("as_D450", pr), ("half_interaction_delta", shrink_delta(pr, 0.5)), ("quarter_interaction_delta", shrink_delta(pr, 0.25))):
            res[label] = {n: delta_power(P, n, sims=600) for n in (32, 48, 64, 96)}
        out[name]["delta_test"] = res
        print(name, "Δ(D450) =", round(eff, 3), {k: v for k, v in res.items() if k != "planning_delta_D450"})
    (ROOT / "reports/d451/h1h2_power.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def shrink_delta(pr, k):
    """Δ를 k배로: 오른쪽 · 왼쪽 δ 분포를 두 쪽 평균 분포 쪽으로 섞는다."""
    L, R = np.array(pr["left"]), np.array(pr["right"])
    M = (L + R) / 2
    return {"left": (M + k * (L - M)).tolist(), "right": (M + k * (R - M)).tolist()}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "delta":
    main2()
