"""D453 - 보충 S10(D452 좌우 상호작용 확인 실험)에 인용할 값을 결과 파일에서 모아 results/f4/f4_d452_paper_numbers.json으로 쓴다.
새로 계산하지 않는다 - results/f4/f4_d452_confirm.json · f4_d452_design.json · results/f4/f4_d453_recount.json(원자료 재검산)의 값을
반올림 없이 옮기고, MANIFEST에 한 줄을 단다. `[확실]`"""
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
C = json.loads((ROOT / "results/f4/f4_d452_confirm.json").read_text())
D = json.loads((ROOT / "results/f4/f4_d452_design.json").read_text())["design_audit"]
R = json.loads((ROOT / "results/f4/f4_d453_recount.json").read_text())
assert R["all_match"], "원자료 재검산이 등록 분석과 다르다"
a, mech = C["analysis"], C["analysis"]["mechanism"]
v = {"pairs": D["pairs"], "conditions": D["conditions"], "blocks": len(C["run"]["blocks_order"]),
     "gpu_h": C["gpu_wall_s"] / 3600, "gpu_s": C["gpu_wall_s"],
     "bearing_lo": D["bearing_abs_quantiles"][0], "bearing_hi": D["bearing_abs_quantiles"][-1],
     "torso_yaw_deg": D["asymmetries_in_setup"]["torso_joint_yaw_deg"], "root_roll_deg": D["asymmetries_in_setup"]["root_roll_deg"],
     "power_h1_half": D["power_96_pairs_holm_first_step"]["H1"]["half"], "power_h2_half": D["power_96_pairs_holm_first_step"]["H2"]["half"]}
for arm, k in (("G0", "g0"), ("G1sym", "g1"), ("TTC_d321", "ttc")):
    for s in ("left", "right"):
        v[f"{k}_{s}_avoid"] = a["side_avoid"][f"{arm}|{s}"]["avoid"]
        v[f"{k}_{s}_lead"] = mech[f"{arm}|{s}"]["lead_median_s"]
        v[f"{k}_{s}_lat_arr"] = mech[f"{arm}|{s}"]["lat_at_arrival_median_m"]
        v[f"{k}_{s}_lat_fin"] = mech[f"{arm}|{s}"]["lat_final_median_m"]
        v[f"{k}_{s}_dir_err"] = mech[f"{arm}|{s}"]["dir_errors"]
        v[f"{k}_{s}_dir_n"] = mech[f"{arm}|{s}"]["dir_n"]
        v[f"{k}_{s}_move_lat"] = mech[f"{arm}|{s}"]["move_minus_latch_s"]
    A = a["asymmetry"][arm]
    v[f"{k}_A"], (v[f"{k}_A_lo"], v[f"{k}_A_hi"]) = A["A_left_minus_right"], A["t_ci95"]
    L = mech[f"{arm}|lead_left_minus_right"]
    v[f"{k}_dlead"], (v[f"{k}_dlead_lo"], v[f"{k}_dlead_hi"]), v[f"{k}_dlead_pairs"] = L["mean_s"], L["t_ci95"], L["pairs"]
for h in ("H1", "H2"):
    x, k = a[h], h.lower()
    v[f"{k}_delta"] = x["delta_right_minus_left"]
    v[f"{k}_lo"], v[f"{k}_hi"] = x["t_ci95"]
    v[f"{k}_boot_lo"], v[f"{k}_boot_hi"] = x["bootstrap_ci95"]
    v[f"{k}_p_holm"] = x["p_holm"]
    v[f"{k}_t"] = x["t"]
    v[f"{k}_block_min"] = min(x["by_block"].values())
    v[f"{k}_block_p"] = x["block_signflip_exact_p"]
    v[f"{k}_bc_lo"], v[f"{k}_bc_hi"] = x["block_cluster_t_ci95"]
    for i in range(3):
        v[f"{k}_s{i}"] = x["by_stratum"][str(i)]["delta"]
v["recount_all_match"] = R["all_match"]

dst = ROOT / "results/f4/f4_d452_paper_numbers.json"
head = subprocess.check_output(["git", "rev-parse", "--short=8", "HEAD"], cwd=ROOT, text=True).strip()
now = datetime.now(timezone.utc).isoformat(timespec="seconds")
payload = {"_provenance": {"source": "results/f4/f4_d452_confirm.json · results/f4/f4_d452_design.json · results/f4/f4_d453_recount.json",
                           "script": "scripts/d453_s10_numbers.py (옮기기만 - 재계산 없음)", "run_id": "d452_paper_numbers",
                           "generating_commit_inferred": head, "collected_at_commit": head, "collected_at": now},
           "values": v}
text = json.dumps(payload, ensure_ascii=False, indent=1)
if dst.exists():
    dst.chmod(0o644)
dst.write_text(text)
src_sha = hashlib.sha256((ROOT / "results/f4/f4_d452_confirm.json").read_bytes()).hexdigest()[:12]
man = ROOT / "results/MANIFEST.csv"
rows = [r for r in man.read_text(encoding="utf-8").splitlines() if not r.startswith("results/f4/f4_d452_paper_numbers.json,")]
rows.append(",".join(["results/f4/f4_d452_paper_numbers.json", "f4", "results/f4/f4_d452_confirm.json · f4_d452_design.json · results/f4/f4_d453_recount.json",
                      "scripts/d453_s10_numbers.py", "d452_paper_numbers", head, head, now, src_sha, str(len(text.encode())), "",
                      "D453 S10 수치 (D452 좌우 상호작용 확인 실험)"]))
man.write_text("\n".join(rows) + "\n", encoding="utf-8")
print(len(v), "값")
