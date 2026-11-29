"""D456 - 독립 감사 지적을 원고(한 · 영)에 반영한다. 원시 결과 · 사전등록 · 등록 분석 값은 바꾸지 않는다.
새 숫자와 고친 숫자는 모두 results/f4/f4_d456_stats.json(scripts/d456_stats.py)에서 오고 numbers.csv를 거친다.
한 번만 적용한다(이미 적용했으면 assert로 멈춘다)."""
import csv
import io
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = "f4/f4_d456_stats.json"
S = json.loads((ROOT / "results" / SRC).read_text())


def get(path):
    cur = S
    for t in [x for x in path.split("/") if x]:
        cur = cur[int(t)] if isinstance(cur, list) else cur[t]
    return cur


def fmt(v, spec):
    if spec == "d":
        return str(int(v))
    out = f"{float(v):.{int(spec[1:])}f}"
    return out.rstrip("0").rstrip(".") if "." in out else out


NEW = [  # 번호, 경로, 형식, 비고
    ("N950", "/s9_lead_040/G0/float_ge_0.40/0", "d", "S9 기존 부동소수점 집계 G0 회피"),
    ("N951", "/s9_lead_040/G0/float_ge_0.40/1", "d", "S9 기존 부동소수점 집계 G0 n"),
    ("N952", "/s9_lead_040/G1sym/float_ge_0.40/0", "d", "S9 기존 부동소수점 집계 G1sym 회피"),
    ("N953", "/s9_lead_040/G1sym/float_ge_0.40/1", "d", "S9 기존 부동소수점 집계 G1sym n"),
    ("N954", "/s9_lead_040/G0/float_misclassified_at_boundary", "d", "S9 20스텝 경계에서 빠진 G0 공"),
    ("N955", "/s9_lead_040/G1sym/float_misclassified_at_boundary", "d", "S9 20스텝 경계에서 빠진 G1sym 공"),
    ("N956", "/s9_lead_curve/float_as_D451/expected_g1_from_g0_curve", "f3", "S9 기존 부동소수점 기대 회피"),
    ("N957", "/s9_lead_bins_all_arms/1/avoid_rate", "f3", "S9 선행 15~17스텝 회피율"),
    ("N958", "/s9_lead_bins_all_arms/1/n", "d", "S9 선행 15~17스텝 n"),
    ("N959", "/s9_lead_bins_all_arms/2/avoid_rate", "f3", "S9 선행 18~19스텝 회피율"),
    ("N960", "/s9_lead_bins_all_arms/2/n", "d", "S9 선행 18~19스텝 n"),
    ("N961", "/s9_lead_bins_all_arms/3/avoid_rate", "f3", "S9 선행 20스텝 이상 회피율"),
    ("N962", "/s9_lead_bins_all_arms/3/n", "d", "S9 선행 20스텝 이상 n"),
    ("N963", "/d452_t_intervals/g0_lead_left_minus_right/registered_ci95/0", "f3", "S10 등록 코드 구간(1.96) 아래"),
    ("N964", "/d452_t_intervals/g0_lead_left_minus_right/registered_ci95/1", "f3", "S10 등록 코드 구간(1.96) 위"),
    ("N965", "/d452_mc/H1/exceedances", "d", "S10 MC 초과 수"),
    ("N966", "/d452_mc/H1/mc_draws", "d", "S10 MC 표본 수"),
    ("N967", "/d452_mc/H1/p_hat", "f6", "S10 MC 추정 p (b+1)/(N+1)"),
    ("N968", "/d452_mc/H1/upper95_true_p", "f6", "S10 MC 참 p 단측 95 % 상한"),
    ("N969", "/d452_mc/H1/holm_upper95", "f5", "S10 MC 상한의 Holm"),
    ("N970", "/d452_block/H1/block_holm_p", "f4", "S10 블록 단위 Holm p"),
    ("N971", "/s9_lead_bins_float_D451/1/avoid_rate", "f3", "S9 기존 칸 0.30~0.36 회피율"),
    ("N972", "/s9_lead_bins_float_D451/2/avoid_rate", "f3", "S9 기존 칸 0.36~0.40 회피율"),
    ("N973", "/d452_t_intervals/g0_lead_left_minus_right/t975", "f3", "S10 t(0.975, 94)"),
    ("N974", "/d452_t_intervals/g0_lead_left_minus_right/t975_df", "d", "S10 t 자유도"),
]
REPOINT = [  # 기존 번호를 D456 값으로 (값이 바뀌는 것 포함)
    ("N857", "/s9_lead_040/G0/integer_steps_ge20/0", "d"), ("N858", "/s9_lead_040/G0/integer_steps_ge20/1", "d"),
    ("N859", "/s9_lead_040/G1sym/integer_steps_ge20/0", "d"), ("N860", "/s9_lead_040/G1sym/integer_steps_ge20/1", "d"),
    ("N861", "/s9_lead_curve/integer_steps/expected_g1_from_g0_curve", "f3"),
    ("N936", "/d452_t_intervals/g0_lead_left_minus_right/ci95_exact_t/0", "f3"),
    ("N937", "/d452_t_intervals/g0_lead_left_minus_right/ci95_exact_t/1", "f3"),
]
V = {n: fmt(get(p), f) for n, p, f, *_ in NEW + [(n, p, f) for n, p, f in REPOINT]}


def k(n):
    return f"**{V[n]}** [{n}]"


def e(n):
    return rf"\num{{{n}}}"


def E(text):
    """영문 자리표시 <<N950>> → \\num{N950}"""
    return re.sub(r"<<(N\d+)>>", lambda m: "\\num{" + m.group(1) + "}", text)


def rep(path, pairs):
    p = ROOT / path
    s = p.read_text(encoding="utf-8")
    for old, new in pairs:
        assert s.count(old) == 1, (path, old[:70])
        s = s.replace(old, new)
    p.write_text(s, encoding="utf-8")


def main():
    idx = ROOT / "paper/numbers.csv"
    rows = list(csv.reader(io.StringIO(idx.read_text(encoding="utf-8"))))
    head, body = rows[0], rows[1:]
    assert not any(r[0] == "N950" for r in body), "이미 적용했다"
    old_vals = {}
    for r in body:
        for n, p, f in REPOINT:
            if r[0] == n:
                old_vals[n] = r[2]
                r[2], r[3], r[4], r[5] = V[n], SRC, p, "d456_stats"     # D번호는 그 숫자를 원고에 넣은 결정 그대로 (정정은 비고)
                r[7] = r[7] + f" (D456 정정: 기존 {old_vals[n]})"
    for n, p, f, note in NEW:
        body.append([n, "05_supplement.md", V[n], SRC, p, "d456_stats", "D456", note])
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    w.writerows(body)
    idx.write_text(buf.getvalue(), encoding="utf-8")

    # ---- 한국어 S9 ----
    rep("paper/05_supplement.md", [
        (f"- **선행이 같으면 회피도 같다**: 정면 밖에서 선행 ≥ 0.40 s인 공은 G0 **116** [N857]/**119** [N858] · G1sym **178** [N859]/**182** [N860]다.\n"
         f"  - G0의 선행 → 회피 곡선에 G1sym의 선행 분포를 넣은 기대 회피(**0.996** [N861])는 G1sym 실측(**0.979** [N862])과 같다.\n"
         f"  - 정면 밖 개선은 경보 시각으로 대부분 설명된다. 다만 관찰 연관이며 매개 분석은 아니다.\n",
         f"- **선행이 같으면 회피도 비슷하다** (관찰 연관): 정면 밖에서 선행 ≥ 0.40 s(정책 20스텝 이상)인 공은 G0 {k('N857')}/{k('N858')} · G1sym {k('N859')}/{k('N860')}다.\n"
         f"  - **D456 정정 (정수 스텝 집계)**: 처음에는 초 단위 부동소수점 비교(선행 ≥ 0.40)로 셌다. 선행은 0.02 s 정책 스텝의 정수배인데, 정확히 20스텝인 공 일부가 0.3999…로 계산돼 빠졌다(G0 {k('N954')}개 · G1sym {k('N955')}개). 위 값은 정수 스텝으로 다시 센 것이고, 기존 값은 G0 {k('N950')}/{k('N951')} · G1sym {k('N952')}/{k('N953')}이었다.\n"
         f"  - G0의 선행 → 회피 곡선에 G1sym의 선행 분포를 넣은 기대 회피는 {k('N861')}(정수 스텝; 기존 부동소수점 집계 {k('N956')})이고, G1sym 실측은 **0.979** [N862]다.\n"
         f"  - 정면 밖 개선은 경보 시각 차와 **함께 나타난다**. 관찰 연관이며, 경보 시각이 개선의 단독 원인이거나 매개 효과라는 결론은 내리지 않는다.\n"),
        ("  - 이 실험에서 회피율은 선행 0.30~0.36 s에서 0.14, 0.36~0.40 s에서 0.88, 0.40 s 이상에서 약 0.97이다.\n",
         f"  - 이 실험(세 팔 합, 정수 스텝)에서 회피율은 선행 15~17스텝(0.30~0.34 s) {k('N957')}(n {k('N958')}), 18~19스텝(0.36~0.38 s) {k('N959')}(n {k('N960')}), 20스텝 이상(≥ 0.40 s) {k('N961')}(n {k('N962')})이다.\n"
         f"  - 기존 부동소수점 칸 값(0.30~0.36 s {k('N971')} · 0.36~0.40 s {k('N972')})은 칸 경계에 놓인 공이 아래 칸으로 잘못 들어간 값이다(D456).\n"),
        ("**편차 기록**: 등록 민감도 \"좌 · 우 쪽별 효과\"가 실행 전에 커밋한 분석 코드에 빠져 있었다. 실행 뒤 같은 함수로 계산했다(정의 변경 없음, D450).\n",
         "**편차 기록** (사전등록 문서 대 실행 코드, D456 독립 감사로 보완 — 셋 다 이 실험의 값에는 영향이 없었다):\n"
         "1. **좌우 분석 코드 누락**: 등록 민감도 \"좌 · 우 쪽별 효과\"가 실행 전에 커밋한 분석 코드에 빠져 있었다. 실행 뒤 같은 함수로 계산했다(정의 변경 없음, D450).\n"
         "2. **리셋 관문 문서 · 코드 불일치**: 등록 문서는 D448 잡음 기준(32 env · s에서 TTC ≤ 1, G0 · G1sym 0)인데, 실행 코드는 세 팔 **모두 0**이어야 통과로 적었다(코드가 더 엄격). 실제 리셋 경보는 G0 · G1sym · TTC 모두 0건이라 판정은 같다.\n"
         "3. **누락 처리 규칙 차이**: 등록 문서는 \"실패 · 누락 에피소드는 분모에 남긴다\"인데, 분석 코드는 누락 짝을 2 × 2 표에서 빼고 따로 세며 무공 헛경보율의 분모에서도 누락 에피소드를 뺀다. 실제 누락 짝 · 누락 에피소드는 0건이라 값은 같다.\n"
         "- 1차 판정(G0 대 TTC 차이 검출 못함)과 등록 보조 비교(G1sym 대 TTC)의 결과는 그대로다.\n"),
        ("- G1sym의 우위는 \"같은 회로 + 대칭 해독기\"의 결과다. **초파리 원래 배선의 독립적 우월성을 보이지 않는다**(배선 대조는 이 실험에 없다, 한계 22).\n",
         "- G1sym의 우위는 \"같은 회로 + 대칭 해독기\"의 결과다. **초파리 원래 배선의 독립적 우월성을 보이지 않는다**(배선 대조는 이 실험에 없다, 한계 22).\n"
         "- G1sym 대 TTC는 **같은 헛경보율에서의 비교가 아니다** — 각 감지기를 자기 원래 보정 규칙으로 썼고, 공 없는 6 s 헛경보는 G1sym 0/256 · TTC 8/256으로 다르다. 같은 헛경보율에서의 우위나 \"생물학적 배선만의 효과\"를 주장하지 않는다(D456).\n"),
    ])
    # ---- 한국어 S10 ----
    rep("paper/05_supplement.md", [
        ("Holm p = **0.00001** [N913]. **성립**.", "Holm p = **0.00001** [N913]. 짝 단위 등록 판정 기준(Holm α 0.05)에서 귀무가설을 기각했다."),
        ("Holm p = **0.00001** [N919]. 감소 조건도 충족했다. **성립**.", "Holm p = **0.00001** [N919]. 감소 조건도 충족했다. 짝 단위 등록 판정 기준에서 귀무가설을 기각했다."),
        ("- **p의 해상도**: 몬테카를로 20만 회 중 관측 이상이 0건이라 실제 p는 5 × 10⁻⁶보다 작다. Holm p는 그 해상도에서의 값이다.\n"
         "  - 보조 정확 합 p는 H1 1.4 × 10⁻¹², H2 1.6 × 10⁻¹⁵다(`results/f4/f4_d452_confirm.json`).\n",
         f"- **p를 읽는 법 (D456 정정)** — 서로 다른 세 값을 구분한다:\n"
         f"  - **몬테카를로(MC) 추정값**: {k('N966')}회 중 관측 이상이 {k('N965')}건이라 MC 추정 p̂ = (0 + 1)/(N + 1) = {k('N967')}이다. 이것은 MC의 **해상도**(가장 작은 값)이며, 참 p가 이보다 작다고 단정하지 않는다.\n"
         f"  - **MC 신뢰상한**: 초과 0건에서 참 p의 단측 95 % 상한은 {k('N968')}(Holm 적용 {k('N969')})다. 위 Holm p **0.00001**은 p̂에 Holm을 적용한 값이다.\n"
         f"  - **별도의 정확 검정**: 같은 짝 안 교환가능성 모형 아래, 스튜던트화하지 않은 합 통계량의 정확 부호 뒤집기 p는 H1 1.4 × 10⁻¹² · H2 1.6 × 10⁻¹⁵다(`results/f4/f4_d452_confirm.json`). 주 검정과 통계량이 다른 보조 검정이다.\n"),
        ("  - 블록 단위 정확 부호 p **0.031** [N922]은 6블록에서 낼 수 있는 최솟값이다.\n",
         f"  - 블록 단위 정확 부호 p **0.031** [N922]은 6블록에서 낼 수 있는 최솟값이고, H1 · H2에 Holm 보정을 하면 {k('N970')}다 — **블록 단위로는 0.05 기준을 넘지 못한다**.\n"
         f"  - **추론 범위의 차이**: 짝 단위 검정은 \"이 궤적 분포에서 뽑힌 짝들\"에 대한 추론이고, 블록 단위 검정은 블록(실행 순서 · 환경 묶음 · 시간)을 독립 단위로 보는 더 보수적인 추론이다. 블록이 6개뿐이라 블록 단위 검정력은 낮다.\n"),
        ("짝 안 선행 차(왼 − 오)는 **0.103** [N935] s [**0.087** [N936], **0.118** [N937]](짝 **95** [N938]개)로, D451의 관찰을 새 자료에서 재현했다.",
         f"짝 안 선행 차(왼 − 오)는 평균 **0.103** [N935] s, 95 % 구간 [{k('N936')}, {k('N937')}](짝 **95** [N938]개, t(0.975, {k('N974')}) = {k('N973')})로, D451의 관찰을 새 자료에서 재현했다.\n"
         f"  - **D456 정정**: 등록 분석 코드는 t 분위수 표에 자유도 94가 없어 1.96(정규 근사)을 써 [{k('N963')}, {k('N964')}]을 냈다. 위 구간은 정확한 t 분위수로 다시 계산한 것이다. 반올림은 소수 셋째 자리, 가장 가까운 값이다."),
        ("- **교환가능성**: 짝을 깨는 전체 순열 대신 짝 안 좌우 라벨만 바꾼다. 이 검정은 \"짝 안에서 좌우 교환가능\"이라는 강한 귀무에서 정확하고, \"평균만 같다\"는 약한 귀무에서는 스튜던트화로 근사적으로 유효하다.\n",
         "- **교환가능성**: 짝을 깨는 전체 순열 대신 짝 안 좌우 라벨만 바꾼다. 이 검정은 \"짝 안에서 좌우 교환가능\"이라는 강한 귀무에서 정확하고, \"평균만 같다\"는 약한 귀무에서는 스튜던트화로 근사적으로 유효하다.\n"
         "  - 이 교환가능성은 **가정**이다. 아래 두 사실 때문에 좌우는 궤적 말고도 다를 수 있다.\n"
         "- **좌우 환경 인덱스 고정** `[확실: 계획]`: 모든 블록에서 왼쪽 공은 환경 0~15, 오른쪽 짝은 환경 16~31에 놓였다(짝 m = 환경 e와 e + 16). 따라서 접근 방향은 환경 인덱스(격자 위치 · 환경별 회로 난수 흐름 · 실행 순서 안의 위치)와 완전히 겹친다. 환경 인덱스에만 따른 효과가 있다면 방향 효과와 분리되지 않는다.\n"
         "- **pose1 비대칭과 물리 난수**: 초기 자세의 좌우 비대칭(위)은 모든 환경에 같다. 감지기마다 독립인 회로 난수와, 물리 엔진의 실행 간 변동(측정하지 않음 `[불확실]`)은 좌우에 같은 분포로 들어간다고 **가정**했다. 이 가정 아래에서만 순열 분포가 정확하다.\n"),
        ("- S10은 그 0에 가까운 전체 차가 **방향별로 반대인 두 효과의 상쇄**였다는 S9 등록 민감도의 양상을, 새 씨 · 거울 설계에서 사전등록 상호작용 검정으로 확인한 것이다.\n",
         "- S10은 그 0에 가까운 전체 차가 **방향별로 반대인 두 효과의 상쇄**였다는 S9 등록 민감도의 양상과 **부합하는** 결과를, 새 씨 · 거울 설계의 사전등록 상호작용 검정에서 얻은 것이다.\n"
         "- 이 결과는 위 가정(짝 안 교환가능성)과 이 궤적 분포 · 이 몸 · 이 환경 배치에 한정된다. 모든 조건에서 H1 · H2가 확정됐다고 말하지 않는다 — 블록 단위 민감도는 Holm 뒤 0.0625다.\n"),
    ])
    # ---- 영문 S9 ----
    rep("paper_en/supplement.tex", [
        (r"""G1sym restores the right-side
lead to \num{N854}\,s and dodges \num{N855} and
\num{N856} of 96 on the two sides. At equal lead the two dodge
alike: off-frontal balls with lead $\ge 0.40$\,s are \num{N857} of
\num{N858} for G0 and \num{N859} of \num{N860} for
G1sym, and applying G0's lead-to-dodge curve to G1sym's leads predicts
\num{N861} against an observed \num{N862}; the off-frontal gain
is largely accounted for by alarm time (an observed association, not a
mediation analysis).""",
         E(r"""G1sym restores the right-side
lead to \num{N854}\,s and dodges \num{N855} and
\num{N856} of 96 on the two sides. At equal lead the two dodge
similarly (an observed association): off-frontal balls with lead $\ge 0.40$\,s
(20 or more policy steps) are \num{N857} of \num{N858} for G0 and
\num{N859} of \num{N860} for G1sym. \emph{Correction (D456):} these were
first counted with a floating-point comparison in seconds; leads are integer
multiples of the 0.02\,s policy step, and some balls at exactly 20 steps were
computed as 0.3999\ldots{} and dropped (<<N954>> for G0, <<N955>> for G1sym). The
values above are recounted in integer steps; the earlier counts were <<N950>>
of <<N951>> and <<N952>> of <<N953>>. Applying G0's lead-to-dodge curve to
G1sym's leads predicts \num{N861} (integer steps; <<N956>> with the earlier
floating-point bins) against an observed \num{N862}. The off-frontal gain
\emph{co-occurs} with the alarm-time difference; this is an observed
association, and alarm time is not concluded to be the sole cause or a
mediator.""")),
        (r"""here the dodge rate is 0.14 for leads of 0.30--0.36\,s, 0.88 for
0.36--0.40\,s and about 0.97 above 0.40\,s.""",
         E(r"""here (three arms pooled, integer steps) the dodge rate is <<N957>> for
15--17 steps (0.30--0.34\,s, $n$ = <<N958>>), <<N959>> for 18--19 steps
(0.36--0.38\,s, $n$ = <<N960>>) and <<N961>> for 20 steps or more
($\ge 0.40$\,s, $n$ = <<N962>>). The earlier floating-point bins
(<<N971>> for 0.30--0.36\,s and <<N972>> for 0.36--0.40\,s) placed
boundary balls in the lower bin (D456).""")),
        (r"""\paragraph{Deviation.} The registered sensitivity ``effect by approach side''
was missing from the analysis code committed before the run; it was computed
after the run with the same function, its definition unchanged (D450).""",
         r"""\paragraph{Deviations} (registration document versus executed code;
completed after the independent audit, D456 -- none changed a value in this
experiment). (1) \emph{Missing side analysis:} the registered sensitivity
``effect by approach side'' was missing from the analysis code committed before
the run; it was computed after the run with the same function, its definition
unchanged (D450). (2) \emph{Reset gate:} the document specifies the D448 noise
criterion (TTC $\le 1$ and G0, G1sym 0 in 32 env$\cdot$s), whereas the code
passes only if all three arms are 0 (stricter); the observed reset alarms were 0
for G0, G1sym and TTC, so the verdict is the same. (3) \emph{Missing data:}
the document says failed and missing episodes stay in the denominator, whereas
the code drops missing pairs from the $2\times2$ table (counting them
separately) and drops missing episodes from the ball-free false-alarm
denominator; there were 0 missing pairs and 0 missing episodes, so the values
are the same. The primary verdict (no detected G0--TTC difference) and the
registered secondary comparison (G1sym vs TTC) are unchanged."""),
    ])
    rep("paper_en/supplement.tex", [
        (r"""Limitation~22). The primary result is a failure to detect a G0--TTC difference,
not evidence that the two are equal.""",
         r"""Limitation~22). G1sym versus TTC is \emph{not} a comparison at equal false-alarm
rates: each detector kept its own original calibration rule, and the six-second
ball-free false alarms differ (G1sym 0 of 256, TTC 8 of 256); no advantage at
equal false-alarm rate and no ``effect of the biological wiring alone'' is
claimed (D456). The primary result is a failure to detect a G0--TTC difference,
not evidence that the two are equal."""),
    ])
    # ---- 영문 S10 ----
    rep("paper_en/supplement.tex", [
        (r"""Holm $p$ = \num{N913};
\emph{supported}.""", r"""Holm $p$ = \num{N913};
the null is rejected at the registered pair-level criterion (Holm $\alpha$ = 0.05)."""),
        (r"""the reduction condition met; \emph{supported}. No Monte Carlo draw reached the
observed statistic in 200\,000, so the true $p$ is below $5\times10^{-6}$ and
the Holm $p$ is stated at that resolution; the auxiliary exact sum $p$ values are
$1.4\times10^{-12}$ (H1) and $1.6\times10^{-15}$ (H2)
(\texttt{results/f4/f4\_d452\_confirm.json}).""",
         E(r"""the reduction condition met; the null is rejected at the registered
pair-level criterion. \emph{Reading the $p$ values (corrected, D456).} Three
quantities are kept apart. The Monte Carlo (MC) estimate: <<N965>> of
<<N966>> draws reached the observed statistic, so $\hat p = (0+1)/(N+1) =$
<<N967>>; this is the MC \emph{resolution}, and the true $p$ is not asserted to
be smaller. The MC confidence bound: with zero exceedances the one-sided 95\,\%
upper bound on the true $p$ is <<N968>> (<<N969>> after Holm); the Holm $p$
above is Holm applied to $\hat p$. A separate exact test: under the same
within-pair exchangeability model, the exact sign-flip $p$ of the
non-studentised sum is $1.4\times10^{-12}$ (H1) and $1.6\times10^{-15}$ (H2)
(\texttt{results/f4/f4\_d452\_confirm.json}), an auxiliary test with a different
statistic.""")),
        (r"""the block-level exact sign $p$ of \num{N922} is the
smallest attainable with six blocks; block-cluster $t$ intervals are H1
[\num{N923}, \num{N924}] and H2 [\num{N925}, \num{N926}].""",
         E(r"""the block-level exact sign $p$ of \num{N922} is the
smallest attainable with six blocks, and after Holm across H1 and H2 it is
<<N970>> -- \emph{at the block level the 0.05 criterion is not met};
block-cluster $t$ intervals are H1 [\num{N923}, \num{N924}] and H2
[\num{N925}, \num{N926}]. Pair-level tests infer about pairs drawn from this
trajectory distribution; block-level tests treat blocks (run order,
environment batch, time) as the independent units, a more conservative
inference with low power at six blocks.""")),
        (r"""the within-pair lead difference (left minus right) is \num{N935}\,s
[\num{N936}, \num{N937}] over \num{N938} pairs,""",
         E(r"""the within-pair lead difference (left minus right) has mean \num{N935}\,s,
95\,\% interval [\num{N936}, \num{N937}] over \num{N938} pairs ($t_{0.975,<<N974>>}$ =
<<N973>>; the registered code used 1.96 because its $t$ table lacked 94
degrees of freedom, giving [<<N963>>, <<N964>>]; rounded to three decimals,
nearest value; D456),""")),
        (r"""valid, through studentisation, under the weak null of equal means.""",
         r"""valid, through studentisation, under the weak null of equal means. This
exchangeability is an \emph{assumption}: in every block the left balls ran in
environments 0--15 and their right partners in 16--31 (pair $m$ = environments
$e$ and $e+16$), so approach side coincides with environment index (grid
position, per-environment circuit random stream, position in the run). Any
effect tied to environment index is not separated from side. The pose1
asymmetry is the same in every environment; circuit noise (independent per
detector) and run-to-run physics variation (not measured, uncertain) are
\emph{assumed} to enter both sides with the same distribution, and only under
that assumption is the permutation distribution exact."""),
    ])
    # S10 끝 관계 문단(영문)
    t = (ROOT / "paper_en/supplement.tex").read_text(encoding="utf-8")
    i = t.index(r"\section{S10:")
    seg = t[i:]
    old = "opposite side effects cancelling."
    assert seg.count(old) == 1
    seg = seg.replace(old, "opposite side effects cancelling. These results are consistent with that "
                           "pattern under the stated assumption (within-pair exchangeability) and are "
                           "limited to this trajectory distribution, body and environment layout; they do "
                           "not establish H1 and H2 under all conditions -- the block-level sensitivity is "
                           "0.0625 after Holm.")
    seg = seg.replace("S10 confirms, with a pre-registered\ninteraction test", "S10 obtains, with a pre-registered\ninteraction test") \
        if "S10 confirms, with a pre-registered\ninteraction test" in seg else seg
    (ROOT / "paper_en/supplement.tex").write_text(t[:i] + seg, encoding="utf-8")
    print("적용", len(NEW), "새 번호,", len(REPOINT), "번호 정정:", {n: (old_vals[n], V[n]) for n in old_vals})


if __name__ == "__main__":
    main()
