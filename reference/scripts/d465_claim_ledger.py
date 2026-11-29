"""D465 주장 원장(claim ledger)과 **문맥 수준** 감사기 — **D467에서 엔진을 고쳤다** (읽기만).

왜 새로 만들었는가 `[확실]`: D463의 `d463_claim_audit.py`는 금지 문구 주변에 올바른 문장이
있으면 **두 줄 창 안에서 자동으로 제외**했다. 그래서 "제한을 적은 문단" 옆에 남아 있던
**모순되는 옛 결론**을 놓쳤다(4차 재심사 P2).

**D467에서 고친 것** `[확실]` — 4차 검증이 이 감사기에서 찾아낸 구멍 다섯이다:

1. **승인 문단 안에 금지 문장을 넣으면 통과했다**. 예외를 **문단 전체**에 걸고 "승인 문장이
   문단 안에 있으면 통과"로 판정했기 때문이다. 이제 예외는 금지 문구를 담은 **그 문장**에
   걸린다(`_sentence_span`).
2. **예외가 어디에 걸렸는지 묶이지 않았다**. 이제 예외마다 `(주장, 언어, 파일, 문장,
   내용 지문)`을 적고, 시작할 때 **지문 일치**와 **그 파일에 정확히 한 번** 나오는지를
   확인한다. 사라진 예외(`stale`)는 **실패**다.
3. **PDF 텍스트 추출 실패가 통과로 처리됐다**. 이제 추출 실패 · 추출 본문이 너무 짧은 경우
   모두 **검사 실패**다(`_pdf_text`가 올림, `pdf_errors`).
4. **필수 문장이 "문서 어딘가에" 있는지만 봤다**. 이제 필수 문장은 **지정한 파일 안에**
   있어야 한다.
5. **의미가 같은 다른 표현을 못 잡았다**. 금지 목록에 의미 변형 패턴을 더했다.

**D469에서 다시 고친 것** `[확실]` — 5차 독립 검증(D468)이 재현한 구멍이다:

6. **승인된 문장 "안"에 금지 절을 끼워 넣으면 통과했다**. D467의 예외는 조각이었고 판정은
   `조각이 그 문장과 겹치는가`였으므로, 승인 문장에 `the wiring alone produces the margin`
   같은 절을 덧붙여도 조각은 그대로 겹쳤다 — 원본 · PDF 둘 다 놓쳤다 `[확실: 재현]`.
   이제 예외의 단위는 **승인된 문장 전체**이고, 원본에서는 금지 문구를 담은 문장이 승인
   문장과 **글자 그대로 같아야** 넘어간다(`_norm` 동일성). PDF에서는 조판 때문에 문장
   경계가 어긋나므로, 추출된 문장이 승인 문장의 **일부**이거나, 승인 조각을 **덜어낸
   잔여물에 금지 문구가 남지 않을 때만** 넘어간다(`_pdf_excused`). 앞 · 중간 · 끝 어디에
   끼워 넣어도 그 절은 잔여물에 남는다.
7. **예외 수와 사람 검토 기록이 어긋나 있었다**(실제 35 · 기록 24). 이제 사람이 읽은 수를
   `EXCEPTIONS_REVIEWED_BY_HAND`에 박아 두고, `REVIEWED`와 다르면 **검사 실패**다. 쓰이지
   않던 예외 18개는 지웠다 — 쓰이지 않는 예외는 나중에 들어올 문장을 가려 줄 뿐이다.

**D470에서 다시 고친 것** `[확실]` — Astra 가 재현한 반례다:

8. **승인된 부정문에서 부정 표현만 지워도 PDF 경로가 통과했다**. D469의 `_pdf_excused`는
   "추출된 문장이 승인 문장의 **일부**면 넘어간다"를 규칙 (1)로 두었으므로, 승인 문장
   `What the paper does not support is the stronger reading that wiring structure creates
   value at equal cell count`에서 앞머리를 지워 `wiring structure creates value at equal
   cell count`만 남기면 그 잔재는 승인 문장의 부분 문자열이어서 **조용히 예외로
   통과**했다 `[확실: D470 재현]`. 이제 PDF 예외는 **승인 문장 전체의 글자**가 PDF 본문에
   순서대로 남아 있을 때만 성립하고(`_verify_in_pdf`), 금지 문구는 그 **문장에서 글자
   그대로 온 덩어리 안**에 있어야 넘어간다(`_pdf_excused`). 부정 표현 삭제 · 주어 변경 ·
   단정 삽입은 모두 그 조건을 깬다. 승인 문장을 PDF에서 **확인할 수 없으면** 통과가 아니라
   `pdf_exception_unverifiable`(수동 검토 요구)로 올리고 감사를 **실패**시킨다.

**Astra 직접 수정 후의 현재 규칙** `[확실]`:

- PDF 금지 패턴은 실제 렌더링의 줄바꿈·대시·Markdown 소실을 반영한다.
- 예외는 단어·숫자·문장 구두점의 연속 일치와 양쪽 문맥 확인을 요구한다.
  삽입된 문구를 건너뛰거나 다른 곳에서 글자를 빌리지 않는다.
- 합자는 복원하고 정상 영문 철자는 지우지 않는다.
- 미확인 예외·문장/표 경계·미검사 패턴은 모두 실패 상태로 수동 검토에 남긴다.
- 승인 예외 19개는 늘리지 않았다. 새로 닿은 미등록 인용은 자동 면제하지 않는다.

**이 감사기가 할 수 없는 것** `[확실]`: 자동 문자열 검사로 **모든 의미적 모순을 잡을 수는
없다**. 그래서 사람이 문맥을 읽고 판단한 결과를 `HUMAN_REVIEW`에 따로 적고, 보고서는 그
둘을 섞지 않는다. PDF에서 **검사하지 못한 패턴**도 숨기지 않고 보고서에 적는다.

쓰기: .venv/bin/python -I scripts/d465_claim_ledger.py [--pdf] [출력 JSON]
"""
from __future__ import annotations

import bisect
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KO = sorted((ROOT / "paper").glob("0*.md"))
EN = [ROOT / "paper_en/main.tex", ROOT / "paper_en/supplement.tex",
      *sorted((ROOT / "paper_en/sections").glob("*.tex"))]
PDFS = [ROOT / "paper_en/main.pdf", ROOT / "paper_en/supplement.pdf",
        ROOT / "paper/paper_ko.pdf"]

#: PDF 본문이 이보다 짧으면 추출이 깨진 것으로 본다 `[확실: 본문 35쪽 · 보충 16쪽]`
MIN_PDF_CHARS = 20_000

#: [확실] PDF 예외는 연속된 전체 문장과 양쪽 문맥을 확인한다.
#: 임의의 글자 구간을 건너뛰는 조각 연결은 허용하지 않는다.

#: 원장. `forbidden`은 (언어, 정규식, 왜 금지인가), `required`는 (언어, **파일**, 문장 조각).
LEDGER = [
  {
   'id': 'C1-bundle',
   'claim': '배선 비교는 (배선 + 그 배선에 맞춘 판독) 묶음의 관측 성능 차이다',
   'evidence': [
    'results/p0/readout_audit.json',
    'results/p0/d458_verification.json',
    'paper/03_results.md §3.7.6 (f)',
    'paper/03_results.md §3.10.4',
   ],
   'allowed': [
    '교차된 구성이 무손상보다 못하다(다섯 전부, 구간 0 제외)',
    '두 관측 성능 차이의 비율 0.5539~1.1538',
    '입력 합을 정확히 보존한 교차에서 구간이 0을 포함한다',
   ],
   'forbidden': [
    ('en', 'refitted on every arm', 'D469: 재적합 범위를 모든 팔로 넓힌다'),
    ('en', 'every closed-loop arm in\\s+this paper refits', 'D469: 재적합 범위를 모든 팔로 넓힌다'),
    ('ko', '— 팔마다 해독기를\\n다시 적합했고', 'D469: 재적합 범위를 모든 팔로 넓힌다'),
    ('en', 'separation is on its own (?:sufficient|enough)', '분리 단독 충분성'),
    ('en', 'breaking only the left--right', '분리만 깬다는 제목'),
    ('en', 'the separation carries', '분리에 몫을 매긴다'),
    ('en', 'wiring contrast rather than a readout contrast', '판독 고정 오인'),
    ('en', 'readout is held fixed', '판독 고정 오인'),
    ('en', 'follows from the crossing alone', '교차 단독 인과'),
    ('en', '& Share\\\\\\\\', "표 열 이름이 '몫'"),
    ('en', 'the \\\\emph\\{large part\\} of the effect', '대부분을 분리 몫으로'),
    ('ko', '구조가 값을 만든다', '등록 문안 — 주장으로 쓰면 안 된다'),
  ('en', 'structure creates value', '등록 문안 — 주장으로 쓰면 안 된다'),
  ('en', "the separation's share", '분리에 몫을 매긴다'),
  ('ko', '좌우 분리의 몫(?!으로 읽지 않는다)', '분리에 몫을 매긴다'),
  ('ko', '좌우 분리 몫', "지표 이름이 '몫'"),
    ('ko', '좌우 분리 붕괴만으로', '분리 단독 충분성'),
    ('ko', '좌우 분리를 깨는 것만으로', '분리 단독 충분성'),
    ('ko', '배선 교차만으로', '교차 단독 인과'),
    ('ko', '좌우 분리가 손실의 (?:대부분|일부)를 만든', '분리에 몫을 매긴다'),
    ('en', 'The structure claim rests on', "D467 이전의 '구조 주장' 문장"),
    ('en', 'differs only in its edges', '간선만 다르다는 오기'),
    ('en', 'wiring (?:alone|by itself) (?:produces|creates|explains|accounts for)', '배선 단독 인과(의미 변형)'),
    ('en', 'is a wiring-only (?:effect|contrast|comparison)', '배선 단독 인과(의미 변형)'),
    ('en', 'independent (?:wiring|structural) contribution', '독립 구조 기여 확정(의미 변형)'),
    ('en', 'the wiring itself (?:accounts|is responsible)', '배선 단독 인과(의미 변형)'),
    ('en', '(?:share|fraction|portion) of the (?:effect|loss) (?:due|attributable) to the', '몫을 매긴다(의미 변형)'),
    ('ko', '구조 효과는 ②−③으로만 주장한다', "D467 이전의 '구조 효과' 문장"),
    ('ko', '배선만의 증거는 3\\.7\\.6이다', '반구 보존을 배선 단독 증거로'),
    ('ko', '배선만의 (?:효과|증거|기여)(?!도 아니다)', '배선 단독 인과(의미 변형)'),
    ('ko', '배선 (?:자체|단독)이? ?.{0,8}(?:만든다|낸다|설명한다)', '배선 단독 인과(의미 변형)'),
    ('ko', '구조만으로 .{0,12}(?:올라간|좋아진|난)다', '구조 단독 인과(의미 변형)'),
    ('ko', '판독 차원을 고정한 채 \\*\\*배선 구조만\\*\\*', '판독 고정 오인'),
   ],
   'required': [
    ('en', 'methods.tex', 'X2 and X3 refit nothing and keep'),
    ('ko', '02_methods.md', 'X2 · X3는 아무것도 다시'),
    ('ko', '02_methods.md', '고유 배선의 독립적 인과 효과를 식별하지 못한다'),
    ('ko', '03_results.md', '두 관측 차이의 비율'),
    ('ko', '03_results.md', '좌우 분리에 몫을 매기지 않는다'),
    ('en', 'methods.tex', 'does not identify an effect of the wiring on its own'),
    ('en', 'results.tex', 'ratio of the two observed differences'),
    ('en', 'introduction.tex', 'attribute\n\\emph{no} share of the effect'),
   ],
  },
  {
   'id': 'C1-question',
   'claim': "'배선의 어느 부분이 중요한가'는 이 논문의 질문이 아니다",
   'evidence': [
    'paper/02_methods.md §2.8',
    'paper/01_introduction.md 0장',
   ],
   'allowed': [
    '질문을 철회한다는 서술',
   ],
   'forbidden': [
    ('ko', '쓸 만하다면 \\*\\*배선의 어느 부분\\*\\*\\n때문인가', '옛 연구 목표'),
    ('en', 'which part of the wiring\\} is the usefulness attributable to\\?', '옛 연구 목표'),
   ],
   'required': [
    ('ko', '01_introduction.md', '이 논문의 질문이 아니다'),
    ('en', 'introduction.tex', 'We do \\emph{not}\nask which part of the wiring'),
   ],
  },
  {
   'id': 'C2-multiset',
   'claim': '주변 법칙은 세포별 가중치 다중집합에, 결합 법칙은 가중치 벡터 다중집합에 의존한다',
   'evidence': [
    'results/p0/d465_multiset_signature.json',
    'results/p0/d463_joint_test.json',
    'results/p0/d458_verification.json',
   ],
   'allowed': [
    '가정 (가)~(라) 아래의 분포 등식',
    '정적 서명 검사의 보존 여부 판정',
    '특정 입력 수준에서 관측된 평균 · 상관',
   ],
   'forbidden': [
    ('en', 'only when no cell projects to both', 'D469: 분해의 필요조건 주장'),
    ('ko', '공유 세포가 없을 때에만', 'D469: 분해의 필요조건 주장'),
    ('en', 'permutes edges \\\\emph\\{within\\} a group cannot be detected',
     'D469: 군 안 모든 재배선이 식별 불가라는 일반화'),
    ('en', 'This design identifies the effect of per-group input',
     'D469: 입력 통계의 독립적 인과 효과 식별 주장'),
    ('en', 'This section confirms that\\s+empirically', 'D469: 평균 비교를 실증으로 쓴다'),
    ('en', 'sum and the sum of squares[^.]{0,60}is sufficient', '합·제곱합 충분성'),
    ('en', 'identical across arms', '같은 개수 → 같은 영향'),
    ('en', "giant fibre's firing law depends only", '주변/결합 미구분'),
    ('ko', '배선 비교를 가르지는 않는다', '같은 개수 → 같은 영향'),
    ('ko', '다중집합을 \\*\\*그대로 두고\\*\\*', '보존했다는 오기'),
    ('ko', '다중집합이 GF 발화\\n법칙을 결정한다', '주변/결합 미구분'),
    ('en', '(?:for|of) every\\s+graph used (?:in this paper|here)', '정적 검사 범위 과장'),
    ('en', 'confirms the permutation invariance', '평균 z로 분포 불변 증명'),
    ('en', 'proves? (?:the )?distributional equality', '평균으로 분포 동일성 증명'),
    ('en', 'the only remaining degree of freedom is the', '합·제곱합 고정 → 자유도 하나'),
    ('en', '(?<!not )(?:determines|fixes) the multiset', '합·제곱합이 다중집합을 결정'),
    ('en', 'same sum and sum of squares[^.]{0,80}same multiset', '합·제곱합 → 다중집합(의미 변형)'),
    ('en', 'within-hemisphere wiring is\\s+unidentifiable\\s*(?:\\\\emph\\{)?in principle', '반구 내 배선 전부 식별 불가 일반화'),
    ('en', 'keeps one synapse & preserved', 'concentrate 서술 오기'),
    ('ko', '순열 불변성이 실측으로 확인된다', '평균 z로 분포 불변 증명'),
    ('ko', '이 논문의 \\*\\*모든 그래프\\*\\*', '정적 검사 범위 과장'),
    ('ko', '다중집합까지 (?:같다|보존된다)', '합·제곱합 → 다중집합(의미 변형)'),
    ('ko', '반구 안의 배선은 원리적으로 식별되지 않는다', '반구 내 배선 전부 식별 불가 일반화'),
    ('ko', '남는 자유도는\\s*\\n?\\*\\*세포형 · 반구 배분\\*\\*뿐', '합·제곱합 고정 → 자유도 하나'),
    #: D470 — 충분조건을 역방향(차이의 발생 보장)으로 넓히는 문장
    ('en', 'does change the law and is detected', 'D470: 다중집합 변경 → 반드시 검출'),
    ('en', 'such a change is detected', 'D470: 다중집합 변경 → 반드시 검출'),
    ('en', 'two such changes that this model\\s+detects easily', 'D470: 다중집합 변경 → 반드시 검출'),
    ('en', 'changes the per-cell multiset as soon as it changes the per-cell\\s+sums',
     'D470: 세포별 합 변경 → 다중집합 변경(맞교환 반례)'),
    ('en', 'multiset[^.]{0,40}(?:is|are) (?:therefore |then )?detected', 'D470: 다중집합 변경 → 반드시 검출'),
    ('en', '(?:changing|changes) the multiset[^.]{0,60}must (?:differ|change|show)',
     'D470: 다중집합 변경 → 반드시 차이'),
    ('ko', '다중집합이 달라지고 그 변경은\\s*\\n?\\s*검출된다', 'D470: 다중집합 변경 → 반드시 검출'),
    ('ko', '다중집합을 \\*\\*바꾸는\\*\\* 재배선은 검출되므로', 'D470: 다중집합 변경 → 반드시 검출'),
    ('ko', '쉽게 잡아내는 그런 변경이다', 'D470: 다중집합 변경 → 반드시 검출'),
    ('ko', '\\| \\*\\*검출한다\\*\\* \\|', 'D470: 표 머리글이 "검출한다"(역방향 보장)'),
    ('ko', '세포별 합이 달라지면 다중집합이 달라지고', 'D470: 세포별 합 변경 → 다중집합 변경(맞교환 반례)'),
   ],
   'required': [
    ('en', 'methods.tex', 'sufficient} condition and do not claim it is necessary'),
    ('ko', '02_methods.md', '**충분조건**이고, 일반적인 **필요조건으로 주장하지 않는다**'),
    ('en', 'methods.tex', 'no independent causal effect of the input statistics is identified here'),
    ('ko', '02_methods.md', '**입력 통계의 독립적 인과 효과는 식별하지 않는다**'),
    ('en', 'supplement.tex', 'do \\emph{not} demonstrate distributional equality'),
    ('ko', '05_supplement.md', '**양립하지만 분포 동일성을 실증하지 않는다**'),
    ('en', 'limitations.tex', 'relabelling that \\emph{preserves} that multiset, and not every rewiring inside a group'),
    ('ko', '04_limitations.md', '**군 안의 모든 재배선이 아니다**'),
    ('ko', '02_methods.md', '가정을 먼저 적는다'),
    ('ko', '02_methods.md', '같은 개수가 출력에 같은\n영향을 준다는 뜻은 아니다'),
    ('ko', '02_methods.md', '증거 종류마다 증명하는 범위가 다르다'),
    ('en', 'methods.tex', 'Fixed external drive'),
    ('en', 'methods.tex', 'Joint exchangeability within a group'),
    ('en', 'methods.tex', 'Permutation symmetry of the'),
    ('en', 'methods.tex', 'What each kind of evidence proves'),
    ('en', 'supplement.tex', 'weight distribution} changed there'),
    #: D470 — 정리의 방향(보존 → 불변)과 역방향 부정을 두 언어에 묶는다
    ('en', 'methods.tex', 'preservation of the joint multiset of weight'),
    ('en', 'methods.tex', 'is not a claim that the output distribution, or the behavioural performance, must then differ'),
    ('en', 'methods.tex', 'falls outside the proposition, so the identity it guarantees no longer applies'),
    ('en', 'limitations.tex', 'changes the multiset only when the collection of per-cell sums differs'),
    ('en', 'limitations.tex', 'which is weaker than saying the change must show up'),
    ('en', 'limitations.tex', 'is not covered by the invariance'),
    ('ko', '02_methods.md', '**이 명제가 지지하는 방향은 하나다**'),
    ('ko', '02_methods.md', '**반드시 발생한다는 의미는 아니다**'),
    ('ko', '04_limitations.md', '**반드시 검출된다는 뜻이 아니다**'),
    ('ko', '04_limitations.md', '다중집합으로서 달라질 때**뿐이고'),
    ('ko', '01_introduction.md', '차이가 반드시 생긴다는 뜻은'),
    ('ko', '02_methods.md', '| **보장이 사라진다** |'),
   ],
  },
  {
   'id': 'D9-alarm',
   'claim': '경보 출처 교환의 시스템 총효과만 측정했고, 경보 시점의 독립 효과는 측정하지 않았다',
   'evidence': [
    'paper/03_results.md §3.11',
    'results/p0/p0_5_factorial.json',
   ],
   'allowed': [
    '경보 축 교체 효과 0.3635',
    '방향 축 효과 미검출(구간 0 포함)',
   ],
   'forbidden': [
    ('en', 'we registered\\s*\\n?and ran it', '시점만 바꾼 실험을 등록·실행했다'),
    ('en', 'direction source does not, so the useful part', '방향 정보 무용 일반화'),
    ('en', 'therefore refute ``', '모든 대안 반박'),
    ('ko', '방향 정보가 (?:쓸모|유용하지) ?없', '방향 정보 무용 일반화'),
    ('ko', '반박하지만 \\*\\*', '모든 대안 반박'),
    ('en', 'would have to move the same\\s*\\n?way', '헛경보 → 두 계열 동일 방향이라는 논리'),
    ('en', 'direction source does not\\s*\\n?\\(', '방향 효과 없음 단정'),
    ('ko', '같은 쪽으로 움직여야 한다 — 그렇지 않다', '헛경보 → 두 계열 동일 방향이라는 논리'),
    ('ko', '헛경보가 회피를 만드는 양이라면', '헛경보 → 두 계열 동일 방향이라는 논리'),
   ],
   'required': [
    ('ko', '01_introduction.md', '경보 발생 시각을 따로 조작한 팔은 없다'),
    ('ko', '03_results.md', '방향 출처를 바꾼 효과는 검출되지 않았다'),
    ('ko', '03_results.md', '다른\n설명을 전부 반박했다고 적지 않는다'),
    ('en', 'results.tex', 'No experiment in this paper\ndoes that'),
    ('en', 'introduction.tex', 'not as evidence that direction\ninformation is useless'),
    ('en', 'results.tex', 'rule out every alternative account'),
   ],
  },
  {
   'id': 'D4-controller',
   'claim': '두 주요 연구의 폐루프 판정 팔은 모두 같은 v1이고, 확인 실험만 R0clip이다',
   'evidence': [
    'results/p0/condition_audit.json',
    'paper/03_results.md §3.7',
   ],
   'allowed': [
    '같은 v1 체크포인트 91507a3a',
    '실험 A와 바닥·천장 팔만 v5',
    '확인 실험은 R0clip',
   ],
   'forbidden': [
    ('en', 'differ in\\s+ten conditions, not only in the controller', 'D469: 두 연구가 제어기로 다르다는 서술'),
    ('en', 'Every closed-loop result in this paper is therefore a number',
     'D469: 모든 폐루프가 v1 제자리걸음이라는 일반화'),
    ('ko', '이 논문의 모든 폐루프 결과는', 'D469: 모든 폐루프가 v1 제자리걸음이라는 일반화'),
    ('ko', '2차\\(v5\\)', '2차를 v5로 표기'),
    ('en', 'the first study under a weaker controller', '1차가 약한 제어기라는 옛 표현'),
    ('en', 'differ in the\\s*\\n?controller and in nine further conditions', '제어기가 다르다는 오기'),
    ('en', 'every closed-loop arm in this paper ran on low-level controller v1', '모든 팔이 v1이라는 오기'),
   ],
   'required': [
    ('en', 'limitations.tex', 'The two studies \\emph{share} the low-level controller v1'),
    ('en', 'limitations.tex', 'ran on the retrained v5'),
    ('ko', '04_limitations.md', '**이 논문의 모든 폐루프 실행으로 넓히지 않는다**'),
    ('ko', '03_results.md', '두 연구가 같은 몸이다'),
    ('ko', '04_limitations.md', '제어기가 셋이고 섞이지 않는다'),
    ('en', 'results.tex', 'The two studies share that body'),
    ('en', 'limitations.tex', 'Three controllers, which are not interchangeable'),
   ],
  },
  {
   'id': 'D6-realisations',
   'claim': '반구 보존은 주 판독 5실현 · 보조 판독 2실현이고 계열 수준 보정 뒤 유지되지 않는다',
   'evidence': [
    'paper/03_results.md §3.7.7',
    'paper/05_supplement.md S13',
   ],
   'allowed': [
    '실현마다의 구간 분류',
    '묶음 평균 -0.0433은 본페로니 뒤 탈락',
   ],
   'forbidden': [
    ('en', 'second study ran two of the five registered realisations',
     'D469: 주 판독 실현 수를 둘로 적는다'),
    ('ko', '등록된 다섯 실현 가운데 둘\\*\\*\\(1차 최고', 'D469: 주 판독 실현 수를 둘로 적는다'),
    ('en', 'the shuffle wins in all five\\s*\\n?realisations', '보정 전 확정 제목'),
    ('ko', '\\*\\*\\(e\\) v2 — 반구 보존 GF: 다섯 실현 전부에서 섞기가 높다\\*\\*', '보정 전 확정 제목'),
    ('en', 'comparison is decided but confounded', '보정 전 확정 표현'),
    ('ko', '다섯 실현 전부에서 섞기가 높다 — 그런데 그 비교는 교란돼 있다', '보정 조건 누락 제목'),
   ],
   'required': [
    ('en', 'limitations.tex', 'ran all five registered realisations in the \\emph{primary} readout'),
    ('ko', '04_limitations.md', '주 판독에서 등록된 다섯 실현을 전부 돌렸고'),
    ('ko', '03_results.md', '주 판독은 **다섯 실현** 전부, 보조 판독은 **두'),
    ('ko', '03_results.md', '계열 수준 다중성\n보정에서 이 판정은 유지되지 않는다'),
    ('en', 'results.tex', 'does not\nsurvive the family-level multiplicity correction'),
    ('en', 'results.tex', 'the \\emph{secondary} readout has only two of them'),
   ],
  },
  {
   'id': 'D7-missing-rule',
   'claim': 'D452 등록 문서와 코드의 결측 규칙이 다르고 실제 결측은 0건이다',
   'evidence': [
    'docs/d452_prereg.md:56',
    'scripts/d452_analysis.py:98-105',
    'results/f4/f4_d452_confirm.json',
   ],
   'allowed': [
    '규칙 불일치 사실',
    '결측 0건 · 값 불변',
   ],
   'forbidden': [
    ('ko', '누락 0이다\\. 사전등록과 다르게 한 부분은 없다', '어긋남 없음이라는 단정'),
    ('en', 'nothing missing, no\\s*\\n?deviation from the registration', '어긋남 없음이라는 단정'),
   ],
   'required': [
    ('ko', '05_supplement.md', '등록 문서와 실행 코드가 어긋난 곳 하나'),
    ('en', 'supplement.tex', 'One place where the registration and the executed code differ'),
   ],
  },
  {
   'id': 'D8-defective',
   'claim': '결함 표시가 붙은 1차 연구의 ④ · ⑦ 비교는 기술적 이력이고 근거가 아니다',
   'evidence': [
    'paper/03_results.md §3.8',
    'paper/04_limitations.md 49',
   ],
   'allowed': [
    '2차 연구의 ⑥ − ⑦ = 0.1302를 역전의 근거로',
   ],
   'forbidden': [
    ('en', '\\\\num\\{N120\\} against\\s*\\n?\\\\num\\{N122\\} and \\\\num\\{N124\\} in the first study; and in the second', '결함 팔을 역전 근거로'),
    ('ko', '1차 \\*\\*0\\.3900\\*\\* \\[N120\\] 대 ④ \\*\\*0\\.2146\\*\\* \\[N122\\] · ⑦ \\*\\*0\\.1466\\*\\* \\[N124\\]이고 2차', '결함 팔을 역전 근거로'),
   ],
   'required': [
    ('ko', '01_introduction.md', '기술적 이력으로만\n남기고 이 역전의 근거로 쓰지 않는다'),
    ('en', 'discussion.tex', 'keep them as technical history'),
   ],
  },
  {
   'id': 'D10-reproduction',
   'claim': '재현은 저장소만 / 패키지까지 / 외부 재추출까지 / 불가능 네 단계다',
   'evidence': [
    'paper/05_supplement.md S15',
    'scripts/d463_d450_intervals.py:33',
   ],
   'allowed': [
    '단계별 필요 조건',
    'd463_d450_intervals.py가 dist/ 경로를 읽는다',
   ],
   'forbidden': [
    ('en', 'reviewer can recompute all of the above', '패키지가 전부를 받쳐 준다는 오기'),
    ('ko', '`make paper-check` 972줄', '낡은 줄 수'),
    ('ko', '`d463_d450_intervals\\.py` \\| \\*\\*된다\\*\\*', '저장소만으로 된다는 오기'),
    ('en', 'What cannot be re-run at all', "'원리적으로 불가능'으로 읽히는 제목"),
    ('ko', '\\*\\*4\\. 불가능한 전체 재실행\\*\\*', "'원리적으로 불가능'으로 읽히는 제목"),
   ],
   'required': [
    ('ko', '05_supplement.md', '심사 패키지가 더 필요한 재계산'),
    ('ko', '05_supplement.md', '외부 자료 재추출이 필요한 검증'),
    ('ko', '05_supplement.md', '불가능한 전체 재실행'),
    ('en', 'supplement.tex', 'What the repository alone supports'),
    ('en', 'supplement.tex', 'What needs\na review package as well'),
    ('en', 'supplement.tex', 'What cannot be re-run from the materials provided here'),
   ],
  },
 ]

#: 사람이 읽고 통과시킨 자리 — (주장, 언어, 파일, **승인된 문장 전체**, 내용 지문, 이유).
#: D469: 예외의 단위는 조각이 아니라 **문장 전체**다. 금지 문구를 담은 문장이 아래 문장과
#: **글자 그대로 같을 때만** 넘어간다. 승인 문장 앞 · 중간 · 끝에 절을 하나라도 끼워 넣으면
#: 문장이 달라지므로 걸린다. 문맥 근접으로 **자동으로 제외하지 않는다**.
#: 문장이 바뀌면 지문이 달라지고 그 자리는 **재심사 대상**으로 올라온다.
REVIEWED = [
 ('C1-bundle', 'ko', '03_results.md',
  '**"조건마다 다른 방향으로 있다"**가 측정된 사실이고, 등록 문안("같은 세포 수에서 배선\n구조가 값을 만든다")은 **이 설계가 식별하지 못하는 구조 효과를 전제한다** `[확실: D467]` —\n팔마다 입력 통계와 다시 적합된 판독이 따라 바뀌기 때문이다',
  '03863ddf2f', '등록 문안의 인용 — 바로 그 자리에서 전제를 부정한다'),
 ('C1-bundle', 'en', 'discussion.tex',
  'What the paper does \\emph{not} support is the stronger reading that wiring\nstructure creates value at equal cell count',
  'f0074ad9f9', '부정문'),
 ('C1-bundle', 'en', 'results.tex',
  'That \\inp{6} wins means a\nnarrow readout suits this task \\emph{within this set of inputs}, not that\nstructure creates value and not that narrow readouts are better in general,\nsince added dimensions also add false alarms',
  '040f803724', '부정문'),
 ('C1-bundle', 'en', 'results.tex',
  "All four measurements exclude\nzero, so the measured fact is not ``there is no difference'' but ``there is a\ndifference whose direction depends on the condition''; the pre-registered\nwording (``at equal cell count, wiring structure creates value'') presumes a\nstructural effect that this design does not identify, since each arm carries its\nown input statistics and its own refitted readout; where we quote that wording we\nreport what was registered rather than assert it",
  '29aefe76a6', '등록 문안의 인용 — 바로 그 자리에서 전제를 부정한다'),
 ('C1-bundle', 'en', 'introduction.tex',
  "The ratio of the\ntwo observed differences runs from \\num{N498} to \\num{N493}; it compares two\nconfigurations and is not the separation's share",
  'ee72399c70', '부정문'),
 ('C1-bundle', 'en', 'limitations.tex',
  "That \\emph{most} of the loss is the separation's\nshare is a separate and weaker claim, which we marked as an estimate because the\nsurviving fraction runs from \\num{N498} to \\num{N493} -- and which we now\n\\emph{withdraw to the extent} that the input-preserving crossing (limitation 14)\nleaves \\num{N591} with an interval covering zero, so that those fractions should\nno longer be read even as an upper bound on the separation's share",
  'ec83e7e479', '부정문'),
 ('C1-bundle', 'en', 'results.tex',
  "We \\emph{withdraw} the reading that most of\nthe loss is the separation's share; the ratio of the two observed differences\n(\\num{N498} to \\num{N493}, about half for one realisation) compares two\nconfigurations and attributes nothing",
  'ad794f4474', '철회 문장'),
 ('C1-bundle', 'ko', '03_results.md',
  '**(나) "그 손실의 대부분이 좌우 분리 몫이다"는 주장은 철회한다** `[확실: D465]` —\n   좌우 분리를 바꾸면서 **입력 통계와 판독을 고정한 팔이 없으므로** 어떤 몫도\n   식별되지 않는다',
  'a373970b58', '철회 선언'),
 ('C1-bundle', 'ko', '03_results.md',
  '**(나)** "그 손실의 대부분이 좌우 분리 몫이다"는 **철회한다**',
  '1cd21d7492', '철회 선언'),
 ('C1-bundle', 'ko', '04_limitations.md',
  '**두 축을 가르는 대조는 D388에서 돌렸고**\n    (가중치를 간선과 함께 옮기는 섞기 다섯) **다섯 전부 ⑥이 높아** 두 관측 차이의 비가\n    **0.5539** [N498]~**1.1538** [N493]이었다 → 적을 수 있는 것은 **"좌우를 교차시킨 그\n    구성들이 무손상보다 못한다"** `[확실]`이고, **"그 손실의 대부분이 좌우 분리 몫이다"는\n    D465에서 철회한다** `[확실: D465]` — 그 대조도 좌우 분리와 함께 **입력 합 · 두 GF\n    공유 전시냅스 · 재적합 판독**을 바꾸므로 분리 단독의 몫이 식별되지 않는다',
  '1bb988793b', '철회 선언'),
 ('C1-bundle', 'ko', '03_results.md',
  '등록 당시 그 갈래에 붙여 둔 문안은 "좌우 분리 붕괴만으로\n손실이 생긴다"였다 — **갈래가 적용됐다는 사실만 보고하고 그 인과 문장은 주장하지\n않는다** `[확실: D465]`',
  'ca5663c8dc', '등록 문안의 인용 — 바로 뒤에서 주장하지 않는다고 적는다'),
 ('C1-bundle', 'ko', '05_supplement.md',
  '같은 헛경보율에서의 우위나 "생물학적 배선만의 효과"를 주장하지 않는다(D456)',
  '22cf64b581', '부정문 — 같은 헛경보율 비교가 아님을 적는 문장'),
 #: D471 — 소스 공백 유연화(_flex)로 드러난 두 자리. 둘 다 **등록 문안을 인용하고 그 자리에서
 #: 부인·철회**하는 문장이고, 한국어 PDF(공백 없는 추출)에서도 같은 자리에서 걸린다.
 ('C1-bundle', 'ko', '03_results.md',
  '즉 2차원 판독과 31차원 판독의 비교이고, **배선이 있고 없음의 비교가 아니다.**\n  ⑥이 ②를 이긴다는 것은 **"이 입력 집합 안에서는 좁은 판독이 낫다"**는 뜻이지 "구조가\n  값을 만든다"는 뜻도, 좁은 판독이 일반적으로 낫다는 뜻도 아니다 — 차원이 늘면 헛경보도\n  함께 늘어난다(3.2의 ② 느린 이동 중 헛경보 0.115 대 ⑥ 0.000)',
  '04eddfe9c6', '등록 문안의 인용 — 같은 문장이 "…는 뜻도 … 아니다"로 부인한다 (D471: 줄바꿈 때문에 D470까지 패턴이 비켜 갔다)'),
 ('C1-bundle', 'ko', '03_results.md',
  '거기 붙여 둔 문안("같은 세포 수에서 배선 구조가 값을\n  만든다")은 **주장하지 않는다** `[확실: D467]` — ②와 ③은 입력 통계와 재적합 판독까지\n  함께 다르므로 이 관측은 두 구성의 성능 차이이고 독립적 구조 효과가 아니다(3.0 · 2.8 (ㅁ))',
  'b188779600', '등록 문안의 인용 — 같은 문장이 "주장하지 않는다"로 철회하고 까닭까지 적는다 (D471)'),
 ('C2-multiset', 'en', 'methods.tex',
  '\\emph{We do not claim that\npreserving the sum, or the sum and the sum of squares, is sufficient in\ngeneral}; that the sum dominates in the weight range of these graphs (at most 16\nsynapses per edge) is an observation about that range, at the input levels\ntested, and not a general property',
  '71f117f84e', '부정문'),
 ('C2-multiset', 'en', 'limitations.tex',
  'We withdraw the broader claim, made in an earlier revision, that\nwithin-hemisphere wiring is unidentifiable \\emph{in principle}: a rewiring inside\none hemisphere that changes the multiset is not covered by the invariance, and\n\\texttt{sumonly} and \\texttt{concentrate} are two changes of that kind whose\neffect on the giant-fibre output we measured (supplement S11) rather than\nderived',
  '1851a0feb1', '철회 선언 — 옛 일반화를 인용하고 그 자리에서 철회한다 (D470: 측정 · 유도를 가른 문장으로 고쳤다)'),
 ('C2-multiset', 'ko', '04_limitations.md',
  '**앞선 판이 적은 "반구 안의 배선은 원리적으로 식별되지 않는다"는\n    더 넓은 주장은 철회한다** `[확실: D467]` — 한 반구 안의 재배선이 **다중집합을 바꾸면**\n    그 재배선은 불변성이 **덮지 않는 쪽**에 놓이고, `sumonly` · `concentrate`는 그런 꼴의\n    변경 가운데 GF 출력에 대한 효과를 **유도한 것이 아니라 측정한** 두 예다(보충 S11)',
  '6bb8fb8c3e', '철회 선언 — 옛 일반화를 인용하고 그 자리에서 철회한다 (D470: 측정 · 유도를 가른 문장으로 고쳤다)'),
 ('D9-alarm', 'en', 'results.tex',
  'An earlier\nrevision drew a stronger inference here -- that if false alarms produced dodges\nthe two families would have to move the same way -- and we withdraw it: the two\nfamilies differ in more than their false-alarm rates (the global family also\npermutes weights, and both families change the input sum), so false alarms can\ncontribute to dodging in both while other differences set the ordering',
  '3e167de97b', '철회 문장 — 옛 논리를 인용하고 그 자리에서 철회한다'),
 ('D4-controller', 'en', 'first_study.tex',
  "Earlier versions of this manuscript called this section\n``the first study under a weaker controller'', which wrongly implied a stronger\ncontroller in the second",
  '1657bc3818', '옛 표현을 정정하는 문장'),
 ]

#: 위 예외를 **사람이 직접 읽은 수** (D469 항목 P0-3 F). `REVIEWED` 와 어긋나면 감사가
#: 실패한다 — 예외를 더하거나 빼면 반드시 다시 읽고 이 수를 고쳐야 한다.
EXCEPTIONS_REVIEWED_BY_HAND = 19

#: 자동 검사가 닿지 않는 자리 — **사람이 읽고 판정한 기록**이다 (항목 5-E).
#: 자동 결과와 섞지 않는다. 각 항목은 (주장, 어디를, 무엇을 확인했나, 판정).
HUMAN_REVIEW = [
 ("C1-bundle", "paper_en/sections/results.tex §'The wiring comparison'",
  "배선 비교 절 전체를 읽고, 관측된 성능 차이를 적은 문장과 그 차이를 배선에 귀속하는 문장을 가렸다",
  "해결 — 귀속 문장은 남지 않았다. 다만 '교차 대조가 손실을 줄였다'는 서술은 입력 합과 재적합 판독이 함께 바뀐 비교의 관측이다"),
 ("C1-bundle", "paper_en/sections/discussion.tex 전체",
  "'구조가 가치를 만든다'를 부정하는 문장 밖에서 구조 효과를 전제하는 서술이 있는지 읽었다",
  "해결 — 남은 서술은 모두 부정문 · 인용 · 후속 연구 제안이다"),
 ("C2-multiset", "paper_en/sections/methods.tex 2.8 · supplement S11",
  "가정 (가)~(마)와 S11의 각 팔 판정이 서로 모순되지 않는지 문단별로 맞댔다",
  "해결 — 공유 40 팔은 세 곳(방법 · S11 (i) · S11 (ii)) 모두에서 '가중치까지 바뀐 혼합 개입'으로 같게 적혀 있다"),
 ("C2-multiset", "정적 검사기가 실제로 검사한 그래프 목록",
  "scripts/d465_multiset_check.py 의 SHARE_COUNTS 와 음성 대조 둘을 세어 원고의 범위 서술과 맞댔다",
  "해결 — 그래프는 여섯 개뿐이고, 등록된 섞기 계열에는 돌리지 않았다는 사실을 두 언어에 적었다"),
 ("D9-alarm", "paper_en/sections/results.tex 헛경보 세 측정 · 한국어 3.7.4",
  "세 측정이 무엇을 좁히고 무엇을 좁히지 못하는지, 그리고 '두 계열 동일 방향' 논리가 남았는지 읽었다",
  "해결 — 그 논리는 두 언어에서 철회 문장으로 바뀌었고, 세 측정의 범위는 그대로 남겼다"),
 ("D4-controller", "서론 · 결과 3.7 · 한계 19 · 한계 52 · 1차 연구 표",
  "다섯 자리의 제어기 서술이 서로 어긋나지 않는지 맞댔다",
  "해결 — 다섯 자리 모두 '두 주요 연구는 같은 v1, 실험 A와 바닥·천장 팔은 v5, 확인 실험은 R0clip'으로 같다"),
 ("D6-realisations", "결과 3.7.6~3.7.7 · 한계 26 · 방법 2.2 · 보충 S13",
  "주 판독 5실현 · 보조 판독 2실현과 다중비교 보정 뒤의 지위가 네 자리에서 같은지 읽었다",
  "해결 — 네 자리 모두 보정 뒤 확정이 아니라고 적는다"),
 ("ledger-itself", "scripts/d465_claim_ledger.py 의 예외 19개 (REVIEWED 전부)",
  "예외마다 **승인한 문장 전체**를 다시 읽고, 그 문장이 철회 · 부정 · 인용 문맥인지 확인했다. "
  "D467까지 35개였던 조각 예외 가운데 **어느 금지 패턴도 걸리지 않는 18개는 지웠다** — "
  "쓰이지 않는 예외는 나중에 들어올 문장을 가려 줄 뿐이다",
  "해결 — 당시 17개 모두 그 문맥이고, D471의 두 추가 인용은 아래 별도 기록에 있다. "
   "현재 19개 각 항목의 마지막 칸이 그 근거다. 수는 "
  "EXCEPTIONS_REVIEWED_BY_HAND 로 코드에 박아 두었고, 어긋나면 감사가 실패한다"),
 ("C2-multiset", "D469 — 영문 Methods · Limitations · Supplement S11 · 한국어 2.8 · 한계 43 · S11",
  "식별 불가능성을 적은 자리를 전부 읽고, 정리가 보장하는 범위(다중집합을 **보존하는** 재배정)"
  "보다 넓게 적힌 문장을 가렸다. 결합분포의 분해를 필요조건으로 적은 자리도 같이 읽었다",
  "해결 — 여섯 자리를 고쳤다. 남은 '식별되지 않는다'는 전부 (가) 질문 자체 · (나) 배선과 "
  "해독기의 교락 · (다) 다중집합 보존 재배정을 가리키고, 그 셋은 이 설계가 실제로 못 가르는 것이다"),
 ("C1-bundle", "D469 — 재적합 범위: 영문 Methods 2.2 · 2.8 · Discussion · 한국어 1.3 · 2.6",
  "'팔마다 · 모든 팔에서 판독을 다시 적합한다'고 적은 자리를 전부 읽고, D403 교차 팔(X2 · X3)이 "
  "부모 보정을 그대로 쓴다는 사실과 맞댔다",
  "해결 — 다섯 자리를 '배선 비교 팔'로 좁혔고, 교차 팔이 아무것도 재적합하지 않는다는 문장을 "
  "두 언어에 적었다. 보충 S11 · S13의 '팔마다 적합'은 그 절이 다루는 배선 팔 안의 서술이라 그대로 뒀다"),
 ("D4-controller", "D469 — 제어기 · 제자리걸음 일반화: 영문 Limitations 3 · 35 · 한국어 한계 35 · 서론",
  "'두 연구가 제어기로 다르다' · '이 논문의 모든 폐루프가 제자리걸음 몸이다'를 실행 조건표와 맞댔다",
  "해결 — 두 연구는 같은 v1이고, v5(실험 A · 바닥 · 천장)와 R0clip(S9 · S10 확인)은 네 자리에서 "
  "따로 적는다. 표(Table 4)와 본문이 같은 말을 한다"),
 ("D6-realisations", "D469 — 실현 수: 영문 Limitations 3 · 한국어 한계 24 (e)",
  "반구 보존 재배선의 실현 수를 결과 3.7.6 · 방법 2.2 · 보충 S13과 맞댔다",
  "해결 — 주 판독 다섯 · 보조 판독 둘(s2 · s3)로 네 자리가 같아졌고, 다중성 보정 뒤 확정이 아니라는 "
  "말이 서론 · 한계 · 결과 · 논의 네 곳에 들어갔다"),
 ("typesetting", "D469 — 영문 본문 PDF 9쪽 실행 조건표와 넘침 경고 전체",
  "표를 전폭으로 옮긴 뒤 **쪽을 그림으로 렌더링해** 일곱 열과 네 행이 모두 읽히는지 눈으로 봤고, "
  "본문 · 보충의 넘침 경고를 하나씩 추적했다",
  "해결 — 본문 넘침 0 · 보충 넘침 0. 417.44pt 넘침(잘림)과 8.72pt · 6.46pt · 5.72pt · 4.02pt "
  "(여백 침범)가 모두 사라졌다. 텍스트 추출만으로 판정하지 않았다"),
 ("C2-multiset", "D470 — 역방향 보장: 영문 Methods 2.8 · Limitations 43 · 한국어 2.8 표 · "
  "한계 43 · 서론 머리글 · 초록 · 보충 S11",
  "\"다중집합이 바뀌면 반드시 검출된다\" 계열을 전부 읽고, (가) 세포별 가중치 변경 → 다중집합 변경 "
  "(나) 다중집합 변경 → 결과 분포 차이 두 단계를 각각 따져 봤다",
  "해결 — 일곱 자리를 고쳤다. (가)는 맞교환 반례로 거짓이고(합을 주고받으면 다중집합은 그대로), "
  "(나)는 정리가 주는 것이 동일성의 **충분조건**일 뿐이라 차이의 발생을 보장하지 않는다. 두 언어 모두 "
  "'보존 → 결합분포 불변(보장)' · '변경 → 보장 소멸(차이 보장 아님)'으로 적었고, sumonly · "
  "concentrate는 **측정**으로만 적는다. 초록 · 보충 S11의 올바른 방향 서술은 건드리지 않았다"),
 ("ledger-itself", "D470 — 바뀐 승인 문장 둘 (영문 limitations.tex · 한국어 04_limitations.md)",
  "두 예외의 **문장 전체**를 다시 읽고, 고친 뒤에도 철회 · 인용 문맥인지와 그 예외가 실제로 "
  "금지 패턴을 가리는지(하나씩 빼 보는 시험)를 확인했다",
  "해결 — 둘 다 옛 일반화를 인용하고 그 자리에서 철회하는 문장이고, 예외 수는 17개 그대로다. "
  "새 예외는 더하지 않았다"),
 ("C1-bundle", "D471 — 한국어 PDF 공백 소실로 드러난 두 자리: paper/03_results.md:284 · :803",
  "두 문장을 앞뒤 문맥까지 읽고 ① 현재 원고의 잘못된 주장인지 ② 등록 문안의 인용과 명시적 "
  "철회인지 ③ 판단 불가인지 가렸다. 둘 다 등록 문안을 따옴표로 인용하고 **같은 문장 안에서** "
  "부인한다 — :284는 '…는 뜻도 … 아니다', :803은 '…은 주장하지 않는다'이고 까닭(②와 ③은 입력 "
  "통계와 재적합 판독까지 함께 다르다)까지 적는다",
  "판정 = ② **인용 + 명시적 철회**. 예외 둘을 그 **문장 전체 · 파일 · 지문**에 묶어 더했다"
  "(17 → 19). 두 자리는 줄바꿈(`구조가 값을\n만든다`) 때문에 D470까지 소스에서도 비켜 갔고, "
  "이번에 소스 검사를 공백 유연(_flex)으로 바꾸면서 드러났다"),
 ("coverage", "D471 — 한국어 PDF 감사 경로",
  "ko 금지 패턴 43개가 한국어 PDF 본문에 맞을 수 있는지 세어 보고, 공백을 지운 본문으로 "
  "바꾼 뒤 걸리는 9자리를 하나씩 읽었다. 예외를 하나씩 빼 보며 **PDF 경로가 실제로 잡는지**도 확인했다",
  "해결 — 전에는 **43개 가운데 0개**가 맞을 수 있었다(완전 사각지대). 이제 5개 패턴이 9자리에서 "
  "맞고, 아홉 모두 승인된 인용 · 철회 문장 안이다. 한국어 예외 9개는 **전부 PDF 경로에서도 "
  "쓰인다**(하나 빼면 PDF가 적발한다)"),
 ("coverage", "PDF에서 검사하지 못한 패턴",
  "LaTeX 명령이 남아 PDF 본문에 그대로 맞댈 수 없는 금지 패턴을 세어 보고서에 적었다",
  "해결 — D467 시점에 못 본 패턴은 **0개**다(되돌아보기 묶음의 공백을 건드리지 않게 고쳤다). "
  "앞으로 LaTeX 명령이 든 패턴을 더하면 그때는 목록에 남고, 보고서가 그 목록을 그대로 싣는다"),
]


def _read(paths):
    return {p.name: p.read_text(encoding="utf-8") for p in paths if p.is_file()}


def _fp(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", "", text).encode("utf-8")).hexdigest()[:10]


def _pdf_text(path: Path) -> str:
    """PDF 본문. **실패하면 올린다** — 통과로 처리하지 않는다 (D467 항목 5-D).

    `-layout` 과 기본 모드는 두 단 조판에서 **왼 단과 오른 단의 글을 한 줄에 섞어**
    놓아 문장이 끊긴다. `-raw` 는 내용 흐름 순서로 뽑으므로 문장이 이어진다
    `[확실: D467 실측]`.
    """
    out = subprocess.run(["pdftotext", "-raw", str(path), "-"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"pdftotext 종료코드 {out.returncode}: {out.stderr.strip()[:200]}")
    body = out.stdout.strip()
    if len(body) < MIN_PDF_CHARS:
        raise RuntimeError(f"추출 본문이 {len(body)}자뿐이다 (최소 {MIN_PDF_CHARS}자)")
    return out.stdout


#: 문장 경계. 문단이 아니라 **문장**으로 끊는다.
_BOUND = re.compile(r"(?:\n\n|\n(?=[-#*|0-9])|\. |\.\n|\.\}|\? |! |\\\\|\|)")


def _sentence_span(text: str, start: int, end: int) -> tuple[int, int]:
    left = 0
    for m in _BOUND.finditer(text, 0, start):
        left = m.end()
    nxt = _BOUND.search(text, end)
    return left, (nxt.start() if nxt else len(text))


def _norm(text: str) -> str:
    """공백만 고른 꼴 — **원본끼리** 맞댈 때 쓴다."""
    return re.sub(r"\s+", " ", text).strip()


#: 승인 문장 안에서 PDF 조판 결과를 예측할 수 없는 명령 (번호 · 인용 · 표 뼈대).
_UNRENDERABLE = re.compile(
    r"\\(?:ref|cite|label|begin|end|toprule|midrule|bottomrule|S)\b(?:\{[^}]*\})?")


def _numbers() -> dict:
    r"""`\num{Nxxx}` 의 실제 값. PDF 본문에는 **값**이 찍히므로 펼쳐서 맞대야 한다."""
    f = ROOT / "paper_en/generated/numbers.tex"
    if not f.is_file():
        return {}
    return dict(re.findall(r"\\paperNdef\{(N\d+)\}\{([^}]*)\}",
                           f.read_text(encoding="utf-8")))


def _semantic_char(ch: str) -> bool:
    """[확실] 단어·숫자와 문장 경계를 보존한다. 공백/장식만 비교에서 제외한다."""
    return ch.isalnum() or ch in ".!?;:"


def _letters(text: str) -> str:
    """소스의 비교 서명. 이름은 호환용이며 숫자·문장 구두점도 보존한다."""
    out = re.sub(r"\\[A-Za-z]+\s*", " ", text)
    return "".join(c for c in _bare(out) if _semantic_char(c))


def _pdf_sentence_letters(sentence: str, nums: dict) -> str:
    r"""[확실] 승인 문장의 비교 서명: 단어·숫자·문장 구두점.

    num 명령은 등록된 값으로, inp 명령은 입력 번호로 펼친다.
    ref/cite 와 표 뼈대처럼 렌더링 값을 알 수 없는 명령은 제거한다.
    실제 PDF와 연속 대응이 안 되면 audit()이 확인 불가로 보고한다.
    """
    s = re.sub(r"\\num\{(N\d+)\}", lambda m: nums.get(m.group(1), m.group(1)), sentence)
    s = re.sub(r"\\inp\{([^}]*)\}", r"(\1)", s)
    return "".join(_letters(part) for part in _UNRENDERABLE.split(s) if part)


def _letters_index(flat: str) -> tuple[str, list]:
    """[확실] PDF의 단어·숫자·문장 구두점 서명과 본문 위치 색인."""
    letters, where = [], []
    for i, ch in enumerate(flat):
        if _semantic_char(ch):
            letters.append(ch)
            where.append(i)
    return "".join(letters), where


def _verify_in_pdf(approved: str, body: str) -> list | None:
    """[확실] 전체 승인 서명이 연속해서 정확히 한 번 있어야 한다.

    줄바꿈·공백·합자는 앞 단계에서 정규화한다. 새 단어, 삭제된 글자,
    문장 구두점을 다른 위치에서 빌려 채우지 않는다. 모호하면 확인 불가다.
    """
    if not approved:
        return None
    start = body.find(approved)
    if start < 0 or body.find(approved, start + 1) >= 0:
        return None
    return [(start, start + len(approved))]


def _pdf_context_matches(sentence: str, source: str, nums: dict,
                         body: str, spans: list) -> bool:
    """[확실] 승인 문장 바로 앞·뒤에 새 절이 붙었는지도 확인한다.

    문장 중간에서 시작/끝나는 기존 승인 구간은 소스의 나머지 문맥까지
    일치해야 한다. 조판이 문장 안에 표/머리글을 넣으면 자동 면제하지 않고
    수동 검토로 보낸다. 문서 처음/끝은 문장 경계로 취급한다.
    """
    if source.count(sentence) != 1 or len(spans) != 1:
        return False
    at = source.index(sentence)
    before = _pdf_sentence_letters(source[:at], nums)
    after = _pdf_sentence_letters(source[at + len(sentence):], nums)
    lo, hi = spans[0]
    def edge(text: str, left: bool) -> tuple[str, str]:
        parts = re.split(r"([.!?])", text)
        if left:
            return parts[-1], parts[-2] if len(parts) > 1 else ""
        return parts[0], parts[1] if len(parts) > 1 else ""

    def agrees(expected: tuple, actual: tuple) -> bool:
        # A document edge can replace a sentence boundary; two present boundary
        # marks must agree (a question is not the approved declarative sentence).
        return expected[0] == actual[0] and (
            not expected[1] or not actual[1] or expected[1] == actual[1])

    return (agrees(edge(before, True), edge(body[:lo], True))
            and agrees(edge(after, False), edge(body[hi:], False)))


def _pdf_excused(spans: list, lo: int, hi: int) -> bool:
    """[확실] 전체 문장·양쪽 문맥 검증을 통과한 한 구간 안에서만 면제한다.

    audit()은 확인되지 않은 문장/조각을 이 목록에 넣지 않는다.
    """
    return hi > lo and any(a <= lo and hi <= b for a, b in spans)


#: 어느 원고 파일이 어느 PDF로 조판되는가 — 승인 문장을 **그 PDF 안에서** 확인한다.
_PDF_OF_SOURCE = {"supplement.tex": "supplement.pdf"}


def _pdf_of(lang: str, fname: str) -> str:
    if lang == "ko":
        return "paper_ko.pdf"
    return _PDF_OF_SOURCE.get(fname, "main.pdf")


#: [확실] Unicode 합자와 현재 T1 PDF의 ToUnicode 제어코드 표현을 복원한다.
#: 정상 영문 ff/fi/fl을 지우지 않는다: 새로 삽입된 글자를 숨기면 안 된다.
_LIGATURES = (("\ufb03", "ffi"), ("\ufb04", "ffl"), ("\ufb00", "ff"),
              ("\ufb01", "fi"), ("\ufb02", "fl"))
_T1_TEXT = {"\x1b": "ff", "\x1c": "fi", "\x1d": "fl", "\x1e": "ffi", "\x1f": "ffl",
            "\x10": '"', "\x11": '"', "\x15": "\u2013", "\x16": "\u2014"}


def _delig(text: str) -> str:
    for lig, plain in (*_LIGATURES, *_T1_TEXT.items()):
        text = text.replace(lig, plain)
    return text


def _pdf_flat(text: str) -> str:
    """[확실] 추출 글자를 보존하면서 합자·실제 줄끝 하이픈·공백을 정규화한다."""
    # Only a literal word-ending hyphen across a physical line break is joined.
    # A dash between clauses is not a missing character.
    out = re.sub(r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)", "", text)
    out = _delig(out)
    out = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", out)
    out = re.sub(r"[\u2010-\u2015]", "-", out)
    return re.sub(r"\s+", " ", out)


def _bare(text: str) -> str:
    """표기 기호를 떼고 공백을 모두 지워 **PDF 본문과 원본 문장을 맞댄다**."""
    out = re.sub(r"\\(?:emph|texttt|textbf|num|inp|S)\{", "", text)
    out = re.sub(r"[*`${}~\\]", "", out)
    out = out.replace("--", "-")
    out = re.sub(r"[\u2010-\u2015]", "-", out)
    out = re.sub(r"[\u2018\u2019\u201c\u201d'\"]", "", out)
    #: 사상 없는 글리프는 제어 문자로 떨어진다 (`` '' -- 따위)
    out = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", out)
    out = _delig(out).replace("-", "")
    return re.sub(r"\s+", "", out)


#: 되돌아보기 묶음(고정 폭이어야 한다)은 건드리지 않고 나머지 공백만 바꾼다.
_LOOKBEHIND = re.compile(r"(\(\?<[=!][^)]*\))")


def _flex(pattern: str, glue: str = "\\s+") -> str:
    r"""금지 정규식의 **글자 그대로의 공백**을 `glue` 로 바꾼다 `[확실: D471]`.

    원고는 줄을 80자에서 끊으므로 `구조가 값을 만든다` 는 소스에서 `구조가 값을\n만든다`
    로 적혀 있을 수 있고, 공백을 글자 그대로 맞추면 **줄바꿈 하나로 금지 패턴을 비켜
    간다**. 소스 검사는 `\s+`(공백이 **한 번 이상**), 한국어 PDF 검사는 `""`(공백이
    **지워진** 본문)로 맞댄다.
    """
    parts = _LOOKBEHIND.split(pattern)
    return "".join(part if i % 2 else re.sub(r"(?<!\\)\s+", lambda _m: glue, part)
                   for i, part in enumerate(parts))


def _pdf_pattern(pattern: str, glue: str = "\\s+") -> str | None:
    r"""금지 정규식을 PDF 본문에 맞댈 수 있게 고친다. **못 고치면 None** (숨기지 않고 보고한다).

    `glue` 는 패턴 안의 공백을 무엇으로 바꿀지다 `[확실: D471]` — 영문 본문은 `\s+`,
    **한국어 본문은 `""`** 다. `pdftotext` 는 한국어를 낱말 사이 공백 없이 뽑고 줄바꿈
    자리에는 거꾸로 공백을 끼워 넣으므로(실측: `구조가값을만든 다`), 공백을 **지운 본문**에
    **공백을 지운 패턴**을 맞대야 한다. `\s*` 로 느슨하게 푸는 것과 달리 이 꼴은 공백을
    아예 **사실로 쓰지 않으므로**, 걸린 자리는 따로 **문장 경계 검사**를 거친다.
    """
    p = pattern
    for cmd in ("emph", "textbf", "texttt", "num", "inp"):
        p = p.replace("\\\\" + cmd + "\\{", "")
    p = p.replace("\\\\\\\\", " ").replace("\\{", "").replace("\\}", "")
    p = p.replace("\\*\\*", "").replace("\\*", "")
    p = re.sub(r"[\u2010-\u2015]", "-", p.replace("--", "-"))
    p = p.replace("`", "").replace(r"\|", "")
    # Escaped whitespace tokens have their own quantifiers. Removing just \n
    # would leave ? attached to the preceding Korean character.
    if glue == "":
        p = re.sub(r"(?<!\\)\\[snrt](?:[+*?]|\{\d+(?:,\d*)?\})?", "", p)
        p = re.sub(r"(?<!\\)\s+[?*+]?", "", p)
    else:
        p = re.sub(r"(?<!\\)\\[nrt]\?", lambda _m: r"\s*", p)
        p = re.sub(r"(?<!\\)\\[nrt]", lambda _m: r"\s+", p)
    p = _delig(p)
    p = _flex(p, glue)
    if re.search(r"\\\\[A-Za-z]", p):
        return None
    try:
        re.compile(p)
    except re.error:
        return None
    return p


def _squeeze_index(flat: str) -> tuple[str, list]:
    """공백을 **지운** 본문과, 그 글자가 본문 어디에서 왔는지의 색인 (D471)."""
    kept, where = [], []
    for i, ch in enumerate(flat):
        if not ch.isspace():
            kept.append(ch)
            where.append(i)
    return "".join(kept), where


def _squeezed_sentences(sources: dict, lang: str) -> list:
    """소스 원고를 **문장으로 끊고 공백을 지운** 목록 — PDF에서 걸린 문구가 소스의
    **한 문장 안**에 있는지 보는 데 쓴다 (D471 문장 경계 검사)."""
    out = []
    for text in sources.get(lang, {}).values():
        pos = 0
        for m in _BOUND.finditer(text):
            out.append(re.sub(r"\s+", "", text[pos:m.start()]))
            pos = m.end()
        out.append(re.sub(r"\s+", "", text[pos:]))
    return [s for s in out if s]


def _check_exceptions(sources: dict) -> list[dict]:
    """예외가 지문과 맞고, 그 파일에 **정확히 한 번** 나오는지 (D467 항목 5-B).

    D469: 예외는 이제 **승인된 문장 전체**다. 문장이 달라지면 지문이 달라지고, 그
    자리는 **재심사 대상**으로 올라온다 (항목 P0-3 B).
    """
    problems = []
    if len(REVIEWED) != EXCEPTIONS_REVIEWED_BY_HAND:
        problems.append({"claim": "ledger-itself", "file": "d465_claim_ledger.py",
                         "kind": f"예외 {len(REVIEWED)}개인데 사람 검토 기록은 "
                                 f"{EXCEPTIONS_REVIEWED_BY_HAND}개다 — 다시 읽고 수를 맞춰라",
                         "snippet": "REVIEWED vs HUMAN_REVIEW"})
    for claim, lang, fname, snippet, fingerprint, why in REVIEWED:
        if not why:
            problems.append({"claim": claim, "file": fname, "kind": "근거가 비어 있다",
                             "snippet": snippet[:90]})
        if _fp(snippet) != fingerprint:
            problems.append({"claim": claim, "file": fname, "kind": "지문 불일치",
                             "snippet": snippet[:90], "expected": fingerprint,
                             "actual": _fp(snippet)})
            continue
        text = sources[lang].get(fname)
        if text is None:
            problems.append({"claim": claim, "file": fname, "kind": "파일 없음",
                             "snippet": snippet[:90]})
            continue
        hits = text.count(snippet)
        if hits != 1:
            problems.append({"claim": claim, "file": fname,
                             "kind": f"그 파일에 {hits}번 나온다 (1이어야 한다)",
                             "snippet": snippet[:90], "why": why})
    return problems


def audit(with_pdf: bool = False, sources: dict | None = None,
          pdfs: list | None = None) -> dict:
    """원장 감사. `sources` · `pdfs` 를 주면 그것을 본다 (변형 시험이 실제 이 경로를 쓴다)."""
    if sources is None:
        sources = {"ko": _read(KO), "en": _read(EN)}
    findings, missing = [], []
    exception_problems = _check_exceptions(sources)
    for entry in LEDGER:
        for lang, pattern, why in entry["forbidden"]:
            #: D471: 줄바꿈 하나로 비켜 가지 못하게 공백을 유연하게 맞댄다
            flexible = _flex(pattern)
            for name, text in sources[lang].items():
                #: 이 파일에서 **사람이 통째로 읽고 승인한 문장들**
                mine = [_norm(s) for c, l, fn, s, _f, _w in REVIEWED
                        if c == entry["id"] and l == lang and fn == name]
                for m in re.finditer(flexible, text):
                    span = _sentence_span(text, m.start(), m.end())
                    #: 부분 일치 · 문장 겹침으로는 넘어가지 않는다 — 문장이 **그대로**
                    #: 승인된 문장이어야 한다 (D469 항목 P0-3 A · B).
                    if _norm(text[span[0]:span[1]]) in mine:
                        continue
                    findings.append({
                        "claim": entry["id"], "lang": lang, "file": name,
                        "line": text.count("\n", 0, m.start()) + 1,
                        "sentence_full": text[span[0]:span[1]].strip(),
                        "why_forbidden": why, "match": m.group(0)[:120],
                        "sentence": text[span[0]:span[1]].strip()[:400]})
        for lang, fname, needle in entry["required"]:
            text = sources[lang].get(fname, "")
            if re.sub(r"\s+", " ", needle) not in re.sub(r"\s+", " ", text):
                missing.append({"claim": entry["id"], "lang": lang, "file": fname,
                                "missing_required": needle})
    report = {"stage": "d465_claim_ledger (strict PDF context and rendered-pattern audit)",
              "claims": len(LEDGER),
              "forbidden_patterns": sum(len(e["forbidden"]) for e in LEDGER),
              "required_statements": sum(len(e["required"]) for e in LEDGER),
              "reviewed_exceptions": len(REVIEWED),
              "human_reviews": len(HUMAN_REVIEW),
              "self_limitation": "[확실] 자동 문자열 검사는 **모든 의미적 모순을 잡지 못한다**. "
                                 "사람의 문맥 검토는 HUMAN_REVIEW에 따로 적는다",
              "exception_problems": exception_problems,
              "source_findings": findings,
              "missing_required": missing}
    if with_pdf:
        pdf_findings, pdf_errors, not_checked, unverifiable = [], [], [], []
        suspect = []
        nums = _numbers()
        sq_sentences = {l: _squeezed_sentences(sources, l) for l in ("ko", "en")}
        rendered_source = {l: [_pdf_sentence_letters(s, nums) for s in sq_sentences[l]]
                           for l in ("ko", "en")}
        for pdf in (PDFS if pdfs is None else pdfs):
            if not pdf.is_file():
                pdf_errors.append({"pdf": pdf.name, "error": "파일이 없다"})
                continue
            try:
                text = _pdf_text(pdf)
            except Exception as exc:
                pdf_errors.append({"pdf": pdf.name, "error": str(exc)[:200]})
                continue
            flat = _pdf_flat(text)
            letters, where = _letters_index(flat)
            lang = "ko" if "ko" in pdf.name else "en"
            #: 한국어 추출은 낱말 사이 공백을 잃고 줄바꿈 자리에 공백을 끼워 넣는다 →
            #: 공백을 **지운 본문**에 맞대고 걸린 자리를 본문 위치로 되돌린다 (D471).
            squeezed, sq_where = _squeeze_index(flat) if lang == "ko" else ("", [])
            #: ① 이 PDF로 조판되는 승인 문장을 **문장 전체**로 먼저 확인한다 (D470).
            #:    확인된 문장만 덩어리를 남기고, 확인되지 않은 문장은 `lost` 로 간다.
            verified: dict = {}
            lost = []
            for claim, l, fname, sentence, _f, _w in REVIEWED:
                if l != lang or _pdf_of(l, fname) != pdf.name:
                    continue
                spans = _verify_in_pdf(_pdf_sentence_letters(sentence, nums), letters)
                if (spans is None or not _pdf_context_matches(
                        sentence, sources.get(l, {}).get(fname, ""), nums, letters, spans)):
                    lost.append((claim, fname, sentence))
                else:
                    verified.setdefault(claim, []).extend(spans)
            #: ② 금지 문구는 **확인된 문장에서 글자 그대로 온 덩어리 안**에서만 넘어간다.
            for entry in LEDGER:
                for plang, pattern, why in entry["forbidden"]:
                    if plang != lang:
                        continue
                    pat = _pdf_pattern(pattern, glue="" if lang == "ko" else "\\s+")
                    if pat is None:
                        not_checked.append({"pdf": pdf.name, "claim": entry["id"],
                                            "pattern": pattern,
                                            "reason": "LaTeX 명령이 남아 PDF 본문에 맞댈 수 없다"})
                        continue
                    for m in re.finditer(pat, squeezed if lang == "ko" else flat):
                        if lang == "ko":
                            start = sq_where[m.start()]
                            end = sq_where[m.end() - 1] + 1
                        else:
                            start, end = m.start(), m.end()
                        lo = bisect.bisect_left(where, start)
                        hi = bisect.bisect_left(where, end)
                        if _pdf_excused(verified.get(entry["id"], []), lo, hi):
                            continue
                        span = _sentence_span(flat, start, end)
                        row = {"pdf": pdf.name, "claim": entry["id"],
                               "why_forbidden": why, "match": m.group(0)[:160],
                               "sentence": flat[span[0]:span[1]][:400]}
                        #: 공백을 지우고 맞댔으므로 **떨어져 있던 두 토막을 이어 붙여**
                        #: 걸렸을 수 있다 — 그런 경우는 걸린 자리 **안에 공백이 있다**.
                        #: 이어 붙인 자리이면서 소스의 **한 문장** 안에도 없으면 적발로
                        #: 단정하지 않되 **조용히 통과시키지도 않는다**(수동 검토) (D471).
                        joined = any(ch.isspace() for ch in flat[start:end])
                        table_context = r"\|" in pattern
                        # A newly reachable rendered-source phrase is NOT automatically
                        # excused. Its unregistered quotation/retraction context needs review.
                        source_context = (not any(c == entry["id"] and l == lang
                                                  for c, l, *_rest in REVIEWED)
                                          and any(_letters(m.group(0)) in s
                                                  for s in rendered_source[lang]))
                        if (table_context or source_context or (lang == "ko" and joined
                                and not any(m.group(0) in s for s in sq_sentences["ko"]))):
                            if table_context:
                                row["kind"] = "표의 셀/행 대응을 텍스트만으로 확정할 수 없어 수동 검토가 필요하다"
                            elif source_context:
                                row["kind"] = ("소스에도 표시 문구가 있지만 승인된 전체 문장과의 대응은 "
                                               "확인되지 않았다. 인용·철회 여부를 수동 검토해야 한다")
                            else:
                                row["kind"] = ("조판이 띄워 놓은 토막을 공백을 지워 이은 자리이고, "
                                               "소스의 어느 한 문장 안에도 없다. 수동 검토가 필요하다")
                            row["pdf_region"] = flat[start:end][:120]
                            suspect.append(row)
                        else:
                            pdf_findings.append(row)
            #: ③ 금지 문구를 담은 승인 문장을 PDF에서 확인할 수 없으면 **조용히 통과시키지
            #:    않는다** — 수동 검토를 요구하고 감사를 실패시킨다 (D470 항목 2).
            for claim, fname, sentence in lost:
                covers = [why for e in LEDGER if e["id"] == claim
                          for l2, pat, why in e["forbidden"]
                          if l2 == lang and _pdf_pattern(pat) is not None
                          and re.search(_flex(pat), sentence)]
                if not covers:
                    continue
                unverifiable.append({
                    "pdf": pdf.name, "claim": claim, "file": fname,
                    "kind": "승인 문장 전체를 PDF 본문에서 확인할 수 없다 — "
                            "통과가 아니라 **수동 검토**가 필요하다",
                    "sentence": _norm(sentence)[:200],
                    "would_cover": covers[:3]})
        report["pdf_findings"] = pdf_findings
        report["pdf_errors"] = pdf_errors
        report["pdf_exception_unverifiable"] = unverifiable
        report["pdf_boundary_suspect"] = suspect
        report["patterns_not_checked_in_pdf"] = not_checked
    return report


def main(argv: list[str]) -> int:
    with_pdf = "--pdf" in argv
    out = [a for a in argv[1:] if not a.startswith("--")]
    report = audit(with_pdf)
    dest = Path(out[0]) if out else ROOT / "reports/d465/claim_ledger.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                    encoding="utf-8")
    bad = (report["source_findings"] + report["missing_required"]
           + report["exception_problems"] + report.get("pdf_findings", [])
           + report.get("pdf_errors", [])
           + report.get("pdf_exception_unverifiable", [])
           + report.get("pdf_boundary_suspect", [])
           + report.get("patterns_not_checked_in_pdf", []))
    print(f"[claim-ledger] 주장 {report['claims']}개 · 금지 {report['forbidden_patterns']}개 · "
          f"필수 {report['required_statements']}개 · 검토 예외 {report['reviewed_exceptions']}개 · "
          f"사람 검토 {report['human_reviews']}건")
    for f in report["exception_problems"]:
        print(f"  [예외] {f['claim']} {f.get('file')} {f['kind']} → {f['snippet'][:60]!r}")
    for f in report["source_findings"]:
        print(f"  [원본] {f['claim']} {f['file']}:{f['line']} ({f['why_forbidden']}) "
              f"→ {f['match'][:70]!r}")
    for f in report["missing_required"]:
        print(f"  [누락] {f['claim']} {f['lang']}/{f['file']} ← {f['missing_required'][:60]!r}")
    for f in report.get("pdf_errors", []):
        print(f"  [PDF 실패] {f['pdf']}: {f['error']}")
    for f in report.get("pdf_exception_unverifiable", []):
        print(f"  [PDF 예외 확인 불가] {f['claim']} {f['pdf']} ← {f['file']}: {f['kind']} "
              f"→ {f['sentence'][:60]!r}")
    for f in report.get("pdf_boundary_suspect", []):
        print(f"  [PDF 경계 의심] {f['claim']} {f['pdf']} ({f['why_forbidden']}) "
              f"→ {f['match'][:50]!r}: {f['kind']}")
    for f in report.get("pdf_findings", []):
        print(f"  [PDF] {f['claim']} {f['pdf']} ({f['why_forbidden']}) → {f['match'][:70]!r}")
    if with_pdf and report["patterns_not_checked_in_pdf"]:
        print(f"  [검토 필요] PDF에서 못 본 금지 패턴 {len(report['patterns_not_checked_in_pdf'])}개 "
              f"— 원본에서만 검사됐다 (보고서에 목록이 있다)")
    display = dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest
    if bad:
        print(f"[claim-ledger] 문제 {len(bad)}건 — {display}")
        return 1
    print(f"[claim-ledger] 모순 없음 — {display}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
