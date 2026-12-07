# -*- coding: utf-8 -*-
"""서비스 소개 — 랜딩

건당 과금 서비스를 전제로 한 소개 화면. 무엇을 하는가 · 어떻게 동작하는가 ·
무엇이 다른가 · 요금 · 신뢰 근거 순으로 배치한다.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import streamlit as st

from core import auth, store, ui

ui.setup("서비스 소개")
ui.navbar()

MODELS = pathlib.Path(__file__).resolve().parent / "models"


def _load(name: str) -> dict:
    p = MODELS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


stats = _load("descriptor_stats.json")
active = _load("active_ratio.json")
adref = _load("ad_reference.json")
n_train = stats.get("n_molecules", 7039)
overall = active.get("endpoints", {}).get("label_EDC_overall", {})
sim_thr = adref.get("similarity", {}).get("threshold", 0.6)

# ---------------------------------------------------------------- Hero
# 헤더에서 뺀 브랜드 설명을 여기에 둔다.
st.markdown(f"""
<div class="hero">
  <span class="tag">Tox21 {n_train:,}건 학습 · OECD QSAR 5원칙 대응</span>
  <h2>EDC Screening</h2>
  <p class="lead">AI 기반 내분비계 장애물질 스크리닝</p>
  <p>화학물질의 내분비계 장애(EDC) 가능성을 스크리닝해 <b>검토 우선순위</b>를
  제시하고, 그 판단 근거·적용범위·불확실성을 <b>규제 문서 양식</b>으로 산출합니다.
  모든 물질에 같은 검토 자원을 쓰는 방식에서, 위험 가능성이 높은 물질에
  전문가 자원을 집중하는 방식으로 전환하는 것을 목표로 합니다.</p>
</div>""", unsafe_allow_html=True)

u = auth.current_user()
c1, c2, c3 = st.columns([1, 1, 2.2])
if u:
    if c1.button("물질 판정하기", type="primary", use_container_width=True):
        st.switch_page("pages/2_단건_입력.py")
    if c2.button("분석 내역", use_container_width=True):
        st.switch_page("pages/5_분석_내역.py")
    c3.caption(f"{u.name}님으로 로그인되어 있습니다 · 잔여 크레딧 {u.credits}건")
else:
    if c1.button("무료로 시작하기", type="primary", use_container_width=True):
        st.switch_page("pages/1_로그인.py")
    if c2.button("로그인", use_container_width=True):
        st.switch_page("pages/1_로그인.py")
    c3.caption(f"가입 시 {store.SIGNUP_CREDITS}건 체험 크레딧을 지급합니다 · "
               f"신용카드 등록 불필요")

ui.cards([
    ("학습 데이터", f"{n_train:,}", "Tox21 · Low Confidence 제외"),
    ("평가 Endpoint", "5 + 2", "NR 5종(Overall) + LBD 2종(Risk Flag)"),
    ("EDC Active 비율",
     f"{overall.get('active_ratio', 0.254) * 100:.1f}%", "불균형 데이터 · Recall 우선 설계"),
    ("적용범위 기준", f"유사도 {sim_thr}", "scaffold 제외 분포 하위 10%"),
])

# ---------------------------------------------------------------- 무엇이 다른가
ui.section("무엇이 다른가", "벤치마크한 상용·학술 서비스와 비교해 우리만 제공하는 것")
ui.feature_cards([
    ("🚫", "예측할 수 없으면 예측하지 않습니다",
     "적용범위를 벗어난 물질에는 등급을 부여하지 않고 <b>판정 보류</b>로 분류합니다. "
     "확률값은 참고값으로만 남기고 고객 전달 문서에서는 제외합니다. "
     "벤치마크한 3개 서비스는 모두 적용범위 밖에서도 예측값을 그대로 제시합니다."),
    ("📐", "불확실성을 문서에 채웁니다",
     "상용 도구로 뽑은 QPRF 실물에서 <b>예측의 불확실성</b> 칸은 비어 있었습니다. "
     "유사물질의 Label Confidence, endpoint별 모델 성능, 국소 정확도로 이 칸을 "
     "채웁니다. OECD Principle 4에 해당하는 항목입니다."),
    ("🧭", "신호 불일치를 버리지 않습니다",
     "Pathway 반응과 LBD 결합을 조합해 <b>Risk Flag 4등급</b>으로 제시합니다. "
     "두 신호가 어긋나는 경우를 무시하지 않고 추가 검토 대상으로 분리합니다."),
    ("📄", "우려 없음도 문서로 남깁니다",
     "Low 판정도 동일한 형식의 보고서로 산출합니다. 규제 대응에서는 "
     "\"검토했고 우려 없음\"을 문서로 남기는 것 자체가 근거가 됩니다."),
])

# ---------------------------------------------------------------- 동작 방식
ui.section("동작 방식")
ui.steps([
    ("1", "물질 등록", "SMILES · 구조 그리기 · CAS · 물질명<br>인식된 구조를 그림으로 확인"),
    ("2", "적용범위 판정", "모델이 판단할 자격이 있는지 먼저 확인<br>Descriptor 범위 · 구조 단편 · 유사도 · Leverage"),
    ("3", "AI Screening", "NR 5종 + LBD 2종 예측<br>Overall Label과 검토 등급 산정"),
    ("4", "근거 제시", "유사물질 Top 5 · 실측값 대조<br>불확실성 · 기여 기술자"),
    ("5", "문서 산출", "Screening Report · QPRF<br>QMRF 첨부"),
])

# ---------------------------------------------------------------- 등급
ui.section("판정 등급과 권고 행동")
ui.table(
    ["등급", "의미", "권고 행동", "검토 비용"],
    [[ui.grade_badge("High"), "위험 신호가 강하고 모델이 판단 가능한 범위",
      "즉시 정밀검토 — 문헌조사 · 자료구매", "높음"],
     [ui.grade_badge("Medium"), "중간 수준 신호",
      "축약 검토 — 기존 자료 · 공개 DB 확인", "중간"],
     [ui.grade_badge("Low"), "위험 신호 없음",
      "기록 보관 — 검토 결과를 문서로 남김", "낮음"],
     [ui.grade_badge(None, withheld=True), "<b>모델이 판단할 수 없는 물질</b>",
      "전문가 수동 검토 — 예측값 제시 안 함", "높음 · 절감 효과 없음"]],
    widths=["13%", "27%", "40%", "20%"])
st.markdown('<p class="note">등급은 검토 자원을 어디에 쓸지 정하는 기준입니다. '
            '임계값은 Recall 목표와 정밀검토 가용 자원에서 각각 산출합니다.</p>',
            unsafe_allow_html=True)

# ---------------------------------------------------------------- 요금
ui.section("요금", "건당 과금 · 판정 1건 = 크레딧 1개")
st.markdown(f"""
<div class="price">
  <div class="pc on">
    <div class="nm">체험</div>
    <div class="pr">무료<small> · {store.SIGNUP_CREDITS}건</small></div>
    <ul><li>가입 시 자동 지급</li><li>전체 기능 사용</li>
        <li>Screening Report · QPRF 산출</li><li>신용카드 등록 불필요</li></ul>
  </div>
  <div class="pc">
    <div class="nm">건당</div>
    <div class="pr">협의<small> / 1건</small></div>
    <ul><li>사용한 만큼만 과금</li><li>분석 내역 보관</li>
        <li>문서 재발급 무료</li><li>최소 약정 없음</li></ul>
  </div>
  <div class="pc">
    <div class="nm">기업 · 정액</div>
    <div class="pr">협의<small> / 월</small></div>
    <ul><li>다건 일괄 등록</li><li>사용자 계정 다수</li>
        <li>켐토피아 규제정보 DB 연계</li><li>양식 맞춤</li></ul>
  </div>
</div>
<p class="note">요금은 확정되지 않았습니다. 실제 단가는 켐토피아의 검토 시간·비용
정보를 반영해 산정할 예정입니다.</p>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- 신뢰 근거
ui.section("신뢰 근거")
c1, c2 = st.columns([1.1, 1])
with c1:
    st.markdown("""
**학습 데이터** · Tox21 공개 실험 데이터. 미국 NIH·EPA·FDA·NCATS 공동
프로그램의 고속 스크리닝 결과입니다. 측정된 endpoint가 0~1개뿐인 물질
542건을 제외하고 **7,039건**을 사용합니다.

**적용범위 판정** · 6개 방법을 계산하고 그중 4개를 종합 판정에 반영하며,
적용 중인 방법 하나라도 벗어나면 적용범위 외로 봅니다. 유사도 임계값은 같은 Murcko scaffold를 제외한 최근접 유사도 분포에서
산출했습니다. 학습셋 내부 분포를 그대로 쓰면 신규 물질을 과도하게
탈락시키기 때문입니다.

**문서 표준** · OECD QSAR 5원칙에 대응하는 QMRF·QPRF 양식을 따릅니다.
QPRF는 켐토피아가 실제로 작성해 사용하는 한글 양식을 기준으로 삼았습니다.
""")
with c2:
    st.markdown("""
**한계를 먼저 밝힙니다**

· Agonist / Antagonist를 구분하지 않습니다
· 갑상선 경로(THR·TTR·NIS)를 포함하지 않습니다
· in vitro 데이터 기반이며 체내 대사를 반영하지 않습니다
· 적용범위 밖 물질은 판정하지 않습니다
· 구조 단편 영역 판정은 학습셋이 MACCS 162/167 비트를 덮고 있어
  실효 판정력이 낮습니다
""")
    st.caption("모델 문서(QMRF) 화면에서 성능 지표와 한계를 전부 확인할 수 있습니다.")

ui.disclaimer()
ui.footer()
