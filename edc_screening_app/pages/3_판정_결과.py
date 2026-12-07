# -*- coding: utf-8 -*-
"""판정 결과 — 물질 상세

화면 구성을 Screening Report 구성과 일치시킨다. 화면에서 본 것이 그대로
문서로 나오므로 컨설턴트가 두 번 학습하지 않는다.

시각화 출처
  Radar        ProTox 3.0 Toxicity Radar Chart
  분포 비교     ProTox 3.0 "Comparison of input compound with dataset compounds"
  스케일 바     ProTox 3.0 Toxicity Class 색상 스케일
  게이지 바     CompTox Dashboard PhysChem Parameters

판정보류 물질은 등급 배지를 표시하지 않고, 확률을 회색 참고값으로 두고,
적용범위 블록을 맨 위로 올려 왜 판정할 수 없는지를 먼저 보여준다.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import streamlit as st

from core import ad as ad_mod
from core import auth, charts, featurize as F, identify, store, ui

ui.setup("판정 결과")
ui.navbar("판정_결과")

user = auth.require_login()
ss = st.session_state

if "assessment" not in ss:
    ui.page_title("판정 결과", "판정 결과가 없습니다")
    st.info("먼저 물질을 입력해 판정을 실행하거나, 분석 내역에서 지난 결과를 확인하십시오.")
    c1, c2 = st.columns(2)
    if c1.button("단건 입력으로 이동", type="primary", use_container_width=True):
        st.switch_page("pages/2_단건_입력.py")
    if c2.button("분석 내역", use_container_width=True):
        st.switch_page("pages/5_분석_내역.py")
    ui.footer()
    st.stop()

a = ss.assessment
ident = a.identity
held = a.withheld

ui.page_title("판정 결과",
              f"{ident.chemical_name or ident.smiles}"
              + (f" · CAS {ident.cas}" if ident.cas else ""))
ui.dummy_banner(a)

# ---------------------------------------------------------------- 요약
if held:
    ui.cards([
        ("검토 등급", "판정 보류", a.action),
        ("적용범위 (AD)", a.ad.verdict_ko, "탈락 · " + ", ".join(a.ad.failed_methods())),
        ("EDC 종합 판정", "제시 불가", f"참고값 {a.overall_probability:.2f}"),
        ("Risk Flag", "—", "적용범위 외이므로 산출하지 않음"),
    ], accent="판정 보류")
    st.markdown(
        '<div class="hold"><b>이 물질은 예측값을 제시하지 않습니다.</b> '
        '모델이 학습한 화학구조 범위를 벗어나 판단할 자격이 없습니다.<br>'
        + "<br>".join(f"· {r}" for r in a.withheld_reasons())
        + '<br><b>전문가 수동 검토가 필요합니다.</b> 아래 유사물질과 물질 정보를 '
          '검토의 출발점으로 활용하십시오.</div>', unsafe_allow_html=True)
else:
    ui.cards([
        ("검토 등급", a.grade, a.action),
        ("적용범위 (AD)", a.ad.verdict_ko,
         f"{len(a.ad.methods_applied)}개 방법 모두 통과"),
        ("EDC 종합 판정", a.overall_label,
         f"확률 {a.overall_probability:.2f} · 임계값 {a.t_high:.2f}/{a.t_low:.2f}"),
        ("Risk Flag", a.risk_flag[0],
         f"NR 활성 {a.n_active_nr}/5 · LBD {'양성' if a.lbd_positive else '음성'}"),
    ], accent=a.grade)

c1, c2 = st.columns([1, 1.6])
with c1:
    st.markdown(charts.scale_bar(
        None if held else a.grade,
        empty_label=("판정 보류 · 등급 부여 안 함" if held
                     else "음성 · 등급 부여 안 함")), unsafe_allow_html=True)
with c2:
    st.markdown(f'<p class="note">임계값 · High ≥ {a.t_high:.2f} · '
                f'Medium ≥ {a.t_low:.2f} · 그 아래 Low. '
                f't_low는 Recall 목표에서, t_high는 정밀검토 가용 자원에서 '
                f'각각 산출합니다.</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------- 적용범위
def render_ad() -> None:
    ui.section("적용범위 판정", "QPRF 3.3.가 · 모델이 이 물질을 판단할 자격이 있는가")
    rows = []
    hot = []
    for r in ad_mod.method_breakdown(a.ad):
        rows.append([
            r["label"],
            "적용" if r["applied"] else '<span class="note">계산만</span>',
            ('<span style="color:#059669;font-weight:700">통과</span>' if r["passed"]
             else '<span style="color:#DC2626;font-weight:700">탈락</span>'),
            f'<span class="mono">{r["detail"]}</span>',
        ])
        hot.append(r["applied"] and not r["passed"])
    ui.table(["판정 방법", "적용", "결과", "근거 수치"], rows, hot=hot,
             widths=["22%", "10%", "10%", "58%"])
    st.markdown('<p class="note">메카니즘 영역 · 물질대사 영역은 No Information으로 '
                '기재합니다. 본 모델은 in vitro 데이터 기반이며 체내 대사를 반영하지 '
                '않습니다. 적용 중인 방법 하나라도 벗어나면 적용범위 외로 봅니다.</p>',
                unsafe_allow_html=True)
    if a.ad.imputed_descriptors:
        st.markdown(f'<p class="note">계산 불가로 학습셋 중앙값으로 대치한 기술자 · '
                    f'{", ".join(a.ad.imputed_descriptors)}</p>', unsafe_allow_html=True)


if held:
    render_ad()

# ---------------------------------------------------------------- 물질 정보
ui.section("물질 정보", "QPRF 1장")
left, right = st.columns([1, 1.85])
with left:
    ui.structure(identify.structure_svg(ident.mol, size=(290, 220)))
with right:
    ui.table(["항목", "값"], [
        ["물질명", ident.chemical_name or '<span class="note">No Information</span>'],
        ["CAS 번호", ident.cas or '<span class="note">No Information</span>'],
        ["기존 화학물질 번호", '<span class="note">DB 연계 시 표시</span>'],
        ["화학식 · 분자량", f"{ident.formula} · {ident.mol_weight}"],
        ["SMILES", f'<span class="mono">{ident.smiles}</span>'],
        ["InChIKey", f'<span class="mono">{ident.inchikey}</span>'],
    ], widths=["26%", "74%"])
    st.markdown(f'<p class="note">입체화학 · {ident.stereo_description}</p>',
                unsafe_allow_html=True)

if a.uncertainty.in_training_set:
    st.info(f"이 물질은 **학습 데이터에 포함**되어 있습니다. "
            f"실측 Label은 **{a.uncertainty.training_actual_label}**입니다.", icon="📌")

# 게이지 + 분포 비교
try:
    ref = ad_mod.load_reference()
    feats = F.featurize(ident.mol)
    stats = {c: (float(lo), float(hi))
             for c, lo, hi in zip(ref.columns, ref.desc_min, ref.desc_max)}
    keys = [("desc_MW", "분자량 (MW)", ""), ("desc_logP", "지용성 (logP)", ""),
            ("desc_TPSA", "극성 표면적 (TPSA)", " Å²")]
    ui.section("물리화학 특성", "학습 데이터 분포상 위치 · CompTox 게이지 패턴")
    gc1, gc2 = st.columns([1, 1.25])
    with gc1:
        html = []
        for col, lab, _ in keys + [("desc_HBD", "수소결합 공여체", ""),
                                   ("desc_HBA", "수소결합 수용체", "")]:
            lo, hi = stats[col]
            v = feats.descriptors[col]
            html.append(ui.gauge(lab, v, lo, hi, not (lo <= v <= hi)))
        st.markdown("".join(html), unsafe_allow_html=True)
        st.markdown('<p class="note">보라색 마커는 학습셋 범위 초과를 뜻합니다.</p>',
                    unsafe_allow_html=True)
    with gc2:
        for col, lab, unit in keys:
            tr = charts.training_column(col)
            if tr is not None:
                st.markdown(charts.distribution(tr, feats.descriptors[col], lab,
                                                unit=unit), unsafe_allow_html=True)
        st.markdown('<p class="note">회색 막대 = 학습셋 7,039건 분포 · '
                    '검은 선 = 이 물질 · 빨간 점선 = 학습셋 평균. '
                    'ProTox 3.0의 입력물질·데이터셋 비교 패턴입니다.</p>',
                    unsafe_allow_html=True)
except Exception as e:  # noqa: BLE001
    st.caption(f"물리화학 특성 시각화를 표시할 수 없습니다 ({type(e).__name__})")

# ---------------------------------------------------------------- Endpoint
ui.section("Endpoint별 예측 결과", "QPRF 3.1 · 3.2")
ec1, ec2 = st.columns([1.55, 1])
with ec1:
    rows, hot = [], []
    for e in a.nr_endpoints + a.lbd_endpoints:
        rows.append([
            e.endpoint,
            f'<span class="mono">{e.shorthand}</span>',
            ui.badge("—", muted=True) if held else ui.badge(e.label),
            f'<span class="num">{"(" + format(e.probability, ".2f") + ")" if held else format(e.probability, ".2f")}</span>',
            '<span class="note">—</span>' if held else e.potency,
            '<span class="note">Overall 제외 · Risk Flag 해석용</span>' if e.is_lbd
            else '<span class="note">Overall 산정 포함</span>',
        ])
        hot.append(not held and e.is_active and not e.is_lbd)
    ui.table(["Endpoint", "약어", "예측", "확률", "정성 등급", "비고"], rows, hot=hot,
             widths=["21%", "16%", "12%", "11%", "13%", "27%"])
with ec2:
    st.markdown(
        charts.radar([e.endpoint.replace("NR-", "") for e in a.nr_endpoints],
                     [e.probability for e in a.nr_endpoints],
                     threshold=0.5, muted=held),
        unsafe_allow_html=True)

if held:
    st.markdown('<p class="note">적용범위 외 물질이므로 확률은 괄호 안 <b>참고값</b>으로만 '
                '표시하며 판정 근거로 사용할 수 없습니다. Radar도 회색으로 표시합니다.</p>',
                unsafe_allow_html=True)
else:
    st.markdown('<p class="note">Overall Label · LBD를 제외한 NR 5종 중 하나라도 '
                'Active이면 EDC 후보로 분류합니다 (OR 규칙). LBD는 세포 반응이 아니라 '
                '수용체 직접 결합 가능성이므로 Overall에 포함하지 않습니다.</p>',
                unsafe_allow_html=True)

# ---------------------------------------------------------------- Risk Flag
if not held:
    ui.section("Risk Flag", "Pathway × LBD 조합 · 4등급")
    rc1, rc2 = st.columns([1.5, 1])
    with rc1:
        st.markdown(ui.risk_matrix(a), unsafe_allow_html=True)
    with rc2:
        st.markdown(f"**{a.risk_flag[0]}**")
        st.markdown(f'<p class="note">{a.risk_flag[1]}</p>', unsafe_allow_html=True)
        if not a.uncertainty.risk_flag_consistent:
            st.warning("두 신호가 불일치합니다. 규제 목적상 본 결과는 **불확실한 것으로 "
                       "간주**하고 추가 검토를 권고합니다.", icon="⚠️")
    render_ad()

# ---------------------------------------------------------------- 유사물질
ui.section("유사 구조 물질", "QPRF 3.3.나 · 고객 설명용 주력 근거")
st.markdown("".join(ui.analog_card(g, i + 1) for i, g in enumerate(a.analogs)),
            unsafe_allow_html=True)
if a.analogs and not a.analogs[0].has_prediction:
    st.markdown('<p class="note">모델 예측 칸은 <b>out-of-fold 예측</b>이 필요합니다. '
                '최종 모델이 확정되면 채워집니다. in-sample 예측을 쓰면 거의 모두 '
                '일치로 나와 국소 정확도를 판정 기준으로 쓸 수 없게 됩니다.</p>',
                unsafe_allow_html=True)

# ---------------------------------------------------------------- 신뢰도
ui.section("예측 신뢰도 및 불확실성", "QPRF 3.4 · 상용 도구가 비워둔 칸")
if held:
    for r in a.withheld_reasons():
        st.markdown(f"· {r}")
    st.markdown("위 사유로 본 물질에 대한 모델 예측은 신뢰할 수 없습니다.")
else:
    for s in a.uncertainty.sentences():
        st.markdown(s)

with st.expander("기여 기술자 · SHAP (QPRF 3.2.사 · 3.5)"):
    st.info("SHAP은 최종 모델 확정 후 연결됩니다. 현재 QPRF 3.2.사와 3.5는 "
            "No Information으로 기재됩니다.", icon="🔧")
    st.caption("고객 전달 근거는 유사물질 사례를 주력으로 하고 SHAP은 내부 검증용으로 "
               "둡니다. 켐토피아 검토의견의 XAI 이원화 방향입니다.")

# ---------------------------------------------------------------- 외부 링크
ui.section("정밀검토 진입점")
q = ident.smiles
c1, c2, c3 = st.columns(3)
c1.link_button("PubChem 조회", f"https://pubchem.ncbi.nlm.nih.gov/#query={q}",
               use_container_width=True)
c2.link_button("EPA CompTox 조회",
               f"https://comptox.epa.gov/dashboard/chemical-search?search={ident.cas or q}",
               use_container_width=True)
c3.link_button("ECHA 검색",
               f"https://echa.europa.eu/search-for-chemicals?q={ident.cas or ''}",
               use_container_width=True)

st.markdown("")
c1, c2, c3 = st.columns(3)
if c1.button("보고서 생성", type="primary", use_container_width=True):
    st.switch_page("pages/4_보고서_생성.py")
if c2.button("다른 물질 판정", use_container_width=True):
    st.switch_page("pages/2_단건_입력.py")
if c3.button("분석 내역", use_container_width=True):
    st.switch_page("pages/5_분석_내역.py")

ui.disclaimer()
ui.footer()
