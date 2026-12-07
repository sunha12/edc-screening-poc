# -*- coding: utf-8 -*-
"""보고서 생성 — Screening Report · QPRF

문서 두 종은 단위가 다르다 (기획서 03장).
  Screening Report  물질 1개 · 전체 endpoint · 자체 양식 · 전건 자동
  QPRF              예측 1개 · 켐토피아 한글 양식 · High는 자동, 그 외 선택

4.4 결론은 컨설턴트가 직접 쓴다. 모델이 대신 쓰면 "규제 판정을 대체하지
않는다"는 전제와 모순된다. 문서 재발급은 크레딧을 차감하지 않는다.
"""
import datetime as dt
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import streamlit as st

from core import ad as ad_mod
from core import auth, featurize as F, render, store, ui
from core.render import AuthorInfo, build_gauges

ui.setup("보고서 생성")
ui.navbar("보고서_생성")

user = auth.require_login()
ss = st.session_state

if "assessment" not in ss:
    ui.page_title("보고서 생성", "판정 결과가 없습니다")
    st.info("먼저 물질을 판정하거나 분석 내역에서 지난 결과를 열어주십시오.")
    c1, c2 = st.columns(2)
    if c1.button("단건 입력으로 이동", type="primary", use_container_width=True):
        st.switch_page("pages/2_단건_입력.py")
    if c2.button("분석 내역", use_container_width=True):
        st.switch_page("pages/5_분석_내역.py")
    ui.footer()
    st.stop()

a = ss.assessment
ident = a.identity

ui.page_title("보고서 생성",
              f"{ident.chemical_name or ident.smiles} · 검토 등급 {a.grade_display}")
ui.dummy_banner(a)
st.markdown('<p class="note">문서 재발급은 크레딧을 차감하지 않습니다.</p>',
            unsafe_allow_html=True)

# ---------------------------------------------------------------- 문서 유형
ui.section("문서 유형")
c1, c2 = st.columns([1, 1.25])
with c1:
    kinds = st.multiselect(
        "생성할 문서",
        ["Screening Report", "QPRF (Overall)"],
        default=(["Screening Report", "QPRF (Overall)"] if a.grade == "High"
                 else ["Screening Report"]),
        help="High 등급은 정밀검토 대상이므로 QPRF도 기본 생성합니다.")
with c2:
    ui.table(["문서", "단위", "양식"],
             [["<b>Screening Report</b>", "물질 1개", "자체 양식 · 전체 endpoint"],
              ["<b>QPRF</b>", "예측 1개", "(주)켐토피아 한글 양식 · OECD 5원칙"]],
             widths=["34%", "20%", "46%"])
    if a.withheld:
        st.markdown('<p class="note">판정보류 물질도 QPRF를 생성할 수 있습니다. '
                    '3.2.라에 「판정 보류」, 4.3에 「Outside Applicability Domain」이 '
                    '기재되어 <b>이 모델로는 판단할 수 없음</b>을 규제 문서로 '
                    '남깁니다.</p>', unsafe_allow_html=True)

# ---------------------------------------------------------------- 작성자
ui.section("작성자 정보 및 컨설턴트 작성 칸")
c1, c2 = st.columns(2)
with c1:
    org = st.text_input("작성기관 (QPRF 2.2)", value=user.org or "(주) 켐토피아")
    addr = st.text_input("주소", value="서울 구로구 디지털로 33길 48 대륭포스트타워 7차")
    person = st.text_input("작성자", value=user.name)
with c2:
    client = st.text_input("고객사명", value="")
    date = st.text_input("작성일 (QPRF 2.1)", value=dt.date.today().isoformat())
    purpose = st.text_input("규제 목적 (QPRF 4.1)", value="EU REACH EDC 사전 스크리닝")

st.markdown("**결론 (QPRF 4.4)** — 컨설턴트가 직접 작성합니다")
hint = ("본 물질은 모델 적용범위를 벗어나 예측값이 제시되지 않았다. "
        "전문가 수동 검토 결과를 여기에 기재한다."
        if a.withheld else
        "예 · 본 물질은 ER 경로 활성 가능성이 확인되어 정밀검토 대상으로 분류한다.")
conclusion = st.text_area("결론", value="", placeholder=hint, height=92,
                          label_visibility="collapsed")
st.markdown('<p class="note">이 칸은 규제 맥락을 고려한 사람의 판단입니다. '
            '자동 생성하지 않습니다. 비워두면 문서에 No corresponding information으로 '
            '기재됩니다.</p>', unsafe_allow_html=True)

author = AuthorInfo(organization=org, address=addr, person=person or None,
                    client=client or None, date=date,
                    regulatory_purpose=purpose or None, conclusion=conclusion or None)


def _gauges():
    try:
        ref = ad_mod.load_reference()
        keys = ["desc_MW", "desc_logP", "desc_TPSA"]
        labels = {"desc_MW": "분자량 (MolWt)", "desc_logP": "소수성 (logP)",
                  "desc_TPSA": "극성 표면적 (TPSA)"}
        feats = F.featurize(ident.mol)
        stats = {c: {"min": float(lo), "max": float(hi)}
                 for c, lo, hi in zip(ref.columns, ref.desc_min, ref.desc_max)}
        return build_gauges({k: feats.descriptors[k] for k in keys},
                            {k: stats[k] for k in keys}, labels)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------- 생성
ui.section("생성")
slug = (ident.cas or ident.inchikey or "substance").replace("/", "_")

if st.button("보고서 생성", type="primary", use_container_width=True):
    if not kinds:
        st.warning("생성할 문서를 하나 이상 선택하십시오.")
        st.stop()
    made = []
    with st.spinner("문서를 생성하고 있습니다..."):
        if "Screening Report" in kinds:
            made.append(("Screening Report", f"ScreeningReport_{slug}",
                          render.render_screening_report(a, author, gauges=_gauges())))
        if "QPRF (Overall)" in kinds:
            made.append(("QPRF", f"QPRF_{slug}", render.render_qprf(a, author)))
    ss.generated = made
    st.success(f"{len(made)}건 생성했습니다.")

if ss.get("generated"):
    ui.section("다운로드")
    for label, base, html in ss.generated:
        c1, c2, c3 = st.columns([2, 1, 1])
        c1.markdown(f"**{label}** · `{base}`")
        c2.download_button("HTML", data=html.encode("utf-8"),
                           file_name=f"{base}.html", mime="text/html",
                           key=f"dl_html_{base}", use_container_width=True)
        if c3.button("PDF 생성", key=f"pdf_{base}", use_container_width=True):
            try:
                outdir = pathlib.Path(tempfile.gettempdir()) / "edc_reports"
                p = render.html_to_pdf(html, outdir / f"{base}.pdf")
                st.download_button("PDF 내려받기", data=p.read_bytes(),
                                   file_name=p.name, mime="application/pdf",
                                   key=f"dl_pdf_{base}")
            except RuntimeError as e:
                st.error(f"PDF 생성 실패 · {e}")
                st.caption("HTML을 내려받아 브라우저에서 인쇄하면 동일한 문서가 나옵니다.")

    with st.expander("미리보기", expanded=True):
        pick = st.radio("문서", [m[0] for m in ss.generated], horizontal=True,
                        key="preview_pick")
        html = next(m[2] for m in ss.generated if m[0] == pick)
        st.components.v1.html(html, height=700, scrolling=True)

st.markdown("")
c1, c2, c3 = st.columns(3)
if c1.button("판정 결과로 돌아가기", use_container_width=True):
    st.switch_page("pages/3_판정_결과.py")
if c2.button("다른 물질 판정", use_container_width=True):
    st.switch_page("pages/2_단건_입력.py")
if c3.button("분석 내역", use_container_width=True):
    st.switch_page("pages/5_분석_내역.py")

ui.disclaimer()
ui.footer()
