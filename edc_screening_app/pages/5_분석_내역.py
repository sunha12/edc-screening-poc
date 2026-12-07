# -*- coding: utf-8 -*-
"""분석 내역 — 사용자별 판정 이력

건당 과금이므로 어떤 물질을 언제 판정했는지 남아야 한다.
지난 결과를 다시 열어 보고서를 재발급할 수 있다.
"""
import io
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from core import auth, charts, identify, store, ui
from core.schema import ADResult, Assessment, EndpointPrediction, Uncertainty

ui.setup("분석 내역")
ui.navbar("분석_내역")
ui.page_title("분석 내역", "계정에 기록된 판정 이력입니다. 지난 결과를 다시 열 수 있습니다")

user = auth.require_login("분석 내역은 로그인이 필요합니다.")
summary = store.usage_summary(user.id)

ui.cards([
    ("총 판정", f"{summary['n']}건", f"사용 크레딧 {summary['used']}건"),
    ("High", f"{summary['high']}건", "즉시 정밀검토"),
    ("Medium · Low", f"{summary['medium']} · {summary['low']}", "축약 검토 · 기록"),
    ("판정 보류", f"{summary['held']}건", "전문가 수동 검토"),
])

if summary["n"] == 0:
    st.info("아직 판정 기록이 없습니다.")
    if st.button("첫 물질 판정하기", type="primary"):
        st.switch_page("pages/2_단건_입력.py")
    ui.footer()
    st.stop()

c1, c2 = st.columns([1, 1.6])
with c1:
    counts = {"High": summary["high"], "Medium": summary["medium"],
              "Low": summary["low"], "판정 보류": summary["held"]}
    st.markdown(charts.donut({k: v for k, v in counts.items() if v}),
                unsafe_allow_html=True)
with c2:
    st.markdown(f'<p class="note">첫 판정 {summary["first"][:16] if summary["first"] else "-"}'
                f' · 최근 판정 {summary["last"][:16] if summary["last"] else "-"}</p>',
                unsafe_allow_html=True)
    if summary["n"]:
        held_pct = summary["held"] / summary["n"] * 100
        st.markdown(
            f'<div class="warn"><b>판정보류 비율 {held_pct:.1f}%</b> · '
            f'적용범위를 벗어난 물질은 모델이 판단하지 않으므로 전문가 검토가 '
            f'필요하고 <b>절감 효과가 없습니다.</b> 이 비율이 높으면 대상 물질군이 '
            f'학습 데이터와 구조적으로 멀다는 뜻입니다.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- 필터
ui.section("기록")
f1, f2, f3 = st.columns([1, 1, 2])
grade = f1.selectbox("등급", ["전체", "High", "Medium", "Low", "판정 보류"])
limit = f2.selectbox("표시 건수", [50, 100, 200], index=0)
query = f3.text_input("물질명 · CAS · SMILES 검색", placeholder="Bisphenol · 80-05-7")

rows = store.list_analyses(user.id, limit=limit,
                           grade=None if grade == "전체" else grade, query=query)
if not rows:
    st.info("조건에 맞는 기록이 없습니다.")
    ui.footer()
    st.stop()

NR5 = ["NR-ER", "NR-AR", "NR-Aromatase", "NR-AhR", "NR-PPAR-gamma"]
SHORT = ["ER", "AR", "Aro", "AhR", "PPAR"]

trows = []
for r in rows:
    p = r["payload"]
    nr = {e["endpoint"]: e["probability"] for e in p["endpoints"] if not e["is_lbd"]}
    heat = charts.mini_heatmap([nr.get(k, 0.0) for k in NR5], SHORT,
                               muted=bool(r["withheld"]))
    trows.append([
        r["created_at"][5:16].replace("T", " "),
        (r["name"] or "—"),
        (r["cas"] or '<span class="note">—</span>'),
        ui.grade_badge(r["grade"], withheld=bool(r["withheld"])),
        (f'<span class="num note">({r["probability"]:.2f})</span>' if r["withheld"]
         else f'<span class="num">{r["probability"]:.2f}</span>'),
        heat,
        (r["risk_flag"] or '<span class="note">—</span>'),
        ('<span style="color:#059669">내</span>' if r["ad_within"]
         else '<span style="color:#6D5BA6;font-weight:700">외</span>'),
        f'<span class="mono">{r["smiles"][:26]}{"…" if len(r["smiles"]) > 26 else ""}</span>',
    ])
ui.table(["판정일시", "물질명", "CAS", "등급", "확률", "NR 5종", "Risk Flag", "AD", "SMILES"],
         trows, hot=[bool(r["grade"] == "High" and not r["withheld"]) for r in rows],
         widths=["11%", "14%", "9%", "8%", "7%", "12%", "10%", "5%", "24%"])
st.markdown('<p class="note">NR 5종 칸은 ER · AR · Aromatase · AhR · PPAR-γ 순서입니다. '
            '붉은색이 진할수록 활성 확률이 높습니다. 판정보류 물질은 회색으로 표시합니다.</p>',
            unsafe_allow_html=True)

# ---------------------------------------------------------------- 상세 재열람
ui.section("지난 결과 다시 열기")
labels = {
    f'{r["created_at"][5:16].replace("T", " ")} · {r["name"] or r["smiles"][:22]} '
    f'· {"판정 보류" if r["withheld"] else r["grade"]}': r["id"]
    for r in rows
}
pick = st.selectbox("기록 선택", list(labels))
c1, c2, c3 = st.columns(3)

if c1.button("판정 결과 화면으로 열기", type="primary", use_container_width=True):
    rec = store.get_analysis(user.id, labels[pick])
    if rec is None:
        st.error("기록을 찾을 수 없습니다.")
    else:
        p = rec["payload"]
        ident = identify.identify(p["smiles"], lookup=False,
                                  known_cas=rec["cas"], known_name=rec["name"])
        if not ident.ok:
            st.error("저장된 구조를 다시 읽을 수 없습니다.")
        else:
            # 저장된 판정을 그대로 복원한다. 모델을 다시 돌리지 않으므로
            # 크레딧이 차감되지 않는다.
            from core import ad as ad_mod, similarity as sim
            eps = [EndpointPrediction(
                endpoint=e["endpoint"], shorthand=e["shorthand"],
                target_full=e["endpoint"], label=e["label"],
                probability=e["probability"], model_name="(기록 복원)",
                is_lbd=e["is_lbd"]) for e in p["endpoints"]]
            adr = ad_mod.judge(ident.mol)
            analogs = sim.top_analogs(ident.mol, top_n=5)
            unc = sim.build_uncertainty(
                analogs, p["overall_label"], endpoint_recall=0.86,
                endpoint_auprc=0.71,
                in_training_set=sim.lookup_training(ident.mol) is not None,
                risk_flag_consistent=True,
                unassigned_stereocenter=identify.has_unassigned_stereocenter(ident.mol))
            st.session_state.assessment = Assessment(
                identity=ident, overall_label=p["overall_label"],
                overall_probability=p["overall_probability"], endpoints=eps,
                ad=adr, analogs=analogs, uncertainty=unc,
                grade=p["grade"], withheld=p["withheld"],
                t_low=p["t_low"], t_high=p["t_high"],
                overall_model_name="(기록 복원 · 더미)",
                qmrf_id="EDC-Screen-QMRF-v1.0 (미작성)",
                is_dummy=p.get("is_dummy", True))
            st.session_state["analysis_id"] = rec["id"]
            st.switch_page("pages/3_판정_결과.py")

# CSV 내보내기
exp = pd.DataFrame([{
    "판정일시": r["created_at"], "물질명": r["name"], "CAS": r["cas"],
    "SMILES": r["smiles"], "InChIKey": r["inchikey"],
    "등급": "판정 보류" if r["withheld"] else r["grade"],
    "Overall 확률": r["probability"], "적용범위": "내" if r["ad_within"] else "외",
    "Risk Flag": r["risk_flag"], "NR Active 수": r["n_active_nr"],
    "사용 크레딧": r["credits_used"],
} for r in rows])
buf = io.StringIO()
exp.to_csv(buf, index=False)
c2.download_button("CSV 내보내기", data=buf.getvalue().encode("utf-8-sig"),
                   file_name="edc_analysis_history.csv", mime="text/csv",
                   use_container_width=True)

if c3.button("이 기록 삭제", use_container_width=True):
    if store.delete_analysis(user.id, labels[pick]):
        st.success("삭제했습니다.")
        st.rerun()

ui.footer()
