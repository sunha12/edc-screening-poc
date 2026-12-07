# -*- coding: utf-8 -*-
"""단건 입력 — 입력 4탭 · 예시 원클릭 · 구조 확인 · Endpoint 선택

구조 확인과 판정 실행을 분리한다. 잘못된 SMILES로 판정을 돌리는 것을 막고,
컨설턴트가 "내가 찾으려던 물질이 맞나"를 먼저 확인할 수 있다.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import streamlit as st

from core import auth, dummy, identify, store, ui

ui.setup("단건 입력")
ui.navbar("단건_입력")
ui.page_title("단건 입력", "물질 하나를 입력해 EDC 위험 가능성을 판정합니다")

user = auth.require_login("물질 판정은 로그인이 필요합니다. 건당 크레딧으로 과금됩니다.")

ss = st.session_state
ss.setdefault("query", "")
ss.setdefault("input_type", "smiles")
ss.setdefault("known_cas", None)
ss.setdefault("known_name", None)

# ---------------------------------------------------------------- 입력 4탭
ui.section("입력")
tabs = st.tabs(["SMILES", "구조 그리기", "CAS · 물질명", "MOL 파일"])

with tabs[0]:
    v = st.text_input("Canonical SMILES",
                      value=ss.query if ss.input_type == "smiles" else "",
                      placeholder="CC(C)(c1ccc(O)cc1)c1ccc(O)cc1", key="in_smiles")
    if v and v != ss.query:
        ss.query, ss.input_type = v, "smiles"
        ss.known_cas = ss.known_name = None
        ss.pop("assessment", None)

with tabs[1]:
    try:
        from streamlit_ketcher import st_ketcher
        drawn = st_ketcher(ss.query if ss.input_type == "smiles" else "", key="ketcher")
        st.caption("구조를 그린 뒤 에디터의 Apply 버튼을 누르면 SMILES가 전달됩니다.")
        if drawn and drawn != ss.query:
            ss.query, ss.input_type = drawn, "smiles"
            ss.known_cas = ss.known_name = None
            ss.pop("assessment", None)
    except Exception as e:  # noqa: BLE001
        st.warning(f"구조 에디터를 불러올 수 없습니다 ({type(e).__name__}). "
                   f"SMILES 탭을 사용하십시오.")

with tabs[2]:
    c1, c2 = st.columns([3, 1])
    q = c1.text_input("CAS 번호 또는 물질명",
                      placeholder="80-05-7 · Bisphenol A · 비스페놀 A", key="in_name")
    kind = c2.selectbox("종류", ["자동 판별", "CAS", "물질명"], key="in_kind")
    if st.button("조회", key="btn_lookup") and q:
        if kind == "CAS":
            t = "cas"
        elif kind == "물질명":
            t = "name"
        else:
            t = "cas" if identify.pubchem.is_valid_cas(q) else "name"
        ss.query, ss.input_type = q, t
        ss.known_cas = ss.known_name = None
        ss.pop("assessment", None)
    st.caption("로컬 예시 표를 먼저 조회하고 없으면 PubChem을 조회합니다. "
               "CAS는 체크디짓을 검증합니다.")

with tabs[3]:
    up = st.file_uploader("MOL 파일", type=["mol"], key="in_mol")
    if up is not None:
        ss.query = up.getvalue().decode("utf-8", "replace")
        ss.input_type = "molblock"
        ss.known_cas = ss.known_name = None
        ss.pop("assessment", None)

if not ss.query:
    st.info("위에서 물질을 입력하거나 예시 물질을 선택하십시오.")
    ui.footer()
    st.stop()

# ---------------------------------------------------------------- 구조 확인
ui.section("구조 확인", "입력값이 의도한 물질로 인식되었는지 확인하십시오")
ident = identify.identify(ss.query, input_type=ss.input_type,
                          known_cas=ss.known_cas, known_name=ss.known_name)
if not ident.ok:
    st.error(f"물질을 인식할 수 없습니다 — {ident.error}")
    ui.footer()
    st.stop()

left, right = st.columns([1, 1.85])
with left:
    ui.structure(identify.structure_svg(ident.mol, size=(300, 230)),
                 "입력값이 이 구조로 인식되었습니다")
with right:
    ui.table(["항목", "값"], [
        ["물질명", ident.chemical_name or '<span class="note">No Information</span>'],
        ["CAS 번호", ident.cas or '<span class="note">No Information</span>'],
        ["기존 화학물질 번호", '<span class="note">DB 연계 시 표시</span>'],
        ["화학식 · 분자량", f"{ident.formula} · {ident.mol_weight}"],
        ["중원자 · 고리", f"{ident.n_heavy_atoms} · {ident.n_rings}"],
        ["SMILES", f'<span class="mono">{ident.smiles}</span>'],
        ["InChIKey", f'<span class="mono">{ident.inchikey}</span>'],
    ], widths=["26%", "74%"])
    st.markdown(f'<p class="note">입체화학 · {ident.stereo_description}</p>',
                unsafe_allow_html=True)

for w in ident.warnings:
    st.warning(w, icon="⚠️")

# ---------------------------------------------------------------- Endpoint
ui.section("Endpoint 선택")
c1, c2 = st.columns(2)
NR = ["NR-ER", "NR-AR", "NR-Aromatase", "NR-AhR", "NR-PPAR-gamma"]
with c1:
    nr = st.multiselect("NR 계열 (Overall Label 산정)", NR, default=NR)
with c2:
    lbd = st.multiselect("LBD (Risk Flag 해석용)", ["NR-ER-LBD", "NR-AR-LBD"],
                         default=["NR-ER-LBD", "NR-AR-LBD"])

c1, c2 = st.columns([2, 1])
c1.markdown(f'<p class="note">선택 {len(nr) + len(lbd)}개 · 적용범위 판정과 '
            f'유사물질 조회 포함 · 예상 1초 미만</p>', unsafe_allow_html=True)
c2.markdown(f'<p class="note" style="text-align:right">차감 크레딧 '
            f'<b>{store.CREDIT_PER_ANALYSIS}건</b> · 잔여 {user.credits}건</p>',
            unsafe_allow_html=True)

# ---------------------------------------------------------------- 실행
if st.button("판정 실행", type="primary", use_container_width=True):
    auth.require_credits(store.CREDIT_PER_ANALYSIS)
    with st.spinner("적용범위 판정과 유사물질 조회를 수행하고 있습니다..."):
        try:
            # 구조 확인 단계의 ident를 재사용한다. 다시 식별하면 PubChem
            # 조회가 반복되어 판정이 크게 느려진다.
            a = dummy.make_dummy_assessment(ss.query, input_type=ss.input_type,
                                            ident=ident)
        except ValueError as e:
            st.error(f"판정에 실패했습니다 — {e}")
            st.stop()
        if ss.known_cas and not a.identity.cas:
            a.identity.cas = ss.known_cas
        if ss.known_name and not a.identity.chemical_name:
            a.identity.chemical_name = ss.known_name
        ss.assessment = a
        ss["analysis_id"] = store.save_analysis(user.id, a, ss.query, ss.input_type)
    st.switch_page("pages/3_판정_결과.py")

if "assessment" in ss:
    st.success("이전 판정 결과가 있습니다.")
    if st.button("판정 결과 보기", use_container_width=True):
        st.switch_page("pages/3_판정_결과.py")

ui.footer()
