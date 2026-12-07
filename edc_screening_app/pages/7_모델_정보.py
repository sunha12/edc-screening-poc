# -*- coding: utf-8 -*-
"""모델 정보 — QMRF 요약 · 성능 · 한계

QMRF는 모델 1개당 1개인 문서다. 물질과 무관하며 모든 QPRF가 이를 참조한다.
모델 확정 전이므로 성능 지표는 비어 있고, 학습 데이터와 적용범위 기준은
실제 산출물 파일에서 읽는다.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import streamlit as st

from core import featurize as F
from core import store, ui

ui.setup("모델 정보")
ui.navbar("모델_정보")
ui.page_title("모델 정보", "QMRF 요약 · 학습 데이터 · 적용범위 기준 · 한계")

MODELS = pathlib.Path(__file__).resolve().parents[1] / "models"


def load(name: str) -> dict:
    p = MODELS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


pre = load("preprocess_log.json")
act = load("active_ratio.json")
adr = load("ad_reference.json")
stats = load("descriptor_stats.json")
bits = load("fingerprint_used_bits.json")
elem = load("element_inventory.json")
n_train = stats.get("n_molecules", 7039)

ui.dummy_banner()
ui.cards([
    ("학습 물질", f"{n_train:,}", "Low Confidence 제외 후"),
    ("Feature 후보", "2,240", "Descriptor 18 · Flag 7 · MACCS 167 · Morgan 2048"),
    ("고유 scaffold", f"{adr.get('similarity', {}).get('n_unique_scaffolds', 0):,}",
     "Murcko scaffold 기준"),
    ("모델 상태", "미확정", "predict.py 연결 대기"),
])

ui.section("전처리 이력", "QMRF 6.6")
ui.table(["단계", "진입", "제외", "사유", "잔여"],
         [[s["step"], f"{s['n_in']:,}", f"{s['n_excluded']:,}", s["reason"],
           f"{s['n_out']:,}"] for s in pre.get("steps", [])],
         widths=["22%", "11%", "11%", "40%", "16%"])

ui.section("Endpoint별 Active 비율", "QMRF 6.5 · Recall 우선 설계의 근거")
rows, hot = [], []
for k, v in act.get("endpoints", {}).items():
    ratio = v.get("active_ratio") or 0
    rows.append([k,
                 f'<span class="num">{v["n_active"]:,}</span>',
                 f'<span class="num">{v["n_measured"]:,}</span>',
                 f'<span class="num">{ratio * 100:.1f}%</span>',
                 f'<span class="num note">{v["n_missing"]:,}</span>'])
    hot.append(0 < ratio < 0.05)
ui.table(["Endpoint", "Active", "측정됨", "Active 비율", "결측"], rows, hot=hot,
         widths=["28%", "15%", "15%", "18%", "24%"])
st.markdown('<p class="note">붉게 표시된 endpoint는 Active 비율이 5% 미만입니다. '
            'Recall 목표를 높이면 Medium 구간이 크게 벌어집니다. 결측이 endpoint별로 '
            '크게 다른 점(Aromatase 1,438건 vs AR 102건)은 라벨 설계 논의 항목입니다.</p>',
            unsafe_allow_html=True)

ui.section("적용범위 기준", "QMRF 5.2 · 5.4")
sim = adr.get("similarity", {})
lev = adr.get("leverage", {})
euc = adr.get("euclidean", {})
ui.table(
    ["방법", "기준값", "산출 근거", "적용"],
    [["분자기술자 영역", "학습셋 Min ~ Max",
      "Descriptor 18개 · 표준화 공간에서 비교. 대치된 기술자는 판정에서 제외하고 별도 표시",
      "적용"],
     ["구조 단편 영역", f"MACCS {bits.get('maccs_n_used', 0)}/167 사용",
      "학습셋 미출현 비트가 플레이스홀더 2개·러더포듬·악티늄족뿐이라 "
      "우라늄·토륨 화합물이 아니면 발동하지 않음", "적용"],
     ["Tanimoto 유사도", f"≥ {sim.get('threshold', '—')}",
      f"같은 Murcko scaffold를 제외한 최근접 유사도 분포 하위 "
      f"{sim.get('percentile_used', 10):.0f}%. 전체 분포 기준으로 잡으면 "
      f"{sim.get('threshold_if_all_basis', '—')}이 되어 신규 물질을 과도하게 탈락시킴",
      "적용"],
     ["Leverage", f"≤ {lev.get('threshold', 0):.5f}",
      f"3p/n · p={lev.get('p')} n={lev.get('n')}. Descriptor 공간에서만 계산해야 "
      f"의미가 있음. 학습셋 {lev.get('train_exceed_ratio', 0) * 100:.1f}% 초과",
      "적용"],
     ["Euclidean 거리", f"≤ {euc.get('train_max_pairwise', '—')}",
      f"학습셋 최대 쌍거리 기준 · 평균 쌍거리 {euc.get('train_mean_pairwise', '—')}. "
      f"기준이 느슨해 실측 탈락률 0%", "제외"],
     ["희소 원소", "학습셋 5건 미만 원소 없음",
      "구조 단편 영역을 보강하는 후보. 학습셋 원소 대부분이 1~3건뿐이라 "
      "원소가 존재해도 학습 근거가 없음", "계산만"]],
    widths=["15%", "17%", "54%", "14%"])
st.markdown('<p class="note">방법 하나라도 벗어나면 적용범위 외로 봅니다. '
            '6개 방법을 모두 계산하고 방법별 탈락 비율을 확인한 뒤 4개를 적용 조합으로 '
            '선정했습니다 — Leverage를 빼면 학습셋에서 아무것도 걸러지지 않습니다.</p>',
            unsafe_allow_html=True)

ui.section("성능 지표", "QMRF 7.7 · 모델 확정 후 채워집니다")
st.markdown(
    '<div class="warn"><b>아직 비어 있습니다.</b> endpoint별 혼동행렬 원수치'
    '(TP · FP · TN · FN)와 Recall · AUPRC · AUROC · Precision · F1 · MCC를 '
    'Random Split과 Scaffold Split 각각으로 산출해 채웁니다. 켐토피아 내부 모델'
    '(AUROC 0.79 · AUPRC 0.70 · F1 0.68 · Recall 0.83)을 비교 기준선으로 둡니다.</div>',
    unsafe_allow_html=True)

ui.section("Feature 조합 비교", "QMRF 4.4 · 4.7")
ui.table(["조합", "Feature 수", "Chemicals / Descriptors ratio", "비고"],
         [[c, f'<span class="num">{len(F.combo_columns(c)):,}</span>',
           f'<span class="num">{n_train / len(F.combo_columns(c)):.1f}</span>',
           "참고 · BIOVIA Ames 모델은 901.9 (기술자 7개)" if c == "D" else ""]
          for c in F.FEATURE_COMBOS],
         widths=["20%", "16%", "26%", "38%"])
st.markdown('<p class="note">ratio는 QMRF 기재 항목입니다. Feature가 많은 조합은 '
            '문서상 약점으로 보이므로, 성능 차이가 크지 않다면 간결한 조합을 택할 '
            '근거가 됩니다.</p>', unsafe_allow_html=True)

ui.section("한계", "명시 사항 · QMRF 5.1 · 8")
st.markdown("""
- **Agonist / Antagonist를 구분하지 않습니다.** ProtoED와 EPA CERAPP·COMPARA는 구분합니다.
- **갑상선 경로를 포함하지 않습니다.** THR·TTR·NIS는 Tox21 12개 endpoint에 없습니다.
- **in vitro 데이터 기반이며 체내 대사를 반영하지 않습니다.** QPRF 3.3.가.iv
  물질대사 영역을 No Information으로 두는 이유입니다.
- **구조 단편 영역 판정의 실효 판정력이 낮습니다.** 학습셋이 MACCS 162/167 비트를
  덮고 있어 사실상 항상 통과합니다. Morgan으로 바꿔도 2048/2048이 전부 사용되어
  동일합니다.
- **적용범위 밖 물질은 판정하지 않습니다.** 예측값 대신 판정 보류로 분류합니다.
- **입체이성질체를 구분하지 않습니다.** 입체중심이 SMILES에 지정되지 않은 경우
  불확실성 요인으로 기록만 합니다.
""")
st.markdown(f'<p class="note">학습셋 원소 {elem.get("n_elements", 0)}종 · '
            f'아이소토프 표지 물질 {elem.get("n_isotope_labeled_molecules", 0)}건</p>',
            unsafe_allow_html=True)

ui.section("문서 체계")
ui.table(["문서", "단위", "생성", "내용"],
         [["<b>Screening Report</b>", "물질 1개", "전건 자동",
           "전체 endpoint · 등급 · Risk Flag · 유사물질 · 불확실성 · 자체 양식"],
          ["<b>QPRF</b>", "예측 1개", "High 자동 · 그 외 선택",
           "(주)켐토피아 한글 양식 · OECD 5원칙 대응 4대섹션"],
          ["<b>QMRF</b>", "모델 1개", "1회 작성 후 고정",
           "모델 자체의 문서 · 모든 QPRF가 이를 참조"]],
         widths=["20%", "13%", "22%", "45%"])

st.caption(f"산출물 생성 시각 · {stats.get('generated_at', '—')} · "
           f"{stats.get('status', '')}")
ui.footer()
