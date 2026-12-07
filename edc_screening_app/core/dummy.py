# -*- coding: utf-8 -*-
"""더미 모델 — 화면과 템플릿을 모델 확정 전에 완성하기 위한 임시 구현

최종 모델이 나오면 predict.py · ad.py · similarity.py · uncertainty.py 가
이 모듈을 대체한다. Assessment 객체의 형태는 동일하므로 템플릿과 화면은
수정할 필요가 없다.

경고
----
예측 확률만 가짜다. SMILES 해시에서 결정론적으로 생성한다.
적용범위 판정(ad.py)과 유사물질 조회(similarity.py)는 실제 학습셋
7,039건을 쓰는 진짜 계산이다. 성능 지표(Recall·AUPRC)는 가짜다.

생성되는 Assessment는 is_dummy=True를 달고 있으며 보고서 상단에
경고 배너가 찍힌다. 절대 제거하지 말 것.
"""
from __future__ import annotations

import hashlib

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from . import ad as _ad
from . import identify as _id
from . import similarity as _sim
from .schema import (
    LBD_ENDPOINTS,
    NR_ENDPOINTS,
    ADResult,
    Assessment,
    EndpointPrediction,
    SimilarAnalog,
    Uncertainty,
)

# 확정된 임계값 (기획서 09-1)
# predict.grade_bounds() 와 같은 값으로 맞춘다 — 두 경로가 다른 등급을
# 내면 안 된다. 근거는 그쪽 docstring 에 적어 두었다.
T_LOW = 0.73807    # 양성 중 상위 50% 자리
T_HIGH = 0.866063  # 양성 중 상위 20% 자리
T_POS = 0.5523809790611267  # 양성 판정 임계값 · 이 아래는 등급 없음
# 유사도 임계값은 models/ad_reference.json 에서 읽는다 (0.600 · scaffold 제외 분포 하위 10%)



def _rand(seed: str, salt: str) -> float:
    """SMILES + 항목명에서 0~1 결정론적 난수. 같은 입력이면 항상 같은 값."""
    h = hashlib.sha256(f"{seed}|{salt}".encode()).digest()
    return int.from_bytes(h[:4], "big") / 0xFFFFFFFF


def _feat(mol: Chem.Mol):
    from . import featurize as _F
    return _F.featurize(mol)


def _phenol_like(mol: Chem.Mol) -> float:
    """페놀성 OH와 방향족 비율로 EDC 가능성을 흉내 낸다.

    진짜 모델이 아니다. 다만 Bisphenol A가 Active로, Aspirin이 Inactive로
    나오게 해서 시연이 화학적으로 엉뚱해 보이지 않게 한다.
    """
    n_phenol = sum(
        1 for a in mol.GetAtoms()
        if a.GetSymbol() == "O" and a.GetTotalNumHs() == 1
        and any(nb.GetIsAromatic() for nb in a.GetNeighbors())
    )
    n_arom_ring = rdMolDescriptors.CalcNumAromaticRings(mol)
    logp = Descriptors.MolLogP(mol)
    score = 0.18 + 0.30 * min(n_phenol, 2) + 0.06 * min(n_arom_ring, 3) + 0.03 * max(logp, 0)
    return min(max(score, 0.02), 0.97)


def endpoint_predictions(mol: Chem.Mol, smi: str) -> list[EndpointPrediction]:
    """endpoint 7종의 **가짜** 확률.

    endpoint 별 모델은 아직 없다. EDC Overall 모델 하나만 학습했다
    (`predict.py`). 화면이 7칸을 비워 둘 수 없어 이 휴리스틱이 자리를
    지키고, `Assessment.endpoints_dummy` 가 True 로 서서 화면과 보고서가
    그 구간에 경고를 띄운다.

    같은 분자면 늘 같은 값이 나온다 — SMILES 해시에서 만들기 때문이다.
    시연 중에 숫자가 흔들리지 않게 하려는 것이지, 재현성이 모델의
    신뢰성을 뜻하지 않는다.
    """
    base = _phenol_like(mol)
    eps: list[EndpointPrediction] = []
    for name, (short, full) in NR_ENDPOINTS.items():
        p = min(max(base * (0.55 + 0.9 * _rand(smi, short)), 0.01), 0.98)
        eps.append(EndpointPrediction(
            endpoint=name, shorthand=short, target_full=full,
            label="Active" if p >= 0.5 else "Inactive", probability=round(p, 2),
            model_name=f"EDC-Screen {name} (미산출 · 자리표시)",
        ))
    for name, (short, full) in LBD_ENDPOINTS.items():
        p = min(max(base * (0.45 + 0.9 * _rand(smi, short)), 0.01), 0.98)
        eps.append(EndpointPrediction(
            endpoint=name, shorthand=short, target_full=full,
            label="Active" if p >= 0.5 else "Inactive", probability=round(p, 2),
            model_name=f"EDC-Screen {name} (미산출 · 자리표시)", is_lbd=True,
        ))
    return eps


def feature_dict(mol: Chem.Mol):
    """적용범위 판정이 쓰는 피처. `predict.py` 도 같은 것을 쓴다."""
    return _feat(mol)


def make_dummy_assessment(query: str, input_type: str = "smiles", lookup: bool = False,
                          force_withheld: bool = False, ident=None) -> Assessment:
    """더미 Assessment 생성. 실패 시 ValueError.

    ident를 넘기면 재식별하지 않는다. 화면에서 구조 확인 단계에 이미
    identify()를 호출했으므로 그 결과를 재사용해야 한다. 다시 호출하면
    PubChem 조회가 반복되고, PubChem이 혼잡할 때 재시도 대기가 겹쳐
    판정에 20초가 걸린다.
    """
    if ident is None:
        ident = _id.identify(query, input_type=input_type, lookup=lookup)
    if not ident.ok:
        raise ValueError(ident.error)
    mol, smi = ident.mol, ident.smiles

    base = _phenol_like(mol)
    eps = endpoint_predictions(mol, smi)
    overall_p = round(min(max(base, 0.02), 0.97), 2)

    # 적용범위 — 실제 ad.py 판정 (학습셋 7,039건 기준)
    feats = _feat(mol)
    ad = _ad.judge(mol, features=feats)
    if force_withheld:
        # 시연용으로 강제 탈락시킨다. 사유를 실제처럼 채워 넣는다.
        ad.descriptor_range_ok = False
        ad.out_of_range = ad.out_of_range or ["desc_logP", "desc_TPSA"]
        ad.max_similarity = 0.31

    # 유사물질 — 실제 similarity.py 조회
    analogs = _sim.top_analogs(mol, endpoint="EDC_overall", top_n=5)
    hit = _sim.lookup_training(mol)

    n_act = sum(1 for e in eps if not e.is_lbd and e.label == "Active")
    lbd_act = any(e.is_lbd and e.label == "Active" for e in eps)

    unc = _sim.build_uncertainty(
        analogs,
        predicted_label="Active" if overall_p >= 0.5 else "Inactive",
        endpoint_recall=0.86,        # 더미 · 실제 값은 metrics.json에서
        endpoint_auprc=0.71,         # 더미
        in_training_set=hit is not None,
        training_actual_label=(hit["labels"].get("EDC_overall") if hit else None),
        risk_flag_consistent=(n_act > 0) == lbd_act,
        unassigned_stereocenter=_id.has_unassigned_stereocenter(mol),
    )

    withheld = not ad.within
    # 등급은 적용범위 안의 **양성** 건에만 매긴다.
    grade = None
    if not withheld and overall_p >= T_POS:
        grade = ("High" if overall_p >= T_HIGH else
                 ("Medium" if overall_p >= T_LOW else "Low"))

    return Assessment(
        identity=ident,
        overall_label="Active" if overall_p >= 0.5 else "Inactive",
        overall_probability=overall_p,
        endpoints=eps, ad=ad, analogs=analogs, uncertainty=unc,
        grade=grade, withheld=withheld,
        t_low=T_LOW, t_high=T_HIGH,
        overall_model_name="EDC-Screen Overall XGBoost v1.0 (더미)",
        qmrf_id="EDC-Screen-QMRF-v1.0 (미작성)",
        is_dummy=True,
    )

