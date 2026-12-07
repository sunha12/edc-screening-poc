# -*- coding: utf-8 -*-
"""모델 서비스 — FastAPI

화학 처리와 모델 추론만 담당한다. 인증·회원·크레딧·내역은 Node API의 몫이다.
기존 Streamlit 판의 core/ 모듈을 그대로 import한다. 다시 쓰지 않는다.

이 서비스는 외부에 열지 않는다. Node API만 호출한다. 크레딧 차감을 우회해
추론을 부르는 경로를 없애기 위한 것이다.

실행 · python -m uvicorn app:app --port 8000 --reload
"""
from __future__ import annotations

import functools
import pathlib
import sys
import urllib.parse
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Response
from rdkit import Chem
from pydantic import BaseModel, Field

# 기존 구현 재사용 · edc_screening_app/core 를 경로에 추가한다
_LEGACY = pathlib.Path(__file__).resolve().parents[2] / "edc_screening_app"
if not _LEGACY.exists():
    raise RuntimeError(f"기존 core 모듈을 찾을 수 없습니다 · {_LEGACY}")
sys.path.insert(0, str(_LEGACY))

from core import ad as ad_mod          # noqa: E402
from core import charts                # noqa: E402
from core import dummy                 # noqa: E402
from core import featurize as F        # noqa: E402
from core import identify as ident_mod  # noqa: E402
from core import predict               # noqa: E402
from core import predict_endpoints as _eps  # noqa: E402
from core import render                # noqa: E402
from core import similarity as sim     # noqa: E402
from core.render import AuthorInfo, build_gauges  # noqa: E402

# 외부자료 연계 · 등록·조회의 알맹이는 이쪽에 있다
import external as ext  # noqa: E402

app = FastAPI(title="EDC Screening · Model Service", version="1.0.0")

NR5 = ["NR-ER", "NR-AR", "NR-Aromatase", "NR-AhR", "NR-PPAR-gamma"]
NR5_SHORT = ["ER", "AR", "Aro", "AhR", "PPAR"]
#: 게이지로 보여 줄 디스크립터 — **기여가 큰 순서**로 고른다.
#
#  예전에는 설명하기 쉬운 물리화학 값 여섯 개를 손으로 박아 두었다. 그러니
#  「주요」라는 이름과 내용이 어긋났다 — 전역 SHAP 3위(sp3 탄소 비율)와
#  5위(최소 부분전하)가 빠져 있고, 순위권 밖인 수소결합 공여체가 들어가
#  있었다. 바로 아래 「판정 근거」 탭이 최소 부분전하를 1위로 띄우는데 위
#  구역에는 그 게이지가 없어, 두 구역이 서로를 반박했다.
#
#  이제 `global_xai.json` 의 평균 |기여| 순위에서 뽑는다. 모델을 다시
#  돌려 그 파일이 바뀌면 목록도 따라간다.
GAUGE_N = 6

#: 단위 칸이 `unit` 그대로면 「2 count」처럼 읽힌다. 세는 값과 비율은 비운다.
_NO_UNIT = {"unitless", "count", "ratio", "0~1"}


@functools.lru_cache(maxsize=1)
def _gauge_keys() -> list[tuple[str, str, str]]:
    from core import featurize as _F  # noqa: PLC0415

    meta = {d.column: (d.name_ko, "" if d.unit in _NO_UNIT else f" {d.unit}")
            for d in _F.DESCRIPTORS}
    ranked = [r["피처"] for r in _xai().get("상위피처", [])
              if r.get("블록") == "디스크립터"]
    out = [(c, *meta[c]) for c in ranked if c in meta][:GAUGE_N]
    if out:
        return out
    # 전역 XAI 를 못 읽으면 예전 목록으로 돌아간다. 게이지가 통째로
    # 사라지는 것보다는 낫다.
    return [(c, *meta[c]) for c in
            ("desc_MW", "desc_logP", "desc_HBD", "desc_HBA") if c in meta]


# ---------------------------------------------------------------- 전역 XAI
#: 학습셋에서 뽑아 둔 전역 SHAP. `스캐폴드_모델링/code/export_xai_json.py` 가
#: 적는다. 앱이 엑셀을 읽지 않게 한 번 고정해 둔 파일이다.
_XAI_PATH = _LEGACY / "models" / "global_xai.json"


def _xai() -> dict:
    """파일을 매번 읽는다. 모델을 다시 돌린 뒤 서버를 재시작하지 않아도
    화면이 새 숫자를 받는다 — 20KB 짜리라 아낄 이유가 없다."""
    import json
    if not _XAI_PATH.exists():
        return {}
    try:
        return json.loads(_XAI_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — 자료가 깨져도 판정은 유효하다
        return {}


def _groups_json(mol: Any) -> list[dict]:
    """이 분자에 **실제로 있는** 작용기를 찾아 전역 방향과 함께 돌려준다.

    왜 비트를 되짚지 않나
      모델은 Morgan 을 1024 로 **빈도 접기** 해서 쓰고, 이 서비스의
      `featurize` 는 2048 **modulo** 로 뽑는다. 비트 번호가 서로 다른
      공간에 있어 옮겨 쓸 수 없다. 그래서 번호 대신 **작용기를 SMARTS 로
      직접 찾는다** — 「이 분자에 페놀이 있다」는 되짚기가 필요 없는 사실이다.

    무엇이 아닌가
      **이 물질의 SHAP 기여가 아니다.** 돌려주는 숫자는 학습셋에서 그
      작용기가 보인 전역 방향이다. 화면은 그렇게 적어야 한다.
    """
    if mol is None:
        return []
    out = []
    for g in _xai().get("작용기", []):
        pat = Chem.MolFromSmarts(g.get("smarts", ""))
        if pat is None:
            continue
        hits = mol.GetSubstructMatches(pat)
        if not hits:
            continue
        atoms = sorted({a for h in hits for a in h})
        out.append({
            "name": g["작용기"],
            "direction": g["방향"],
            "nMatches": len(hits),
            "atoms": atoms,
            "globalMaxContribution": g.get("최대기여"),
            "bits": g.get("비트", []),
        })
    out.sort(key=lambda x: -(x.get("globalMaxContribution") or 0))
    return out


# ---------------------------------------------------------------- 요청 모델
class IdentifyReq(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    input_type: str = Field("smiles", pattern="^(smiles|cas|name|molblock)$")
    lookup: bool = True
    known_cas: Optional[str] = None
    known_name: Optional[str] = None


class AssessReq(IdentifyReq):
    force_withheld: bool = False
    with_charts: bool = True


class ReportReq(BaseModel):
    query: str
    input_type: str = "smiles"
    kind: str = Field("screening", pattern="^(screening|qprf|qprf_endpoint)$")
    #: kind="qprf_endpoint" 일 때 주인공이 되는 endpoint. 7종 중 하나.
    endpoint: Optional[str] = None
    known_cas: Optional[str] = None
    known_name: Optional[str] = None
    organization: str = "(주) 켐토피아"
    address: str = "서울 구로구 디지털로 33길 48 대륭포스트타워 7차"
    person: Optional[str] = None
    client: Optional[str] = None
    date: Optional[str] = None
    regulatory_purpose: Optional[str] = None
    conclusion: Optional[str] = None


# ---------------------------------------------------------------- 직렬화
def _identity_json(i: Any, with_svg: bool = True) -> dict:
    return {
        "ok": i.ok,
        "cas": i.cas,
        "existingChemNo": i.existing_chem_no,
        "chemicalName": i.chemical_name,
        "formula": i.formula,
        "smiles": i.smiles,
        "inchi": i.inchi,
        "inchikey": i.inchikey,
        "otherRepresentation": i.other_representation,
        "stereoDescription": i.stereo_description,
        "molWeight": i.mol_weight,
        "nAtoms": i.n_atoms,
        "nHeavyAtoms": i.n_heavy_atoms,
        "nRings": i.n_rings,
        "pubchemCid": i.pubchem_cid,
        "warnings": list(i.warnings),
        "qprfSection1": i.qprf_section1(),
        "structureSvg": (ident_mod.structure_svg(i.mol, size=(300, 230))
                         if with_svg and i.mol is not None else None),
    }


def _ad_json(a: Any) -> dict:
    return {
        "within": a.within,
        "verdictKo": a.verdict_ko,
        "verdictEn": a.verdict_en,
        "failedMethods": a.failed_methods(),
        "methodsApplied": list(a.methods_applied),
        "reasons": a.reason_sentences(),
        "descriptorRangeOk": a.descriptor_range_ok,
        "outOfRange": list(a.out_of_range),
        "fragmentsCovered": a.fragments_covered,
        "novelBits": list(a.novel_bits),
        "nFragments": a.n_fragments,
        "maxSimilarity": a.max_similarity,
        "similarityThreshold": a.similarity_threshold,
        "leverage": a.leverage,
        "leverageThreshold": a.leverage_threshold,
        "euclideanMax": a.euclidean_max,
        "euclideanTrainMax": a.euclidean_train_max,
        "rareElements": list(a.rare_elements),
        "rareElementMinCount": a.rare_element_min_count,
        "imputedDescriptors": list(a.imputed_descriptors),
        "breakdown": ad_mod.method_breakdown(a),
    }


def _endpoint_json(e: Any) -> dict:
    return {
        "endpoint": e.endpoint,
        "shorthand": e.shorthand,
        "targetFull": e.target_full,
        "label": e.label,
        "probability": e.probability,
        "potency": e.potency,
        "isActive": e.is_active,
        "isLbd": e.is_lbd,
        "classification": e.classification,
        "modelName": e.model_name,
    }


def _analog_json(g: Any) -> dict:
    return {
        "smiles": g.smiles,
        "actual": g.actual,
        "predicted": g.predicted,
        "hasPrediction": g.has_prediction,
        "correct": g.correct,
        "correctKo": g.correct_ko,
        "inTrainingSet": g.in_training_set,
        "similarity": g.similarity,
        "labelConfidence": g.label_confidence,
        "reference": g.reference,
        "molId": g.mol_id,
        "name": g.name,
        "cas": g.cas,
        "isSelf": g.is_self,
        "svg": g.svg,
    }


@functools.lru_cache(maxsize=1)
def _train_leverages() -> Any:
    """학습 물질 5,631개의 Leverage · 분포 그림의 바탕.

    h_i = z_i' (Z'Z)^-1 z_i 의 대각 성분이다. 합이 p(=12)가 나와야 맞는
    값인데, 그 검산이 되므로 따로 저장하지 않고 여기서 계산해 캐시한다.
    """
    import numpy as np  # noqa: PLC0415

    ref = ad_mod.load_reference()
    if ref.train_Z is None:
        raise RuntimeError("descriptor_matrix.npz 가 없습니다.")
    return np.einsum("ij,jk,ik->i", ref.train_Z, ref.ztz_inv, ref.train_Z)


@functools.lru_cache(maxsize=1)
def _ad_pca() -> Any:
    """적용범위 그림의 두 축 · 학습셋 12차원을 주성분 둘로 누른다.

    학습셋이 바뀌지 않으므로 한 번 구해 두고 돌려 쓴다. 부호는 SVD 가
    임의로 정하는데, 판본이 달라져 뒤집히면 **그림이 좌우로 뒤집혀**
    같은 물질이 다른 자리에 찍힌 것처럼 보인다. 각 축에서 절댓값이 가장
    큰 성분이 양수가 되게 고정한다.
    """
    import numpy as np  # noqa: PLC0415

    Z = ad_mod.load_reference().train_Z
    if Z is None:
        raise RuntimeError("descriptor_matrix.npz 가 없어 적용범위 그림을 그릴 수 없습니다.")
    c = Z.mean(axis=0)
    _U, S, Vt = np.linalg.svd(Z - c, full_matrices=False)
    W = Vt[:2].T.copy()
    for k in range(W.shape[1]):
        if W[np.argmax(np.abs(W[:, k])), k] < 0:
            W[:, k] *= -1
    P = (Z - c) @ W
    evr = (S[:2] ** 2) / float((S ** 2).sum())
    return c, W, P, evr


def _nr_thresholds(nr: Any) -> list[float]:
    """레이더 차트의 축마다 쓸 임계값.

    수용체별 모델은 학습 양성 비율 지점에서 각자 임계값을 잡아 0.168~0.422
    로 흩어져 있다. 사양을 못 읽으면 0.5 로 물러서되, 그때는 그림이 표와
    어긋날 수 있으므로 되도록 사양 값을 쓴다.
    """
    try:
        sp = _eps.specs()
    except Exception:  # noqa: BLE001
        return [0.5] * len(nr)
    out = []
    for e in nr:
        try:
            out.append(float(sp[e.endpoint]["임계값"]["threshold"]))
        except Exception:  # noqa: BLE001
            out.append(0.5)
    return out


def _charts_json(a: Any) -> dict:
    """SVG를 서버에서 만들어 문자열로 준다.

    차트 코드를 Python에 두는 이유 · 학습셋 분포를 읽어야 하고, 같은 SVG가
    보고서(HTML→PDF)에도 들어가기 때문이다. 화면과 문서가 같은 그림을 쓴다.
    """
    nr = a.nr_endpoints
    out: dict[str, Any] = {
        # 임계값은 수용체마다 다르다. 하나로 뭉뚱그리면 그림과 표가 어긋난다.
        "radar": charts.radar([e.endpoint.replace("NR-", "") for e in nr],
                              [e.probability for e in nr],
                              threshold=_nr_thresholds(nr), muted=a.withheld),
        "scaleBar": charts.scale_bar(
            None if a.withheld else a.grade,
            empty_label=("판정 보류 · 등급 부여 안 함" if a.withheld
                         else "음성 · 등급 부여 안 함")),
        "miniHeatmap": charts.mini_heatmap([e.probability for e in nr],
                                           NR5_SHORT, muted=a.withheld),
        "distributions": [],
        "gauges": [],
        "adSpace": "",
        "adDescriptors": "", "adFragments": "",
        "adSimilarity": "", "adLeverage": "",
    }
    # 적용범위 네 관문 · **한 구역에서 동시에** 보여 준다. 다른 데
    # 흩어 두면 발표 중에 스크롤해야 하고, 「넷을 다 봤다」가 전달되지
    # 않는다. 관문마다 그림 모양은 다르되 문법은 같다 — 빨간 점선이
    # 기준, 진한 표시가 이 물질, 분홍이 위험 구역.
    try:
        import numpy as np  # noqa: PLC0415

        ref = ad_mod.load_reference()
        feats = F.featurize(a.identity.mol)
        ad = a.ad

        vals = [feats.descriptors.get(c) for c in ref.columns]
        keep = [i for i, v in enumerate(vals) if v is not None and v == v]
        if keep:
            out["adDescriptors"] = charts.ad_panel_descriptors(
                [float(vals[i]) for i in keep],
                [float(ref.desc_min[i]) for i in keep],
                [float(ref.desc_max[i]) for i in keep])

        # 이 물질이 켠 MACCS 조각마다 **학습셋 출현율**. 학습셋에 없던
        # 조각은 0 이 되어 바닥에 남는다.
        on = np.flatnonzero(np.asarray(feats.maccs, dtype=bool))
        if on.size and ref.maccs_matrix is not None:
            freq = ref.maccs_matrix[:, on].mean(axis=0)
            out["adFragments"] = charts.ad_panel_fragments(freq.tolist())

        sims = [g.similarity for g in a.analogs] or [ad.max_similarity]
        out["adSimilarity"] = charts.ad_panel_similarity(
            sims, float(ad.similarity_threshold))

        if ad.leverage is not None and ad.leverage_threshold:
            out["adLeverage"] = charts.ad_panel_leverage(
                _train_leverages(), float(ad.leverage),
                float(ad.leverage_threshold))
    except Exception as e:  # noqa: BLE001 — 그림이 없어도 판정은 유효하다
        out.setdefault("error", f"{type(e).__name__}: {e}")
    # 적용범위 산점도 · 화면에서 뺐으므로 만들지 않는다. 판정 한 건마다
    # 60KB SVG 를 빚어 실어 보내던 자리다. 되살릴 때 아래 주석을 푼다.
    #
    # try:
    #     ref0 = ad_mod.load_reference()
    #     c, W, P, evr = _ad_pca()
    #     z, _imp = ref0.standardize(F.featurize(a.identity.mol).descriptors)
    #     out["adSpace"] = charts.ad_space(P, ((z - c) @ W).tolist(), evr.tolist(),
    #                                      outside=not a.ad.within)
    # except Exception as e:  # noqa: BLE001
    #     out.setdefault("error", f"{type(e).__name__}: {e}")
    try:
        ref = ad_mod.load_reference()
        feats = F.featurize(a.identity.mol)
        stats = {c: {"min": float(lo), "max": float(hi)}
                 for c, lo, hi in zip(ref.columns, ref.desc_min, ref.desc_max)}
        # 참조표에 없는 열은 **건너뛴다.** 한 열 때문에 구역 전체가
        # 사라지는 일을 다시 만들지 않는다.
        keys = [(k, lab) for k, lab, _ in _gauge_keys()
                if k in stats and k in feats.descriptors]
        out["gauges"] = build_gauges(
            {k: feats.descriptors[k] for k, _ in keys},
            {k: stats[k] for k, _ in keys},
            dict(keys))
    except Exception as e:  # noqa: BLE001 — 차트는 없어도 판정은 유효하다
        out["error"] = f"{type(e).__name__}: {e}"
    try:
        feats = F.featurize(a.identity.mol)
        for col, lab, unit in _gauge_keys()[:3]:
            tr = charts.training_column(col)
            if tr is not None and col in feats.descriptors:
                out["distributions"].append({
                    "column": col, "label": lab,
                    "svg": charts.distribution(tr, feats.descriptors[col], lab,
                                               unit=unit)})
    except Exception as e:  # noqa: BLE001
        out.setdefault("error", f"{type(e).__name__}: {e}")
    return out


def _local_xai_json(a: Any) -> Optional[dict]:
    """이 분자 하나의 기여도 · 국소 TreeSHAP.

    **없어도 판정은 유효하다.** shap 이 빠졌거나 설명이 실패해도 화면의
    나머지는 그대로 나와야 하므로 조용히 None 을 돌려준다.
    적용범위 밖이면 계산하지 않는다 — 내지 않기로 한 예측의 근거를
    풀어 보여 줄 이유가 없다.
    """
    if a.withheld:
        return None
    try:
        from core import xai_local  # noqa: PLC0415
        return xai_local.explain(a.identity.mol)
    except Exception:  # noqa: BLE001
        return None


def _assessment_json(a: Any, with_charts: bool = True) -> dict:
    flag, flag_desc = a.risk_flag
    d = {
        "identity": _identity_json(a.identity),
        "overallLabel": a.overall_label,
        "overallProbability": a.overall_probability,
        "grade": a.grade,
        "gradeDisplay": a.grade_display,
        "withheld": a.withheld,
        "withheldReasons": a.withheld_reasons(),
        "action": a.action,
        "tLow": a.t_low,
        "tHigh": a.t_high,
        "endpoints": [_endpoint_json(e) for e in a.endpoints],
        "nrEndpoints": [_endpoint_json(e) for e in a.nr_endpoints],
        "lbdEndpoints": [_endpoint_json(e) for e in a.lbd_endpoints],
        "nActiveNr": a.n_active_nr,
        "pathwayPositive": a.pathway_positive,
        "lbdPositive": a.lbd_positive,
        "riskFlag": {"name": flag, "description": flag_desc},
        "groups": _groups_json(a.identity.mol),
        "localXai": _local_xai_json(a),
        "regulatory": _regulatory_json(a.identity),
        "ad": _ad_json(a.ad),
        "analogs": [_analog_json(g) for g in a.analogs],
        "uncertainty": {
            "sentences": a.uncertainty.sentences(),
            "analogConfidenceCounts": a.uncertainty.analog_confidence_counts,
            "endpointRecall": a.uncertainty.endpoint_recall,
            "endpointAuprc": a.uncertainty.endpoint_auprc,
            "splitUsed": a.uncertainty.split_used,
            "localAccuracy": a.uncertainty.local_accuracy,
            "analogAgreement": a.uncertainty.analog_agreement,
            "inTrainingSet": a.uncertainty.in_training_set,
            "trainingActualLabel": a.uncertainty.training_actual_label,
            "riskFlagConsistent": a.uncertainty.risk_flag_consistent,
            "unassignedStereocenter": a.uncertainty.unassigned_stereocenter,
        },
        "qprf": {
            "predictedValue": a.qprf_predicted_value,
            "probability": a.qprf_probability,
            "result": a.qprf_result,
        },
        "overallModelName": a.overall_model_name,
        "qmrfId": a.qmrf_id,
        "isDummy": a.is_dummy,
        "endpointsDummy": getattr(a, "endpoints_dummy", False),
    }
    if with_charts:
        d["charts"] = _charts_json(a)
    return d


def _assess(query: str, input_type: str, ident, force_withheld: bool = False):
    """실제 모델로 판정한다. 모델이 없으면 더미로 물러선다.

    물러서는 이유 · 모델 파일(10MB)이 빠진 배포에서도 화면은 떠야 한다.
    다만 조용히 물러서지 않는다 — 더미로 간 판정에는 `isDummy` 가 서고
    화면 상단에 경고 배너가 찍힌다.
    """
    if predict.available():
        return predict.make_assessment(query, input_type=input_type, ident=ident,
                                       force_withheld=force_withheld)
    return dummy.make_dummy_assessment(query, input_type=input_type, ident=ident,
                                       force_withheld=force_withheld)


# ---------------------------------------------------------------- 엔드포인트
@app.get("/health")
def health() -> dict:
    ref = ad_mod.load_reference()
    return {
        "status": "ok",
        "nTrain": ref.n_train,
        "similarityThreshold": ref.similarity_threshold,
        "leverageThreshold": ref.leverage_threshold,
        "modelStatus": "ready" if predict.available() else "dummy",
        "model": predict.status(),
        "legacyCorePath": str(_LEGACY),
    }


@app.post("/identify")
def identify(req: IdentifyReq) -> dict:
    i = ident_mod.identify(req.query, input_type=req.input_type,
                           lookup=req.lookup, known_cas=req.known_cas,
                           known_name=req.known_name)
    if not i.ok:
        raise HTTPException(status_code=422, detail=i.error)
    return _identity_json(i)


@app.post("/assess")
def assess(req: AssessReq) -> dict:
    """판정 · 적용범위 → 등급. 크레딧 검증은 Node API가 이미 했다고 본다."""
    i = ident_mod.identify(req.query, input_type=req.input_type,
                           lookup=req.lookup, known_cas=req.known_cas,
                           known_name=req.known_name)
    if not i.ok:
        raise HTTPException(status_code=422, detail=i.error)
    try:
        a = _assess(req.query, req.input_type, i,
                    force_withheld=req.force_withheld)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from None
    if req.known_cas and not a.identity.cas:
        a.identity.cas = req.known_cas
    if req.known_name and not a.identity.chemical_name:
        a.identity.chemical_name = req.known_name
    return _assessment_json(a, with_charts=req.with_charts)


def _qprf_descriptors(a: Any) -> list[dict]:
    """QPRF 3.2.사 · 모델이 실제로 쓴 분자기술자와 그 값.

    **표준화 전 원값**을 적는다. 표준화 값은 학습셋을 모르는 사람에게
    뜻이 없고, 양식이 묻는 것은 이 물질에서 잰 값이다. 계산에 실패해
    학습셋 중앙값으로 대치한 항목은 그렇다고 밝힌다 — 그 값은 이
    물질에서 잰 것이 아니다.
    """
    import math  # noqa: PLC0415

    try:
        feats = F.featurize(a.identity.mol)
        cols = [c for c in predict.dense_columns() if c.startswith("desc_")]
    except Exception:  # noqa: BLE001 — 칸이 비어도 문서는 나와야 한다
        return []
    ko = {d.column: d.name_ko for d in F.DESCRIPTORS}
    imputed = set(getattr(a.ad, "imputed_descriptors", ()) or ())
    rows = []
    for c in cols:
        v = feats.descriptors.get(c)
        ok = isinstance(v, (int, float)) and math.isfinite(float(v))
        rows.append({
            "name": f"{ko.get(c, c)} · {c}",
            "value": round(float(v), 4) if ok else "계산 불가",
            "imputed": c in imputed,
        })
    return rows


@app.post("/report")
def report(req: ReportReq) -> dict:
    """보고서 HTML. PDF 변환은 호출한 쪽이 결정한다."""
    i = ident_mod.identify(req.query, input_type=req.input_type, lookup=False,
                           known_cas=req.known_cas, known_name=req.known_name)
    if not i.ok:
        raise HTTPException(status_code=422, detail=i.error)
    a = _assess(req.query, req.input_type, i)

    author = AuthorInfo(
        organization=req.organization, address=req.address,
        person=req.person, client=req.client,
        date=req.date or AuthorInfo().date,
        regulatory_purpose=req.regulatory_purpose, conclusion=req.conclusion)

    if req.kind == "qprf_endpoint":
        if not req.endpoint:
            raise HTTPException(status_code=422, detail="endpoint 를 지정하십시오.")
        try:
            subject = render.endpoint_subject(req.endpoint, a)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=422, detail=str(e)) from e
        html = render.render_qprf(a, author, subject=subject,
                                  descriptors=_qprf_descriptors(a))
    elif req.kind == "qprf":
        html = render.render_qprf(a, author, descriptors=_qprf_descriptors(a))
    else:
        # Screening Report 는 **판정 결과 화면과 같은 것**을 싣는다. 화면이
        # 쓰는 재료를 그대로 넘긴다 — 접힌 자리는 펴고, 한 장씩 넘겨 보던
        # 자리는 죽 늘어놓는 것만 다르다.
        ch = _charts_json(a)
        html = render.render_screening_report(
            a, author,
            gauges=ch.get("gauges"),
            charts=ch,
            local_xai=_local_xai_json(a),
            regulatory=_regulatory_json(a.identity),
            # ADResult 자체에는 없는 값이다. 화면이 쓰는 그 표를 그대로 넘긴다.
            ad_breakdown=ad_mod.method_breakdown(a.ad),
        )
    slug = (a.identity.cas or a.identity.inchikey or "substance").replace("/", "_")
    tag = (f"qprf_{req.endpoint}" if req.kind == "qprf_endpoint" else req.kind)
    return {"kind": req.kind, "endpoint": req.endpoint,
            "filename": f"{tag}_{slug}", "html": html}


# ---------------------------------------------------------------- PDF 변환
#: 보고서 양식은 `@page { size: A4; margin: … }` 으로 종이와 여백을 직접
#: 정해 두었다. 그래서 `prefer_css_page_size` 를 켜 **양식이 적은 값을 그대로**
#: 따르게 한다. 여백을 여기서 또 주면 두 번 들어가 본문이 좁아진다.
#:
#: 한글은 서버 폰트에 달려 있다. `fonts-noto-cjk` 가 없으면 중국어 폰트로
#: 대체되어 글자 모양이 달라지므로, 양식의 글꼴 목록에 Noto Sans CJK KR 을
#: 명시해 두었다.
_PDF_LAUNCH = ["--no-sandbox", "--disable-dev-shm-usage"]


class PdfItem(BaseModel):
    filename: str
    html: str


class PdfReq(BaseModel):
    items: list[PdfItem]


def _render_pdfs(items: list[PdfItem]) -> list[tuple[str, bytes]]:
    """브라우저를 **한 번만** 띄워 여러 장을 뽑는다.

    장마다 새로 띄우면 한 건에 1초 넘게 더 걸린다. 7종 QPRF 를 한꺼번에
    받는 자리가 있어 그 차이가 그대로 대기 시간이 된다.
    """
    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    out: list[tuple[str, bytes]] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=_PDF_LAUNCH)
        try:
            page = browser.new_page()
            for it in items:
                page.set_content(it.html, wait_until="load")
                out.append((it.filename,
                            page.pdf(print_background=True,
                                     prefer_css_page_size=True)))
        finally:
            browser.close()
    return out


@app.post("/pdf")
def pdf(req: PdfReq) -> Response:
    """이미 만들어 둔 보고서 HTML 을 PDF 로 바꾼다.

    모델을 다시 돌리지 않는다 — 저장해 둔 문서를 그대로 변환하는 자리다.
    여러 건이면 zip 으로 묶는다. 브라우저 인쇄는 한 번에 한 장뿐이라
    한꺼번에 받는 길이 없었다.
    """
    if not req.items:
        raise HTTPException(status_code=422, detail="변환할 문서가 없습니다.")
    try:
        made = _render_pdfs(req.items)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=503,
                            detail=f"PDF 변환에 실패했습니다 · {e}") from e

    if len(made) == 1:
        name, data = made[0]
        return Response(content=data, media_type="application/pdf",
                        headers={"X-Filename": f"{name}.pdf"})

    import io          # noqa: PLC0415
    import zipfile     # noqa: PLC0415

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in made:
            z.writestr(f"{name}.pdf", data)
    return Response(content=buf.getvalue(), media_type="application/zip",
                    headers={"X-Filename": "reports.zip"})


# ---------------------------------------------------------------- 모델 진단
@functools.lru_cache(maxsize=1)
def _oof_errors() -> Any:
    """학습셋에 대한 모델의 out-of-fold 예측. 분석가 화면이 쓴다."""
    import pandas as pd  # noqa: PLC0415

    return pd.read_parquet(_LEGACY / "models" / "oof_errors.parquet")


@functools.lru_cache(maxsize=1)
def _oof_meta() -> dict:
    import json  # noqa: PLC0415

    p = _LEGACY / "models" / "oof_errors.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@functools.lru_cache(maxsize=1)
def _training_ids() -> frozenset:
    """실제로 학습에 들어간 mol_id 집합.

    참조표(7,039건)와 학습셋(5,631건)은 다르다. 전처리에서 라벨 신뢰도
    Low 를 떨어낸 뒤 학습을 돌렸기 때문이다. 둘을 섞으면 「학습에 쓴
    물질을 다시 맞혔다」와 「처음 보는 물질을 맞혔다」가 구별되지 않으므로,
    학습 여부는 **OOF 산출물의 mol_id** 로만 가린다.
    """
    try:
        return frozenset(_oof_errors()["mol_id"].astype(str))
    except Exception:  # noqa: BLE001
        return frozenset()


@functools.lru_cache(maxsize=1)
def _actual_index() -> dict:
    """정규 SMILES → 참조표의 실측 라벨.

    Tox21 이 **실제로 세포 시험으로 재 둔 값**이다. 이 서비스에서 돌린
    판정 중 참조표에 있는 물질은, 누가 따로 올려 주지 않아도 여기서
    실측값이 붙는다 — 모델 진단의 「모델 예측 검증」이 사람 손을 거치지
    않고 채워지는 경로다.
    """
    df = sim.load_table().df
    train = _training_ids()
    out: dict[str, dict] = {}
    for r in df.itertuples():
        key = str(r.smiles_canonical)
        if key in out:
            continue
        y = getattr(r, "label_EDC_overall", None)
        if y != y or y is None:  # NaN
            continue
        n = getattr(r, "label_measured_count", None)
        mol_id = str(r.mol_id)
        out[key] = {
            "molId": mol_id,
            "actual": "Active" if int(y) == 1 else "Inactive",
            "labelConfidence": str(getattr(r, "label_confidence", "") or "") or None,
            "measuredCount": int(n) if n == n and n is not None else None,
            "inTrainingSet": mol_id in train,
        }
    return out


class ActualReq(BaseModel):
    smiles: list[str] = Field(default_factory=list, max_length=1000)


@app.post("/actual-labels")
def actual_labels(req: ActualReq) -> dict:
    """SMILES 목록에 참조표의 실측 라벨을 붙여 돌려준다.

    들어온 SMILES 를 RDKit 으로 한 번 정규화한 뒤 맞춘다. 같은 분자를
    다르게 적어 온 입력(예 `OC1=CC=CC=C1` 과 `Oc1ccccc1`)이 어긋나지
    않게 하려는 것이다. 참조표에 없으면 그 키는 빠진다 — **모르는 것을
    Inactive 로 적지 않는다.**
    """
    idx = _actual_index()
    found: dict[str, dict] = {}
    for raw in req.smiles:
        q = (raw or "").strip()
        if not q or q in found:
            continue
        mol = Chem.MolFromSmiles(q)
        if mol is None:
            continue
        hit = idx.get(Chem.MolToSmiles(mol))
        if hit:
            found[q] = hit
    return {"items": found, "nReference": len(idx), "nTraining": len(_training_ids())}


@app.get("/errors")
def errors(cell: str = "FN", sort: str = "", limit: int = 20,
           offset: int = 0, q: str = "") -> dict:
    """혼동행렬 한 칸의 물질 목록.

    기본은 FN 이다. 스크리닝에서 **놓친 양성**이 가장 비싼 오류라,
    모델을 고치는 사람이 맨 먼저 보는 자리다. 기본 정렬도 임계값에서
    멀리 틀린 순 — 아슬아슬하게 빗나간 건보다 **크게 틀린 건**이
    구조적인 원인을 품고 있다.
    """
    try:
        df = _oof_errors()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"오분류 산출물이 없습니다 · {e}") from None

    cell = cell.upper()
    if cell not in ("TP", "FP", "FN", "TN", "ALL"):
        raise HTTPException(status_code=400, detail="cell 은 TP·FP·FN·TN·ALL 중 하나입니다.")
    sub = df if cell == "ALL" else df[df["cell"] == cell]
    if q:
        needle = q.strip().lower()
        sub = sub[sub["mol_id"].str.lower().str.contains(needle)
                  | sub["smiles"].str.lower().str.contains(needle)]
    # 확률 하나로 세운다. 한 칸의 행은 전부 임계값의 같은 쪽에 있어
    # 「임계값에서 먼 순」은 확률 정렬과 **같은 말**이다.
    #
    # 기본값은 칸마다 다르다 — 가장 멀리 간 건이 맨 위로 와야 한다.
    # 음성이라 답한 칸(FN·TN)은 확률이 낮을수록, 양성이라 답한
    # 칸(FP·TP)은 높을수록 모델이 강하게 그렇게 본 것이다.
    if sort not in ("asc", "desc"):
        sort = "desc" if cell in ("FP", "TP") else "asc"
    sub = sub.sort_values("p", ascending=(sort == "asc"))

    total = int(len(sub))
    page = sub.iloc[offset:offset + max(1, min(limit, 100))]
    return {
        "cell": cell,
        "total": total,
        "offset": offset,
        "items": [
            {
                "molId": r.mol_id, "smiles": r.smiles, "inchikey": r.inchikey,
                "actual": "Active" if r.y == 1 else "Inactive",
                "predicted": "Active" if r.pred == 1 else "Inactive",
                "probability": float(r.p), "margin": float(r.margin),
                "labelConfidence": r.label_confidence,
                "scaffold": r.scaffold,
                "measuredCount": int(r.label_measured_count)
                if r.label_measured_count == r.label_measured_count else None,
            }
            for r in page.itertuples()
        ],
        **_oof_meta(),
    }


@app.get("/error-detail")
def error_detail(mol_id: str = "", smiles: str = "", full: int = 0) -> dict:
    """오분류 한 건이 **왜** 그렇게 나왔나.

    구조 · 적용범위 · 국소 기여도 · 학습셋 이웃을 한자리에 모은다.
    모델을 고치려면 「이 분자의 어떤 피처가 확률을 끌어내렸나」와
    「주변 물질은 어떤 라벨을 달고 있나」를 같이 봐야 한다.

    두 가지로 찾는다. `mol_id` 는 학습셋 기준 목록에서 오는 길이고,
    `smiles` 는 **학습셋 밖**에서 오는 길이다 — ECHA 대조 목록의
    물질은 학습셋에 없을 수 있어 번호로 찾을 수 없다.
    """
    r = None
    if mol_id:
        try:
            df = _oof_errors()
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=503,
                                detail=f"오분류 산출물이 없습니다 · {e}") from None
        hit = df[df["mol_id"] == mol_id]
        if hit.empty:
            raise HTTPException(status_code=404, detail="학습셋에 없는 물질입니다.")
        r = hit.iloc[0]
        smiles = r["smiles"]
    if not smiles:
        raise HTTPException(status_code=400, detail="mol_id 또는 smiles 가 필요합니다.")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise HTTPException(status_code=422, detail="구조를 읽을 수 없습니다.")

    # 학습셋 밖 물질은 OOF 가 없다. 그 자리에 **지금 모델의 예측**을 둔다 —
    # 이 물질은 학습에 쓰이지 않았으므로 in-sample 과장이 없다.
    if r is None:
        sc = predict.screen(mol)
        r = {
            "mol_id": "", "smiles": smiles, "inchikey": "",
            "y": None, "pred": 1 if sc.positive else 0,
            "p": sc.probability, "cell": "",
            "label_confidence": "", "scaffold": "",
            "label_measured_count": None,
        }

    ad = ad_mod.judge(mol, features=dummy.feature_dict(mol))
    try:
        from core import xai_local  # noqa: PLC0415
        xai = xai_local.explain(mol)
    except Exception:  # noqa: BLE001 — 설명이 없어도 나머지는 보여 준다
        xai = None

    analogs = sim.top_analogs(mol, endpoint="EDC_overall", top_n=5)

    # `full` · **판정 결과 화면이 내는 것 전부**를 같은 물질에 대해 다시 만든다.
    #
    # 분석가는 모델 진단에서 오분류 한 건을 파고드는데, 거기 모달에는
    # 적용범위 4관문 그림도 Endpoint 표도 디스크립터 분포도 없었다.
    # 판정 결과 화면에는 다 있지만 분석가 메뉴에는 그리로 가는 길이 없다.
    # 그래서 같은 조립 함수를 여기서 한 번 더 돌린다 — 판정 기록을
    # 만들지 않으므로 **크레딧을 쓰지 않는다.**
    full_json = None
    if full:
        try:
            ident = ident_mod.identify(smiles, input_type="smiles", lookup=False)
            if ident.ok:
                full_json = _assessment_json(
                    _assess(smiles, "smiles", ident), with_charts=True)
        except Exception:  # noqa: BLE001 — 없어도 나머지는 보여 준다
            full_json = None

    y = r["y"]
    mc = r["label_measured_count"] if "label_measured_count" in r else None
    mcount = int(mc) if mc is not None and mc == mc else None
    return {
        "molId": r["mol_id"],
        "smiles": r["smiles"],
        "inchikey": r["inchikey"],
        # 학습 라벨이 없는 물질이면 실측 칸을 비운다. 모르는 것을
        # Inactive 로 적으면 음성으로 읽힌다.
        "actual": None if y is None else ("Active" if y == 1 else "Inactive"),
        "predicted": "Active" if r["pred"] == 1 else "Inactive",
        "probability": float(r["p"]),
        "cell": r["cell"],
        "labelConfidence": r["label_confidence"],
        # NR 5종 중 몇 종을 실제로 쟀나. Overall 라벨이 OR 규칙이라
        # **Inactive 쪽이** 이 수에 흔들린다 — 안 잰 endpoint 가 양성
        # 이었을 수 있다. 신뢰도 High/Medium 은 이 수를 묶은 이름이다.
        "measuredCount": mcount,
        "scaffold": r["scaffold"],
        "structureSvg": ident_mod.structure_svg(mol, size=(300, 230)),
        "ad": _ad_json(ad),
        "localXai": xai,
        "analogs": [_analog_json(g) for g in analogs],
        "threshold": predict.THRESHOLD,
        "full": full_json,
    }


@app.get("/model-info")
def model_info() -> dict:
    """QMRF 요약 화면이 쓰는 학습셋 산출물."""
    import json

    mdir = _LEGACY / "models"

    def load(name: str) -> dict:
        p = mdir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    stats = load("descriptor_stats.json")
    n = stats.get("n_molecules", 0)
    return {
        # 학습을 마친 모델의 사양. 없으면 ready=False 가 그대로 간다 —
        # 화면이 「미확정」이라고 적어야 할지 여기서 결정된다.
        "model": predict.status(),
        # OOF 성능 · 화면이 숫자를 글자로 들고 있지 않게 여기서 보낸다.
        # 모델을 바꾸면 build_oof_errors.py 를 다시 돌리는 것만으로
        # 화면이 따라온다. 예전에 이 값들을 화면에 박아 두었다가 모델을
        # 갈아 끼운 뒤에도 옛 수치가 남아 있던 적이 있다.
        "oof": {k: v for k, v in _oof_meta().items()
                if k in ("threshold", "split", "folds", "nTotal",
                         "counts", "metrics", "generatedAt")},
        "preprocess": load("preprocess_log.json"),
        "activeRatio": load("active_ratio.json"),
        "adReference": load("ad_reference.json"),
        "descriptorStats": {"nMolecules": n,
                            "zeroVariance": stats.get("zero_variance_columns", []),
                            "generatedAt": stats.get("generated_at"),
                            "status": stats.get("status")},
        "fingerprintBits": {k: v for k, v in load("fingerprint_used_bits.json").items()
                            if k != "morgan_used"},
        "elementInventory": load("element_inventory.json"),
        "descriptors": [{"column": d.column, "nameKo": d.name_ko,
                         "unit": d.unit, "definition": d.definition}
                        for d in F.DESCRIPTORS],
        "limitations": [
            "Antagonist assay 는 학습 데이터에 없습니다.",
            "갑상선 경로(THR·TTR·NIS)를 포함하지 않습니다.",
            "in vitro 데이터 기반이며 체내 대사를 반영하지 않습니다.",
            "입체이성질체를 구분하지 않습니다.",
        ],
    }


@app.get("/xai-global")
def xai_global() -> dict:
    """전역 XAI · XAI 설계의 **Level 1 (Technical XAI)** 이 쓰는 자료.

    학습셋 Train 5,631 건에 TreeSHAP 을 돌린 결과다. **Test 를 읽지 않았다.**
    성능 지표가 아니라 「이 모델이 무엇을 배웠나」에 대한 답이다.
    """
    d = _xai()
    if not d:
        raise HTTPException(503, "전역 XAI 자료가 없습니다 · global_xai.json 을 먼저 만들어야 합니다.")
    return d


@functools.lru_cache(maxsize=1)
def _maccs_smarts() -> dict:
    """MACCS 비트 → SMARTS. RDKit 이 정의를 들고 있다.

    166개 중 1·125·166 세 개는 SMARTS 가 없다. RDKit 이 코드로 따로
    세는 비트(동위원소·방향족 고리 수·조각 수)라 그림으로 그릴 수 없다.
    """
    from rdkit.Chem import MACCSkeys  # noqa: PLC0415

    return {int(b): sm for b, (sm, _n) in MACCSkeys.smartsPatts.items()
            if sm not in ("?", "")}


@app.get("/maccs-bit")
def maccs_bit(bit: int, smiles: str = "") -> dict:
    """MACCS 비트 하나가 **이 분자의 어디를 가리키는가.**

    판정 근거 표에 「6원자 고리 2개 이상」처럼 이름만 떠 있으면, 그게
    이 분자의 어느 부분인지 알 수 없다. 비트의 SMARTS 로 분자를 훑어
    맞는 원자를 칠한 그림을 돌려준다.

    고객에게 「왜 이 물질이 그렇게 판정됐나」를 설명할 때, 말보다 구조에
    칠한 그림 한 장이 빠르다.
    """
    sm = _maccs_smarts().get(int(bit))
    # 한글 라벨은 predict 쪽 로더를 쓴다. 두 벌을 두면 한쪽만
    # 고쳐졌을 때 같은 비트가 화면마다 다른 이름으로 뜬다.
    label = predict._maccs_labels_ko().get(str(bit))
    out = {"bit": int(bit), "label": label, "smarts": sm,
           "svg": "", "nMatches": 0, "note": ""}
    if sm is None:
        out["note"] = ("이 비트는 구조식이 아니라 개수를 세는 규칙이라 "
                       "그림으로 보여 줄 수 없습니다.")
        return out

    if not smiles:
        return out

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise HTTPException(status_code=400, detail="구조를 읽을 수 없습니다.")
    patt = Chem.MolFromSmarts(sm)
    if patt is None:
        out["note"] = "이 비트의 구조식을 해석할 수 없습니다."
        return out

    hits = mol.GetSubstructMatches(patt)
    atoms = sorted({a for h in hits for a in h})
    out["nMatches"] = len(hits)
    # 맞는 원자를 칠해서 돌려준다. 하나도 없으면 분자만 그린다.
    out["svg"] = ident_mod.structure_svg(mol, size=(330, 250),
                                         highlight_atoms=atoms)
    if not hits:
        out["note"] = "이 분자에서는 해당 구조를 찾지 못했습니다."
    return out


@app.get("/structure")
def structure(smiles: str, w: int = 300, h: int = 230) -> dict:
    """SMILES 하나를 구조 SVG 로 그린다.

    왜 따로 두나
      판정 목록(`/analyses`)은 SVG 를 싣지 않는다. 한 건에 수 KB 라 200건을
      실으면 목록이 수백 KB 가 된다. 목록은 가볍게 두고, **그림이 필요한
      몇 건만** 여기로 따로 받아 간다.

    `/identify` 와 다른 점 · 조회도 검증도 하지 않는다. 이미 판정을 마친
    물질의 SMILES 를 다시 그리는 용도라 PubChem 을 거칠 이유가 없다.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise HTTPException(422, "구조를 읽을 수 없습니다.")
    w = max(80, min(int(w), 600))
    h = max(60, min(int(h), 600))
    return {"svg": ident_mod.structure_svg(mol, size=(w, h))}


# ---------------------------------------------------------------- 규제 대조
_ECHA_PATH = _LEGACY / "models" / "echa_tox21.csv"

#: ECHA 의 내분비계 교란물질 판정. `ED_HH` 가 양성, `not_ED` 가 음성이고
#: `inconclusive` 는 ECHA 가 아직 결론을 내지 않은 것이다 — 대조할 수 없다.
_ECHA_VERDICT = {"ED_HH": "양성", "not_ED": "음성"}


#: ECHA 자료를 InChIKey 앞 14자(골격)와 CAS 로 찾을 수 있게 펼쳐 둔다.
#: 앞 14자를 쓰는 이유는 뒤쪽이 입체·동위원소·염 표기라, 같은 물질인데
#: 표기만 다른 건을 놓치지 않기 위해서다.
@functools.lru_cache(maxsize=1)
def _echa_index() -> tuple[dict, dict]:
    import csv

    by_key: dict[str, dict] = {}
    by_cas: dict[str, dict] = {}
    if not _ECHA_PATH.exists():
        return by_key, by_cas
    with _ECHA_PATH.open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            k = (r.get("inchikey") or "").strip()
            if k:
                by_key.setdefault(k[:14], r)
            cas = (r.get("cas") or "").strip()
            if cas:
                by_cas.setdefault(cas, r)
    return by_key, by_cas


#: EPA CompTox 의 물질 식별자(DTXSID) 조회.
#:
#:  **규제 내용은 못 가져온다.** `api-ccte.epa.gov` 가 API 키를 요구하고
#:  (무료·신청제) 키 없는 `dashboard-api` 는 상세·목록 경로가 모두 막혀 있다.
#:  열려 있는 것은 CAS→DTXSID 검색 하나뿐이라, 그것만 받아 **링크를 정확히
#:  거는 데** 쓴다. 검색어로 거는 것보다 틀릴 여지가 없다.
_CTX_SEARCH = "https://comptox.epa.gov/dashboard-api/ccdapp1/search/chemical/start-with/"


@functools.lru_cache(maxsize=512)
def _dtxsid(cas: str) -> Optional[str]:
    import json as _json
    import urllib.parse
    import urllib.request

    if not cas:
        return None
    try:
        req = urllib.request.Request(
            _CTX_SEARCH + urllib.parse.quote(cas),
            headers={"User-Agent": "EDC-Screening/1.0"})
        with urllib.request.urlopen(req, timeout=6) as fh:
            rows = _json.loads(fh.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 — 외부 조회는 없어도 판정은 유효하다
        return None
    for r in rows or []:
        if r.get("searchMatch") == "CASRN" and r.get("dtxsid"):
            return str(r["dtxsid"])
    return None


def _regulatory_match(identity: Any) -> Optional[dict]:
    """이 물질에 대한 **규제기관의 결론**을 찾는다.

    학습 라벨(Tox21)은 in vitro 시험값이고, ECHA 판정은 자료 전체를 보고
    내린 규제 결론이라 축이 다르다. 모델이 맞혔는지를 재는 자리가 아니라,
    **이미 나와 있는 판단을 같이 보여 주는** 자리다.

    자료에 없으면 None 이다. 44건짜리 목록이라 대부분은 없다 —
    「없음」을 「음성」으로 읽히게 두어서는 안 된다.
    """
    by_key, by_cas = _echa_index()
    row = how = None
    key = (getattr(identity, "inchikey", None) or "").strip()
    if key and key[:14] in by_key:
        row, how = by_key[key[:14]], "InChIKey"
    if row is None:
        cas = (getattr(identity, "cas", None) or "").strip()
        if cas and cas in by_cas:
            row, how = by_cas[cas], "CAS"
    if row is None:
        return None

    label = (row.get("HH_label") or "").strip()
    return {
        "agency": "ECHA",
        "source": "ECHA Endocrine disruptor assessment",
        "asOf": "2026-09-30",
        "substance": row.get("substance"),
        "cas": row.get("cas"),
        "ec": row.get("ec"),
        "matchedBy": how,
        # 인체 건강 · 결론 전이면 None 으로 두고 화면이 그렇게 적는다.
        "humanHealth": _ECHA_VERDICT.get(label),
        "humanHealthLabel": label,
        "environment": (row.get("ENV_ED") or "").strip() == "1",
    }


_EPA_PATH = _LEGACY / "models" / "epa_er_ar.json"

#: 등급 한글 이름. EPA 원문 등급을 그대로 두면 화면에서 읽히지 않는다.
#: 수용체 이름. 어세이 이름(TOX21_ERa_…)만 보여 주면 읽히지 않는다.
_EPA_MODE_KO = {
    "er": "ER · 에스트로겐 수용체",
    "ar": "AR · 안드로겐 수용체",
}


@functools.lru_cache(maxsize=8)
def _epa_reference_at(_stamp: tuple) -> dict:
    """참조표를 읽는다. `_stamp` 는 파일의 수정 시각·크기다."""
    import json

    if not _EPA_PATH.exists():
        return {}
    try:
        return json.loads(_EPA_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _epa_reference() -> dict:
    """EPA ER·AR 참조표.

    월 1회 타이머(`edc-epa-refresh`)가 이 파일을 통째로 바꾼다. 캐시를
    한 번만 채우면 갱신을 못 보고 서비스를 재시작해야 하므로, **파일의
    수정 시각과 크기를 열쇠로 삼아** 바뀌면 저절로 다시 읽는다.
    """
    try:
        st = _EPA_PATH.stat()
        stamp = (st.st_mtime_ns, st.st_size)
    except OSError:
        stamp = (0, 0)
    return _epa_reference_at(stamp)


def _epa_match(identity: Any) -> Optional[dict]:
    """EPA 가 실제로 **시험한** 이 물질의 ER·AR 결과.

    참조표는 CTX API 로 월 1회 받아 둔 Tox21 ER·AR 어세이 14종의 결과다
    (`scripts/build_epa_reference.py`). 등급이 아니라 **어세이별 활성
    여부**이므로, 「ER 어세이 8개 중 3개에서 활성」처럼 센 값을 돌려준다.

    맞추는 열쇠는 InChIKey 앞 14자가 먼저고 CAS 가 다음이다. 우리 분자에
    CAS 가 없는 것이 많아 구조 쪽을 앞에 둔다.
    """
    ref = _epa_reference()
    if not ref:
        return None
    subs = ref.get("substances") or []
    key = (getattr(identity, "inchikey", None) or "").strip()
    idx = (ref.get("byInchiKey14") or {}).get(key[:14]) if key else None
    how = "InChIKey" if idx is not None else None
    if idx is None:
        cas = (getattr(identity, "cas", None) or "").strip()
        idx = (ref.get("byCas") or {}).get(cas) if cas else None
        how = "CAS" if idx is not None else None
    if idx is None or not isinstance(idx, int) or idx >= len(subs):
        return None
    rec = subs[idx]

    scores = []
    for m in ("er", "ar"):
        v = rec.get(m) or {}
        tested, active = int(v.get("tested") or 0), int(v.get("active") or 0)
        if not tested:
            continue
        scores.append({
            "mode": m, "label": _EPA_MODE_KO.get(m, m.upper()),
            "tested": tested, "activeCount": active,
            # 화면이 쓰던 이름을 그대로 둔다 — 등급 자리에 센 값이 들어간다.
            "score": f"{active}/{tested}",
            "scoreKo": (f"어세이 {tested}개 중 {active}개 활성" if active
                        else f"어세이 {tested}개 모두 비활성"),
            "active": active > 0,
        })
    return {
        "agency": "EPA",
        "source": ref.get("source", "EPA CompTox (CTX) API"),
        "builtAt": ref.get("builtAt"),
        "dtxsid": rec.get("dtxsid"),
        "name": rec.get("name"),
        "casrn": rec.get("casrn"),
        "matchedBy": how,
        "scores": scores,
        "activeAssays": rec.get("activeAssays") or [],
        "anyActive": any(x["active"] for x in scores),
    }


def _regulatory_json(identity: Any) -> dict:
    """외부 규제 자료 **기관별** 묶음.

    둘 다 프로그램으로 내용을 받을 수 없다 — ECHA 는 공개 API 가 없고
    (검색 페이지가 403), EPA CompTox 는 `api-ccte` 가 API 키를 요구한다.
    그래서 ECHA 쪽은 저장소에 받아 둔 평가 목록을 조회하고, EPA 쪽은
    식별자만 받아 **정확한 링크**를 건다. 화면이 「무엇을 받아 왔고 무엇은
    직접 봐야 하는가」를 구분해 적을 수 있도록 기관별로 나눠 돌려준다.
    """
    cas = (getattr(identity, "cas", None) or "").strip()
    smiles = getattr(identity, "smiles", None) or ""
    epa = _epa_match(identity)
    # 받아 둔 자료에 DTXSID 가 있으면 그것을 쓰고, 없을 때만 밖에 묻는다.
    dtxsid = (epa or {}).get("dtxsid") or _dtxsid(cas)
    return {
        "echa": _regulatory_match(identity),
        "echaSearchUrl": (
            "https://echa.europa.eu/search-for-chemicals?q="
            + urllib.parse.quote(cas) if cas else
            "https://echa.europa.eu/search-for-chemicals"),
        "epa": epa,
        "epaDtxsid": dtxsid,
        "epaUrl": (
            f"https://comptox.epa.gov/dashboard/chemical/details/{dtxsid}"
            if dtxsid else
            "https://comptox.epa.gov/dashboard/chemical-search?search="
            + urllib.parse.quote(cas or smiles)),
        "pubchemUrl": (
            "https://pubchem.ncbi.nlm.nih.gov/#query=" + urllib.parse.quote(smiles)),
    }


@functools.lru_cache(maxsize=1)
def _regulatory() -> dict:
    """우리 모델과 ECHA 규제 판정을 맞대어 본다.

    왜 분석가 화면인가
      모델 개선이 역할인 사람에게 가장 필요한 것은 **틀린 건의 목록**이다.
      Test 성능 숫자는 「얼마나」를 말하지만 「무엇을」은 말하지 않는다.
      규제기관이 이미 결론을 낸 물질에서 우리 모델이 반대로 답했다면,
      그 물질이 곧 다음에 볼 자리다.

    왜 ECHA 인가
      학습 라벨(Tox21)은 in vitro 시험 결과다. ECHA 판정은 **규제기관이
      자료 전체를 보고 내린 결론**이라 축이 다르다. 같은 축으로 재면
      학습 데이터를 다시 재는 것이 되어 아무것도 알 수 없다.

    한 번만 계산한다 — 모델도 자료도 고정이라 매번 돌릴 이유가 없다.
    """
    import csv

    if not _ECHA_PATH.exists():
        return {"ready": False, "reason": f"{_ECHA_PATH.name} 이 없습니다."}
    if not predict.available():
        return {"ready": False, "reason": "모델이 연결되지 않았습니다."}

    rows, skipped = [], 0
    with _ECHA_PATH.open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            smi = (r.get("smiles") or "").strip()
            mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is None:
                skipped += 1
                continue
            sc = predict.screen(mol)
            echa = _ECHA_VERDICT.get((r.get("HH_label") or "").strip())
            model = "양성" if sc.positive else "음성"
            rows.append({
                "substance": r.get("substance"),
                "cas": r.get("cas"),
                "echaLabel": r.get("HH_label"),
                "echa": echa,                       # 결론 전이면 None
                "model": model,
                "probability": round(sc.probability, 4),
                "grade": sc.grade,
                "smiles": smi,
                # 대조는 **ECHA 가 결론을 낸 건에서만** 가능하다.
                "agree": None if echa is None else (echa == model),
            })

    judged = [r for r in rows if r["agree"] is not None]
    miss = [r for r in judged if not r["agree"] and r["echa"] == "양성"]
    over = [r for r in judged if not r["agree"] and r["echa"] == "음성"]
    return {
        "ready": True,
        "source": "ECHA Endocrine disruptor assessment · 2026-09-30",
        # **실제 쓰는 상수**에서 읽는다. 사양 파일의 값은 한때 뒤처져
        # 있었다 — 판정은 0.4363 으로 하면서 화면에는 0.3821 이 떴다.
        "threshold": predict.THRESHOLD,
        "total": len(rows),
        "judged": len(judged),
        "agree": sum(1 for r in judged if r["agree"]),
        "missed": len(miss),        # ECHA 양성 · 모델 음성 — 놓친 것
        "over": len(over),          # ECHA 음성 · 모델 양성 — 과잉
        "pending": len(rows) - len(judged),
        "skipped": skipped,
        "items": rows,
    }


@app.get("/regulatory")
def regulatory() -> dict:
    """규제 대조 · 분석가 화면이 쓴다."""
    return _regulatory()


# ---------------------------------------------------------------- 외부자료 연계
#: 등록·조회의 알맹이는 `external.py` 에 있다. 여기서는 그 함수들에
#: 경로를 달고, 자료가 바뀌었을 때 캐시를 비우는 일만 한다.


class CtxKeyReq(BaseModel):
    key: str = Field(..., min_length=8, max_length=200)


class EchaUploadReq(BaseModel):
    filename: str = Field(..., min_length=1, max_length=260)
    dataBase64: str = Field(..., min_length=1)


class EchaRestoreReq(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)


def _echa_cache_clear() -> None:
    """ECHA 표를 읽어 둔 자리를 모두 비운다.

    둘 다 `lru_cache` 라 한 번 읽으면 프로세스가 사는 동안 그대로다.
    비우지 않으면 자료를 새로 올려도 판정 결과의 「규제기관 평가」와
    모델 진단의 ECHA 대조가 **예전 표를 계속 보여 준다.**
    """
    _echa_index.cache_clear()
    _regulatory.cache_clear()


@app.get("/external/status")
def external_status() -> dict:
    """연계 상태 · 키 등록 여부 · ECHA 표 요약 · 백업 목록."""
    return ext.status()


@app.post("/external/ctx-key")
def external_ctx_key(req: CtxKeyReq) -> dict:
    """CTX API 키를 바꾼다. 저장한 뒤 **실제로 한 번 조회해** 확인한다.

    키 원문은 돌려주지 않는다 — 가린 모양만 `status` 에 실린다.
    """
    try:
        ext.write_key(req.key)
    except OSError as e:
        raise HTTPException(status_code=503,
                            detail=f"키를 저장할 수 없습니다 · {e}") from e
    return {"check": ext.check_key(), "status": ext.status()}


@app.post("/external/ctx-test")
def external_ctx_test() -> dict:
    """등록된 키가 살아 있는지 점검한다."""
    return ext.check_key()


@app.get("/external/echa-template")
def external_echa_template() -> Response:
    """작성 양식 엑셀.

    파일 이름은 `/pdf` 와 같이 `X-Filename` 으로 알려 준다. 다만 이름이
    한글이라 **백분율 인코딩해서** 싣는다 — HTTP 헤더 값은 latin-1 로만
    적을 수 있어, 한글을 그대로 넣으면 응답을 만드는 자리에서 터진다.
    받는 쪽에서 `decodeURIComponent` 로 되돌린다.
    """
    try:
        data = ext.template_xlsx()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=503,
                            detail=f"양식을 만들 수 없습니다 · {e}") from e
    name = urllib.parse.quote("ECHA_등록양식.xlsx")
    return Response(
        content=data,
        media_type=("application/vnd.openxmlformats-officedocument"
                    ".spreadsheetml.sheet"),
        headers={"X-Filename": name})


@app.post("/external/echa")
def external_echa(req: EchaUploadReq) -> dict:
    """올린 엑셀·CSV 로 ECHA 참조표를 다시 만든다.

    바꾸기 전에 `ingest` 가 백업을 남긴다. 다 만든 뒤 캐시를 비워야
    화면이 새 자료를 본다.
    """
    import base64  # noqa: PLC0415

    try:
        data = base64.b64decode(req.dataBase64, validate=True)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=422,
                            detail="올린 파일을 읽을 수 없습니다.") from e
    if not data:
        raise HTTPException(status_code=422, detail="올린 파일이 비어 있습니다.")
    try:
        report = ext.ingest(data, req.filename)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=503,
                            detail=f"등록에 실패했습니다 · {e}") from e
    _echa_cache_clear()
    return {"report": report, "status": ext.status()}


@app.post("/external/echa-restore")
def external_echa_restore(req: EchaRestoreReq) -> dict:
    """백업 하나를 되돌린다. 자료가 바뀌므로 캐시도 같이 비운다."""
    try:
        out = ext.restore(req.name)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=503,
                            detail=f"되돌릴 수 없습니다 · {e}") from e
    _echa_cache_clear()
    return {"restored": out, "status": ext.status()}
