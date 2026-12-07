# -*- coding: utf-8 -*-
"""엔드포인트 7종 추론 — `dummy.endpoint_predictions` 를 대체한다.

무엇이 바뀌나
    지금까지 화면의 7칸은 SMILES 해시로 만든 자리표시였다. 이 모듈은
    엔드포인트마다 **따로 학습한 모델**을 불러 실제 확률을 낸다.

      NR-ER          RF  EP085 CFG010  2,073열   D_CT + F + Mor_A
      NR-AR          RF  EP061 CFG004  2,240열   D_B + F + Mor_A
      NR-ER-LBD      RF  EP083 CFG009  1,209열   D_CT + M_CT + Mor_B
      NR-AR-LBD      RF  EP032 CFG012  1,192열   D_A + M_B + Mor_B
      NR-Aromatase   RF  EP091 CFG000  2,229열   D_CT + F + M_B + Mor_A
      NR-AhR         RF  EP073 CFG000  2,066열   D_CT + Mor_A
      NR-PPAR-gamma  RF  EP041 CFG000  1,193열   D_A + F + M_A + Mor_B

    선정은 내 후보·팀원 대표·켐토피아 192열 세 벌을 같은 Frozen 5-fold 에서
    짝지어 비교한 뒤, 신뢰구간이 0 을 포함하면 팀원 평가 원칙을 순서대로
    적용해 정했다 (`모델링/엔드포인트_7종/outputs/3자비교/3자비교_최종선정.csv`).
    7종 중 4종이 팀원 대표, 3종이 내 확정이다. 운영에 올리는 모델은 Train
    전체로 다시 학습한 것이다 — Overall 모델과 같은 방식이다.

엔드포인트마다 입력이 다르다
    일곱 모델이 **서로 다른 Feature 조합**을 쓴다. 그래서 공통 입력 한 벌을
    만들어 돌려 쓸 수 없고, 모델마다 사양 json 의 `블록` 순서대로 입력을
    새로 조립한다 (`endpoint_features.build_row`).

임계값 — 고정 점수다 (오버럴과 같다)
    운영 규칙은 사양 json 의 `임계값.threshold` 다. 폴드 OOF 점수를 내림차순으로
    세워 학습 양성 비율만큼 내려간 자리의 점수를 박아 둔 값이고, 단건이든
    묶음이든 같은 점수로 자른다. `임계값.상위비율` 은 그 점수가 어느 자리에서
    나왔는지 적어 둔 설명값이다 (2.94% PPAR ~ 12.86% ER).

    알아 둘 것 · 독립 Test 에서는 점수 분포가 학습 때보다 내려앉아, 같은
    점수로 자르면 예측 양성이 줄어든다. PPAR 은 1,233건 중 6건만 양성이라
    부르고 재현율이 0.125 다. 묶음마다 비율로 다시 자르면 0.344 가 되지만,
    오버럴과 기준을 맞추기 위해 고정 점수를 쓴다.

주의 · `EndpointPrediction.potency` 는 0.25/0.5/0.75 로 끊는 별도 등급이다.
    이 임계값들보다 높은 자리에서 끊으므로 임계값을 넘겨 Active 로 판정된
    건이 potency 는 낮게 표시될 수 있다. 두 값은 다른 질문에 답하므로
    화면에서 함께 읽을 때 기준을 밝혀야 한다.
"""
from __future__ import annotations

import functools
import json
import pathlib
from typing import Any

from rdkit import Chem

from . import endpoint_features as EF
from .schema import LBD_ENDPOINTS, NR_ENDPOINTS, EndpointPrediction

MODEL_DIR = pathlib.Path(__file__).resolve().parents[1] / "models_endpoints"

#: 화면 순서 — NR 5종 다음 LBD 2종. `dummy.endpoint_predictions` 와 같다.
ORDER = tuple(NR_ENDPOINTS) + tuple(LBD_ENDPOINTS)


class EndpointModelsUnavailable(RuntimeError):
    """모델 파일이 없거나 열 수 없다. 호출부가 더미로 물러설 수 있게 한다."""


@functools.lru_cache(maxsize=1)
def specs() -> dict[str, dict[str, Any]]:
    """엔드포인트별 사양 json. 열 이름·어휘·임계값이 들어 있다."""
    out: dict[str, dict[str, Any]] = {}
    for ep in ORDER:
        p = MODEL_DIR / f"{ep}.json"
        if not p.exists():
            raise EndpointModelsUnavailable(f"모델 사양이 없습니다 · {p}")
        out[ep] = json.loads(p.read_text(encoding="utf-8"))
    return out


@functools.lru_cache(maxsize=16)
def model(endpoint: str) -> Any:
    """학습된 Pipeline. 전처리(중앙값 대치·분산 0 제거)가 안에 들어 있다."""
    p = MODEL_DIR / f"{endpoint}.joblib"
    if not p.exists():
        raise EndpointModelsUnavailable(f"모델 파일이 없습니다 · {p}")
    import joblib

    try:
        return joblib.load(p)
    except Exception as e:  # noqa: BLE001
        raise EndpointModelsUnavailable(
            f"모델을 열 수 없습니다 · {type(e).__name__}: {e}") from e



#: 블록 이름 → 화면에 쓰는 말과 열 수. 열 수가 곧 변종을 가리킨다
#: (Descriptor 12=A · 185=B · 18=켐토피아, MACCS 150=A · 156=B · 167=켐토피아,
#: Morgan 2,048=A · 1,024=B) 이므로 이름에 변종을 따로 적지 않는다.
_BLOCK_KO = {
    "D_A": ("Descriptor", 12), "D_B": ("Descriptor", 185), "D_CT": ("Descriptor", 18),
    "F": ("Flag", 7),
    "M_A": ("MACCS", 150), "M_B": ("MACCS", 156), "M_CT": ("MACCS", 167),
    "MOR_A": ("Morgan", 2048), "MOR_B": ("Morgan", 1024),
}


def blocks_ko(endpoint: str) -> str:
    """`D_CT + F + Mor_A` 대신 `Descriptor 18 · Flag 7 · Morgan 2,048`."""
    out = []
    for b in specs()[endpoint]["블록"]:
        name, n = _BLOCK_KO.get(b, (b, 0))
        out.append(f"{name} {n:,}" if n else name)
    return " · ".join(out)


def available() -> bool:
    """7종 모두 쓸 수 있는가. 하나라도 없으면 더미로 물러선다 —
    일부만 실제 값이면 화면이 어느 칸이 진짜인지 말할 수 없다."""
    try:
        s = specs()
        for ep in ORDER:
            if not (MODEL_DIR / f"{ep}.joblib").exists():
                return False
            assert s[ep]["endpoint"] == ep
        return True
    except (EndpointModelsUnavailable, AssertionError, KeyError):
        return False


def score(endpoint: str, mol: Chem.Mol) -> dict[str, Any]:
    """엔드포인트 하나의 확률과 판정 — 단건용 고정 점수로 자른다."""
    sp = specs()[endpoint]
    x = EF.build_row(mol, sp)
    p = float(model(endpoint).predict_proba(x)[:, 1][0])
    t = float(sp["임계값"]["threshold"])
    return {"probability": p, "threshold": t, "label":
            "Active" if p >= t else "Inactive",
            "topRatio": float(sp["임계값"]["상위비율"])}


def score_batch(endpoint: str, mols: list[Chem.Mol]) -> list[dict[str, Any]]:
    """묶음 판정 — 단건과 **같은 고정 점수**로 자른다.

    여러 건을 한 번에 넣을 때 입력 조립과 추론을 한 번에 돌리는 것뿐이고,
    판정 기준은 `score` 와 같다. 묶음 안에서 상위 비율로 다시 자르려면
    `top_ratio` 를 받아 호출한 쪽에서 자르면 된다 — 그렇게 자르면 오버럴
    모델과 기준이 달라지므로 기본 동작으로 두지 않는다.
    """
    import numpy as np

    sp = specs()[endpoint]
    X = np.vstack([EF.build_row(m, sp) for m in mols])
    p = model(endpoint).predict_proba(X)[:, 1].astype(float)
    t = float(sp["임계값"]["threshold"])
    ratio = float(sp["임계값"]["상위비율"])
    return [{"probability": float(v), "threshold": t, "topRatio": ratio,
             "label": "Active" if v >= t else "Inactive"} for v in p]


def model_label(endpoint: str) -> str:
    sp = specs()[endpoint]
    return (f"EDC-Screen {endpoint} · {sp['모델']} · "
            f"{sp['조합']} {sp['설정']} · {sp['열수']}열")


def predictions(mol: Chem.Mol) -> list[EndpointPrediction]:
    """7종 예측. 순서는 화면 순서(`ORDER`)를 따른다."""
    out: list[EndpointPrediction] = []
    for ep in ORDER:
        lbd = ep in LBD_ENDPOINTS
        short, full = (LBD_ENDPOINTS if lbd else NR_ENDPOINTS)[ep]
        r = score(ep, mol)
        out.append(EndpointPrediction(
            endpoint=ep, shorthand=short, target_full=full,
            label=r["label"], probability=round(r["probability"], 4),
            model_name=model_label(ep), is_lbd=lbd,
        ))
    return out


def status() -> dict[str, Any]:
    """모델 정보 화면이 읽는 요약."""
    if not available():
        return {"ready": False,
                "reason": f"{MODEL_DIR.name} 에 엔드포인트 모델 7종이 없습니다."}
    s = specs()
    return {
        "ready": True,
        "builtAt": s[ORDER[0]]["만든_시각"],
        "bundle": s[ORDER[0]]["번들_signature"][:16],
        "thresholdBasis": "실제 양성 비율",
        "preprocessing": s[ORDER[0]]["전처리"],
        "endpoints": [{
            "endpoint": ep,
            "model": s[ep]["모델"],
            "combo": s[ep]["조합"],
            "config": s[ep]["설정"],
            "blocks": blocks_ko(ep),
            "blocksRaw": s[ep]["블록_구성"],
            "dim": s[ep]["열수"],
            "dimAfterVariance": s[ep]["분산0_제거후"],
            "threshold": s[ep]["임계값"]["threshold"],
            "trainedOn": s[ep]["학습"]["n"],
            "positives": s[ep]["학습"]["양성"],
            "positiveRate": s[ep]["학습"]["양성비"],
            "oofAuprc": s[ep]["폴드OOF"]["auprc"],
            "oofAuroc": s[ep]["폴드OOF"]["auroc"],
            "thresholdRecall": s[ep]["임계값"]["recall"],
            "topRatio": s[ep]["임계값"]["상위비율"],
            "test": _test().get(ep),
        } for ep in ORDER],
    }


@functools.lru_cache(maxsize=1)
def _test() -> dict[str, Any]:
    """독립 Test 성능 — 없으면 빈 칸으로 둔다 (모델 파일만으로도 동작한다)."""
    p = MODEL_DIR / "Test성능.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8")).get("endpoints", {})
