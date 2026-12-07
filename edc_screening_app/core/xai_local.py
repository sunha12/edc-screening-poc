# -*- coding: utf-8 -*-
"""이 분자 하나에 대한 기여도 · 국소 TreeSHAP.

전역 XAI(`models/global_xai.json`)는 **학습셋 5,631건의 평균**이다. 그것으로
「모델이 무엇을 배웠나」에는 답할 수 있지만 「이 물질이 왜 이렇게 판정됐나」
에는 답할 수 없다. 화면의 「구조 신호」가 전역 수치를 쓰면서 그 한계를
문장으로 적어 두어야 했던 이유다.

여기서는 같은 방법(TreeSHAP)을 **이 분자 한 줄**에 돌린다. 전처리를 통과한
1,186칸 각각의 기여가 그대로 나오고, 가산성이 성립한다.

    기준값 + 기여합 = 예측 확률

기준값은 학습셋 평균 예측이다. 그래서 각 기여는 「평균적인 분자에 견주어
이 피처가 확률을 얼마나 밀어 올렸나/내렸나」로 읽는다.

비용 · 설명기 생성 0.1초, 분자 하나 0.3초. 판정 한 건에 묻힌다.
"""
from __future__ import annotations

import functools
from typing import Any, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from . import predict as P

#: 화면에 싣는 부분구조 개수 — **종류별로** 이만큼씩. 비트 하나를 단독
#: 근거로 쓰지 말라는 것이 전역 XAI 의 「읽는 순서」이므로 여러 개를 함께
#: 보인다.
#:
#: MACCS 와 Morgan 을 한 줄에 섞어 세우면 물질마다 구성이 3:5 에서 5:3 으로
#: 뒤집혀, 한쪽이 안 보이는 것이 기여가 없어서인지 밀려서인지 알 수 없다.
#: 읽는 방식도 다르다 — MACCS 는 이름이 붙은 구조 키이고 Morgan 은 학습셋
#: 에서 고른 조각이라 날 SMILES 로 나온다.
TOP_SUBSTRUCTURES = 8

_MORGAN_RADIUS = 2


class Unavailable(RuntimeError):
    """shap 이 없거나 모델을 열 수 없다. 판정 자체는 영향받지 않는다."""


# ---------------------------------------------------------------- 열 이름
@functools.lru_cache(maxsize=1)
def feature_names() -> tuple[str, ...]:
    """전처리를 **통과한 뒤**의 1,186칸 이름.

    학습 때 쓴 이름을 전처리 파일(`feature_names`)에서 그대로 읽는다.
    여기서 다시 만들지 않는 이유는 `VarianceThreshold` 가 떨어뜨린 열이
    있으면 순서가 어긋나기 때문이다 — 지금 모델은 162 + 1,024 가 모두
    남았지만, 그 사실에 기대어 목록을 짜 두면 다음 모델에서 조용히
    틀린다.

    팀원 쪽 이름은 Morgan 을 `MorganFreq_0..1023` 으로 적는데, 화면과
    비트 되짚기는 `Mor_0..1023` 을 쓴다. 여기서 한 번만 맞춰 둔다.
    """
    names = [str(n) for n in P.prep()["feature_names"]]
    return tuple(n.replace("MorganFreq_", "Mor_") for n in names)


@functools.lru_cache(maxsize=1)
def _explainer() -> Any:
    try:
        import shap
    except ImportError as e:  # noqa: BLE001
        raise Unavailable("shap 이 설치되어 있지 않습니다.") from e
    return shap.TreeExplainer(P.model())


@functools.lru_cache(maxsize=1)
def _desc_labels() -> dict[str, str]:
    """`desc_MW` → `분자량`. `featurize` 의 명세를 그대로 쓴다."""
    from . import featurize as F

    return {d.column: d.name_ko for d in F.DESCRIPTORS}


# ---------------------------------------------------------------- 조각 되짚기
def _morgan_fragments(mol: Chem.Mol) -> dict[int, str]:
    """이 분자에서 켜진 Morgan 비트 → **이 분자 안의** 조각 SMILES.

    전역 XAI 의 「조각」은 학습셋에서 그 비트를 켠 분자들의 대표 조각이다.
    여기서는 이 분자에서 실제로 그 비트를 켠 환경을 꺼내므로, 화면에
    적힌 조각이 눈앞의 구조와 어긋나지 않는다.
    """
    folder = _folder()
    if not folder:
        return {}
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=_MORGAN_RADIUS)
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    gen.GetSparseCountFingerprint(mol, additionalOutput=ao)

    out: dict[int, str] = {}
    for h, envs in (ao.GetBitInfoMap() or {}).items():
        bit = folder.get(int(h))
        if bit is None:
            continue
        atom, rad = envs[0]
        out[int(bit)] = _fragment_smiles(mol, int(atom), int(rad))
    return out


def _fragment_smiles(mol: Chem.Mol, atom: int, radius: int) -> str:
    if radius == 0:
        return mol.GetAtomWithIdx(atom).GetSymbol()
    env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom)
    if not env:
        return mol.GetAtomWithIdx(atom).GetSymbol()
    amap: dict[int, int] = {}
    sub = Chem.PathToSubmol(mol, env, atomMap=amap)
    try:
        return Chem.MolToSmiles(sub, canonical=True)
    except Exception:  # noqa: BLE001
        return ""


@functools.lru_cache(maxsize=1)
def _folder() -> Any:
    """해시 → 비트 번호. 전처리 파일의 어휘 순서가 곧 비트 번호다."""
    return P._vocab()


# ---------------------------------------------------------------- 본체
def explain(mol: Chem.Mol) -> dict[str, Any]:
    """분자 하나의 기여도. 화면이 그대로 그릴 수 있는 모양으로 돌려준다."""
    clf = P.model()
    Z = P.transform(P.features(mol), mol)

    ex = _explainer()
    raw = ex.shap_values(Z)
    v = np.asarray(raw)
    # shap 은 판에 따라 (n, feat, class) 로도 [class](n, feat) 로도 준다.
    if v.ndim == 3:
        v = v[0, :, 1]
    elif isinstance(raw, list):
        v = np.asarray(raw[1])[0]
    else:
        v = v[0]
    base = ex.expected_value
    base = float(np.ravel(base)[1]) if np.ndim(base) else float(base)

    names = feature_names()
    z = np.asarray(Z)[0]
    prob = float(clf.predict_proba(Z)[0, 1])

    desc_ko = _desc_labels()
    maccs_ko = P._maccs_labels_ko()
    maccs_en = P._maccs_labels()
    frags = _morgan_fragments(mol)

    descriptors: list[dict[str, Any]] = []
    subs: list[dict[str, Any]] = []
    blocks = {"디스크립터": 0.0, "MACCS": 0.0, "Morgan": 0.0}

    for i, name in enumerate(names):
        c = float(v[i])
        if name.startswith("desc_"):
            blocks["디스크립터"] += c
            descriptors.append({
                "key": name,
                "label": desc_ko.get(name, name.replace("desc_", "")),
                "value": round(float(z[i]), 4),
                "contribution": round(c, 5),
            })
        elif name.startswith("MACCS_"):
            blocks["MACCS"] += c
            bit = int(name.split("_")[1])
            if z[i] > 0:                      # **켜진 비트만** 구조로 읽는다
                subs.append({
                    "kind": "MACCS",
                    "bit": bit,
                    "label": maccs_ko.get(str(bit)) or maccs_en.get(bit) or f"MACCS {bit}",
                    "fragment": "",
                    "contribution": round(c, 5),
                })
        else:
            blocks["Morgan"] += c
            bit = int(name.split("_")[1])
            if z[i] > 0:
                subs.append({
                    "kind": "Morgan",
                    "bit": bit,
                    "label": "",
                    "fragment": frags.get(bit, ""),
                    "contribution": round(c, 5),
                })

    descriptors.sort(key=lambda d: -abs(d["contribution"]))
    subs.sort(key=lambda d: -abs(d["contribution"]))
    # 종류별로 끊은 뒤 다시 기여 순으로 합친다. 화면은 탭으로 갈라 보고,
    # 설명 문장은 종류를 가리지 않고 가장 큰 것부터 부른다.
    kept = [x for k in ("MACCS", "Morgan")
            for x in [y for y in subs if y["kind"] == k][:TOP_SUBSTRUCTURES]]
    kept.sort(key=lambda d: -abs(d["contribution"]))

    return {
        # 화면의 「판정 근거」 옆에 그대로 붙는 한 줄이다. 「양성 클래스」는
        # SHAP 을 어느 쪽 확률에 대해 풀었는지를 말하는 기술 표현인데,
        # 발표에서는 **이 패널이 무엇을 보여주는지**로 읽히는 쪽이 낫다.
        # 방법 이름(TreeSHAP)은 근거의 출처라 남기고, 뒷말만 바꾼다.
        "method": "TreeSHAP · 주요 피처 리스트",
        "base": round(base, 5),
        "probability": round(prob, 5),
        "total": round(float(v.sum()), 5),
        "blocks": [{"block": k, "contribution": round(x, 5)} for k, x in blocks.items()],
        "descriptors": descriptors,
        "substructures": kept,
        "narrative": _narrative(prob, base, descriptors, kept),
    }


def _ga(word: str) -> str:
    """끝 글자 받침에 따라 「이」와 「가」를 고른다.

    영문·기호로 끝나는 조각 이름(`cccc(c)O`)은 받침을 알 수 없어 「가」로
    둔다 — 읽을 때 어색함이 덜하다.
    """
    if not word:
        return "가"
    ch = word[-1]
    if "가" <= ch <= "힣":
        return "이" if (ord(ch) - 0xAC00) % 28 else "가"
    return "가"


def _narrative(prob: float, base: float,
               descriptors: list[dict], subs: list[dict]) -> str:
    """판정 근거 한 문단.

    숫자를 다시 읽어 주는 글이 아니라, **무엇이 이 판정을 끌고 갔는지**를
    한 줄로 말한다. 기여가 큰 쪽 두세 개만 이름으로 부른다.
    """
    up = prob >= base
    pull = "끌어올렸습니다" if up else "끌어내렸습니다"

    pos_d = [d for d in descriptors if d["contribution"] > 0][:2]
    neg_d = [d for d in descriptors if d["contribution"] < 0][:2]
    lead_d = pos_d if up else neg_d

    lead_s = [s for s in subs if (s["contribution"] > 0) == up][:2]

    def say(s: dict) -> str:
        return s["label"] or s["fragment"] or f"{s['kind']} {s['bit']}"

    parts: list[str] = []
    if lead_d:
        names = " · ".join(d["label"] for d in lead_d)
        parts.append(f"분자기술자 쪽에서는 {names}{_ga(names)} 확률을 가장 크게 {pull}.")
    if lead_s:
        names = " · ".join(say(s) for s in lead_s)
        parts.append(f"부분구조 쪽에서는 {names}{_ga(names)} 같이 작용했습니다.")
    if not parts:
        return "두드러지게 작용한 피처가 없습니다."
    return " ".join(parts)
