# -*- coding: utf-8 -*-
"""적용범위(Applicability Domain) 판정 — QPRF 3.3.가

켐토피아 양식의 4개 영역 구조를 채운다.
  i   분자기술자 영역   Descriptor가 학습셋 Min~Max 범위 내인가
  ii  구조 단편 영역     학습셋에 없던 MACCS 비트가 있는가
  iii 메카니즘 영역     No Information (켐토피아 실물도 비움)
  iv  물질대사 영역     No Information (in vitro 기반이라는 한계와 일치)

판정 방법은 5개를 모두 계산하고 적용 조합은 설정으로 고른다
(기획서 09-1 결정 3). 기본 조합은 ①②③+④이며 ⑤ Euclidean은 계산만 한다.
하나라도 벗어나면 적용범위 외로 본다 — ProtoPRED 방식.

핵심 설계
---------
AD 판정은 "예측이 얼마나 정확한가"가 아니라 "이 모델이 이 물질을 판단할
자격이 있는가"를 묻는다. 자격이 없으면 확률값은 근거 없는 숫자이므로
등급을 부여하지 않고 판정보류로 보낸다 (기획서 05-3).
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterable, Optional

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys

from . import featurize as F
from .schema import ADResult

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_MODELS = _ROOT / "models"

ALL_METHODS = ("descriptor_range", "fragments", "similarity", "leverage",
               "euclidean", "rare_element")
DEFAULT_METHODS = ("descriptor_range", "fragments", "similarity", "leverage")


# ---------------------------------------------------------------- 참조 자료
@dataclass
class ADReference:
    """학습셋에서 산출한 판정 기준값 묶음.

    생성 · scripts/build_reference.py · build_ad_reference.py ·
           build_descriptor_matrix.py
    """

    columns: list[str]
    desc_min: np.ndarray
    desc_max: np.ndarray
    desc_median: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    maccs_used: set[int]
    maccs_matrix: np.ndarray            # (n, 167) uint8
    train_smiles: list[str]
    train_ids: list[str]

    ztz_inv: np.ndarray                 # (p, p)
    leverage_threshold: float
    similarity_threshold: float
    euclidean_train_max: float
    euclidean_train_mean: float
    element_counts: dict[str, int] = field(default_factory=dict)
    rare_element_min_count: int = 5
    train_Z: Optional[np.ndarray] = None  # (n, p) 표준화 · Euclidean용

    n_train: int = 0
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------ 변환
    def standardize(self, values: dict[str, float]) -> tuple[np.ndarray, list[str]]:
        """Descriptor dict → 표준화 벡터. 결측은 학습셋 중앙값으로 대치한다."""
        raw = np.array([values.get(c, np.nan) for c in self.columns], dtype=float)
        imputed = [self.columns[i] for i in np.flatnonzero(~np.isfinite(raw))]
        filled = np.where(np.isfinite(raw), raw, self.desc_median)
        return (filled - self.mean) / np.where(self.std == 0, 1.0, self.std), imputed

    # ------------------------------------------------------------ 유사도
    def similarities(self, mol: Chem.Mol) -> np.ndarray:
        """입력 물질과 학습셋 전체의 MACCS Tanimoto 유사도."""
        fq = MACCSkeys.GenMACCSKeys(mol)
        fps = _train_fps(id(self))
        return np.array(DataStructs.BulkTanimotoSimilarity(fq, fps))

    def top_similar(self, mol: Chem.Mol, n: int = 5) -> list[tuple[int, float]]:
        """유사도 상위 N. similarity.py가 메타데이터를 붙여 쓴다."""
        sims = self.similarities(mol)
        idx = np.argsort(-sims)[:n]
        return [(int(i), float(sims[i])) for i in idx]


@lru_cache(maxsize=2)
def _train_fps(_key: int) -> list:
    """학습셋 MACCS를 RDKit ExplicitBitVect 리스트로 캐싱한다.

    BulkTanimotoSimilarity가 비트벡터를 요구하므로 numpy 행렬에서 한 번만
    변환해 재사용한다. 7,039건이면 수십 MB 수준.
    """
    ref = _LOADED.get(_key)
    if ref is None:
        raise RuntimeError("ADReference가 로드되지 않았습니다")
    fps = []
    for row in ref.maccs_matrix:
        bv = DataStructs.ExplicitBitVect(F.MACCS_NBITS)
        for b in np.flatnonzero(row):
            bv.SetBit(int(b))
        fps.append(bv)
    return fps


_LOADED: dict[int, ADReference] = {}


@lru_cache(maxsize=1)
def load_reference(models_dir: Optional[str] = None) -> ADReference:
    """models/ 의 산출물을 읽어 ADReference를 만든다."""
    d = pathlib.Path(models_dir) if models_dir else _MODELS

    stats = json.loads((d / "descriptor_stats.json").read_text(encoding="utf-8"))
    scaler = json.loads((d / "scaler.json").read_text(encoding="utf-8"))
    adref = json.loads((d / "ad_reference.json").read_text(encoding="utf-8"))
    bits = json.loads((d / "fingerprint_used_bits.json").read_text(encoding="utf-8"))
    epath = d / "element_inventory.json"
    elements = (json.loads(epath.read_text(encoding="utf-8"))["counts"]
                if epath.exists() else {})

    cols = scaler["columns"]
    s = stats["stats"]
    mac = np.load(d / "maccs_matrix.npz", allow_pickle=True)
    maccs = np.unpackbits(mac["maccs"], axis=1)[:, : F.MACCS_NBITS].astype(np.uint8)

    train_Z = None
    mpath = d / "descriptor_matrix.npz"
    if mpath.exists():
        dm = np.load(mpath, allow_pickle=True)
        X = dm["X"].astype(float)
        med = np.array(scaler["impute_median"], dtype=float)
        X = np.where(np.isfinite(X), X, med)
        mean = np.array(scaler["mean"], dtype=float)
        std = np.array(scaler["std"], dtype=float)
        train_Z = (X - mean) / np.where(std == 0, 1.0, std)

    ref = ADReference(
        columns=cols,
        desc_min=np.array([s[c]["min"] for c in cols], dtype=float),
        desc_max=np.array([s[c]["max"] for c in cols], dtype=float),
        desc_median=np.array(scaler["impute_median"], dtype=float),
        mean=np.array(scaler["mean"], dtype=float),
        std=np.array(scaler["std"], dtype=float),
        maccs_used=set(bits["maccs_used"]),
        maccs_matrix=maccs,
        train_smiles=[str(x) for x in mac["smiles"]],
        train_ids=[str(x) for x in mac["mol_id"]],
        ztz_inv=np.array(adref["leverage"]["ZtZ_inv"], dtype=float),
        leverage_threshold=float(adref["leverage"]["threshold"]),
        similarity_threshold=float(adref["similarity"]["threshold"]),
        euclidean_train_max=float(adref["euclidean"]["train_max_pairwise"]),
        euclidean_train_mean=float(adref["euclidean"]["train_mean_pairwise"]),
        element_counts=elements,
        train_Z=train_Z,
        n_train=int(adref["n_molecules"]),
        meta={"descriptor_stats": stats.get("generated_at"),
              "ad_reference": adref.get("generated_at"),
              "similarity_basis": adref["similarity"].get("basis"),
              "status": adref.get("status")},
    )
    _LOADED[id(ref)] = ref
    return ref


# ---------------------------------------------------------------- 판정
def leverage(z: np.ndarray, ref: ADReference) -> float:
    """h = z' (Z'Z)^-1 z · 표준화 공간.

    Descriptor 18개 공간에서만 계산해야 의미가 있다. 임계값 3p/n이
    feature 수에 비례하므로 전체 feature(2,240개)로 계산하면 0.954가 되어
    아무것도 걸러내지 못한다 (18개면 0.0077).
    """
    return float(z @ ref.ztz_inv @ z)


def max_euclidean(z: np.ndarray, ref: ADReference) -> Optional[float]:
    """학습셋 물질 중 가장 먼 것과의 거리.

    ProtoPRED 기준 · 이 값이 학습셋 내 최대 쌍거리보다 작으면 적용범위 내.
    기준이 느슨해서 극단값만 걸러낸다.
    """
    if ref.train_Z is None:
        return None
    return float(np.sqrt(((ref.train_Z - z) ** 2).sum(axis=1)).max())


def judge(
    mol: Chem.Mol,
    features: Optional[F.Features] = None,
    ref: Optional[ADReference] = None,
    methods: Iterable[str] = DEFAULT_METHODS,
) -> ADResult:
    """적용범위 판정. schema.ADResult를 돌려주므로 보고서에 바로 들어간다.

    Parameters
    ----------
    methods : 적용할 판정 방법. 5개를 모두 계산하되 이 목록에 있는 것만
              종합 판정에 반영한다. QMRF 5.2에 기재한 조합과 일치시켜야 한다.
    """
    ref = ref or load_reference()
    feats = features or F.featurize(mol)

    z, imputed = ref.standardize(feats.descriptors)

    # i. 분자기술자 영역 — 원값 범위 비교. 표준화는 단조변환이므로 결과가 같다.
    #    대치된 컬럼은 중앙값이라 항상 범위 내이므로 판정에서 제외하고
    #    imputed_descriptors로 따로 알린다 (ProtoPRED이 대치값을 표시하는 방식).
    oor = F.out_of_range_descriptors(
        feats.descriptors,
        {c: {"min": lo, "max": hi}
         for c, lo, hi in zip(ref.columns, ref.desc_min, ref.desc_max)},
        exclude=imputed,
    )

    # ii. 구조 단편 영역 — MACCS 기준
    novel = F.novel_fragments(feats.maccs, ref.maccs_used)

    # iii. 유사도
    sims = ref.similarities(mol)
    max_sim = float(sims.max()) if sims.size else 0.0

    # iv. Leverage · v. Euclidean
    h = leverage(z, ref)
    euc = max_euclidean(z, ref)

    # vi. 희소 원소 — 구조 단편 영역 보강 후보
    #     MACCS 미출현 비트 판정은 학습셋이 162/167을 덮어 사실상 작동하지
    #     않는다. 원소 출현 빈도가 더 실효가 있다. 기본 적용은 하지 않고
    #     수치를 본 뒤 결정한다 (기획서 09-1 결정 3).
    rare = []
    if ref.element_counts:
        els = {a.GetSymbol() for a in mol.GetAtoms()}
        rare = sorted(
            e for e in els
            if ref.element_counts.get(e, 0) < ref.rare_element_min_count
        )

    res = ADResult(
        descriptor_range_ok=not oor,
        out_of_range=oor,
        fragments_covered=not novel,
        novel_bits=novel,
        n_fragments=int(np.count_nonzero(feats.maccs)),
        max_similarity=round(max_sim, 4),
        similarity_threshold=ref.similarity_threshold,
        leverage=round(h, 6),
        leverage_threshold=ref.leverage_threshold,
        euclidean_max=round(euc, 4) if euc is not None else None,
        euclidean_train_max=ref.euclidean_train_max,
        rare_elements=rare,
        rare_element_min_count=ref.rare_element_min_count if ref.element_counts else None,
        imputed_descriptors=imputed,
        methods_applied=[m for m in methods if m in ALL_METHODS],
    )
    return res


def judge_smiles(smiles: str, **kw) -> Optional[ADResult]:
    """SMILES → 판정. 파싱 실패 시 None."""
    mol = Chem.MolFromSmiles(smiles)
    return judge(mol, **kw) if mol is not None else None


# ---------------------------------------------------------------- 진단
def method_breakdown(res: ADResult) -> list[dict]:
    """방법별 판정 내역. 화면과 QPRF 3.3의 '판정 근거 수치' 표에 쓴다."""
    return [
        {"method": "descriptor_range", "label": "분자기술자 영역",
         "applied": "descriptor_range" in res.methods_applied,
         "passed": res.descriptor_range_ok,
         "detail": (", ".join(res.out_of_range) if res.out_of_range else "전 항목 범위 내")},
        {"method": "fragments", "label": "구조 단편 영역",
         "applied": "fragments" in res.methods_applied,
         "passed": res.fragments_covered,
         "detail": (f"학습셋 미출현 MACCS 비트 {len(res.novel_bits)}개 "
                    f"{res.novel_bits[:8]}" if res.novel_bits else "전부 학습셋에 존재")},
        {"method": "similarity", "label": "Tanimoto 유사도",
         "applied": "similarity" in res.methods_applied,
         "passed": res.similarity_ok,
         "detail": f"{res.max_similarity:.3f} / 기준 {res.similarity_threshold:.3f}"},
        {"method": "leverage", "label": "Leverage",
         "applied": "leverage" in res.methods_applied,
         "passed": res.leverage_ok,
         "detail": (f"{res.leverage:.5f} / 기준 {res.leverage_threshold:.5f}"
                    if res.leverage is not None else "계산 불가")},
        {"method": "euclidean", "label": "Euclidean 거리",
         "applied": "euclidean" in res.methods_applied,
         "passed": res.euclidean_ok,
         "detail": (f"{res.euclidean_max:.2f} / 학습셋 최대 쌍거리 "
                    f"{res.euclidean_train_max:.2f}"
                    if res.euclidean_max is not None else "행렬 없음")},
        {"method": "rare_element", "label": "희소 원소",
         "applied": "rare_element" in res.methods_applied,
         "passed": res.rare_element_ok,
         "detail": (f"학습셋 {res.rare_element_min_count}건 미만 원소 "
                    f"{', '.join(res.rare_elements)}"
                    if res.rare_elements else "해당 없음")},
    ]
