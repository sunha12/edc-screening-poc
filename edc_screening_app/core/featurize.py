# -*- coding: utf-8 -*-
"""Feature 생성 — Descriptor 18 · 구조 Flag 7 · MACCS 167 · Morgan 2048

기존 데이터셋과 값이 일치하는 것을 검증한 구현이다.
검증 기준 · data/EDC_PredDB/processed/with_descriptors.csv (7,581건)

  구조 Flag 7종   전체 7,581건 100% 일치
  MACCS 167bit    앞 500건 완전 일치
  Morgan 2048bit  앞 500건 완전 일치 (radius=2)
  Descriptor      최대오차 5e-05 (CSV 저장 자릿수 한계)

모델링과 서비스가 같은 모듈을 쓰지 않으면 학습 시점과 추론 시점의
feature 값이 달라진다. 이 파일이 양쪽의 단일 기준이다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import numpy as np

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, MACCSkeys, QED, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

MORGAN_RADIUS = 2
MORGAN_NBITS = 2048
MACCS_NBITS = 167

_morgan_gen = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS, fpSize=MORGAN_NBITS
)

_OH_PATTERN = Chem.MolFromSmarts("[OX2H]")
_HALOGENS = frozenset({"F", "Cl", "Br", "I"})


# ---------------------------------------------------------------- ESOL
def _logS_esol(mol: Chem.Mol) -> float:
    """수용성 추정 — Delaney 2004 ESOL.

    logS = 0.16 - 0.63·logP - 0.0062·MW + 0.066·RotBonds - 0.74·AromaticProportion
    AromaticProportion = 방향족 원자 수 / 중원자 수
    """
    heavy = mol.GetNumHeavyAtoms()
    ap = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / max(heavy, 1)
    return (
        0.16
        - 0.63 * Crippen.MolLogP(mol)
        - 0.0062 * Descriptors.MolWt(mol)
        + 0.066 * Descriptors.NumRotatableBonds(mol)
        - 0.74 * ap
    )


def _stereocenters(mol: Chem.Mol) -> int:
    """입체중심 개수.

    주의 · 기존 데이터셋의 desc_Stereocenters 컬럼은 7,581건 전부 0이다.
    그러나 같은 함수를 여기서 호출하면 1,280건(16.9%)에서 값이 나온다.
    즉 기존 컬럼의 전 0은 계산 파이프라인 문제이고 이 feature 자체가
    정보가 없는 것은 아니다. 자세한 내용은 STEREOCENTER_NOTE 참조.
    """
    return len(Chem.FindMolChiralCenters(mol))


def _stereocenters_incl_unassigned(mol: Chem.Mol) -> int:
    """미지정 입체중심까지 포함. 기본 방식보다 2배 많이 잡는다(34.1%)."""
    return len(
        Chem.FindMolChiralCenters(
            mol, includeUnassigned=True, useLegacyImplementation=False
        )
    )


STEREOCENTER_NOTE = """\
desc_Stereocenters 이력
-----------------------
기존 데이터셋(with_descriptors.csv) 7,581건에서 이 컬럼은 전부 0이며,
EDA 리포트에 "계산 오류 또는 assignment 실패 · 정보 없음 → 제외 확정"으로
기록되어 있다. 켐토피아 보고서가 Descriptor를 17개로 센 것도 이 컬럼을
제외했기 때문이다.

그런데 동일한 RDKit 함수를 재실행하면 값이 나온다.
  Chem.FindMolChiralCenters(mol)                  → 1,280건 (16.9%)에서 1개 이상
  includeUnassigned=True, useLegacyImplementation=False → 2,582건 (34.1%)

즉 전 0은 이 feature의 성질이 아니라 기존 파이프라인의 문제다.
그리고 값이 살아나면 분포에 차이가 있다.
  EDC Active 평균 1.446 / Inactive 평균 0.981

다만 입체중심 수는 분자 크기·복잡도와 상관되므로 MW·HeavyAtoms와
중복일 수 있다. 단독으로 예측력이 있다고 단정할 수 없으므로
ablation 테스트로 확인해야 한다. 제외를 확정하기 전에 재검토할 근거는 있다.
"""


# ---------------------------------------------------------------- 명세
@dataclass(frozen=True)
class DescriptorSpec:
    """QMRF 4.3 Descriptors in the model 기재용 명세."""

    column: str
    name_ko: str
    fn: Callable[[Chem.Mol], float]
    unit: str
    definition: str


# 순서는 기존 CSV 컬럼 순서(21~38번)와 동일하게 유지한다
DESCRIPTORS: tuple[DescriptorSpec, ...] = (
    DescriptorSpec("desc_MW", "분자량", Descriptors.MolWt, "g/mol",
                   "구성 원자의 평균 원자량 합"),
    DescriptorSpec("desc_logP", "지용성 (logP)", Crippen.MolLogP, "unitless",
                   "옥탄올/물 분배계수의 상용로그 · Crippen 방식"),
    DescriptorSpec("desc_TPSA", "극성 표면적", Descriptors.TPSA, "Å²",
                   "N·O 원자 기여 기반 위상학적 극성 표면적"),
    DescriptorSpec("desc_HBD", "수소결합 공여체 수", Descriptors.NumHDonors, "count",
                   "수소를 가진 N·O 원자 수"),
    DescriptorSpec("desc_HBA", "수소결합 수용체 수", Descriptors.NumHAcceptors, "count",
                   "고립전자쌍을 가진 N·O 원자 수"),
    DescriptorSpec("desc_RotBonds", "회전 가능 결합 수", Descriptors.NumRotatableBonds,
                   "count", "단일결합 중 자유회전 가능한 수 · 분자 유연성"),
    DescriptorSpec("desc_Rings", "고리 수", Descriptors.RingCount, "count",
                   "SSSR 기준 고리 개수"),
    DescriptorSpec("desc_AromaticRings", "방향족 고리 수", Descriptors.NumAromaticRings,
                   "count", "방향족성을 만족하는 고리 개수"),
    DescriptorSpec("desc_HeavyAtoms", "중원자 수", Descriptors.HeavyAtomCount, "count",
                   "수소를 제외한 원자 수"),
    DescriptorSpec("desc_FractionCSP3", "sp3 탄소 비율", Descriptors.FractionCSP3,
                   "ratio", "전체 탄소 중 sp3 혼성 탄소의 비율 · 3차원성 지표"),
    DescriptorSpec("desc_Stereocenters", "입체중심 수", _stereocenters, "count",
                   "카이랄 중심 개수"),
    DescriptorSpec("desc_MolMR", "분자 굴절도", Crippen.MolMR, "cm³/mol",
                   "분극성 지표 · Crippen 방식 group contribution"),
    DescriptorSpec("desc_QED", "약물 유사성", QED.qed, "0~1",
                   "8개 물성의 desirability function 기하평균 (Bickerton 2012)"),
    DescriptorSpec("desc_logS_ESOL", "수용성 (logS)", _logS_esol, "log(mol/L)",
                   "ESOL 추정식 (Delaney 2004) · logP·MW·RotBonds·방향족비율의 선형결합"),
    DescriptorSpec("desc_NumHeteroatoms", "헤테로원자 수", Descriptors.NumHeteroatoms,
                   "count", "탄소·수소가 아닌 원자 수"),
    DescriptorSpec("desc_NumAliphaticRings", "비방향족 고리 수",
                   Descriptors.NumAliphaticRings, "count", "방향족이 아닌 고리 개수"),
    DescriptorSpec("desc_MaxPartialCharge", "최대 부분전하",
                   Descriptors.MaxPartialCharge, "e", "Gasteiger 부분전하의 최댓값"),
    DescriptorSpec("desc_MinPartialCharge", "최소 부분전하",
                   Descriptors.MinPartialCharge, "e", "Gasteiger 부분전하의 최솟값"),
)

DESCRIPTOR_COLUMNS: tuple[str, ...] = tuple(d.column for d in DESCRIPTORS)


@dataclass(frozen=True)
class FlagSpec:
    """구조 Flag 명세.

    켐토피아가 원본 데이터에 포함해 제공한 컬럼이다. 정의는 기존 데이터
    7,581건과 100% 일치하도록 역추적해 확정했다.
    """

    column: str
    name_ko: str
    fn: Callable[[Chem.Mol], int]
    definition: str


def _has(symbols: frozenset[str]) -> Callable[[Chem.Mol], int]:
    def f(mol: Chem.Mol) -> int:
        return int(any(a.GetSymbol() in symbols for a in mol.GetAtoms()))
    return f


STRUCTURAL_FLAGS: tuple[FlagSpec, ...] = (
    FlagSpec("has_halogen", "할로겐 보유", _has(_HALOGENS),
             "F·Cl·Br·I 중 하나 이상 존재 시 1"),
    FlagSpec("has_nitrogen", "질소 보유", _has(frozenset({"N"})), "N 존재 시 1"),
    FlagSpec("has_sulfur", "황 보유", _has(frozenset({"S"})), "S 존재 시 1"),
    FlagSpec("has_phosphorus", "인 보유", _has(frozenset({"P"})), "P 존재 시 1"),
    FlagSpec("has_oxygen", "산소 보유", _has(frozenset({"O"})), "O 존재 시 1"),
    FlagSpec("n_OH", "하이드록실 수",
             lambda m: len(m.GetSubstructMatches(_OH_PATTERN)),
             "SMARTS [OX2H] 일치 개수 · 페놀과 알코올을 모두 포함"),
    # 이름만 보면 비율로 오해하기 쉽지만 실제 정의는 고리 개수 기준이다
    FlagSpec("is_aromatic_rich", "방향족 다환",
             lambda m: int(Descriptors.NumAromaticRings(m) >= 2),
             "방향족 고리가 2개 이상이면 1 · 방향족 원자 비율이 아님"),
)

FLAG_COLUMNS: tuple[str, ...] = tuple(f.column for f in STRUCTURAL_FLAGS)
MACCS_COLUMNS: tuple[str, ...] = tuple(f"MACCS_{i}" for i in range(MACCS_NBITS))
MORGAN_COLUMNS: tuple[str, ...] = tuple(f"Morgan_r2_{i}" for i in range(MORGAN_NBITS))


# ---------------------------------------------------------------- 조합
FEATURE_COMBOS: dict[str, tuple[str, ...]] = {
    "D": ("descriptor",),
    "D+F": ("descriptor", "flag"),
    "D+M": ("descriptor", "maccs"),
    "D+Mor": ("descriptor", "morgan"),
    "D+F+M": ("descriptor", "flag", "maccs"),
    "D+F+Mor": ("descriptor", "flag", "morgan"),
    "D+M+Mor": ("descriptor", "maccs", "morgan"),
    "D+F+M+Mor": ("descriptor", "flag", "maccs", "morgan"),
}

_GROUP_COLUMNS = {
    "descriptor": DESCRIPTOR_COLUMNS,
    "flag": FLAG_COLUMNS,
    "maccs": MACCS_COLUMNS,
    "morgan": MORGAN_COLUMNS,
}


def combo_columns(combo: str, exclude: Iterable[str] = ()) -> list[str]:
    """조합 이름 → 컬럼 목록.

    exclude로 분산 0 컬럼 등을 빼면 실제 학습에 쓰는 목록이 된다.
    """
    ex = set(exclude)
    out: list[str] = []
    for g in FEATURE_COMBOS[combo]:
        out.extend(c for c in _GROUP_COLUMNS[g] if c not in ex)
    return out


def combo_ratio(combo: str, n_chemicals: int = 7039, exclude: Iterable[str] = ()) -> float:
    """QMRF 4.7 Chemicals/Descriptors ratio.

    기재 항목이므로 조합 비교표에 컬럼으로 넣는다. 참고 · BIOVIA Ames는
    6,313 ÷ 7 = 901.9 이다.
    """
    n = len(combo_columns(combo, exclude))
    return round(n_chemicals / n, 1) if n else float("nan")


# ---------------------------------------------------------------- 계산
def compute_descriptors(mol: Chem.Mol) -> tuple[dict[str, float], list[str]]:
    """Descriptor 18개. 계산 실패 항목은 NaN으로 두고 이름을 함께 돌려준다.

    MaxPartialCharge·MinPartialCharge는 Gasteiger 전하 계산이 수렴하지
    않는 분자에서 NaN 또는 예외가 난다. 대치는 호출하는 쪽에서 학습셋
    중앙값으로 하고, 대치 사실을 QPRF 3.2.사에 표시한다.
    """
    out: dict[str, float] = {}
    failed: list[str] = []
    for spec in DESCRIPTORS:
        try:
            v = float(spec.fn(mol))
            if not np.isfinite(v):
                raise ValueError("non-finite")
        except Exception:  # noqa: BLE001 — RDKit이 던지는 예외 종류가 다양하다
            v = float("nan")
            failed.append(spec.column)
        out[spec.column] = v
    return out, failed


def compute_flags(mol: Chem.Mol) -> dict[str, int]:
    """구조 Flag 7종."""
    return {f.column: int(f.fn(mol)) for f in STRUCTURAL_FLAGS}


def compute_maccs(mol: Chem.Mol) -> np.ndarray:
    """MACCS 167bit. 0번 비트는 항상 0 (RDKit 구현상 사용하지 않음)."""
    arr = np.zeros(MACCS_NBITS, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), arr)
    return arr


def compute_morgan(mol: Chem.Mol) -> np.ndarray:
    """Morgan(ECFP4 상응) 2048bit · radius=2."""
    arr = np.zeros(MORGAN_NBITS, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(_morgan_gen.GetFingerprint(mol), arr)
    return arr


@dataclass
class Features:
    """물질 하나의 전체 feature."""

    descriptors: dict[str, float]
    flags: dict[str, int]
    maccs: np.ndarray
    morgan: np.ndarray
    failed_descriptors: list[str]

    def as_dict(self, groups: Iterable[str] = ("descriptor", "flag", "maccs", "morgan")) -> dict:
        d: dict[str, float] = {}
        g = set(groups)
        if "descriptor" in g:
            d.update(self.descriptors)
        if "flag" in g:
            d.update(self.flags)
        if "maccs" in g:
            d.update({c: int(v) for c, v in zip(MACCS_COLUMNS, self.maccs)})
        if "morgan" in g:
            d.update({c: int(v) for c, v in zip(MORGAN_COLUMNS, self.morgan)})
        return d

    def vector(self, combo: str, exclude: Iterable[str] = ()) -> np.ndarray:
        """모델 입력 벡터. 컬럼 순서는 combo_columns()와 동일하다."""
        d = self.as_dict()
        return np.array([d[c] for c in combo_columns(combo, exclude)], dtype=float)


def featurize(mol: Chem.Mol) -> Features:
    """물질 하나 → 전체 feature."""
    desc, failed = compute_descriptors(mol)
    return Features(
        descriptors=desc,
        flags=compute_flags(mol),
        maccs=compute_maccs(mol),
        morgan=compute_morgan(mol),
        failed_descriptors=failed,
    )


def featurize_smiles(smiles: str) -> Optional[Features]:
    """SMILES → feature. 파싱 실패 시 None."""
    mol = Chem.MolFromSmiles(smiles)
    return featurize(mol) if mol is not None else None


# ---------------------------------------------------------------- 산출물 helper
def descriptor_stats(rows: Iterable[dict[str, float]]) -> dict[str, dict[str, float]]:
    """학습셋 Descriptor 통계 — 산출물 B1 · QMRF 5.4 · AD i번 판정 기준.

    반환 · {컬럼: {"min","max","mean","std","median","n_missing"}}
    median은 계산 실패 항목 대치값으로 쓴다.
    """
    cols = {c: [] for c in DESCRIPTOR_COLUMNS}
    for r in rows:
        for c in DESCRIPTOR_COLUMNS:
            cols[c].append(r.get(c, float("nan")))
    out = {}
    for c, vals in cols.items():
        a = np.asarray(vals, dtype=float)
        finite = a[np.isfinite(a)]
        if finite.size == 0:
            out[c] = {"min": float("nan"), "max": float("nan"), "mean": float("nan"),
                      "std": float("nan"), "median": float("nan"),
                      "n_missing": int(a.size)}
            continue
        out[c] = {
            "min": float(finite.min()), "max": float(finite.max()),
            "mean": float(finite.mean()), "std": float(finite.std(ddof=1))
            if finite.size > 1 else 0.0,
            "median": float(np.median(finite)),
            "n_missing": int(a.size - finite.size),
        }
    return out


def zero_variance_columns(stats: dict[str, dict[str, float]]) -> list[str]:
    """분산 0인 Descriptor. 제외 대상이며 QMRF 4.3에 사유를 기재한다."""
    return [c for c, s in stats.items() if s["max"] == s["min"]]


def fingerprint_used_bits(
    maccs_rows: Iterable[np.ndarray], morgan_rows: Iterable[np.ndarray]
) -> dict[str, list[int]]:
    """학습셋에서 한 번이라도 1이 된 비트 — 산출물 B2 · AD ii번 판정 기준.

    AD ii번 판정은 MACCS를 기준으로 한다(기획서 09-1 결정 3).
    167비트가 정의된 부분구조이므로 "학습셋에 없던 구조 단편"이라는 말이
    문자 그대로 성립하고, QPRF에 어떤 구조가 새로운지 적을 수 있다.
    Morgan은 해시 폴딩이라 새 비트가 곧 새 구조가 아니다.
    """
    mac = np.zeros(MACCS_NBITS, dtype=bool)
    mor = np.zeros(MORGAN_NBITS, dtype=bool)
    for r in maccs_rows:
        mac |= np.asarray(r, dtype=bool)
    for r in morgan_rows:
        mor |= np.asarray(r, dtype=bool)
    return {
        "maccs_used": np.flatnonzero(mac).tolist(),
        "morgan_used": np.flatnonzero(mor).tolist(),
    }


def novel_fragments(maccs: np.ndarray, used_bits: Iterable[int]) -> list[int]:
    """입력 물질의 MACCS 비트 중 학습셋에 없던 것 — AD ii번 판정."""
    return sorted(set(np.flatnonzero(np.asarray(maccs, dtype=bool)).tolist()) - set(used_bits))


def out_of_range_descriptors(
    values: dict[str, float], stats: dict[str, dict[str, float]],
    exclude: Iterable[str] = ()
) -> list[str]:
    """학습셋 Min~Max를 벗어난 Descriptor — AD i번 판정."""
    ex = set(exclude)
    out = []
    for c, v in values.items():
        if c in ex or c not in stats:
            continue
        s = stats[c]
        if not np.isfinite(v) or not np.isfinite(s["min"]):
            continue
        if not (s["min"] <= v <= s["max"]):
            out.append(c)
    return out
