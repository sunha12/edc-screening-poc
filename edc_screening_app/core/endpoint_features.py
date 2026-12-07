# -*- coding: utf-8 -*-
"""엔드포인트 7종 모델의 입력 블록 — **학습 때와 같은 값**을 만든다.

왜 `featurize.py` 를 그대로 쓰지 않는가
    엔드포인트 모델은 `모델링/엔드포인트_7종/bundle` 의 행렬로 학습했다.
    그 행렬은 `build_bundle.py` 가 만든 것이고 `featurize.py` 와 두 군데가
    다르다 —

      1. 디스크립터가 **소수 4자리로 반올림**되어 있다
         (`prepared.parquet` 의 저장 자릿수).
      2. `desc_Stereocenters` 는 `FindMolChiralCenters(includeUnassigned=True)`
         로 덮어쓴 값이다. `featurize._stereocenters` 도
         `_stereocenters_incl_unassigned` 도 이 값과 다르다.

    그래서 이 모듈이 블록을 직접 만든다. Overall 모델이 `predict.features()`
    에서 같은 이유로 같은 보정을 하는 것과 짝을 이룬다.

대조 결과
    Train 5,631건 전부에서 번들과 블록 값을 맞대어 보고 **셀 단위 불일치 0**
    을 확인했다 (`모델링/엔드포인트_7종/outputs/최종모델_7종/추론재현_검증.csv`).
    번들은 RDKit 2026.03.3, 대조는 2026.03.5 에서 돌렸다.

블록 아홉 가지
    D_A 12 · D_CT 18 · D_B 185 · F 7 · M_A 150 · M_B 156 · M_CT 167
    MOR_A 2048 · MOR_B 1024

    D_B 는 RDKit `Descriptors.descList` 중 184종(이름 오름차순) + `desc_imputed`
    다. 184종 목록은 모델 사양 json 의 `열이름` 에 들어 있다 — 여기에 적어
    두면 모델을 바꿨을 때 어긋난다.

    MOR_B 는 1,024개 환경 ID 어휘다. 어휘도 사양 json 에 들어 있고, 어휘
    밖의 부분구조는 버린다.
"""
from __future__ import annotations

import functools

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, MACCSkeys, QED
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

#: 디스크립터 저장 자릿수. 번들이 이 자리로 반올림된 값을 쓴다.
DECIMALS = 4

MORGAN_RADIUS = 2
MORGAN_CHIRALITY = False
MORGAN_A_NBITS = 2048
MACCS_NBITS = 167

#: D_CT · 켐토피아 제공 원본 18종. **순서가 모델 입력 순서다.**
DESC18 = (
    "desc_MW", "desc_logP", "desc_TPSA", "desc_HBD", "desc_HBA",
    "desc_RotBonds", "desc_Rings", "desc_AromaticRings", "desc_HeavyAtoms",
    "desc_FractionCSP3", "desc_Stereocenters", "desc_MolMR", "desc_QED",
    "desc_logS_ESOL", "desc_NumHeteroatoms", "desc_NumAliphaticRings",
    "desc_MaxPartialCharge", "desc_MinPartialCharge",
)

#: D_A · 18종을 audit 한 뒤 정리한 12종.
DESC12 = (
    "desc_MW", "desc_logP", "desc_HBD", "desc_HBA", "desc_RotBonds",
    "desc_AromaticRings", "desc_NumAliphaticRings", "desc_FractionCSP3",
    "desc_Stereocenters", "desc_QED", "desc_MaxPartialCharge",
    "desc_MinPartialCharge",
)

#: F · 구조 Flag 7종. `featurize.FLAG_COLUMNS` 와 **순서가 다르다** —
#: 번들은 is_aromatic_rich 가 n_OH 앞이다. 순서를 바꾸면 모델이 다른 칸을 본다.
FLAG7 = ("has_halogen", "has_nitrogen", "has_sulfur", "has_phosphorus",
         "has_oxygen", "is_aromatic_rich", "n_OH")

_OH = Chem.MolFromSmarts("[OX2H]")
_HALOGENS = frozenset({"F", "Cl", "Br", "I"})


def _logS_esol(mol: Chem.Mol) -> float:
    """ESOL (Delaney 2004). `featurize._logS_esol` 과 같은 식이다."""
    heavy = mol.GetNumHeavyAtoms()
    arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / max(heavy, 1)
    return (0.16 - 0.63 * Crippen.MolLogP(mol) - 0.0062 * Descriptors.MolWt(mol)
            + 0.066 * Descriptors.NumRotatableBonds(mol) - 0.74 * arom)


def _stereocenters(mol: Chem.Mol) -> float:
    """번들이 쓰는 정의. `useLegacyImplementation` 을 넘기지 않는 것까지 같다."""
    return float(len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)))


def _partial_charge(mol: Chem.Mol, which: str) -> float:
    """부분전하의 최댓값·최솟값 — **유한한 전하만** 놓고 고른다.

    `Descriptors.MaxPartialCharge` 는 비유한 전하가 하나라도 있으면 `inf`
    나 `nan` 을 돌려준다. Gasteiger 파라미터가 없는 금속이 든 분자에서
    그렇다 — Train 5,631건 중 Co·Sn 이 든 3건이 이에 해당한다.

    그런데 학습이 쓴 `prepared.parquet` 의 값은 **비유한 전하를 버리고 남은
    것들의 max/min** 이다. 그 3건에서 저장값이 소수 4자리까지 이 규칙으로
    재현된다 (예 · TOX24346 max 0.2682 · min -0.7561). 수소를 붙이지 않은
    분자에서 계산한다 — AddHs 를 하면 값이 달라진다.

    RDKit 함수를 그대로 쓰면 이 3건에서 NaN 이 들어가 파이프라인이
    중앙값으로 메우고, 학습 때와 다른 값이 모델에 들어간다. Aromatase 에서
    확률이 0.024 움직이는 것을 확인했다.
    """
    m = Chem.Mol(mol)
    AllChem.ComputeGasteigerCharges(m)
    q = np.array([float(a.GetDoubleProp("_GasteigerCharge")) for a in m.GetAtoms()])
    q = q[np.isfinite(q)]
    if q.size == 0:
        return float("nan")
    return float(q.max() if which == "max" else q.min())


_DESC_FN = {
    "desc_MW": Descriptors.MolWt,
    "desc_logP": Crippen.MolLogP,
    "desc_TPSA": Descriptors.TPSA,
    "desc_HBD": Descriptors.NumHDonors,
    "desc_HBA": Descriptors.NumHAcceptors,
    "desc_RotBonds": Descriptors.NumRotatableBonds,
    "desc_Rings": Descriptors.RingCount,
    "desc_AromaticRings": Descriptors.NumAromaticRings,
    "desc_HeavyAtoms": Descriptors.HeavyAtomCount,
    "desc_FractionCSP3": Descriptors.FractionCSP3,
    "desc_Stereocenters": _stereocenters,
    "desc_MolMR": Crippen.MolMR,
    "desc_QED": QED.qed,
    "desc_logS_ESOL": _logS_esol,
    "desc_NumHeteroatoms": Descriptors.NumHeteroatoms,
    "desc_NumAliphaticRings": Descriptors.NumAliphaticRings,
    "desc_MaxPartialCharge": lambda m: _partial_charge(m, "max"),
    "desc_MinPartialCharge": lambda m: _partial_charge(m, "min"),
}

_FLAG_FN = {
    "has_halogen": lambda m: int(any(a.GetSymbol() in _HALOGENS
                                     for a in m.GetAtoms())),
    "has_nitrogen": lambda m: int(any(a.GetSymbol() == "N" for a in m.GetAtoms())),
    "has_sulfur": lambda m: int(any(a.GetSymbol() == "S" for a in m.GetAtoms())),
    "has_phosphorus": lambda m: int(any(a.GetSymbol() == "P"
                                        for a in m.GetAtoms())),
    "has_oxygen": lambda m: int(any(a.GetSymbol() == "O" for a in m.GetAtoms())),
    "is_aromatic_rich": lambda m: int(Descriptors.NumAromaticRings(m) >= 2),
    "n_OH": lambda m: len(m.GetSubstructMatches(_OH)),
}

_MOR_A_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS, fpSize=MORGAN_A_NBITS,
    includeChirality=MORGAN_CHIRALITY)
#: fpSize 를 주지 않은 생성기. 접지 않은 환경 ID 를 뽑는 데 쓴다 — MOR_B 원재료.
_MOR_SPARSE_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS, includeChirality=MORGAN_CHIRALITY)


@functools.lru_cache(maxsize=1)
def _descList() -> dict:
    """RDKit 전체 디스크립터 함수. D_B 184종을 여기서 꺼낸다."""
    return dict(Descriptors.descList)


def desc18(mol: Chem.Mol) -> dict[str, float]:
    """18종. 계산 실패·비유한값은 NaN 으로 둔다 — 대치는 파이프라인이 한다."""
    out: dict[str, float] = {}
    for c in DESC18:
        try:
            v = float(_DESC_FN[c](mol))
            if not np.isfinite(v):
                v = float("nan")
        except Exception:  # noqa: BLE001 — RDKit 예외 종류가 다양하다
            v = float("nan")
        out[c] = v if not np.isfinite(v) else round(v, DECIMALS)
    return out


def flags(mol: Chem.Mol) -> dict[str, float]:
    return {c: float(_FLAG_FN[c](mol)) for c in FLAG7}


def maccs(mol: Chem.Mol) -> np.ndarray:
    a = np.zeros(MACCS_NBITS, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), a)
    return a


def morgan_a(mol: Chem.Mol) -> np.ndarray:
    a = np.zeros(MORGAN_A_NBITS, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(_MOR_A_GEN.GetFingerprint(mol), a)
    return a


def morgan_envs(mol: Chem.Mol) -> np.ndarray:
    """접지 않은 Morgan 환경 ID. 번들의 `morgan_env_id` 와 같은 값이다."""
    return np.fromiter(
        (int(k) for k in
         _MOR_SPARSE_GEN.GetSparseCountFingerprint(mol).GetNonzeroElements()),
        dtype=np.int64)


def morgan_b(mol: Chem.Mol, vocab: np.ndarray) -> np.ndarray:
    """어휘 1,024칸 이진 벡터. 어휘 순서가 곧 칸 번호다.

    어휘는 학습 때 env_id 오름차순으로 칸을 배정해 저장했으므로 그 순서를
    그대로 쓴다. 어휘 밖 환경은 버린다 — 그 비율이 적용범위 지표다.
    """
    out = np.zeros(len(vocab), dtype=np.uint8)
    e = morgan_envs(mol)
    if e.size:
        j = np.searchsorted(vocab, e)
        ok = (j < len(vocab)) & (vocab[np.minimum(j, len(vocab) - 1)] == e)
        out[j[ok]] = 1
    return out


def desc_b(mol: Chem.Mol, names: list[str]) -> np.ndarray:
    """D_B · 184종 + `desc_imputed`. **반올림하지 않는다** (원본 parquet 값).

    `desc_imputed` 는 184종 중 하나라도 결측인 분자에 1 이 선다. 학습 때
    `build_desc185.py` 가 185번째 열로 넣은 값과 같은 규칙이다.
    """
    fns = _descList()
    v = np.empty(len(names) + 1, dtype=np.float64)
    for i, n in enumerate(names):
        try:
            x = fns[n](mol)
            x = float("nan") if x is None else float(x)
            if not np.isfinite(x):
                x = float("nan")
        except Exception:  # noqa: BLE001
            x = float("nan")
        v[i] = x
    v[len(names)] = float(np.isnan(v[:len(names)]).any())
    return v


#: MACCS 부분집합 · 빼는 비트. `모델링/엔드포인트_7종/code/spec.py` 와 같다.
MACCS_A_EXCLUDE = frozenset({0, 1, 2, 4, 6, 10, 24, 32, 35, 51, 55, 56, 61,
                             110, 118, 127, 166})
MACCS_B_EXCLUDE = frozenset({0, 1, 2, 4, 166, 55, 60, 61, 118, 127, 33})

MACCS_BITS = {
    "M_A": tuple(i for i in range(MACCS_NBITS) if i not in MACCS_A_EXCLUDE),
    "M_B": tuple(i for i in range(MACCS_NBITS) if i not in MACCS_B_EXCLUDE),
    "M_CT": tuple(range(MACCS_NBITS)),
}
assert [len(v) for v in (MACCS_BITS["M_A"], MACCS_BITS["M_B"],
                         MACCS_BITS["M_CT"])] == [150, 156, 167]


def build_row(mol: Chem.Mol, spec: dict) -> np.ndarray:
    """모델 입력 한 줄. 사양 json 의 `블록` 순서대로 이어 붙인다.

    순서를 바꾸면 에러는 나지 않고 확률만 조용히 틀린다. 그래서 길이를
    사양의 `열수` 와 맞대어 확인한다.
    """
    names = spec["열이름"]
    parts: list[np.ndarray] = []
    at = 0
    cache: dict[str, object] = {}

    for b in spec["블록"]:
        if b in ("D_A", "D_CT"):
            d = cache.get("d18") or desc18(mol)
            cache["d18"] = d
            cols = DESC12 if b == "D_A" else DESC18
            parts.append(np.array([d[c] for c in cols], dtype=np.float64))
            at += len(cols)
        elif b == "D_B":
            width = 185
            bn = list(names[at:at + width - 1])      # 184종 이름 · 마지막은 desc_imputed
            assert names[at + width - 1] == "desc_imputed", "D_B 열 이름이 어긋난다"
            parts.append(desc_b(mol, bn))
            at += width
        elif b == "F":
            f = flags(mol)
            parts.append(np.array([f[c] for c in FLAG7], dtype=np.float64))
            at += len(FLAG7)
        elif b in MACCS_BITS:
            m = cache.get("maccs")
            if m is None:
                m = maccs(mol)
                cache["maccs"] = m
            bits = MACCS_BITS[b]
            # 사양에 적힌 열 이름과 같은 비트인지 확인한다 — 어긋나면 모델이
            # 다른 칸을 본다
            want = [f"MACCS_{i}" for i in bits]
            assert list(names[at:at + len(bits)]) == want, (b, "열 이름 불일치")
            parts.append(np.asarray(m)[list(bits)].astype(np.float64))
            at += len(bits)
        elif b == "MOR_A":
            parts.append(morgan_a(mol).astype(np.float64))
            at += MORGAN_A_NBITS
        elif b == "MOR_B":
            vocab = np.asarray(spec["MorB_어휘"], dtype=np.int64)
            parts.append(morgan_b(mol, vocab).astype(np.float64))
            at += len(vocab)
        else:
            raise ValueError(f"모르는 블록 · {b}")

    x = np.concatenate(parts)
    assert x.size == spec["열수"] == at, (spec["endpoint"], x.size, spec["열수"], at)
    return x.reshape(1, -1)
