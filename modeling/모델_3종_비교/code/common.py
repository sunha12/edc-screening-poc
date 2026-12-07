"""경로 · 상수 · 배정표. 이 폴더 안에서만 완결된다.

왜 따로 두나
  스캐폴드_모델링 은 8개 후보를 탐색하는 틀이라 fold · 튜닝 칸 · 조합 열거가
  얽혀 있다. 여기서 할 일은 **세 후보를 한 번씩 돌려 같은 Validation 에서
  재는 것**뿐이라, 필요한 조각만 옮겨 왔다. 원본을 건드리지 않는다.

가져온 것
  fingerprint.py        그대로 (Morgan 어휘 생성 — 바꾸면 피처가 달라진다)
  경로·상수·전처리 틀     여기에 다시 썼다

분할
  윤민경 님 `three_model_comparison_split` v1 을 그대로 쓴다.
  **우리가 분할을 만들지 않는다** — 안내 §5.
"""
from __future__ import annotations

import os

#: BLAS 스레드 고정. **pandas·numpy 를 들이기 전에** 정해야 먹는다.
#: 두 사람이 각자 돌려 숫자를 맞춰 보는 것이 목적이라, 스레드 합산 순서까지
#: 맞춰 둔다. 모델의 n_jobs 는 후보 정의에서 1 로 고정한다 (안내 §1).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
OUT = BASE / "outputs"

#: 스캐폴드 쪽 원본. **읽기만 한다.**
SCAFFOLD = BASE.parent / "스캐폴드_모델링" / "data"

SEED = 42
KEY = "mol_id"
GROUP = "inchikey_rdkit"
TARGET = "label_EDC_overall"
SMILES = "smiles_canonical"
ROLE = "comparison_role_v1"

#: Structure Flag 7종 · 켐토피아가 원본 데이터에 포함해 제공한 열이다.
#:
#: **순서 주의** · `prepared.parquet` 의 물리적 열 순서는 n_OH 가
#: is_aromatic_rich 보다 앞이다. 여기서는 스캐폴드_모델링 `common.FLAG7` 의
#: 순서를 따른다 — 지금까지의 모델링이 전부 이 순서를 썼다.
#: XGB 는 colsample_bytree 로 열을 추출하므로 **순서가 결과를 바꾼다.**
#: 켐토피아 후보에만 쓰이고, 윤민경 님과 맞춰야 할 항목이다.
FLAG7 = ["has_halogen", "has_nitrogen", "has_sulfur", "has_phosphorus",
         "has_oxygen", "is_aromatic_rich", "n_OH"]

#: 디스크립터 원본 18종. 켐토피아 후보가 이것을 통째로 쓴다.
#: 순서는 `prepared.parquet` 의 열 순서 그대로다.
DESC18 = [
    "desc_MW", "desc_logP", "desc_TPSA", "desc_HBD", "desc_HBA",
    "desc_RotBonds", "desc_Rings", "desc_AromaticRings", "desc_HeavyAtoms",
    "desc_FractionCSP3", "desc_Stereocenters", "desc_MolMR", "desc_QED",
    "desc_logS_ESOL", "desc_NumHeteroatoms", "desc_NumAliphaticRings",
    "desc_MaxPartialCharge", "desc_MinPartialCharge",
]

#: A-D · 디스크립터 12종. 18종을 audit 한 뒤 정리한 것으로 **사전 정의**다.
DESC12 = [
    "desc_MW", "desc_logP", "desc_HBD", "desc_HBA", "desc_RotBonds",
    "desc_AromaticRings", "desc_NumAliphaticRings", "desc_FractionCSP3",
    "desc_Stereocenters", "desc_QED", "desc_MaxPartialCharge",
    "desc_MinPartialCharge",
]

MACCS167 = [f"MACCS_{i}" for i in range(167)]

#: A-M2 가 빼는 17비트. Strategy A 가이드 1절 표의 **사전 정의**다.
#:   상수(전 건 0) 5개 · 0 1 2 4 166
#:   high-redundancy cluster 12개 · 나머지 — 값이 있다
#: 이번 Sub-train 에서 다시 고르지 않는다.
MACCS_EXCLUDE = [0, 1, 2, 4, 6, 10, 24, 32, 35, 51, 55, 56, 61,
                 110, 118, 127, 166]
MACCS150 = [f"MACCS_{i}" for i in range(167) if i not in set(MACCS_EXCLUDE)]

SLIM = DATA / "features_slim.parquet"
ASSIGN = DATA / "three_model_train_validation_assignment_v1.csv"
MANIFEST = DATA / "three_model_split_manifest_v1.json"


# ══════════════════════════════════════════════════════════════════
#  배정표
# ══════════════════════════════════════════════════════════════════

def load_assignment() -> pd.DataFrame:
    """윤민경 님 공식 배정표 5,631행. **읽기만 한다.**"""
    d = pd.read_csv(ASSIGN)
    if len(d) != 5631:
        raise SystemExit(f"배정표가 5,631행이 아니다 · {len(d)}")
    return d


def load_our_train() -> pd.DataFrame:
    """**우리** Train 명단 5,631행. 배정표와 대조하려고 읽는다.

    왜 필요한가 · 안내 §4-1 이 「물질 수 · 라벨 · inchikey_rdkit 일치 여부를
    확인」 하라고 한다. 배정표의 라벨을 그대로 받아 쓰면 대조가 아니라
    **복사**다. 우리 쪽 원본과 맞는지 봐야 대조다.
    """
    return pd.read_csv(SCAFFOLD / "train" / "random_cv_fold_assignment_v1.csv",
                       usecols=[KEY, GROUP, TARGET])


def manifest() -> dict:
    """생성 방법 · seed · 개수 기록."""
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def load_features() -> pd.DataFrame:
    """슬림 피처 표. `build_data.py` 가 먼저 돌아야 한다."""
    if not SLIM.exists():
        raise SystemExit(f"{SLIM.name} 가 없다 — 먼저 python code/build_data.py")
    return pd.read_parquet(SLIM)


def outdir(name: str) -> Path:
    p = OUT / name
    p.mkdir(parents=True, exist_ok=True)
    return p
