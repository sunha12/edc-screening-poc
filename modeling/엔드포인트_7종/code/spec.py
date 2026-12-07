"""고정 조건 한 군데. 여기를 고치면 실험 조건이 바뀐다.

출처
  블록 정의 · 전처리 · 모델 설정 — 오버럴 `exhaustive_feature_combination_v1`
  (`최종 선정 모델/EDC_results/.../v1/run_spec.json` 와
   `Modeling_07_Hyperparameter_Tuning.ipynb` 셀 7-4 · 7-7 · 8-3 · 8-4)

이 모듈은 numpy 외의 의존성이 없다. 머신 B 에서도 그대로 읽힌다.
"""
from __future__ import annotations

SEED = 42
KEY = "mol_id"
GROUP = "inchikey_rdkit"
SMILES = "smiles_canonical"
FOLD = "random_cv_fold"
FOLDS = (1, 2, 3, 4, 5)
N_TRAIN = 5631
MISSING = -1                      # 엔드포인트 미측정 표시

#: NR 핵수용체 7종. `models/active_ratio.json` 의 7개와 같다.
#: SR 5종(유전독성)은 이번 범위가 아니다.
ENDPOINTS = (
    "NR-ER",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER-LBD",
    "NR-AR",
    "NR-AR-LBD",
    "NR-PPAR-gamma",
)

# ══════════════════════════════════════════════════════════════════
#  Feature 블록
# ══════════════════════════════════════════════════════════════════

#: Structure Flag 7종. 순서가 결과를 바꾼다 (XGB colsample_bytree).
FLAG7 = ["has_halogen", "has_nitrogen", "has_sulfur", "has_phosphorus",
         "has_oxygen", "is_aromatic_rich", "n_OH"]

#: D_CT · 켐토피아 제공 원본 디스크립터 18종. `prepared.parquet` 열 순서.
DESC18 = [
    "desc_MW", "desc_logP", "desc_TPSA", "desc_HBD", "desc_HBA",
    "desc_RotBonds", "desc_Rings", "desc_AromaticRings", "desc_HeavyAtoms",
    "desc_FractionCSP3", "desc_Stereocenters", "desc_MolMR", "desc_QED",
    "desc_logS_ESOL", "desc_NumHeteroatoms", "desc_NumAliphaticRings",
    "desc_MaxPartialCharge", "desc_MinPartialCharge",
]

#: D_A · 18종을 audit 한 뒤 정리한 12종. 사전 정의이고 다시 고르지 않는다.
DESC12 = [
    "desc_MW", "desc_logP", "desc_HBD", "desc_HBA", "desc_RotBonds",
    "desc_AromaticRings", "desc_NumAliphaticRings", "desc_FractionCSP3",
    "desc_Stereocenters", "desc_QED", "desc_MaxPartialCharge",
    "desc_MinPartialCharge",
]

#: M_A · A-M2 가 빼는 17비트 (상수 5 · high-redundancy 12)
MACCS_A_EXCLUDE = [0, 1, 2, 4, 6, 10, 24, 32, 35, 51, 55, 56, 61,
                   110, 118, 127, 166]
#: M_B · 상수 5 + 상관 6
MACCS_B_EXCLUDE = [0, 1, 2, 4, 166, 55, 60, 61, 118, 127, 33]

MACCS_CT = [f"MACCS_{i}" for i in range(167)]
MACCS_A = [f"MACCS_{i}" for i in range(167) if i not in set(MACCS_A_EXCLUDE)]
MACCS_B = [f"MACCS_{i}" for i in range(167) if i not in set(MACCS_B_EXCLUDE)]

MORGAN_A_COLS = [f"Morgan_r2_{i}" for i in range(2048)]

#: Morgan 생성 조건 — radius 2 · includeChirality=False · 이진값
MORGAN_RADIUS = 2
MORGAN_CHIRALITY = False
MORGAN_B_NBITS = 1024

#: 블록별 열 수. 레지스트리의 `n_features` 와 맞는지 검증하는 데 쓴다.
BLOCK_WIDTH = {
    "D":   {"NONE": 0, "A": 12, "B": 185, "CT": 18},
    "F":   {"NONE": 0, "F": 7},
    "M":   {"NONE": 0, "A": 150, "B": 156, "CT": 167},
    "MOR": {"NONE": 0, "A": 2048, "B": 1024},
}

#: 격자 순서. 조합 ID 가 이 순서로 EP001~EP095 로 붙는다.
BLOCK_ORDER = {
    "D":   ("NONE", "A", "B", "CT"),
    "F":   ("NONE", "F"),
    "M":   ("NONE", "A", "B", "CT"),
    "MOR": ("NONE", "A", "B"),
}

# ══════════════════════════════════════════════════════════════════
#  모델 — 오버럴 `make_tuning_model` 그대로
# ══════════════════════════════════════════════════════════════════

MODELS = ("LR", "RF", "XGB", "SVM")

BASELINE_PARAMS = {
    "LR":  {"C": 1.0, "class_weight": "balanced", "max_iter": 2000},
    "RF":  {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 1,
            "max_features": "sqrt", "class_weight": "balanced"},
    "XGB": {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6,
            "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8,
            "reg_lambda": 1.0, "reg_alpha": 0.0, "eval_metric": "logloss"},
    "SVM": {"kernel": "rbf", "C": 1.0, "gamma": "scale",
            "class_weight": "balanced", "probability": True},
}

#: 2단계 하이퍼파라미터 탐색 격자. 오버럴
#: `tuning_8_shortlist_random_v1/run_spec.json` 의 `search_spaces` 그대로다.
#: CFG000 이 baseline 과 같아야 한다 (아래 assert 로 확인).
SEARCH_SPACES = {
    "LR": [
        {"C": 1.0},
        {"C": 0.03},
        {"C": 0.1},
        {"C": 0.3},
        {"C": 3.0},
        {"C": 10.0},
        {"C": 30.0},
    ],
    "RF": [
        {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 5, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 8, "min_samples_leaf": 1, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 8, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 8, "min_samples_leaf": 5, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 16, "min_samples_leaf": 1, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 16, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 16, "min_samples_leaf": 5, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 24, "min_samples_leaf": 1, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 24, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": 24, "min_samples_leaf": 5, "max_features": "sqrt"},
        {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 1, "max_features": 0.3},
        {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 2, "max_features": 0.3},
        {"n_estimators": 500, "max_depth": 8, "min_samples_leaf": 2, "max_features": 0.3},
        {"n_estimators": 500, "max_depth": 16, "min_samples_leaf": 2, "max_features": 0.3},
        {"n_estimators": 500, "max_depth": 16, "min_samples_leaf": 2, "max_features": 0.5},
        {"n_estimators": 500, "max_depth": 24, "min_samples_leaf": 2, "max_features": 0.5},
    ],
    "XGB": [
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 3, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 3, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 3, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 5, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 5, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 7, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 800, "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 800, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1, "subsample": 0.7, "colsample_bytree": 0.7, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1, "subsample": 0.7, "colsample_bytree": 0.9, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1, "subsample": 0.9, "colsample_bytree": 0.7, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 5, "min_child_weight": 1, "subsample": 0.7, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 3, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 1.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0, "reg_alpha": 0.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.1},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0, "reg_alpha": 0.1},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 5, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0, "reg_alpha": 0.0},
        {"n_estimators": 800, "learning_rate": 0.03, "max_depth": 5, "min_child_weight": 3, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 5.0, "reg_alpha": 0.0},
    ],
    "SVM": [
        {"C": 1.0, "gamma": "scale"},
        {"C": 0.3, "gamma": "scale"},
        {"C": 0.3, "gamma": 0.001},
        {"C": 0.3, "gamma": 0.01},
        {"C": 1.0, "gamma": 0.001},
        {"C": 1.0, "gamma": 0.01},
        {"C": 3.0, "gamma": "scale"},
        {"C": 3.0, "gamma": 0.001},
        {"C": 3.0, "gamma": 0.01},
        {"C": 10.0, "gamma": "scale"},
        {"C": 10.0, "gamma": 0.001},
        {"C": 10.0, "gamma": 0.01},
    ],
}

TUNING_N_CONFIGS = {m: len(v) for m, v in SEARCH_SPACES.items()}


def config_id(i: int) -> str:
    """CFG000 ~ . 오버럴과 같은 표기."""
    return f"CFG{i:03d}"

PREPROCESSING = ("SimpleImputer(median), VarianceThreshold(0), "
                 "StandardScaler for LR/SVM")
MORGAN_B_NOTE = ("FrequencyMorgan1024 — molecule frequency top-1024, "
                 "ties by env_id asc, fitted on each (endpoint, fold) "
                 "training rows only")
METRICS = ("auprc", "auroc", "precision_05", "recall_05", "f1_05")
DECISION_THRESHOLD = 0.5
