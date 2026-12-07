# -*- coding: utf-8 -*-
"""featurize.py 검증 — 기존 데이터셋과 값이 일치하는지 확인

모델링과 서비스가 같은 값을 만들어야 한다. 이 테스트가 그것을 보장한다.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from rdkit import Chem
from core import featurize as F

CSV = pathlib.Path(r"C:\Users\user\OneDrive\바탕 화면\claude\캡스톤\data\EDC_PredDB\processed\with_descriptors.csv")
N = 400


def _load(cols, n=N):
    return pd.read_csv(CSV, usecols=cols, nrows=n)


def test_spec_counts():
    assert len(F.DESCRIPTORS) == 18
    assert len(F.STRUCTURAL_FLAGS) == 7
    assert len(F.MACCS_COLUMNS) == 167
    assert len(F.MORGAN_COLUMNS) == 2048


def test_combo_columns():
    assert len(F.combo_columns("D")) == 18
    assert len(F.combo_columns("D+F")) == 25
    assert len(F.combo_columns("D+F+M")) == 192
    assert len(F.combo_columns("D+F+M+Mor")) == 2240
    # 전 0 컬럼 제외 시
    assert len(F.combo_columns("D", exclude=["desc_Stereocenters"])) == 17


def test_combo_ratio():
    # QMRF 4.7 · 참고로 BIOVIA Ames는 901.9
    assert F.combo_ratio("D") == 391.1
    assert F.combo_ratio("D+F+M+Mor") == 3.1


def test_flags_match_dataset():
    d = _load(["smiles_canonical"] + list(F.FLAG_COLUMNS))
    for _, row in d.iterrows():
        mol = Chem.MolFromSmiles(row.smiles_canonical)
        assert mol is not None
        got = F.compute_flags(mol)
        for c in F.FLAG_COLUMNS:
            assert got[c] == row[c], f"{c} 불일치 · {row.smiles_canonical}"


def test_maccs_match_dataset():
    d = _load(["smiles_canonical"] + list(F.MACCS_COLUMNS), n=150)
    for _, row in d.iterrows():
        mol = Chem.MolFromSmiles(row.smiles_canonical)
        got = F.compute_maccs(mol)
        want = row[list(F.MACCS_COLUMNS)].values.astype(np.uint8)
        assert (got == want).all(), f"MACCS 불일치 · {row.smiles_canonical}"


def test_morgan_match_dataset():
    d = _load(["smiles_canonical"] + list(F.MORGAN_COLUMNS), n=100)
    for _, row in d.iterrows():
        mol = Chem.MolFromSmiles(row.smiles_canonical)
        got = F.compute_morgan(mol)
        want = row[list(F.MORGAN_COLUMNS)].values.astype(np.uint8)
        assert (got == want).all(), f"Morgan 불일치 · {row.smiles_canonical}"


def test_descriptors_match_dataset():
    cols = [c for c in F.DESCRIPTOR_COLUMNS if c != "desc_Stereocenters"]
    d = _load(["smiles_canonical"] + cols)
    worst = {}
    for _, row in d.iterrows():
        mol = Chem.MolFromSmiles(row.smiles_canonical)
        got, _ = F.compute_descriptors(mol)
        for c in cols:
            want = row[c]
            if not np.isfinite(want) or not np.isfinite(got[c]):
                continue
            err = abs(got[c] - want)
            worst[c] = max(worst.get(c, 0.0), err)
    for c, e in worst.items():
        assert e < 1e-3, f"{c} 최대오차 {e}"


def test_stereocenters_column_is_all_zero_in_dataset():
    """기존 컬럼은 전 0이지만 재계산하면 값이 나온다 — STEREOCENTER_NOTE"""
    d = _load(["smiles_canonical", "desc_Stereocenters"], n=2000)
    assert (d.desc_Stereocenters == 0).all(), "데이터셋 전제가 바뀜"
    recomputed = sum(
        F._stereocenters(Chem.MolFromSmiles(s)) > 0 for s in d.smiles_canonical
    )
    assert recomputed > 0, "재계산해도 0이면 실제로 정보가 없는 것"


def test_descriptor_stats_and_zero_variance():
    d = _load(["smiles_canonical"], n=300)
    rows = [F.compute_descriptors(Chem.MolFromSmiles(s))[0] for s in d.smiles_canonical]
    st = F.descriptor_stats(rows)
    assert set(st) == set(F.DESCRIPTOR_COLUMNS)
    for s in st.values():
        assert s["min"] <= s["median"] <= s["max"]
    # 재계산본에서는 Stereocenters가 분산 0이 아니어야 한다
    assert "desc_Stereocenters" not in F.zero_variance_columns(st)


def test_ad_helpers():
    d = _load(["smiles_canonical"], n=200)
    mols = [Chem.MolFromSmiles(s) for s in d.smiles_canonical]
    feats = [F.featurize(m) for m in mols]
    st = F.descriptor_stats([f.descriptors for f in feats])
    used = F.fingerprint_used_bits([f.maccs for f in feats], [f.morgan for f in feats])
    assert 0 < len(used["maccs_used"]) <= 167
    # 학습셋 안의 물질은 새 단편이 없고 범위도 벗어나지 않아야 한다
    assert F.novel_fragments(feats[0].maccs, used["maccs_used"]) == []
    assert F.out_of_range_descriptors(feats[0].descriptors, st) == []
    # 극단적인 분자는 범위를 벗어난다
    big = F.featurize_smiles("C" * 200)
    assert F.out_of_range_descriptors(big.descriptors, st)


def test_vector_shape_and_order():
    f = F.featurize_smiles("CC(C)(c1ccc(O)cc1)c1ccc(O)cc1")
    v = f.vector("D+F", exclude=["desc_Stereocenters"])
    assert v.shape == (24,)
    d = f.as_dict()
    assert v[0] == d["desc_MW"]
    assert d["is_aromatic_rich"] == 1   # 방향족 고리 2개
    assert d["n_OH"] == 2               # 페놀성 OH 2개


def test_failed_descriptor_tracking():
    f = F.featurize_smiles("CC(=O)Oc1ccccc1C(=O)O")
    assert isinstance(f.failed_descriptors, list)
    for c in f.failed_descriptors:
        assert np.isnan(f.descriptors[c])


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"  PASS  {name}")
            except AssertionError as e:
                fails += 1; print(f"  FAIL  {name}  {e}")
            except Exception as e:
                fails += 1; print(f"  ERR   {name}  {type(e).__name__}: {e}")
    print(f"\n{'실패 ' + str(fails) + '건' if fails else '전부 통과'}")
