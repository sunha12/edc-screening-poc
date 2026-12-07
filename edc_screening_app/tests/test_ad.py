# -*- coding: utf-8 -*-
"""ad.py 검증 — 적용범위 판정"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from rdkit import Chem
from core import ad, featurize as F

REF = ad.load_reference()

def test_reference_loaded():
    assert REF.n_train == 7039
    assert REF.maccs_matrix.shape == (7039, 167)
    assert REF.train_Z is not None and REF.train_Z.shape == (7039, 18)
    assert len(REF.columns) == 18
    assert 0 < REF.similarity_threshold < 1
    assert REF.leverage_threshold > 0

def test_similarity_basis_is_scaffold_excluded():
    """전체 기준 분포로 잡으면 신규 물질을 과도하게 탈락시킨다"""
    assert REF.meta["similarity_basis"] == "same-scaffold-excluded nearest-neighbour distribution"
    assert REF.similarity_threshold < 0.70

def test_leverage_threshold_matches_3p_over_n():
    assert abs(REF.leverage_threshold - 3 * 18 / 7039) < 1e-6

def test_training_molecules_mostly_inside():
    """학습셋 물질은 대부분 적용범위 내여야 한다"""
    smis = REF.train_smiles[:300]
    inside = sum(1 for s in smis if (r := ad.judge_smiles(s)) and r.within)
    assert inside / len(smis) > 0.90, f"적용범위 내 비율 {inside/len(smis):.2f}"

def test_leverage_catches_what_others_miss():
    """장쇄 알칸 · 다른 방법은 다 통과하는데 Leverage가 잡는다"""
    r = ad.judge_smiles("C" * 40)
    assert r.descriptor_range_ok and r.fragments_covered and r.similarity_ok
    assert not r.leverage_ok
    assert not r.within and r.failed_methods() == ["leverage"]

def test_fragments_check_rarely_fires():
    """MACCS 미출현 비트는 플레이스홀더·악티늄족뿐이라 실효가 낮다"""
    unused = sorted(set(range(167)) - REF.maccs_used)
    assert unused == [0, 1, 2, 4, 166]
    for smi in ["[13CH3]c1ccccc1", "C[Ge](C)(C)C", "O[As](O)(O)=O"]:
        assert ad.judge_smiles(smi).fragments_covered

def test_rare_element_fires_where_fragments_cannot():
    r = ad.judge_smiles("C[Te]C", methods=ad.ALL_METHODS)
    assert r.fragments_covered            # MACCS로는 못 잡음
    assert r.rare_elements == ["Te"]      # 원소 기준으로는 잡힘
    r2 = ad.judge_smiles("C[Ge](C)(C)C", methods=ad.ALL_METHODS)
    assert not r2.rare_element_ok and "rare_element" in r2.failed_methods()

def test_rare_element_not_applied_by_default():
    r = ad.judge_smiles("C[Ge](C)(C)C")
    assert "rare_element" not in r.methods_applied
    assert r.rare_elements == ["Ge"]      # 계산은 되어 있다

def test_methods_configurable():
    smi = "C" * 40
    assert not ad.judge_smiles(smi, methods=("leverage",)).within
    assert ad.judge_smiles(smi, methods=("similarity",)).within

def test_imputed_descriptors_excluded_from_range_check():
    """대치된 컬럼은 중앙값이라 항상 범위 내 · 판정에서 빼고 따로 알린다"""
    n = 0
    for s in REF.train_smiles[:1500]:
        r = ad.judge_smiles(s)
        if r.imputed_descriptors:
            n += 1
            for c in r.imputed_descriptors:
                assert c not in r.out_of_range
    assert n > 0, "대치 사례가 없어 검증 불가"

def test_reason_sentences():
    r = ad.judge_smiles("NCC(=O)" * 25 + "O")
    assert not r.within
    sents = r.reason_sentences()
    assert sents and all(isinstance(x, str) and x.endswith(".") for x in sents)

def test_verdict_strings_for_qprf():
    r = ad.judge_smiles("CC(C)(c1ccc(O)cc1)c1ccc(O)cc1")
    assert r.verdict_en == "Within Applicability Domain"
    assert r.verdict_ko == "적용범위 내"

def test_method_breakdown_shape():
    rows = ad.method_breakdown(ad.judge_smiles("C" * 40, methods=ad.ALL_METHODS))
    assert len(rows) == 6
    assert all({"method", "label", "applied", "passed", "detail"} <= set(r) for r in rows)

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
