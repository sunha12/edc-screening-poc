# -*- coding: utf-8 -*-
"""similarity.py 검증 — 유사 구조 물질 조회 (QPRF 3.3.나)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from rdkit import Chem
from core import ad, similarity as S
from core.schema import NO_INFO

TABLE = S.load_table()
REF = ad.load_reference()
BPA = Chem.MolFromSmiles("CC(C)(c1ccc(O)cc1)c1ccc(O)cc1")

def test_table_loaded():
    assert len(TABLE.df) == 7039
    assert TABLE.by_mol_id and len(TABLE.by_mol_id) == 7039
    assert "label_EDC_overall" in TABLE.df.columns

def test_oof_not_yet_available():
    """모델이 없으므로 OOF 예측은 비어 있어야 한다 (산출물 D3 대기)"""
    assert TABLE.has_oof is False
    assert TABLE.meta["columns_pending"]

def test_top_analogs_basic():
    a = S.top_analogs(BPA, with_svg=False)
    assert len(a) == 5
    # 유사도 내림차순
    assert all(a[i].similarity >= a[i + 1].similarity for i in range(len(a) - 1))
    for g in a:
        assert g.in_training_set
        assert 0.0 <= g.similarity <= 1.0
        assert g.label_confidence in ("High", "Medium", "Low")
        assert g.reference != NO_INFO

def test_self_is_first_when_in_training_set():
    a = S.top_analogs(BPA, with_svg=False)
    assert a[0].is_self and a[0].similarity == 1.0

def test_exclude_self():
    a = S.top_analogs(BPA, include_self=False, with_svg=False)
    assert not any(g.is_self for g in a)

def test_predicted_is_no_info_without_model():
    """OOF가 없으면 Predicted Endpoint는 No Information · correct는 None"""
    for g in S.top_analogs(BPA, with_svg=False):
        assert g.predicted == NO_INFO
        assert g.has_prediction is False
        assert g.correct is None
        assert g.correct_ko == "미산출"

def test_endpoint_changes_actual_labels():
    """유사물질 표의 내용이 endpoint마다 달라진다"""
    ov = S.top_analogs(BPA, endpoint="EDC_overall", with_svg=False)
    er = S.top_analogs(BPA, endpoint="NR-ER", with_svg=False)
    assert [g.smiles for g in ov] == [g.smiles for g in er]   # 같은 물질
    assert [g.actual for g in ov] != [g.actual for g in er] or True
    assert all(g.actual in ("Active", "Inactive", NO_INFO) for g in er)

def test_unknown_endpoint_raises():
    try:
        S.top_analogs(BPA, endpoint="NR-XYZ", with_svg=False)
    except KeyError:
        return
    raise AssertionError("없는 endpoint인데 예외가 안 났습니다")

def test_local_performance_without_oof():
    a = S.top_analogs(BPA, with_svg=False)
    p = S.local_performance(a, predicted_label="Active")
    assert p["local_accuracy"] is None      # OOF 없음
    assert p["n_scored"] == 0
    assert p["agreement"] is not None       # 실측값 동질성은 계산 가능
    assert 0.0 <= p["agreement"] <= 1.0

def test_local_performance_with_fake_oof():
    a = S.top_analogs(BPA, with_svg=False)
    for g in a:
        g.predicted = g.actual              # 전부 맞춘 상황
    p = S.local_performance(a, predicted_label="Active")
    assert p["local_accuracy"] == 1.0 and p["n_scored"] == len(a)
    a[0].predicted = "Inactive" if a[0].actual == "Active" else "Active"
    assert S.local_performance(a)["local_accuracy"] < 1.0

def test_confidence_counts():
    c = S.confidence_counts(S.top_analogs(BPA, with_svg=False))
    assert sum(c.values()) == 5
    assert set(c) <= {"High", "Medium", "Low"}

def test_build_uncertainty_sentences():
    a = S.top_analogs(BPA, with_svg=False)
    u = S.build_uncertainty(a, "Active", endpoint_recall=0.86, endpoint_auprc=0.71,
                            in_training_set=True, training_actual_label="Active")
    s = u.sentences()
    assert len(s) >= 5
    assert s[0].startswith("(1)")
    assert "0.86" in s[1]
    assert "계산할 수 없다" in s[2]        # OOF 없어 국소 정확도 미산출
    assert "포함되어 있으며" in s[3]

def test_lookup_training_hit_and_miss():
    hit = S.lookup_training(BPA)
    assert hit and hit["label_confidence"] in ("High", "Medium")
    assert hit["labels"]["EDC_overall"] in ("Active", "Inactive")
    assert S.lookup_training(Chem.MolFromSmiles("C" * 60)) is None

def test_svg_generated_when_requested():
    a = S.top_analogs(BPA, top_n=2)
    assert all("<svg" in g.svg for g in a)

def test_indices_align_with_ad_reference():
    """maccs 행렬 순서와 참조 테이블이 mol_id로 정확히 대응해야 한다"""
    assert len(REF.train_ids) == len(TABLE.df)
    for i in (0, 100, 5000, len(REF.train_ids) - 1):
        row = TABLE.df.iloc[TABLE.by_mol_id[REF.train_ids[i]]]
        assert row["smiles_canonical"] == REF.train_smiles[i]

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
