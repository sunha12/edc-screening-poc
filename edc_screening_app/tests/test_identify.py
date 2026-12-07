# -*- coding: utf-8 -*-
"""identify.py 검증

ProtoPRED 실물에서 같은 분자(펜테인)에 대해 두 보고서가 입체화학을
반대로 기재한 사례를 발견했으므로, 자동 생성 문구는 반드시 검증한다.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from core import identify as I
from core import pubchem as P

def test_cas_checkdigit():
    for cas in ["80-05-7", "64-18-6", "2216-51-5", "89-78-1", "94-52-0"]:
        assert P.is_valid_cas(cas), cas
    for bad in ["80-05-8", "64-18-5", "80-05", "abc-de-f", "805-7"]:
        assert not P.is_valid_cas(bad), bad

def test_parse_failure():
    r = I.identify("CC(C)(c1ccc(O)cc1", lookup=False)
    assert not r.ok and "SMILES" in r.error

def test_bisphenol_a():
    r = I.identify("CC(C)(c1ccc(O)cc1)c1ccc(O)cc1", lookup=False)
    assert r.ok
    assert r.formula == "C15H16O2"
    assert r.inchikey == "IISBACLAFKSPIT-UHFFFAOYSA-N"
    assert r.n_rings == 2

def test_stereo_none():
    # 펜테인 — 입체중심 없음. ProtoPRED 전문가규칙 리포트가 틀리게 적은 케이스
    r = I.identify("CCCCC", lookup=False)
    assert "입체중심을 가지지 않습니다" in r.stereo_description
    assert not I.has_unassigned_stereocenter(r.mol)

def test_stereo_unassigned():
    # 2-부탄올 — 입체중심 1개, 미지정
    r = I.identify("CCC(O)C", lookup=False)
    assert "지정되어 있지 않습니다" in r.stereo_description
    assert I.has_unassigned_stereocenter(r.mol)
    assert any("입체중심" in w for w in r.warnings)

def test_stereo_assigned():
    r = I.identify("CC[C@H](O)C", lookup=False)
    assert "지정되어 있습니다" in r.stereo_description
    assert not I.has_unassigned_stereocenter(r.mol)

def test_qprf_section1_no_info():
    """값이 없는 칸은 빈칸이 아니라 No Information — 켐토피아 실물 방식"""
    r = I.identify("CCCCC", lookup=False)
    s = r.qprf_section1()
    assert s["1.1_CAS번호"] == "No Information"
    assert s["1.2_기존화학물질번호"] == "No Information"   # DB 연계 지점
    assert s["1.5d_기타구조표현"] == "No Information"
    assert s["1.4_화학식"] == "C5H12"

def test_bad_cas_warning():
    r = I.identify("CCCCC", lookup=False, known_cas="80-05-8")
    assert any("체크디짓" in w for w in r.warnings)

def test_svg_and_png():
    r = I.identify("CC(C)(c1ccc(O)cc1)c1ccc(O)cc1", lookup=False)
    svg = I.structure_svg(r.mol)
    assert svg.lstrip().startswith("<?xml") or "<svg" in svg
    png = I.structure_png(r.mol)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"

def test_highlight():
    r = I.identify("CC(C)(c1ccc(O)cc1)c1ccc(O)cc1", lookup=False)
    oh = [a.GetIdx() for a in r.mol.GetAtoms() if a.GetSymbol() == "O"]
    assert len(oh) == 2
    assert "<svg" in I.structure_svg(r.mol, highlight_atoms=oh)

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
