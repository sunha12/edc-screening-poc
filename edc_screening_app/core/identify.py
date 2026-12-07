# -*- coding: utf-8 -*-
"""물질 식별정보 생성 — QPRF 1장(물질)을 채운다.

담당 범위
---------
QPRF 1.1 CAS 번호 · 1.2 기존 화학물질 번호 · 1.3 화학물질 명 ·
1.4 화학식 · 1.5 구조 코드(가~마) 전체.

Descriptor·fingerprint 계산은 featurize.py, 예측은 predict.py,
적용범위 판정은 ad.py 담당. 이 모듈은 식별과 검증만 한다.

설계 메모
---------
* 구조 이미지는 RDKit이 **우리가 파싱한 Mol 객체에서** 직접 그린다.
  PubChem 이미지를 받아오면 PubChem이 가진 구조를 그리는 것이므로
  "입력이 제대로 인식됐는지" 검증하는 목적에 맞지 않는다.
* 1.5.마 입체화학 특성은 boolean이 아니라 **문장**으로 만든다.
  켐토피아·ProtoPRED 실물 모두 서술형으로 기재한다.
* 1.2 기존 화학물질 번호(KE번호)는 켐토피아 DB 연계 지점이다.
  현재는 "No Information"으로 두고 연계 시 채운다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

from . import pubchem

RDLogger.DisableLog("rdApp.*")  # 파싱 실패는 우리가 직접 처리한다

NO_INFO = "No Information"

# ---------------------------------------------------------------- 결과 객체
@dataclass
class Identity:
    """QPRF 1장 + 화면 표시용 부가 정보."""

    ok: bool
    raw_input: str
    input_type: str

    # QPRF 1장
    cas: Optional[str] = None
    existing_chem_no: str = NO_INFO          # 1.2 · 켐토피아 DB 연계 지점
    chemical_name: Optional[str] = None
    formula: Optional[str] = None
    smiles: Optional[str] = None             # 1.5.가 Canonical
    inchi: Optional[str] = None              # 1.5.나
    inchikey: Optional[str] = None           # 1.5.다
    other_representation: str = NO_INFO      # 1.5.라
    stereo_description: Optional[str] = None  # 1.5.마

    # 부가
    mol_weight: Optional[float] = None
    n_atoms: Optional[int] = None
    n_heavy_atoms: Optional[int] = None
    n_rings: Optional[int] = None
    pubchem_cid: Optional[int] = None

    mol: Optional[Chem.Mol] = field(default=None, repr=False)
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)

    # ------------------------------------------------------------ 출력 변환
    def qprf_section1(self) -> dict[str, str]:
        """QPRF 1장 템플릿에 그대로 넣을 수 있는 형태.

        값이 없는 칸은 빈칸이 아니라 "No Information"을 넣는다.
        켐토피아 실물이 그 방식이다.
        """
        def v(x: object) -> str:
            return NO_INFO if x in (None, "") else str(x)

        return {
            "1.1_CAS번호": v(self.cas),
            "1.2_기존화학물질번호": self.existing_chem_no,
            "1.3_화학물질명": v(self.chemical_name),
            "1.4_화학식": v(self.formula),
            "1.5a_SMILES": v(self.smiles),
            "1.5b_InChI": v(self.inchi),
            "1.5c_InChIKey": v(self.inchikey),
            "1.5d_기타구조표현": self.other_representation,
            "1.5e_입체화학특성": v(self.stereo_description),
        }


# ---------------------------------------------------------------- 입체화학
def stereo_description(mol: Chem.Mol) -> str:
    """QPRF 1.5.마 — 입체화학 특성을 문장으로.

    세 갈래로 나뉜다.
      1) 입체중심 없음
      2) 입체중심은 있으나 SMILES에 미지정  ← 예측 불확실성 요인
      3) 입체화학이 지정되어 있음
    """
    centers = Chem.FindMolChiralCenters(
        mol, includeUnassigned=True, useLegacyImplementation=False
    )
    if not centers:
        return "SMILES에 입체화학 정보가 없으며, 해당 물질은 입체중심을 가지지 않습니다."

    unassigned = [c for c in centers if c[1] == "?"]
    if unassigned:
        return (
            f"해당 물질은 입체중심 {len(centers)}개를 가지나 그중 {len(unassigned)}개가 "
            f"SMILES에 지정되어 있지 않습니다. 라세미 혼합물이거나 입체화학이 "
            f"확정되지 않은 물질일 수 있으며, 이는 예측 불확실성 요인입니다."
        )

    spec = ", ".join(f"원자 {idx}: ({tag})" for idx, tag in centers)
    return f"SMILES에 입체화학 정보가 지정되어 있습니다 — {spec}"


def has_unassigned_stereocenter(mol: Chem.Mol) -> bool:
    """입체중심이 있으나 미지정인지. QPRF 3.4 불확실성 항목에 쓴다."""
    centers = Chem.FindMolChiralCenters(
        mol, includeUnassigned=True, useLegacyImplementation=False
    )
    return any(c[1] == "?" for c in centers)


# ---------------------------------------------------------------- 구조 이미지
def structure_svg(
    mol: Chem.Mol,
    size: tuple[int, int] = (340, 260),
    highlight_atoms: Optional[Iterable[int]] = None,
    transparent: bool = True,
) -> str:
    """구조 이미지 SVG 문자열.

    보고서용 기본 포맷. 벡터이므로 HTML→PDF 변환에서 선명하게 남는다.
    highlight_atoms로 특정 원자를 강조할 수 있다 — 구조 Flag(페놀성 OH 등)나
    SHAP 상위 기여 부분구조를 표시할 때 쓴다.
    """
    d = rdMolDraw2D.MolDraw2DSVG(size[0], size[1])
    opts = d.drawOptions()
    if transparent:
        opts.clearBackground = False
    # 원소별 색(CPK · 산소 빨강 · 질소 파랑)을 끄고 전부 검정으로 그린다.
    #
    # 화학 쪽에서는 당연한 약속이지만, 발표 청중에 비전공자가 섞이면
    # 빨간 OH 를 **「여기가 문제인 부분」** 으로 읽는다. 등급 띠·판정
    # 배지에서 이미 빨강을 「위험」 뜻으로 쓰고 있어 같은 화면 안에서
    # 두 의미가 겹친다. 색을 지우면 그 충돌이 없어진다.
    opts.useBWAtomPalette()
    rdMolDraw2D.PrepareAndDrawMolecule(
        d, mol, highlightAtoms=list(highlight_atoms or [])
    )
    d.FinishDrawing()
    return d.GetDrawingText()


def structure_png(
    mol: Chem.Mol,
    size: tuple[int, int] = (340, 260),
    highlight_atoms: Optional[Iterable[int]] = None,
) -> bytes:
    """구조 이미지 PNG 바이트. Streamlit st.image()에 그대로 넣는다.

    Cairo 없이 빌드된 RDKit에서는 PIL 경로로 대체한다.
    """
    try:
        d = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
        rdMolDraw2D.PrepareAndDrawMolecule(
            d, mol, highlightAtoms=list(highlight_atoms or [])
        )
        d.FinishDrawing()
        return d.GetDrawingText()
    except Exception:  # noqa: BLE001 — Cairo 미지원 빌드 대응
        import io

        from rdkit.Chem import Draw

        buf = io.BytesIO()
        Draw.MolToImage(mol, size=size).save(buf, format="PNG")
        return buf.getvalue()


# ---------------------------------------------------------------- 파싱
def _mol_from(query: str, input_type: str) -> tuple[Optional[Chem.Mol], Optional[str]]:
    """입력을 Mol로. 실패 시 (None, 사유)."""
    q = query.strip()
    if not q:
        return None, "입력이 비어 있습니다"

    if input_type == "smiles":
        mol = Chem.MolFromSmiles(q)
        return (mol, None) if mol else (None, "SMILES를 해석할 수 없습니다")

    if input_type == "molblock":
        mol = Chem.MolFromMolBlock(q)
        return (mol, None) if mol else (None, "MOL 블록을 해석할 수 없습니다")

    if input_type in ("cas", "name"):
        if input_type == "cas" and not pubchem.is_valid_cas(q):
            return None, "CAS 번호 형식이 아니거나 체크디짓이 맞지 않습니다"

        try:
            hit = pubchem.name_to_smiles(q)
        except pubchem.PubChemUnavailable as e:
            # 미등록과 반드시 구분한다 — 이쪽은 나중에 다시 시도하면 된다
            return None, (
                f"PubChem 조회가 일시적으로 불가합니다 ({e}). "
                f"잠시 후 다시 시도하거나 SMILES를 직접 입력하십시오."
            )
        if hit is None:
            return None, "PubChem에 등록되지 않은 물질입니다"
        mol = Chem.MolFromSmiles(hit["smiles"])
        if mol is None:
            return None, "PubChem이 돌려준 SMILES를 해석할 수 없습니다"
        mol.SetProp("_pubchem_cid", str(hit["cid"]))
        if hit.get("title"):
            mol.SetProp("_pubchem_title", hit["title"])
        return mol, None

    return None, f"지원하지 않는 입력 형식입니다: {input_type}"


# ---------------------------------------------------------------- 메인
def identify(
    query: str,
    input_type: str = "smiles",
    lookup: bool = True,
    known_cas: Optional[str] = None,
    known_name: Optional[str] = None,
) -> Identity:
    """물질 하나의 식별정보를 생성한다.

    Parameters
    ----------
    query : 입력값
    input_type : "smiles" | "cas" | "name" | "molblock"
    lookup : PubChem 조회 허용 여부. False면 완전 오프라인으로 동작한다.
    known_cas, known_name : 사용자가 이미 제공한 값. PubChem 조회 결과보다 우선한다.
    """
    mol, err = _mol_from(query, input_type)
    if mol is None:
        return Identity(ok=False, raw_input=query, input_type=input_type, error=err)

    ident = Identity(
        ok=True,
        raw_input=query,
        input_type=input_type,
        mol=mol,
        formula=rdMolDescriptors.CalcMolFormula(mol),
        smiles=Chem.MolToSmiles(mol),
        inchi=Chem.MolToInchi(mol),
        inchikey=Chem.MolToInchiKey(mol),
        stereo_description=stereo_description(mol),
        mol_weight=round(Descriptors.MolWt(mol), 2),
        n_atoms=mol.GetNumAtoms(),
        n_heavy_atoms=mol.GetNumHeavyAtoms(),
        n_rings=rdMolDescriptors.CalcNumRings(mol),
        cas=known_cas,
        chemical_name=known_name,
    )

    if mol.HasProp("_pubchem_cid"):
        ident.pubchem_cid = int(mol.GetProp("_pubchem_cid"))
    if ident.chemical_name is None and mol.HasProp("_pubchem_title"):
        ident.chemical_name = mol.GetProp("_pubchem_title")

    if known_cas and not pubchem.is_valid_cas(known_cas):
        ident.warnings.append(
            f"입력된 CAS '{known_cas}'의 체크디짓이 맞지 않습니다. 오기 가능성이 있습니다."
        )

    # 비어 있는 칸만 PubChem으로 보완한다.
    # 보완 실패는 치명적이지 않다 — QPRF 1장의 나머지는 RDKit만으로 완성되므로
    # CAS·물질명을 No Information으로 두고 진행한다.
    if lookup and (ident.cas is None or ident.chemical_name is None):
        try:
            info = pubchem.smiles_to_info(ident.smiles)
        except pubchem.PubChemUnavailable as e:
            info = None
            ident.warnings.append(
                f"PubChem 조회가 일시적으로 불가합니다 ({e}). "
                f"CAS와 물질명은 No Information으로 기재됩니다."
            )
        if info:
            ident.pubchem_cid = ident.pubchem_cid or info.get("cid")
            if ident.chemical_name is None:
                ident.chemical_name = info.get("title")
            if ident.cas is None and info.get("cas"):
                ident.cas = info["cas"]
                cands = pubchem.all_valid_cas(info["cid"])
                if len(cands) > 1:
                    ident.warnings.append(
                        f"유효한 CAS가 {len(cands)}개 조회되었습니다 "
                        f"({', '.join(cands[:4])}...). 대표값을 확인하십시오."
                    )
        elif info is None and not ident.warnings:
            ident.warnings.append(
                "PubChem에서 이 구조를 찾지 못했습니다. "
                "CAS와 물질명은 No Information으로 기재됩니다."
            )

    if has_unassigned_stereocenter(mol):
        ident.warnings.append(
            "입체중심이 SMILES에 지정되지 않았습니다. 예측 불확실성 요인으로 기록됩니다."
        )

    if input_type in ("cas", "name"):
        ident.warnings.append(
            "조회로 구조를 확보했습니다. 구조 이미지로 대상 물질이 맞는지 확인하십시오."
        )

    return ident
