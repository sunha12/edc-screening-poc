# -*- coding: utf-8 -*-
"""외부자료 연계 — EPA CompTox(CTX) · ECHA

두 자료는 성격이 다르다.

  EPA CompTox   API 로 그때그때 조회한다. 키가 있어야 하고, 키는 이
                파일이 아니라 `model/.env` 에 둔다. 화면에서 바꿀 수 있다.
  ECHA          기관이 평가를 끝낸 건을 **사람이 받아 적는** 자료다.
                API 가 없어 엑셀로 올린다.

ECHA 엑셀을 올리면 여기서 뒷일을 한다 — CAS 로 구조를 찾고(CTX), 구조에서
InChIKey 를 만들고, Tox21 참조표와 맞춰 실측 라벨을 붙인 뒤, 모델 대조가
쓰는 `echa_tox21.csv` 를 다시 쓴다. 사람이 적는 칸은 여덟 개뿐이고
나머지는 전부 여기서 채운다.

**덮어쓰기 전에 반드시 백업한다.** 손으로 모은 자료라 잘못 올리면 되돌릴
길이 없다.
"""
from __future__ import annotations

import csv
import datetime as _dt
import functools
import io
import json
import pathlib
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

_HERE = pathlib.Path(__file__).resolve().parent
_LEGACY = _HERE.parents[1] / "edc_screening_app"
ENV_PATH = _HERE / ".env"
ECHA_PATH = _LEGACY / "models" / "echa_tox21.csv"
EPA_PATH = _LEGACY / "models" / "epa_er_ar.json"
TOX21_PATH = _LEGACY / "data" / "tox21_reference.parquet"
BACKUP_DIR = _LEGACY / "models" / "_외부자료_백업"

#: CTX 는 메일에 적힌 `api-ccte.epa.gov` 가 아니라 이 주소에서 동작한다.
#: 그 호스트는 DNS 에 없다 (2026-12-02 확인).
CTX_BASE = "https://comptox.epa.gov/ctx-api"

#: 사람이 ECHA 에서 받아 적는 칸. 양식에 이 여덟 개만 둔다.
ECHA_COLS = ["substance", "cas", "ec", "HH_label",
             "HH_ED", "HH_not", "HH_inc", "ENV_ED"]
#: 올린 뒤 이 모듈이 채우는 칸.
NR7 = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
       "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma"]
SR5 = ["SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]
DERIVED = ["inchikey", "k14", "tox21_matched", "smiles"] + NR7 + SR5
ALL_COLS = ECHA_COLS[:8] + DERIVED

#: 인체 건강 결론. 이 셋 말고는 받지 않는다 — 오타가 들어가면 대조에서
#: 조용히 빠져 「결론 전」으로 세어진다.
HH_LABELS = {"ED_HH": "내분비계 교란물질로 판정",
             "not_ED": "교란물질이 아님",
             "inconclusive": "결론 전"}


# ---------------------------------------------------------------- API 키
def read_key() -> str:
    if not ENV_PATH.exists():
        return ""
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        if line.startswith("CTX_API_KEY="):
            return line.split("=", 1)[1].strip()
    return ""


def write_key(key: str) -> None:
    """키만 바꾼다. 같은 파일의 다른 줄은 건드리지 않는다."""
    key = key.strip()
    lines: list[str] = []
    if ENV_PATH.exists():
        lines = [x for x in ENV_PATH.read_text(encoding="utf-8").splitlines()
                 if not x.startswith("CTX_API_KEY=")]
    lines.append(f"CTX_API_KEY={key}")
    ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        ENV_PATH.chmod(0o600)
    except OSError:
        pass
    _ctx_cached.cache_clear()


def mask(key: str) -> str:
    """화면에 보여 줄 모양. 앞뒤만 남긴다 — 어느 키인지는 알아볼 수 있다."""
    if not key:
        return ""
    if len(key) <= 12:
        return key[:2] + "…"
    return f"{key[:8]}…{key[-4:]}"


# ---------------------------------------------------------------- CTX 조회
def ctx_get(path: str, timeout: int = 30) -> Any:
    key = read_key()
    if not key:
        raise RuntimeError("API 키가 등록되지 않았습니다.")
    req = urllib.request.Request(
        CTX_BASE + path,
        headers={"x-api-key": key, "accept": "application/json",
                 "User-Agent": "EDC-Screening/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        return json.loads(fh.read().decode("utf-8"))


@functools.lru_cache(maxsize=4096)
def _ctx_cached(value: str) -> Optional[dict]:
    """CAS·InChIKey 하나를 물질로 바꾼다. 같은 값은 다시 묻지 않는다."""
    try:
        rows = ctx_get("/chemical/search/equal/" + urllib.parse.quote(value))
    except Exception:  # noqa: BLE001 — 못 찾아도 나머지 행은 처리한다
        return None
    for r in rows or []:
        if r.get("dtxsid"):
            return {"dtxsid": r.get("dtxsid"), "smiles": r.get("smiles"),
                    "name": r.get("preferredName"), "casrn": r.get("casrn")}
    return None


def check_key() -> dict:
    """키가 살아 있는지 실제로 한 번 불러 본다."""
    if not read_key():
        return {"ok": False, "message": "API 키가 등록되지 않았습니다."}
    try:
        rows = ctx_get("/chemical/search/equal/80-05-7", timeout=20)
    except urllib.error.HTTPError as e:
        msg = ("키가 거부되었습니다 (401)." if e.code == 401
               else f"조회에 실패했습니다 (HTTP {e.code}).")
        return {"ok": False, "message": msg}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "message": f"연결할 수 없습니다 · {e}"}
    name = (rows or [{}])[0].get("preferredName")
    return {"ok": True,
            "message": f"정상 · 시험 조회로 {name or '물질'} 을 찾았습니다."}


# ---------------------------------------------------------------- 현재 상태
def _file_info(p: pathlib.Path) -> dict:
    if not p.exists():
        return {"exists": False}
    st = p.stat()
    return {"exists": True, "sizeKb": round(st.st_size / 1024, 1),
            "updatedAt": _dt.datetime.fromtimestamp(st.st_mtime)
            .strftime("%Y-%m-%d %H:%M")}


def echa_summary() -> dict:
    info = _file_info(ECHA_PATH)
    if not info.get("exists"):
        return {**info, "rows": 0}
    counts: dict[str, int] = {}
    env = structure = 0
    with ECHA_PATH.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        lab = (r.get("HH_label") or "").strip() or "(빈칸)"
        counts[lab] = counts.get(lab, 0) + 1
        if (r.get("ENV_ED") or "").strip() == "1":
            env += 1
        if (r.get("smiles") or "").strip():
            structure += 1
    return {**info, "rows": len(rows), "byLabel": counts,
            "envED": env, "withStructure": structure}


def status() -> dict:
    key = read_key()
    epa = _file_info(EPA_PATH)
    # 물질 수는 `substances` 안을 센다. 파일 전체를 세면 머리 항목이
    # 나와 8,180건짜리 자료가 화면에 「5건」으로 뜬다.
    #
    # `builtAt`·`assays` 는 CTX API 로 만든 참조표에만 있다. 화면이
    # 「언제 받았고 무엇을 받았는지」를 적는 데 쓴다.
    epa_source = epa_built = None
    epa_assays: dict = {}
    try:
        _epa = json.loads(EPA_PATH.read_text(encoding="utf-8"))
        epa_rows = len(_epa.get("substances") or {})
        epa_source = _epa.get("source")
        epa_built = _epa.get("builtAt")
        a = _epa.get("assays") or {}
        if a:
            epa_assays = {"total": a.get("total"), "er": a.get("er"),
                          "ar": a.get("ar"),
                          "names": (a.get("names") or [])[:40]}
    except Exception:  # noqa: BLE001
        epa_rows = 0
    backups = sorted((p.name for p in BACKUP_DIR.glob("echa_tox21_*.csv")),
                     reverse=True)[:5] if BACKUP_DIR.exists() else []
    return {
        "ctx": {
            "base": CTX_BASE,
            "hasKey": bool(key),
            "keyMasked": mask(key),
        },
        "echa": echa_summary(),
        "epa": {**epa, "rows": epa_rows, "source": epa_source,
                "builtAt": epa_built, "assays": epa_assays},
        "backups": backups,
        "columns": {"filled": ECHA_COLS, "derived": DERIVED},
        "labels": HH_LABELS,
    }


# ---------------------------------------------------------------- 양식
def template_xlsx() -> bytes:
    """받아 적을 칸만 있는 빈 양식. 예시 한 줄을 넣어 둔다."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "ECHA"
    head = ["물질명", "CAS 번호", "EC 번호", "인체건강 결론",
            "ED 평가 수", "비ED 평가 수", "결론전 평가 수", "환경 교란 우려"]
    ws.append(head)
    ws.append(ECHA_COLS)
    ws.append(["Bisphenol A", "80-05-7", "201-245-8", "ED_HH", 1, 0, 0, 1])

    fill = PatternFill("solid", fgColor="1F3864")
    sub = PatternFill("solid", fgColor="E8ECF5")
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF", name="맑은 고딕")
        c.fill = fill
        c.alignment = Alignment(horizontal="center", vertical="center")
    for c in ws[2]:
        c.font = Font(bold=True, color="1F3864", name="Consolas", size=9)
        c.fill = sub
        c.alignment = Alignment(horizontal="center")
    for c in ws[3]:
        c.font = Font(color="8A8A8A", italic=True, name="맑은 고딕")

    dv = DataValidation(type="list",
                        formula1='"ED_HH,not_ED,inconclusive"', allow_blank=False)
    ws.add_data_validation(dv)
    dv.add("D3:D1000")
    dv2 = DataValidation(type="list", formula1='"0,1"', allow_blank=True)
    ws.add_data_validation(dv2)
    dv2.add("H3:H1000")

    for col, w in zip("ABCDEFGH", (34, 15, 14, 17, 13, 15, 16, 16)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A3"

    doc = wb.create_sheet("작성 안내")
    for row in [
        ["이 양식에 무엇을 적는가"],
        [""],
        ["ECHA 의 Endocrine disruptor assessment 에서 물질 한 건을 한 줄로 옮겨 적습니다."],
        ["2행의 영문 머리글은 시스템이 읽는 이름이므로 지우거나 바꾸지 마십시오."],
        ["3행은 예시입니다. 지우고 쓰시거나 아래에 이어서 적으시면 됩니다."],
        [""],
        ["칸 설명"],
        ["substance", "물질명. ECHA 에 적힌 이름 그대로."],
        ["cas", "CAS 번호. 이 값으로 구조를 찾으므로 되도록 채워 주십시오."],
        ["ec", "EC 번호. 없으면 비워 두십시오."],
        ["HH_label", "인체건강 결론. ED_HH · not_ED · inconclusive 셋 중 하나."],
        ["HH_ED", "ED 로 본 평가 건수."],
        ["HH_not", "ED 가 아니라고 본 평가 건수."],
        ["HH_inc", "결론을 내지 않은 평가 건수."],
        ["ENV_ED", "환경 쪽 교란 우려가 있으면 1, 없으면 0."],
        [""],
        ["올리면 시스템이 채우는 것"],
        ["구조", "CAS 로 EPA CompTox 를 조회해 SMILES 를 찾습니다."],
        ["InChIKey", "찾은 구조에서 계산합니다."],
        ["Tox21 실측 라벨", "학습 참조표(7,039건)와 맞춰 수용체 7종의 실측값을 붙입니다."],
        [""],
        ["주의"],
        ["올리면 기존 자료를 통째로 바꿉니다. 일부만 더하는 방식이 아닙니다."],
        ["바꾸기 전 자동으로 백업하며, 백업 목록은 화면에서 볼 수 있습니다."],
    ]:
        doc.append(row)
    doc.column_dimensions["A"].width = 20
    doc.column_dimensions["B"].width = 78
    doc["A1"].font = Font(bold=True, size=13, color="1F3864")
    for r in (7, 17, 22):
        doc.cell(row=r, column=1).font = Font(bold=True, color="1F3864")

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------- 등록
def _read_rows(data: bytes, filename: str) -> list[dict]:
    """엑셀이든 CSV 든 같은 모양의 행 목록으로 만든다.

    머리글은 **영문 이름이 적힌 줄**을 찾아 쓴다. 양식 1행은 한글
    설명이라 그대로 읽으면 열 이름이 어긋난다.
    """
    name = (filename or "").lower()
    if name.endswith((".xlsx", ".xlsm")):
        from openpyxl import load_workbook
        wb = load_workbook(io.BytesIO(data), data_only=True)
        ws = wb["ECHA"] if "ECHA" in wb.sheetnames else wb.worksheets[0]
        grid = [[("" if c is None else str(c).strip()) for c in row]
                for row in ws.iter_rows(values_only=True)]
    else:
        text = data.decode("utf-8-sig", errors="replace")
        grid = [r for r in csv.reader(io.StringIO(text))]

    hi = None
    for i, row in enumerate(grid[:10]):
        low = [str(c).strip() for c in row]
        if "substance" in low and "HH_label" in low:
            hi = i
            break
    if hi is None:
        raise ValueError(
            "머리글 줄을 찾지 못했습니다. substance · HH_label 이 적힌 줄이 "
            "있어야 합니다 — 양식을 내려받아 쓰십시오.")
    head = [str(c).strip() for c in grid[hi]]
    out = []
    for row in grid[hi + 1:]:
        d = {h: (str(row[j]).strip() if j < len(row) and row[j] is not None else "")
             for j, h in enumerate(head) if h}
        if any(d.get(c) for c in ("substance", "cas")):
            out.append(d)
    return out


def _canon(smiles: str) -> tuple[Optional[str], Optional[str]]:
    """SMILES → (정규 SMILES, InChIKey)."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None, None
    try:
        return Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol)
    except Exception:  # noqa: BLE001
        return Chem.MolToSmiles(mol), None


@functools.lru_cache(maxsize=1)
def _tox21_index() -> dict:
    """InChIKey 앞 14자 → 수용체 7종 실측값.

    앞 14자(골격)로 맞추는 이유는 뒤쪽이 입체·염 표기라 같은 물질인데
    표기만 다른 건을 놓치기 때문이다. 기존 표와 같은 기준이다.

    키는 **구조에서 직접 계산한다.** 참조표의 `inchikey` 열은 원자료가
    공개하지 않아 `HASH_…` 자리표시자로 채워져 있다 (7,039행 전부). 그
    열을 그대로 쓰면 색인이 빈 채로 만들어져 Tox21 대조가 늘 0건이 된다.

    `itertuples` 로 돌지 않는다. 수용체 열 이름에 붙임표가 있어 파이썬
    식별자가 아니고, pandas 가 `_2`·`_3` 같은 **자리 이름**으로 바꿔
    버린다. `getattr(r, "NR_AR")` 은 그래서 늘 비어 나온다.
    """
    import pandas as pd
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    df = pd.read_parquet(TOX21_PATH, columns=["smiles_canonical"] + NR7)
    idx: dict[str, dict] = {}
    for rec in df.to_dict("records"):
        smi = str(rec.get("smiles_canonical") or "")
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            continue
        try:
            key = Chem.MolToInchiKey(mol)
        except Exception:  # noqa: BLE001 — 한 건 못 만들어도 나머지는 쓴다
            continue
        if not key:
            continue
        idx.setdefault(key[:14], {
            "smiles": smi,
            **{c: rec.get(c) for c in NR7},
        })
    return idx


def _num(v) -> str:
    """Tox21 라벨 표기. 미측정(-1)과 결측은 빈칸으로 둔다."""
    if v is None or v != v:
        return ""
    try:
        iv = int(v)
    except (TypeError, ValueError):
        return ""
    return "" if iv < 0 else f"{float(iv):.1f}"


def _backup_now() -> pathlib.Path:
    """지금의 ECHA 표를 백업한다. **이미 있는 백업을 덮지 않는다.**

    이름이 초 단위라 한 초 안에 두 번 백업하면 부딪친다. 손으로 모은
    자료라 한 벌이라도 잃으면 되돌릴 길이 없어, 부딪치면 뒤에 번호를
    붙여 따로 남긴다.
    """
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = BACKUP_DIR / f"echa_tox21_{stamp}.csv"
    n = 1
    while dst.exists():
        dst = BACKUP_DIR / f"echa_tox21_{stamp}_{n}.csv"
        n += 1
    shutil.copy2(ECHA_PATH, dst)
    return dst


def ingest(data: bytes, filename: str, use_ctx: bool = True) -> dict:
    """올린 엑셀로 ECHA 참조표를 다시 만든다.

    되돌릴 수 있게 **먼저 백업**하고, 다 만든 뒤에 한 번에 바꾼다.
    중간에 실패하면 원래 파일이 그대로 남는다.
    """
    rows = _read_rows(data, filename)
    if not rows:
        raise ValueError("읽을 행이 없습니다.")

    bad = sorted({r.get("HH_label", "") for r in rows} - set(HH_LABELS))
    if bad:
        raise ValueError(
            "인체건강 결론에 쓸 수 없는 값이 있습니다 · "
            + ", ".join(repr(b) for b in bad if b is not None)
            + " — ED_HH · not_ED · inconclusive 중 하나여야 합니다.")

    idx = _tox21_index()
    out, found, matched, missing = [], 0, 0, []
    for r in rows:
        rec = {c: r.get(c, "") for c in ECHA_COLS}
        smi = (r.get("smiles") or "").strip()
        if not smi and use_ctx and rec.get("cas"):
            hit = _ctx_cached(rec["cas"])
            if hit and hit.get("smiles"):
                smi = hit["smiles"]
        canon, key = _canon(smi) if smi else (None, None)
        if canon:
            found += 1
        else:
            missing.append(rec.get("substance") or rec.get("cas") or "?")
        k14 = (key or "")[:14]
        hit = idx.get(k14) if k14 else None
        if hit:
            matched += 1
        rec.update({
            "inchikey": key or "", "k14": k14,
            "tox21_matched": "1" if hit else "0",
            "smiles": canon or "",
            **{c: _num(hit.get(c)) if hit else "" for c in NR7},
            # 참조표에 스트레스 반응 5종이 없어 비워 둔다. 기존 표의
            # 열 구성을 지키려고 칸만 남긴다.
            **{c: "" for c in SR5},
        })
        out.append(rec)

    backup = _backup_now() if ECHA_PATH.exists() else None

    tmp = ECHA_PATH.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ALL_COLS)
        w.writeheader()
        w.writerows(out)
    tmp.replace(ECHA_PATH)

    counts: dict[str, int] = {}
    for r in out:
        counts[r["HH_label"]] = counts.get(r["HH_label"], 0) + 1
    return {
        "rows": len(out),
        "structureFound": found,
        "structureMissing": len(out) - found,
        "missingNames": missing[:12],
        "tox21Matched": matched,
        "byLabel": counts,
        "backup": backup.name if backup else None,
        "usedCtx": bool(use_ctx and read_key()),
    }


def restore(name: str) -> dict:
    """백업 하나를 되돌린다. 되돌리기 직전 상태도 백업해 둔다.

    되돌릴 내용을 **먼저 읽어 둔다.** 직전 상태를 백업하는 쪽을 먼저
    하면, 그 이름이 되돌릴 백업과 같아질 때 되돌릴 파일을 현재 파일로
    덮어쓰게 된다 — 이름이 초 단위라 등록 직후에 되돌리면 실제로
    부딪친다. 그러면 되돌리기가 아무 일도 하지 않고 백업만 사라진다.
    """
    if not re.fullmatch(r"echa_tox21_\d{8}_\d{6}(_\d+)?\.csv", name or ""):
        raise ValueError("백업 이름이 올바르지 않습니다.")
    src = BACKUP_DIR / name
    if not src.exists():
        raise ValueError("그 백업이 없습니다.")
    data = src.read_bytes()
    if ECHA_PATH.exists():
        _backup_now()
    tmp = ECHA_PATH.with_suffix(".csv.tmp")
    tmp.write_bytes(data)
    tmp.replace(ECHA_PATH)
    return {"restored": name, **echa_summary()}
