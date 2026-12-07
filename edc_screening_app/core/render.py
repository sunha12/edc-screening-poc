# -*- coding: utf-8 -*-
"""보고서 렌더링 — QPRF · Screening Report

두 문서는 단위가 다르다(기획서 03장).
  QPRF             : 예측 1개 · 켐토피아 한글 양식 · 선택 생성
  Screening Report : 물질 1개 · 우리 자체 양식 · 전건 자동

같은 Assessment 객체를 서로 다른 템플릿에 넣는 구조이므로
자동 채움 로직을 공유한다.
"""
from __future__ import annotations

import datetime as _dt
import pathlib
import subprocess
from dataclasses import dataclass, field
from typing import Optional

from jinja2 import Environment, FileSystemLoader, select_autoescape

from . import identify as _id
from .schema import Assessment

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_TEMPLATES = _ROOT / "templates"

_env = Environment(
    loader=FileSystemLoader(str(_TEMPLATES), encoding="utf-8"),
    autoescape=select_autoescape(["html"]),
    trim_blocks=True,
    lstrip_blocks=True,
)

INPUT_TYPE_KO = {
    "smiles": "SMILES",
    "cas": "CAS 번호 (PubChem 조회로 구조 확보)",
    "name": "물질명 (PubChem 조회로 구조 확보)",
    "molblock": "MOL 파일",
}


# ---------------------------------------------------------------- 작성자 정보
@dataclass
class AuthorInfo:
    """컨설턴트가 입력하는 칸. 자동 생성하지 않는다.

    특히 conclusion(QPRF 4.4 결론)은 규제 맥락을 고려한 사람의 판단이므로
    모델이 대신 쓰면 "규제 판정을 대체하지 않는다"는 전제와 모순된다.
    """

    organization: str = "(주) 켐토피아"
    address: str = "서울 구로구 디지털로 33길 48 대륭포스트타워 7차"
    person: Optional[str] = None
    client: Optional[str] = None
    date: str = field(default_factory=lambda: _dt.date.today().isoformat())
    regulatory_purpose: Optional[str] = None
    conclusion: Optional[str] = None


# ---------------------------------------------------------------- 게이지 바
def build_gauges(
    values: dict[str, float],
    stats: dict[str, dict[str, float]],
    labels: Optional[dict[str, str]] = None,
) -> list[dict]:
    """물리화학 특성을 학습셋 분포 위 위치로 환산한다.

    "logP 6"이라는 숫자만으로는 높낮이를 알 수 없다. 전체 분포 스케일
    위에 위치를 찍어주면 비전문가도 즉시 판단할 수 있다.
    CompTox Dashboard의 PhysChem 게이지 바 패턴.
    """
    labels = labels or {}
    out = []
    for key, val in values.items():
        st = stats.get(key)
        if not st:
            continue
        lo, hi = float(st["min"]), float(st["max"])
        span = hi - lo
        pct = 50.0 if span <= 0 else (val - lo) / span * 100.0
        out.append(
            {
                "label": labels.get(key, key),
                "value": round(val, 2),
                "min": round(lo, 2),
                "max": round(hi, 2),
                "pct": round(min(max(pct, 0.0), 100.0), 1),
                "out_of_range": not (lo <= val <= hi),
            }
        )
    return out


# ---------------------------------------------------------------- 공통 컨텍스트
def _n_descriptors() -> int:
    """Leverage 공간의 차원 수 (QPRF 3.3 의 3p/n 에서 p)."""
    try:
        from . import ad as _ad  # noqa: PLC0415 — 순환 import 를 피해 늦게 부른다
        return len(_ad.load_reference().columns)
    except Exception:  # noqa: BLE001 — 참조표가 없어도 문서는 나와야 한다
        return 0


def _base_context(a: Assessment, author: AuthorInfo, **extra) -> dict:
    ident = a.identity
    ctx = {
        "a": a,
        "author": author,
        "s1": ident.qprf_section1(),
        "structure_svg": _id.structure_svg(ident.mol, size=(300, 230)),
        "input_type_ko": INPUT_TYPE_KO.get(ident.input_type, ident.input_type),
        "endpoint_title": (
            "Computed Probability of EDC-relevant Nuclear Receptor Activity (Tox21)"
        ),
        # Leverage 를 재는 공간의 차원 수. 참조표가 곧 그 공간이므로
        # 거기서 읽는다 — 숫자를 여기 적어 두면 모델을 바꿨을 때 어긋난다
        # (실제로 12개로 줄인 뒤에도 18 이 남아 있었다).
        "n_descriptors": _n_descriptors(),
        "descriptors": None,
        "analog_discussion": None,
        "mechanism": None,
        "interpretation": None,
        "recommendation": None,
        "gauges": None,
        # 판정 결과 화면이 쓰는 재료. 없으면 그 구역을 통째로 건너뛴다.
        "charts": None,
        "local_xai": None,
        "regulatory": None,
        "ad_breakdown": None,
    }
    ctx.update(extra)
    return ctx


def _auto_analog_discussion(a: Assessment) -> Optional[str]:
    """QPRF 3.3.다 유사물질 고찰 초안.

    ProtoPRED 7.4의 서술 방식을 차용한다. 컨설턴트가 수정할 초안이며
    비워두면 템플릿이 "No Consideration"을 기재한다.
    """
    if not a.analogs:
        return None
    u = a.uncertainty
    if u.analog_agreement is None or u.local_accuracy is None:
        return None
    n = len(a.analogs)
    return (
        f"제시된 유사물질 {n}건 가운데 {u.analog_agreement * 100:.0f}%가 "
        f"예측값과 동일한 실측값을 가지며, 이 유사물질들에서 계산한 모델의 "
        f"국소 정확도는 {u.local_accuracy:.2f}이다. "
        f"최근접 유사도는 {a.ad.max_similarity:.3f}이다."
    )


def _auto_interpretation(a: Assessment) -> Optional[str]:
    """QPRF 4.2 모델 결과 해석 접근 — Risk Flag 불일치 시 문구를 넣는다.

    ProtoPRED QPRF 8.3이 모델 간 결과가 모순되면 uncertain으로 본다고
    기재하는 방식을 우리 Pathway × LBD 불일치에 적용했다.
    """
    if a.withheld:
        return (
            "본 물질은 모델 적용범위를 벗어나 예측값을 제시하지 않았다. "
            "규제 목적의 판단은 전문가 검토로 대체해야 한다."
        )
    if not a.uncertainty.risk_flag_consistent:
        return (
            "Pathway 반응 신호와 LBD 결합 신호가 일치하지 않는다. "
            "규제 목적상 두 신호가 일치할 때 결과를 확정하며, 모순되는 경우 "
            "본 결과는 불확실한 것으로 간주하고 추가 검토 대상으로 분류한다."
        )
    return None


# ---------------------------------------------------------------- 렌더

def _endpoint_descriptors(endpoint: str, a: Assessment) -> list[dict]:
    """QPRF 3.2.사 · **그 endpoint 모델이 쓰는** 분자기술자와 값.

    Overall 과 디스크립터 블록이 다르다(12 / 185 / 켐토피아 18). 그래서
    Overall 표를 그대로 실으면 이 문서에는 틀린 표가 들어간다. 모델 입력을
    다시 만들어 디스크립터 구간만 떼어 쓴다 — 표준화 전 원값이다.
    """
    import math                                   # noqa: PLC0415

    from . import endpoint_features as EF         # noqa: PLC0415
    from . import featurize as F                  # noqa: PLC0415
    from . import predict_endpoints as _eps       # noqa: PLC0415

    sp = _eps.specs()[endpoint]
    blocks = list(sp["블록"])
    if not blocks or not blocks[0].startswith("D_"):
        return []                                  # 디스크립터를 안 쓰는 조합
    try:
        x = EF.build_row(a.identity.mol, sp).ravel()
    except Exception:                              # noqa: BLE001
        return []
    names = list(sp["열이름"])
    width = {"D_A": 12, "D_B": 185, "D_CT": 18}[blocks[0]]
    ko = {d.column: d.name_ko for d in F.DESCRIPTORS}
    imputed = set(getattr(a.ad, "imputed_descriptors", ()) or ())
    out = []
    for c, v in zip(names[:width], x[:width]):
        ok = isinstance(v, (int, float)) and math.isfinite(float(v))
        out.append({
            "name": f"{ko[c]} · {c}" if c in ko else c,
            "value": round(float(v), 4) if ok else "계산 불가",
            "imputed": c in imputed,
        })
    return out


def endpoint_subject(endpoint: str, a: Assessment) -> dict:
    """엔드포인트 하나를 QPRF 의 주인공으로 세울 때 쓰는 값.

    `subject` 가 있으면 템플릿 3.1·3.2·3.4 가 이 값으로 채워진다. 3.3 적용
    영역은 **Overall 모델 기준 판정을 그대로** 쓰고 템플릿이 그 사실을 적는다 —
    endpoint 모델은 입력 조합이 제각각이라 AD 참조표를 따로 만들어야 하고,
    그건 아직 없다.
    """
    from . import predict_endpoints as _eps     # noqa: PLC0415

    sp = _eps.specs()[endpoint]
    pred = next((e for e in a.endpoints if e.endpoint == endpoint), None)
    if pred is None:
        raise ValueError(f"판정 결과에 없는 endpoint · {endpoint}")
    th = sp["임계값"]
    test = (_eps._test().get(endpoint) or {}).get("merged")
    return {
        "descriptors": _endpoint_descriptors(endpoint, a),
        "endpoint": endpoint,
        "shorthand": pred.shorthand,
        "target_full": pred.target_full,
        "label": pred.label,
        "probability": float(pred.probability),
        "model_name": _eps.model_label(endpoint),
        "combo": sp["조합"], "config": sp["설정"],
        "blocks": _eps.blocks_ko(endpoint), "dim": int(sp["열수"]),
        "top_ratio": float(th["상위비율"]), "threshold": float(th["threshold"]),
        "oof_auprc": float(sp["폴드OOF"]["auprc"]),
        "oof_auroc": float(sp["폴드OOF"]["auroc"]),
        "test": test,
        "label_def": (
            f"{endpoint} Label 정의 · Tox21 {pred.target_full} 시험에서 "
            f"Active 이면 1 · 학습 {sp['학습']['n']:,}건 중 양성 "
            f"{sp['학습']['양성']:,}건({sp['학습']['양성비'] * 100:.2f}%)"),
    }


def render_qprf(a: Assessment, author: AuthorInfo, **extra) -> str:
    """켐토피아 한글 QPRF 양식 HTML.

    `subject` 를 넘기면 그 endpoint 를 주인공으로 하는 QPRF 가 된다
    (`endpoint_subject`). 넘기지 않으면 지금까지와 같은 Overall QPRF 다.
    """
    ctx = _base_context(a, author, **extra)
    ctx.setdefault("subject", None)
    if ctx["subject"]:
        # Overall 디스크립터 표가 넘어와 있으면 그 endpoint 것으로 바꾼다
        if ctx["subject"].get("descriptors"):
            ctx["descriptors"] = ctx["subject"]["descriptors"]
        ctx["endpoint_title"] = (
            f"{ctx['subject']['endpoint']} — {ctx['subject']['target_full']} "
            f"(Tox21)")
    ctx.setdefault("analog_discussion", None)
    if ctx["analog_discussion"] is None:
        ctx["analog_discussion"] = _auto_analog_discussion(a)
    if ctx["interpretation"] is None:
        ctx["interpretation"] = _auto_interpretation(a)
    return _env.get_template("qprf_ko.html").render(**ctx)


def _xai_rows(x: dict) -> tuple[float, list[tuple[str, list[dict]]]]:
    """국소 기여도를 화면과 같은 세 갈래로 끊는다.

    화면은 탭으로 갈아 끼우지만 문서에는 넘길 손이 없으므로 셋을 죽
    늘어놓는다. **자는 하나로 둔다** — 갈래마다 제 최대값으로 그리면
    갈래를 건널 때 길이의 뜻이 바뀐다.
    """
    scale = max(
        [abs(d["contribution"]) for d in x.get("descriptors", [])]
        + [abs(v["contribution"]) for v in x.get("substructures", [])]
        + [1e-9]
    )
    desc = [
        {"head": d["label"], "sub": f"{d['key']} · {d['value']}",
         "mono": False, "c": d["contribution"]}
        for d in x.get("descriptors", [])
    ]

    def bits(kind: str) -> list[dict]:
        out = []
        for v in x.get("substructures", []):
            if v["kind"] != kind:
                continue
            sub = f"{v['kind']} {v['bit']}"
            if v["label"] and v["fragment"]:
                sub += f" · {v['fragment']}"
            out.append({"head": v["label"] or v["fragment"],
                        "sub": sub, "mono": not v["label"],
                        "c": v["contribution"]})
        return out

    return scale, [("디스크립터", desc), ("MACCS", bits("MACCS")),
                   ("Morgan", bits("Morgan"))]


def render_screening_report(a: Assessment, author: AuthorInfo, **extra) -> str:
    """우리 자체 Screening Report HTML.

    판정 결과 화면과 **같은 것**을 싣는다. 접힌 자리는 펴고, 한 장씩
    넘겨 보던 유사물질과 탭으로 갈라 보던 기여도는 죽 늘어놓는다.
    """
    ctx = _base_context(a, author, **extra)
    x = ctx.get("local_xai")
    if x:
        ctx["xai_scale"], ctx["xai_groups"] = _xai_rows(x)
    return _env.get_template("screening_report_ko.html").render(**ctx)


# ---------------------------------------------------------------- PDF
_EDGE_CANDIDATES = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)


def html_to_pdf(html: str, out_pdf: pathlib.Path, keep_html: bool = False) -> pathlib.Path:
    """Edge headless로 PDF 생성.

    기존 문서 작업에서 쓰던 방식을 그대로 재활용한다. WeasyPrint는
    한글 폰트 설정이 번거롭고 Windows에서 의존성이 많다.
    """
    out_pdf = pathlib.Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    tmp_html = out_pdf.with_suffix(".html")
    tmp_html.write_text(html, encoding="utf-8")

    edge = next((p for p in _EDGE_CANDIDATES if pathlib.Path(p).exists()), None)
    if edge is None:
        raise RuntimeError("Microsoft Edge를 찾을 수 없습니다. HTML만 생성되었습니다.")

    if out_pdf.exists():
        out_pdf.unlink()
    proc = subprocess.run(
        [edge, "--headless", "--disable-gpu", "--no-margins",
         f"--print-to-pdf={out_pdf}", tmp_html.resolve().as_uri()],
        check=False, capture_output=True, timeout=120,
    )
    if not out_pdf.exists():
        # Edge는 실패해도 종료코드 0을 돌려주는 경우가 있어 파일 존재로 판단한다.
        # 샌드박스 환경에서 하위 프로세스의 파일 쓰기가 차단되면 여기로 온다.
        err = (proc.stderr or b"").decode("utf-8", "replace").strip()[-600:]
        raise RuntimeError(
            f"PDF 생성에 실패했습니다 (Edge 종료코드 {proc.returncode}). "
            f"HTML은 {tmp_html} 에 남겨두었습니다."
            + (f"\nEdge 출력 · {err}" if err else "")
        )
    if not keep_html:
        tmp_html.unlink(missing_ok=True)
    return out_pdf
