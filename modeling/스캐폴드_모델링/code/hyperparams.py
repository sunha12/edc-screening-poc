"""하이퍼파라미터 격자 정의 — 모델 만들 때 여기서 가져간다.

설계 근거 · docs/하이퍼파라미터_격자안.md
  구버전 전체 격자(xgb 1,152 × 2 · rf 48 × 2)와 fold별 선택 빈도(런 62개)에서
  범위를 좁혔다. **고정과 탐색을 가르는 기준은 둘이다.**
    고정 · 두 피처셋(C2·C3)에서 방향이 일치하고 폭이 큰 것
    탐색 · 두 근거가 어긋나거나, 폭이 작아 어느 쪽인지 모르는 것

구조
  SEARCH  탐색할 파라미터와 값들 → 곱집합이 격자가 된다
  FIXED   가이드값에서 **바꿔** 고정하는 것 (근거가 확실한 것만)
  가이드 칸  pipeline.MODEL_PARAMS 그대로 한 칸. 비교 기준이라 반드시 넣는다

사용
  import hyperparams as H
  for cell in H.cells("xgb"):          # 17칸
      model = P.make_model("xgb", **cell["params"])

  python code/hyperparams.py           # 목록 출력 + 엑셀
"""
from __future__ import annotations

import itertools

import pandas as pd

import common as C
import pipeline as P

#: 탐색할 파라미터. 값이 여러 개인 것만 적는다 — 곱집합이 격자다.
SEARCH: dict[str, dict[str, list]] = {
    "lr": {
        "C": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.5, 1.0,
              2.0, 5.0, 10.0],
    },
    "rf": {
        "min_samples_leaf": [2, 5],
        "max_depth": [10, None],
        "n_estimators": [300, 500, 800],
        "class_weight": ["balanced", "balanced_subsample"],
    },
    "xgb": {
        "n_estimators": [200, 500],
        "max_depth": [4, 6],
        "reg_lambda": [1, 10],
        "colsample_bytree": [0.3, 0.7],
    },
    "svm": {
        "C": [0.3, 1.0, 3.0, 10.0],
        "gamma": ["scale", 0.001, 0.01],
    },
}

#: 가이드값에서 바꿔 고정하는 것. 근거가 확실한 것만 — 나머지는 가이드 그대로 둔다.
FIXED: dict[str, dict] = {
    "lr": {},
    "rf": {"max_features": "sqrt"},          # 61/65 선택 · C2·C3 둘 다 1위
    "xgb": {"learning_rate": 0.03,           # 폭 0.0137 · 0.03 이 명확히 위
            "subsample": 0.7,                # 폭 0.0004 → 무관. 선택 1위
            "min_child_weight": 1},          # 59/65 · 평균 1위
    "svm": {},
}

#: 왜 그 값인지 — 목록 파일에 같이 싣는다.
WHY: dict[str, str] = {
    "C": "구버전 선택이 흩어져(lr 0.066~4.33 · svm 0.268/7.197) 로그 간격으로 덮음",
    "gamma": "RBF 에서 C 만큼 중요한 손잡이 · 후보 차원이 작아 수치 지정이 가능해짐",
    "min_samples_leaf": "폭 0.0137/0.0050 인데 C2 는 2 · C3 는 5 로 답이 갈림",
    "max_depth": "rf · 구버전 선택 폭 0.0005~0.0018 / xgb · 폭 작고 4 가 평균 1위",
    "n_estimators": "폭 0.0209 로 영향 1위인데 25차원 근거라 전이가 약함 → 고정 안 함",
    "reg_lambda": "평균은 10 이 위, 최적점은 1 (62/65) → 두 근거가 어긋남",
    "colsample_bytree": "0.3 이 C2·C3 둘 다 1위. 가이드 0.8 은 근거 없음",
    "learning_rate": "폭 0.0137 · 0.03 > 0.1 두 피처셋 일치 → 고정",
    "subsample": "폭 0.0004 → 무관. 선택 1위인 0.7 로 고정",
    "min_child_weight": "59/65 선택 + 평균 1위 → 고정",
    "max_features": "61/65 선택 + C2·C3 둘 다 1위 → 고정",
}

#: 모델마다 근거가 다른 파라미터는 여기가 WHY 를 덮는다.
WHY_BY_MODEL: dict[tuple[str, str], str] = {
    ("lr", "C"): "구버전 선택이 0.066·0.187·0.534·4.33 로 흩어짐 → 로그 간격으로 덮고 "
                 "가이드값 1.0 포함. 1차 튜닝에서 1위가 끝값(0.01)이라 "
                 "0.0003~0.003 을 더 열었다 — 끝값이 1위면 범위 밖이 더 좋을 수 있다",
    ("svm", "C"): "구버전 선택이 0.268 과 7.197 로 26배 갈림 → 그 사이를 로그 간격으로. 표본 20회뿐이라 중심점을 못 잡음",
    ("rf", "max_depth"): "구버전 선택 폭 0.0005~0.0018. rf 가 조합당 51초라 둘 다 둔다",
    ("xgb", "max_depth"): "폭 0.0031~0.0036 으로 작고 4 가 평균 1위 · 선택도 4 가 43/65",
    ("rf", "n_estimators"): "구버전 rf 격자에 없던 항목 · 고정 근거가 없어 300·500·800 을 본다",
    ("rf", "class_weight"): "가이드는 balanced 만 적었다 · balanced_subsample 은 트리마다 "
                            "부트스트랩 표본에서 가중치를 다시 계산한다 — 불균형 RF 에서 "
                            "흔히 쓰는 대안이라 근거 없이 하나로 둘 이유가 없다",
    ("svm", "gamma"): "표준화 후 scale ≈ 1/차원 (185차원 0.0054 · 335차원 0.0030). "
                      "후보가 작은 차원이라 수치 gamma 가 이식 가능 → scale 을 양쪽에서 감싼다",
}


def why(model: str, param: str) -> str:
    """파라미터 근거. 모델별 설명이 있으면 그것을 쓴다."""
    return WHY_BY_MODEL.get((model, param), WHY.get(param, ""))


def guide_params(model: str) -> dict:
    """가이드가 고정한 값. pipeline 에서 그대로 읽어 온다 — 두 곳에 적지 않는다."""
    return dict(P.MODEL_PARAMS[model])


def cells(model: str) -> list[dict]:
    """격자 한 칸씩. 가이드 칸을 **맨 앞에** 둔다.

    반환 · [{'no': 1, '가이드칸': True, 'params': {...}}, ...]
           params 는 `P.make_model(model, **params)` 에 바로 넣을 수 있는 전체 설정이다.
    """
    base = guide_params(model)
    out = [{"가이드칸": True, "params": dict(base)}]

    keys = list(SEARCH[model])
    for vals in itertools.product(*(SEARCH[model][k] for k in keys)):
        p = dict(base)
        p.update(FIXED[model])
        p.update(dict(zip(keys, vals)))
        if p == base:                 # 가이드 칸과 같은 칸은 중복이라 버린다
            continue
        out.append({"가이드칸": False, "params": p})

    for i, c in enumerate(out, 1):
        c["no"] = i
    return out


#: 표에 싣지 않는 열 — 모든 칸이 같아서 읽는 데 방해만 된다.
SKIP = ("random_state", "eval_metric", "n_jobs")


def _show(v) -> str:
    return "sklearn 기본값" if v is _MISSING else ("None" if v is None else str(v))


class _Missing:
    pass


_MISSING = _Missing()


def table(model: str | None = None) -> pd.DataFrame:
    """격자를 표로. 모델을 비우면 4종 전부.

    열 순서 · 모델 · 칸 · 가이드칸 · 탐색값 · [탐색] · [고정] · [가이드 그대로]
              탐색값 한 열만 보면 칸끼리 무엇이 다른지 바로 보인다.
    """
    rows = []
    for m in ([model] if model else list(SEARCH)):
        srch, fx = list(SEARCH[m]), list(FIXED[m])
        rest = [k for k in guide_params(m) if k not in srch + fx + list(SKIP)]
        for c in cells(m):
            p = c["params"]
            r = {"모델": m, "칸": c["no"], "가이드칸": "○" if c["가이드칸"] else "",
                 "탐색값": ("— (가이드 칸)" if c["가이드칸"] else
                         " · ".join(f"{k}={_show(p.get(k, _MISSING))}" for k in srch))}
            for k in srch + fx + rest:
                r[k] = _show(p.get(k, _MISSING))
            rows.append(r)
    return pd.DataFrame(rows)


def summary() -> pd.DataFrame:
    """모델별 칸 수와 탐색/고정 내역."""
    rows = []
    for m in SEARCH:
        n_search = 1
        for v in SEARCH[m].values():
            n_search *= len(v)
        rows.append({
            "모델": m,
            "탐색 파라미터": ", ".join(f"{k}{SEARCH[m][k]}" for k in SEARCH[m]),
            "곱집합": n_search,
            "가이드 칸": 1,
            "총 칸": len(cells(m)),
            "고정으로 바꾼 것": ", ".join(f"{k}={v}" for k, v in FIXED[m].items()) or "—",
        })
    return pd.DataFrame(rows)


def design(model: str | None = None) -> pd.DataFrame:
    """§2 격자안 — 파라미터마다 가이드값 · 격자 · 근거를 나란히.

    구분 · 탐색        격자에 여러 값을 넣은 것
           고정(변경)  가이드값에서 바꿔 하나로 박은 것
           고정(가이드) 가이드 그대로 둔 것
    """
    rows = []
    for m in ([model] if model else list(SEARCH)):
        g = guide_params(m)
        keys = list(SEARCH[m]) + [k for k in FIXED[m] if k not in SEARCH[m]]
        keys += [k for k in g if k not in keys and k not in SKIP]
        for k in keys:
            if k in SEARCH[m]:
                kind, grid = "탐색", str(SEARCH[m][k])
            elif k in FIXED[m]:
                kind, grid = "고정(변경)", f"{FIXED[m][k]} 하나로"
            else:
                kind, grid = "고정(가이드)", "— (가이드 그대로)"
            rows.append({
                "모델": m, "파라미터": k, "구분": kind,
                "가이드값": _show(g.get(k, _MISSING)),
                "격자": grid,
                "근거": why(m, k) or ("가이드가 고정한 값"
                                     if kind == "고정(가이드)" else ""),
            })
    return pd.DataFrame(rows)


def as_dicts(model: str) -> list[str]:
    """격자를 `dict(...)` 한 줄씩. 문서에 붙이거나 눈으로 훑을 때 쓴다."""
    def f(v):
        if v is None:
            return "None"
        if isinstance(v, str):
            return f'"{v}"'
        if v is C.SEED:
            return "C.SEED"
        return repr(v)

    out = []
    for c in cells(model):
        body = ", ".join(f"{k}={f(v)}" for k, v in c["params"].items())
        out.append(f"dict({body}),"
                   + ("  # 가이드 칸" if c["가이드칸"] else ""))
    return out


if __name__ == "__main__":
    s, t = summary(), table()
    print("━━━ 모델별 칸 수")
    print(s.to_string(index=False))
    print(f"\n총 {len(t)}칸")
    for m in SEARCH:
        print(f"\n━━━ {m}  {len(cells(m))}칸")
        sub = t[t.모델 == m].drop(columns=["모델"]).dropna(axis=1, how="all")
        print(sub.to_string(index=False))

    print("\n━━━ dict 한 줄씩")
    for m in SEARCH:
        print(f"\n# ── {m} · {len(cells(m))}칸")
        for ln in as_dicts(m):
            print("    " + ln)

    C.REPORT.mkdir(parents=True, exist_ok=True)
    out = C.REPORT / "하이퍼파라미터_격자.xlsx"
    why_df = pd.DataFrame(
        [{"적용": "공통", "파라미터": k, "왜 이 값인가": v} for k, v in WHY.items()]
        + [{"적용": m, "파라미터": k, "왜 이 값인가": v}
           for (m, k), v in WHY_BY_MODEL.items()])
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        s.to_excel(w, sheet_name="모델별 요약", index=False)
        design().to_excel(w, sheet_name="격자안", index=False)
        t.to_excel(w, sheet_name="격자 전체", index=False)
        why_df.to_excel(w, sheet_name="근거", index=False)
        for nm in ("모델별 요약", "격자안", "격자 전체", "근거"):
            ws = w.sheets[nm]
            ws.auto_filter.ref = ws.dimensions
            ws.freeze_panes = "A2"
            for i in range(1, ws.max_column + 1):
                ws.column_dimensions[
                    ws.cell(1, i).column_letter].width = 20
    print(f"\n{out}")
