# -*- coding: utf-8 -*-
"""모델을 사람이 읽는 말로 풀어 쓴다.

`RF EP073 CFG001` 같은 코드는 파일을 찾을 때나 쓰고, 표와 발표자료에는
알고리즘 이름 · 피처 구성 · 하이퍼파라미터를 풀어서 적는다.

  algo("RF")                    → "Random Forest"
  features("EP073")             → "켐토피아 Descriptor 18개 + Morgan A 2,048비트"
  features("EP073", short=True) → "켐토피아 D 18 + Morgan A 2,048"
  params('{"n_estimators": 500, ...}')
                                → "트리 500그루 · 깊이 제한 없음 · 리프 최소 2개 · 분할 후보 √p"

쓰는 쪽에서 `load(ROOT)` 를 한 번 부르면 registry 와 튜닝 설정을 읽어 둔다.
"""
from __future__ import annotations

import json
import pathlib

import pandas as pd

ALGO = {"RF": "Random Forest", "XGB": "XGBoost",
        "SVM": "SVM (RBF 커널)", "LR": "로지스틱 회귀"}

_DESC = {"A": ("Descriptor A 12개", "D A 12"),
         "B": ("Descriptor B 185개", "D B 185"),
         "CT": ("켐토피아 Descriptor 18개", "켐토피아 D 18")}
_STRU = {"F": ("구조 지표 7개", "구조 7")}
_MACCS = {"A": ("MACCS A 150비트", "MACCS A 150"),
          "B": ("MACCS B 156비트", "MACCS B 156"),
          "CT": ("켐토피아 MACCS 167비트", "켐토피아 MACCS 167")}
_MOR = {"A": ("Morgan A 2,048비트", "Morgan A 2,048"),
        "B": ("Morgan B 1,024비트", "Morgan B 1,024")}

_REG: pd.DataFrame | None = None
_CFG: dict[tuple[str, str, str], str] = {}
#: 팀원 설정은 번호 체계가 달라 따로 둔다 — E0xx 를 그대로 키로 쓴다
_TEAM: dict[tuple[str, str, str], str] = {}


def load(root: pathlib.Path) -> None:
    """registry 와 튜닝 설정값을 읽어 둔다. 여러 번 불러도 괜찮다."""
    global _REG
    if _REG is None:
        _REG = pd.read_csv(root / "outputs" / "조합_registry_95.csv",
                           encoding="utf-8-sig").set_index("endpoint_combination_id")
    for p in (root / "outputs" / "엔드포인트7종_튜닝결과.csv",
              root / "outputs" / "켐토피아_EP093" / "엔드포인트7종_튜닝결과.csv"):
        if not p.exists():
            continue
        t = pd.read_csv(p, encoding="utf-8-sig")
        for r in t.itertuples(index=False):
            _CFG.setdefault((r.endpoint_combination_id, r.model, r.config_id),
                            r.config_params)
    tp = root / "outputs" / "팀원_설정값.csv"
    if tp.exists():
        for r in pd.read_csv(tp, encoding="utf-8-sig").itertuples(index=False):
            _TEAM.setdefault((str(r.조합), str(r.알고리즘), str(r.설정)), r.config_params)


def reg_id(combo: str) -> str:
    """팀원 E0xx 는 내 EP0xx 와 같은 조합이다."""
    combo = str(combo)
    return combo if combo.startswith("EP") else "EP" + combo[1:]


def algo(m: str) -> str:
    return ALGO.get(str(m), str(m))


def features(combo: str, short: bool = False) -> str:
    """피처 블록 구성을 풀어 쓴다. EP093 은 켐토피아 고정 192열이다."""
    i = 1 if short else 0
    c = reg_id(combo)
    if c == "EP093":
        return " + ".join(x[i] for x in (_DESC["CT"], _STRU["F"], _MACCS["CT"]))
    if _REG is None or c not in _REG.index:
        return str(combo)
    r = _REG.loc[c]
    out = []
    for tab, key in ((_DESC, r.descriptor), (_STRU, r.structure),
                     (_MACCS, r.maccs), (_MOR, r.morgan)):
        if key in tab:
            out.append(tab[key][i])
    return " + ".join(out) if out else "피처 없음"


def ncols(combo: str) -> int:
    c = reg_id(combo)
    if c == "EP093":
        return 192
    return int(_REG.loc[c, "n_features"]) if _REG is not None and c in _REG.index else -1


def _rf(p: dict) -> list[str]:
    out = ([f"트리 {int(p['n_estimators']):,}그루"] if "n_estimators" in p
           else ["트리 수 기록 없음"])
    d = p.get("max_depth")
    out.append("깊이 제한 없음" if d in (None, "null") else f"최대 깊이 {int(d)}")
    out.append(f"리프 최소 {int(p.get('min_samples_leaf', 1))}개")
    mf = p.get("max_features")
    if mf == "sqrt":
        out.append("분할 후보 √p")
    elif isinstance(mf, (int, float)):
        out.append(f"분할 후보 전체의 {float(mf) * 100:.0f}%")
    else:
        out.append(f"분할 후보 {mf}")
    return out


def _xgb(p: dict) -> list[str]:
    out = [f"트리 {int(p.get('n_estimators', 0)):,}그루",
           f"학습률 {p.get('learning_rate')}",
           f"최대 깊이 {int(p.get('max_depth', 0))}"]
    if "min_child_weight" in p:
        out.append(f"자식 최소 가중 {p['min_child_weight']}")
    if "subsample" in p:
        out.append(f"행 표본 {p['subsample']}")
    if "colsample_bytree" in p:
        out.append(f"열 표본 {p['colsample_bytree']}")
    if "reg_lambda" in p:
        out.append(f"L2 {p['reg_lambda']}")
    if "reg_alpha" in p:
        out.append(f"L1 {p['reg_alpha']}")
    return out


def params(combo: str, model: str, cfg: str, short: bool = False) -> str:
    """하이퍼파라미터를 풀어 쓴다. 모르는 설정이면 그렇다고 적는다.

    short 는 발표자료 표처럼 자리가 좁을 때 쓴다 — 줄이되 코드로 돌아가지는 않는다.
    """
    c = str(combo)
    team = c.startswith("E") and not c.startswith("EP")
    raw = (_TEAM.get((c, str(model), str(cfg))) if team
           else _CFG.get((reg_id(c), str(model), str(cfg))))
    if raw is None:
        return "설정값 없음"
    p = json.loads(raw)
    if str(model) == "RF":
        if short:
            d = p.get("max_depth")
            mf = p.get("max_features")
            head = (f"트리 {int(p['n_estimators']):,} · " if "n_estimators" in p else "")
            return (f"{head}깊이 {'제한 없음' if d in (None, 'null') else int(d)} · "
                    f"리프 {int(p.get('min_samples_leaf', 1))} · "
                    f"분할 {'√p' if mf == 'sqrt' else f'{float(mf) * 100:.0f}%'}")
        parts = _rf(p)
    elif str(model) == "XGB":
        if short:
            return (f"트리 {int(p.get('n_estimators', 0)):,} · "
                    f"학습률 {p.get('learning_rate')} · "
                    f"깊이 {int(p.get('max_depth', 0))} · "
                    f"행 {p.get('subsample')} · 열 {p.get('colsample_bytree')}")
        parts = _xgb(p)
    else:
        parts = [f"{k} {v}" for k, v in p.items()]
    return " · ".join(parts)


def full(combo: str, model: str, cfg: str, short: bool = False) -> str:
    """알고리즘 + 피처 구성 한 줄."""
    return f"{algo(model)} · {features(combo, short)}"


def code(combo: str, model: str, cfg: str) -> str:
    """파일을 찾을 때 쓰는 식별자 — 이름 대신 쓰지 않는다."""
    return f"{model} {combo} {cfg}"
