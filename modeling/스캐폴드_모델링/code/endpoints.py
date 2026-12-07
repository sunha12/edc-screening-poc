"""Target 3단 구조 — **무엇을 예측하고 각자 어떤 역할인가.**

`docs/XAI_설계.md` §1 을 코드로 옮긴 것이다. 모델이 8개로 늘어날 때 **모델링 쪽도
XAI 쪽도 이 파일 하나를 읽는다** — 정의가 두 곳에 있으면 어긋난다.

  1단  1차 스크리닝   label_EDC_overall = LBD 제외 NR5 중 1개 이상 active
                      대량 물질 중 정밀검토 후보 **우선 선별** · Priority 가 이 점수다
  2단  Endpoint별     핵심 ER · AR · Aromatase (OECD EATS 의 E·A·S)
                      보조 AhR · PPAR-γ
                      Endpoint별 **위험 신호 확인** · 설명의 본체
  3단  해석·확장      Risk Flag · ER-LBD · AR-LBD
                      확장 후보 · SR 5종 — 자리만 비워 둔다

핵심3만 보면 안 되는 이유
  1차 스크리닝 양성 1,431개 중 **483개(33.8%)는 보조2(AhR·PPAR-γ)만으로 양성**이다.
  ER·AR·Aromatase 가 셋 다 음성인데 양성이다. 설명 경로를 핵심3에만 만들면
  양성의 3분의 1이 설명되지 않는다.

라벨 저장 방식 · **-1 미측정 · 0 inactive · 1 active**
  미측정이 있어 endpoint 마다 학습 가능한 분자가 다르다 (4,495~5,631).
  「음성」은 「잰 것들에서 음성」일 뿐이다 — 증거로 쓸 때 측정 개수를 같이 적는다.

사용 · python code/endpoints.py      구조와 실제 분포 점검
"""
from __future__ import annotations

import pandas as pd

import common as C

#: 1차 스크리닝 라벨을 이루는 수용체 5개. **LBD 2개는 라벨에 들어가지 않는다.**
CORE = ["NR-ER", "NR-AR", "NR-Aromatase"]        # 핵심 · OECD EATS 의 E·A·S
SUB = ["NR-AhR", "NR-PPAR-gamma"]                # 보조
NR5 = CORE + SUB
#: full-length 수용체 → 그 LBD 어세이. 독립 endpoint 가 아니라 Risk Flag 다.
#: **어떻게 활용할지는 이 파일이 정하지 않는다.**
RISK_FLAG = {"NR-ER": "NR-ER-LBD", "NR-AR": "NR-AR-LBD"}
LBD = list(RISK_FLAG.values())
#: 아직 손대지 않는다. 자리만 비워 둔다.
EXPANSION = ["SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]

SCREEN = "1차스크리닝"

#: 이름 → (단, 역할, 라벨 열). **모델이 필요한 것 전부** = 8개.
TIER: dict[str, tuple[int, str, str]] = {
    SCREEN: (1, "우선 선별 · Priority", C.TARGET),
    **{e: (2, "위험 신호 · 핵심", e) for e in CORE},
    **{e: (2, "위험 신호 · 보조", e) for e in SUB},
    **{e: (3, "Risk Flag", e) for e in LBD},
}

#: 지금 저장된 모델이 있는 것. **모델을 만들 때마다 여기 추가한다.**
MODELLED = {SCREEN}


def label_col(endpoint: str) -> str:
    """그 endpoint 의 라벨 열 이름."""
    if endpoint not in TIER:
        raise KeyError(f"모르는 endpoint · {endpoint!r} (가능 · {list(TIER)})")
    return TIER[endpoint][2]


def modelled(endpoint: str) -> bool:
    return endpoint in MODELLED


def flag_of(endpoint: str) -> str | None:
    """그 endpoint 의 Risk Flag. 없으면 None."""
    return RISK_FLAG.get(endpoint)


def truth(cols: list[str] | None = None) -> pd.DataFrame:
    """Train 분자의 endpoint 별 실측. -1 은 미측정이다."""
    cols = cols or NR5 + LBD
    p = pd.read_parquet(C.DATA / "features" / "prepared.parquet",
                        columns=[C.KEY, "label_measured_count"] + cols)
    sp = C.load_train_splits()[[C.KEY, C.TARGET, "label_confidence"]]
    d = sp.merge(p, on=C.KEY)
    d["켜진 수용체"] = [" · ".join(c for c in NR5 if r[c] == 1) or "없음"
                      for _, r in d.iterrows()]
    d["측정"] = (d[NR5] >= 0).sum(axis=1)
    return d


def shape() -> pd.DataFrame:
    """endpoint 마다 학습셋이 어떤 모양인가. **-1 을 뺀 수가 실제 학습셋이다.**"""
    d = truth()
    rows = []
    for e, (tier, role, col) in TIER.items():
        if e == SCREEN:
            n, a = len(d), int((d[C.TARGET] == 1).sum())
        else:
            m = d[d[col] >= 0]
            n, a = len(m), int((m[col] == 1).sum())
        rows.append({"endpoint": e, "단": tier, "역할": role,
                     "학습 가능": n, "양성": a, "양성률": a / n,
                     "제외(미측정)": len(d) - n, "모델": e in MODELLED})
    return pd.DataFrame(rows)


def main() -> None:
    print("━━━ Target 3단 구조")
    print(shape().round(4).to_string(index=False))

    d = truth()
    pos = d[d[C.TARGET] == 1]
    core = (pos[CORE] == 1).any(axis=1)
    sub = (pos[SUB] == 1).any(axis=1)
    print(f"\n━━━ 1차 스크리닝 양성 {len(pos):,}개는 무엇 때문인가")
    print(f"  핵심3 만으로   {int((core & ~sub).sum()):>5,}  "
          f"({(core & ~sub).mean()*100:4.1f}%)")
    print(f"  보조2 만으로   {int((~core & sub).sum()):>5,}  "
          f"({(~core & sub).mean()*100:4.1f}%)  ← 핵심3 만 보면 놓친다")
    print(f"  둘 다          {int((core & sub).sum()):>5,}  "
          f"({(core & sub).mean()*100:4.1f}%)")

    print(f"\n모델이 있는 endpoint · {sorted(MODELLED)}")
    print(f"모델이 필요한 것 전부 · {len(TIER)}개 (확장 후보 {len(EXPANSION)}종은 제외)")


if __name__ == "__main__":
    main()
