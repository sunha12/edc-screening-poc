"""Morgan 비트 길이를 줄이면 무엇을 잃나 — 충돌과 정보량.

교수님 지시 (10-21)
  「2048개를 다 썼을 때 겹친 애들이 있다. 한 비트에 몇 개나 들어가나.
   그 방 안에 독성 60 비독성 40 이었는데, 1024 짜리 방으로 줄이면
   겹침이 늘어 60:40 이 된다. 정보를 잃어버린다는 얘기다.」
  → 모델 성능보다 이걸 보여주라고 하셨다.

두 가지 접는 방식
  modulo     hash % B        데이터를 보지 않는다. **충돌이 생긴다.**
  frequency  문서빈도 상위 B  충돌이 0 이다. 대신 **어휘 밖을 버린다.**

재는 것
  충돌   한 비트에 서로 다른 부분구조가 몇 개나 들어가나
  쏠림   그 비트가 켜진 분자의 양성률이 전체 양성률에서 얼마나 벗어나나
         여러 구조가 한 칸에 섞이면 양성률이 전체 평균으로 끌려간다 = 정보 손실

자료 · Sub-train 4,504 (이번 비교와 같은 규율 — Validation 을 보지 않는다)

사용 · python code/morgan_bits.py
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import common as C
import split as S
from fingerprint import MorganFolder, hashes

WIDTHS = [256, 512, 1024, 2048, 4096]


def collect(smiles: list[str]) -> list[frozenset[int]]:
    return [hashes(s) for s in smiles]


def modulo_stats(hs, y, B: int, base: float) -> dict:
    """hash % B 로 접었을 때의 충돌과 쏠림."""
    env_per_bit = defaultdict(set)          # 비트 → 거기 들어온 서로 다른 해시
    on = defaultdict(list)                  # 비트 → 그 비트가 켜진 분자의 라벨
    for i, hset in enumerate(hs):
        for b in {h % B for h in hset}:
            on[b].append(y[i])
        for h in hset:
            env_per_bit[h % B].add(h)

    sizes = np.array([len(v) for v in env_per_bit.values()])
    lean, w = [], []
    for b, labs in on.items():
        if len(labs) < 10:                  # 표본이 너무 작으면 쏠림이 불안정
            continue
        lean.append(abs(np.mean(labs) - base))
        w.append(len(labs))
    lean, w = np.array(lean), np.array(w)
    return {"방식": "modulo", "비트": B,
            "쓰인 비트": int((sizes > 0).sum()),
            "충돌 비트": int((sizes > 1).sum()),
            "충돌 비율": round(float((sizes > 1).mean()), 4),
            "한 방 최다": int(sizes.max()),
            "한 방 평균": round(float(sizes.mean()), 2),
            "평균 쏠림": round(float(np.average(lean, weights=w)), 4),
            "쏠림 0.10 이상 비트": int((lean >= 0.10).sum())}


def freq_stats(smi, hs, y, B: int, base: float) -> dict:
    """문서빈도 상위 B. 충돌이 0 인 대신 어휘 밖을 버린다."""
    f = MorganFolder(mode="frequency", n_bits=B).fit(smi)
    on = defaultdict(list)
    for i, hset in enumerate(hs):
        for h in hset:
            j = f.vocab_.get(h)
            if j is not None:
                on[j].append(y[i])
    lean, w = [], []
    for b, labs in on.items():
        if len(labs) < 10:
            continue
        lean.append(abs(np.mean(labs) - base))
        w.append(len(labs))
    lean, w = np.array(lean), np.array(w)
    return {"방식": "frequency", "비트": B,
            "쓰인 비트": len(f.vocab_), "충돌 비트": 0, "충돌 비율": 0.0,
            "한 방 최다": 1, "한 방 평균": 1.0,
            "평균 쏠림": round(float(np.average(lean, weights=w)), 4),
            "쏠림 0.10 이상 비트": int((lean >= 0.10).sum()),
            "coverage": round(float(f.coverage_), 4)}


def main() -> None:
    df = S.load()
    sub, _ = S.masks(df)
    g = df[sub]
    smi = g[C.SMILES].tolist()
    y = g[C.TARGET].to_numpy().astype(int)
    base = float(y.mean())

    print(f"Sub-train {len(g):,} · 양성률 {base:.4f}")
    hs = collect(smi)
    env = len({h for s in hs for h in s})
    print(f"접기 전 서로 다른 부분구조 {env:,}개\n")

    rows = [modulo_stats(hs, y, B, base) for B in WIDTHS]
    rows += [freq_stats(smi, hs, y, B, base) for B in WIDTHS]
    t = pd.DataFrame(rows)

    for mode in ("modulo", "frequency"):
        sub_t = t[t.방식 == mode].drop(columns="방식")
        print(f"■ {mode}\n{sub_t.to_string(index=False)}\n")

    out = C.outdir("보고서") / "Morgan_비트길이.xlsx"
    t.to_excel(out, index=False)
    print(f"→ {out.relative_to(C.BASE)}")


if __name__ == "__main__":
    sys.exit(main())
