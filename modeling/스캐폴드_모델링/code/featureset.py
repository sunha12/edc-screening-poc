"""피처 그룹 4종의 변이형을 전수 교차한 **119개 조합** 열거와 X 생성.

Phase 1~4 의 A/B 전략 구분을 버린다. 전략이 디스크립터와 지문 변이형을 묶어
놓고 있었는데, 그 결합을 풀어 하나의 격자로 본다.

  D  디스크립터   없음 · 12종 · 185종                        3가지
  F  플래그       없음 · 7종                                 2가지
  M  MACCS        없음 · 150종 · 156종 · 159종               4가지
  Mor 모건        없음 · 1024 freq · 1024 mod · 2048 mod · 4096 mod   5가지
                                            3 × 2 × 4 × 5 = 120 − 공집합 = **119**

변이형 정의는 **기존 모듈에서 인용한다** — 여기서 다시 적지 않는다.
제외 목록을 두 곳에 두면 언젠가 어긋난다.
  D12   data_a.DESC12
  D185  data_b.descriptor_names() + desc_imputed
  F7    common.FLAG7            (A·B 공통)
  M150  data_a.maccs_columns("A-M2")    167 − 17
  M156  data_b.MACCS156                 167 − 상수 5 − 상관 6
  M159  data_a.maccs_columns("A-M1")    167 − 8
  Mor   data_a.MOR_CANDIDATES · data_b.MOR_CANDIDATES

사용 · python code/featureset.py          119개 조합 열거 점검
"""
from __future__ import annotations

import pandas as pd

import common as C
import data_a as A
import data_b as B

#: MACCS 원열 167개. 세 변이형의 합집합이 여기 들어 있어 한 번에 읽어 둔다.
MACCS_ALL = [f"MACCS_{i}" for i in range(167)]

#: 변이형 선택지. **순서가 조합 번호를 정한다** — 바꾸면 C001~C119 가 어긋난다.
ORDER = {
    "D":   ("D0", "D12", "D185"),
    "F":   ("F0", "F7"),
    "M":   ("M0", "M150", "M156", "M159"),
    "Mor": ("Mor0", "MorF1024", "MorM1024", "MorM2048", "MorM4096"),
}

#: 이름 붙인 부분집합. **어느 조합을 돌렸는지가 코드에 남아야 재현된다.**
#:   축소53 · random 분할 대조용. scaffold 결과에서 「구분 안 됨」또는「열세」로
#:           판정된 수준 3개(M159 · MorM1024 · MorM4096)를 뺀다.
#:           M150·M156 은 A전략 150 / B전략 156 이라 전략 대조에 필요해 둘 다 남긴다.
SUBSETS: dict[str, dict[str, tuple[str, ...]]] = {
    "축소53": {
        "D":   ("D0", "D12", "D185"),
        "F":   ("F0", "F7"),
        "M":   ("M0", "M150", "M156"),
        "Mor": ("Mor0", "MorM2048", "MorF1024"),
    },
}

#: 부분집합의 조합 수 — 바뀌면 바로 알아채도록 못 박는다.
SUBSET_N = {"축소53": 53}


#: Morgan 설정. 없음은 None — 파이프라인이 Morgan 변환을 아예 끼우지 않는다.
MORGAN = {
    "Mor0":     None,
    "MorF1024": dict(B.MOR_CANDIDATES["B-Mor1"]),   # 1024 frequency
    "MorM1024": dict(B.MOR_CANDIDATES["B-Mor2"]),   # 1024 modulo
    "MorM2048": dict(A.MOR_CANDIDATES["A-Mor1"]),   # 2048 modulo
    "MorM4096": dict(A.MOR_CANDIDATES["A-Mor2"]),   # 4096 modulo
}

_BLOCKS: dict[str, dict[str, list[str]]] | None = None


def blocks() -> dict[str, dict[str, list[str]]]:
    """변이형 → 열 이름 목록. 한 번 만들어 재사용한다 (목록 CSV 를 매번 읽지 않도록).

    반환 · {"D": {"D0": [], "D12": [...], "D185": [...]}, "F": …, "M": …}
    """
    global _BLOCKS
    if _BLOCKS is None:
        _BLOCKS = {
            "D": {"D0": [],
                  "D12": list(A.DESC12),
                  "D185": B.descriptor_names() + ["desc_imputed"]},
            "F": {"F0": [], "F7": list(C.FLAG7)},
            "M": {"M0": [],
                  "M150": A.maccs_columns("A-M2"),
                  "M156": list(B.MACCS156),
                  "M159": A.maccs_columns("A-M1")},
        }
        want = {"D12": 12, "D185": 185, "F7": 7, "M150": 150, "M156": 156, "M159": 159}
        for grp in _BLOCKS.values():
            for name, cols in grp.items():
                if name in want:
                    assert len(cols) == want[name], \
                        f"{name} 이 {want[name]}종이 아니다 · {len(cols)}"
    return _BLOCKS


def enumerate_combos() -> list[dict]:
    """119개 조합. **열거 순서가 고정**이라 번호가 실행마다 같다.

    반환 · [{"no": 1, "id": "D0_F0_M0_MorF1024", "D": "Mor0", …}, …]
           id 는 파일명에 그대로 쓸 수 있는 문자만 쓴다.
    """
    out = []
    for d in ORDER["D"]:
        for f in ORDER["F"]:
            for m in ORDER["M"]:
                for mo in ORDER["Mor"]:
                    if (d, f, m, mo) == ("D0", "F0", "M0", "Mor0"):
                        continue                      # 공집합 — 피처가 하나도 없다
                    out.append({"no": len(out) + 1, "id": f"{d}_{f}_{m}_{mo}",
                                "D": d, "F": f, "M": m, "Mor": mo})
    assert len(out) == 119, f"조합이 119개가 아니다 · {len(out)}"
    return out


def subset(name: str) -> list[dict]:
    """이름 붙인 부분집합의 조합. 열거 순서와 `no` 는 119격자 그대로 유지한다.

    번호를 다시 매기지 않는 이유 · 같은 조합이 119 실행과 53 실행에서 같은 번호여야
                                 로그·OOF 를 나란히 읽을 수 있다.
    """
    if name not in SUBSETS:
        raise SystemExit(f"모르는 부분집합 · {name} (가능 · {list(SUBSETS)})")
    lv = SUBSETS[name]
    out = [s for s in enumerate_combos()
           if all(s[b] in lv[b] for b in ("D", "F", "M", "Mor"))]
    n = SUBSET_N.get(name)
    if n is not None and len(out) != n:
        raise SystemExit(f"{name} 이 {n}개가 아니다 · {len(out)}")
    return out


def columns(spec: dict) -> list[str]:
    """조합 하나가 쓰는 밀집 열 이름. Morgan 은 fold 안에서 생성되므로 여기 없다."""
    bl = blocks()
    cols: list[str] = []
    for grp in ("D", "F", "M"):
        cols += bl[grp][spec[grp]]
    return cols


def prepared_columns() -> list[str]:
    """`prepared.parquet` 에서 가져올 열. D12 · F7 · MACCS 167 이 거기 있다.

    주의 · D185 는 이 파일에 없다. `B_디스크립터184_계산값.parquet` 에만 있어
           `load()` 가 따로 붙인다 — data_b.load() 가 하는 것과 같다.
    """
    bl = blocks()
    seen, out = set(), []
    for c in bl["D"]["D12"] + bl["F"]["F7"] + MACCS_ALL:
        if c not in seen:
            seen.add(c); out.append(c)
    return out


def all_columns() -> list[str]:
    """119개 조합이 쓸 수 있는 모든 밀집 열. 파일이 어디든 합집합을 돌려준다."""
    bl = blocks()
    seen, out = set(), []
    for c in prepared_columns() + bl["D"]["D185"]:
        if c not in seen:
            seen.add(c); out.append(c)
    return out


def load(verbose: bool = False) -> pd.DataFrame:
    """Train 5,631 + 119개 조합이 쓸 모든 열. **한 번 읽어 전 조합이 돌려 쓴다.**

    역할 · 두 파일에서 모아 온다 —
           prepared.parquet              D12 · F7 · MACCS 167
           B_디스크립터184_계산값.parquet  D185 (184 + desc_imputed)
    주의 · 결측을 채우지 않는다. 대치는 fold 학습부에서 파이프라인이 한다.
    """
    df = C.load_train(prepared_columns())

    need = blocks()["D"]["D185"]
    d = pd.read_parquet(C.DATA / "features" / "B_디스크립터184_계산값.parquet")
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise KeyError(f"계산값 파일에 없는 열 · {missing[:5]}")
    d = d.loc[d[C.KEY].isin(set(df[C.KEY])), [C.KEY] + need]

    out = df.merge(d, on=C.KEY)
    assert len(out) == len(df), f"조인으로 행이 바뀌었다 {len(df)} → {len(out)}"

    miss = [c for c in all_columns() if c not in out.columns]
    assert not miss, f"조합이 쓸 열이 빠졌다 · {miss[:5]}"

    if verbose:
        bl = blocks()
        print(f"Train {len(out):,}행 × {out.shape[1]}열 "
              f"(밀집 후보 {len(all_columns()):,} + 키·라벨·SMILES)")
        for grp in ("D", "F", "M"):
            print(f"  {grp:4} " + " · ".join(
                f"{k} {len(v)}" for k, v in bl[grp].items() if v))
    return out


def xy(df: pd.DataFrame, spec: dict):
    """조합 하나의 (X, y, morgan설정).

    역할 · `pipeline.make_pipeline(model, X, mor)` 에 그대로 넘길 모양으로 만든다.
    주의 · Morgan 조합이면 X 에 SMILES 열을 끼워 보낸다 — 피처가 아니라 원재료다.
           `make_pipeline` 이 SMILES 유무와 mor 유무가 어긋나면 막는다.
    """
    cols = columns(spec)
    mor = MORGAN[spec["Mor"]]
    use = cols + [C.SMILES] if mor is not None else cols
    if not use:
        raise ValueError(f"피처가 하나도 없는 조합 · {spec['id']}")
    return df[use].copy(), df[C.TARGET].copy(), (dict(mor) if mor else None)


def nominal_dim(spec: dict) -> int:
    """명목 차원. 실제는 VarianceThreshold 가 학습부 상수열을 떨어뜨려 더 작을 수 있다."""
    mor = MORGAN[spec["Mor"]]
    return len(columns(spec)) + (mor["n_bits"] if mor else 0)


def main() -> None:
    bl = blocks()
    print("변이형")
    for grp in ("D", "F", "M"):
        for k, v in bl[grp].items():
            print(f"  {grp:4} {k:9} {len(v):>5}종")
    for k, v in MORGAN.items():
        print(f"  Mor  {k:9} " + ("없음" if v is None
                                  else f"{v['n_bits']:>5} {v['mode']}"))

    combos = enumerate_combos()
    print(f"\n조합 {len(combos)}개 · 명목 차원 분포")
    dims = sorted(nominal_dim(s) for s in combos)
    print(f"  최소 {dims[0]} · 중앙 {dims[len(dims)//2]:,} · 최대 {dims[-1]:,}")
    for lo, hi in ((0, 100), (100, 500), (500, 1500), (1500, 3000), (3000, 99999)):
        n = sum(1 for d in dims if lo <= d < hi)
        print(f"  {lo:>5}~{hi if hi < 99999 else '':<5} {n:>4}개")

    print(f"\n처음 5개 · 마지막 5개")
    for s in combos[:5] + combos[-5:]:
        print(f"  C{s['no']:03d}  {s['id']:34} 명목 {nominal_dim(s):>6,}")


if __name__ == "__main__":
    main()
