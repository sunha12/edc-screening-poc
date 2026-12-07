"""배정표 결합과 QC. **하나라도 어긋나면 멈춘다.**

왜 게이트를 두나
  세 후보가 「같은 4,504 로 배우고 같은 1,127 에서 겨룬다」는 전제 위에
  서 있다. 결합이 한 줄이라도 어긋나면 그 뒤 숫자는 전부 무의미하다.
  그래서 비교 전에 멈춰 세우고, 그 결과를 윤민경 님께 공유한다 (안내 §6).

확인하는 것
  행 수 · 라벨 일치 · inchikey 일치 · 역할별 개수 · 두 집합 교집합 ·
  Test1 · Test2 혼입

사용 · python code/split.py        QC 만 돌려 보고 표를 찍는다
"""
from __future__ import annotations

import sys

import pandas as pd

import common as C

SUB, VAL = "subtrain", "validation"


def _row(name: str, got, want, ok: bool) -> dict:
    return {"확인": name, "값": got, "기대": want, "판정": "OK" if ok else "FAIL"}


def qc(df: pd.DataFrame) -> pd.DataFrame:
    """결합된 표를 검사한다. 반환은 표 — 실패 판정이 섞여 있을 수 있다."""
    m = C.manifest()
    sub = df[df[C.ROLE] == SUB]
    val = df[df[C.ROLE] == VAL]
    ids = set(sub[C.KEY]) & set(val[C.KEY])
    grp = set(sub[C.GROUP]) & set(val[C.GROUP])

    rows = [
        _row("결합 후 행 수", len(df), 5631, len(df) == 5631),
        _row("subtrain", len(sub), m["subtrain"]["n"],
             len(sub) == m["subtrain"]["n"]),
        _row("validation", len(val), m["validation"]["n"],
             len(val) == m["validation"]["n"]),
        _row("subtrain 양성", int(sub[C.TARGET].sum()), m["subtrain"]["positive"],
             int(sub[C.TARGET].sum()) == m["subtrain"]["positive"]),
        _row("validation 양성", int(val[C.TARGET].sum()),
             m["validation"]["positive"],
             int(val[C.TARGET].sum()) == m["validation"]["positive"]),
        _row("mol_id 교집합", len(ids), 0, not ids),
        _row("inchikey 교집합", len(grp), 0, not grp),
        _row("역할 결측", int(df[C.ROLE].isna().sum()), 0,
             not df[C.ROLE].isna().any()),
        _row("라벨 결측", int(df[C.TARGET].isna().sum()), 0,
             not df[C.TARGET].isna().any()),
        _row("SMILES 결측", int(df[C.SMILES].isna().sum()), 0,
             not df[C.SMILES].isna().any()),
        _row("mol_id 중복", int(df[C.KEY].duplicated().sum()), 0,
             not df[C.KEY].duplicated().any()),
    ]
    return pd.DataFrame(rows)


def cross_check() -> list[dict]:
    """배정표와 **우리 Train 원본**을 대조한다 — 안내 §4-1.

    배정표의 라벨·inchikey 를 그대로 받아 쓰면 대조가 아니라 복사다.
    우리 쪽 `random_cv_fold_assignment_v1.csv` 와 맞는지 봐야 대조다.
    """
    try:
        ours = C.load_our_train()
    except FileNotFoundError:
        return [{"확인": "우리 Train 대조", "값": "원본 없음 — 건너뜀",
                 "기대": "5,631", "판정": "SKIP"}]
    asn = C.load_assignment()[[C.KEY, C.GROUP, C.TARGET]]
    m = ours.merge(asn, on=C.KEY, suffixes=("_ours", "_asn"))
    lab = int((m[C.TARGET + "_ours"] == m[C.TARGET + "_asn"]).sum())
    grp = int((m[C.GROUP + "_ours"] == m[C.GROUP + "_asn"]).sum())
    return [
        _row("우리 Train ↔ 배정표 mol_id", len(m), 5631, len(m) == 5631),
        _row("라벨 일치", lab, 5631, lab == 5631),
        _row("inchikey 일치", grp, 5631, grp == 5631),
    ]


def check_no_test(df: pd.DataFrame) -> dict:
    """Test1 · Test2 가 섞여 있지 않은지. 스캐폴드의 분할 파일을 **읽기만** 한다.

    주의 · 이 함수는 Test 의 mol_id 목록만 본다. 라벨도 피처도 읽지 않는다.
    """
    p = C.SCAFFOLD / "test" / "test1_test2_split_v1.csv"
    if not p.exists():
        return {"확인": "Test 혼입", "값": "원본 없음 — 건너뜀",
                "기대": "0건", "판정": "SKIP"}
    t = pd.read_csv(p, usecols=[C.KEY, "test_split_v2"])
    hit = df[C.KEY].isin(set(t[C.KEY])).sum()
    return _row("Test1·Test2 혼입", int(hit), 0, hit == 0)


def load() -> pd.DataFrame:
    """배정표 + 피처. QC 를 통과하지 못하면 여기서 멈춘다."""
    df = C.load_features()
    asn = C.load_assignment()[[C.KEY, C.ROLE]]
    before = len(df)
    df = df.merge(asn, on=C.KEY, how="inner")
    if len(df) != before:
        raise SystemExit(f"배정표 결합으로 행이 바뀌었다 {before} → {len(df)}")

    table = pd.concat([qc(df),
                       pd.DataFrame(cross_check()),
                       pd.DataFrame([check_no_test(df)])],
                      ignore_index=True)
    bad = table[table["판정"] == "FAIL"]
    if len(bad):
        print(table.to_string(index=False))
        raise SystemExit(f"\nQC 실패 {len(bad)}건 — 여기서 멈춘다")
    return df


def masks(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    return df[C.ROLE] == SUB, df[C.ROLE] == VAL


def main() -> None:
    df = C.load_features()
    asn = C.load_assignment()[[C.KEY, C.ROLE]]
    df = df.merge(asn, on=C.KEY, how="inner")
    table = pd.concat([qc(df),
                       pd.DataFrame(cross_check()),
                       pd.DataFrame([check_no_test(df)])],
                      ignore_index=True)
    print(table.to_string(index=False))

    out = C.outdir("보고서") / "QC.xlsx"
    table.to_excel(out, index=False)
    print(f"\n→ {out.relative_to(C.BASE)}")

    bad = (table["판정"] == "FAIL").sum()
    print("통과" if not bad else f"**실패 {bad}건**")


if __name__ == "__main__":
    sys.exit(main())
