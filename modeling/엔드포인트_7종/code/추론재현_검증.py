"""PoC 추론 모듈이 번들과 같은 블록 값을 내는지 대조한다.

PoC 는 SMILES 하나를 받아 블록을 **그 자리에서** 만들어야 한다. 그 구현은
`edc_screening_app/core/endpoint_features.py` 이고, 이 스크립트는 그 모듈을
**그대로 불러** 번들 행렬과 셀 단위로 맞댄다. 구현을 여기 다시 쓰지 않는다 —
두 벌이 되면 한쪽만 고쳐 놓고 「검증 통과」를 보게 된다.

여기서 불일치가 나오면 그 블록을 쓰는 엔드포인트는 PoC 에 올릴 수 없다 —
학습 때와 다른 값이 들어가 예측이 조용히 어긋난다.

대조 대상
  D_A(12) · D_CT(18) · D_B(185) · F(7) · M_A(150) · M_B(156) · M_CT(167)
  MOR_A(2048) · Morgan 희소환경(MOR_B 어휘의 원재료)

표본은 기본이 전체 5,631건이다. **줄이지 말 것** — 400건 표본에서는
Co·Sn 이 든 3건이 빠져 부분전하 불일치가 보이지 않았다.

사용 · python code/추론재현_검증.py <ROOT> <edc_screening_app 경로> [--n 5631]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = pathlib.Path(__file__).resolve().parent


def b184_names(root: pathlib.Path) -> list[str]:
    """D_B 184종 · **열 순서의 정의**는 이 목록 CSV 다 (이름 오름차순)."""
    t = pd.read_csv(root / "data" / "원본" / "B_디스크립터184_목록.csv",
                    encoding="utf-8-sig")
    names = t[t.columns[0]].tolist()
    assert len(names) == 184, len(names)
    assert names == sorted(names), "목록이 정렬 순서가 아니다"
    return names


def cmp_block(name: str, got: np.ndarray, want: np.ndarray,
              tol: float = 0.0) -> dict:
    """셀 단위 비교. NaN 은 양쪽 모두 NaN 이면 같다고 본다."""
    g, w = np.asarray(got, float), np.asarray(want, float)
    assert g.shape == w.shape, (name, g.shape, w.shape)
    both_nan = np.isnan(g) & np.isnan(w)
    diff = np.abs(g - w)
    bad = ~(both_nan | (diff <= tol))
    n_bad = int(bad.sum())
    worst = float(np.nanmax(np.where(bad, diff, 0.0))) if n_bad else 0.0
    return {"블록": name, "셀": int(g.size), "불일치_셀": n_bad,
            "불일치_행": int(bad.any(axis=1).sum()), "최대오차": worst,
            "판정": "일치" if n_bad == 0 else "불일치"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("app", help="edc_screening_app 경로")
    ap.add_argument("--n", type=int, default=5631)
    a = ap.parse_args()
    root = pathlib.Path(a.root)

    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(pathlib.Path(a.app)))
    import blocks as BL                              # noqa: PLC0415
    import spec as S                                 # noqa: PLC0415
    from core import endpoint_features as EF         # noqa: PLC0415

    bd = BL.Bundle(root / "bundle")
    prep = pd.read_parquet(root / "data" / "원본" / "prepared.parquet",
                           columns=[S.KEY, S.SMILES])
    prep[S.KEY] = prep[S.KEY].astype(str)
    prep = prep.drop_duplicates(subset=[S.KEY])
    smi = (bd.rows[[S.KEY]].merge(prep, on=S.KEY, how="left",
                                  validate="one_to_one")[S.SMILES].tolist())
    assert all(isinstance(s, str) for s in smi)

    rng = np.random.default_rng(S.SEED)
    idx = np.sort(rng.choice(len(smi), size=min(a.n, len(smi)), replace=False))
    print(f"RDKit {rdkit.__version__} · 번들 빌드 {bd.built_on['rdkit']} · "
          f"표본 {len(idx):,} / {len(smi):,}")
    if rdkit.__version__ != bd.built_on["rdkit"]:
        print("  ! 번들과 RDKit 버전이 다르다 — 디스크립터가 어긋날 수 있다")

    # 추론측 구현이 쓰는 열 순서가 모델링측 정의와 같은지 먼저 본다
    assert list(EF.DESC18) == list(S.DESC18), "D_CT 열 순서가 다르다"
    assert list(EF.DESC12) == list(S.DESC12), "D_A 열 순서가 다르다"
    assert list(EF.FLAG7) == list(S.FLAG7), "F 열 순서가 다르다"
    for k, cols in (("M_A", S.MACCS_A), ("M_B", S.MACCS_B), ("M_CT", S.MACCS_CT)):
        assert [f"MACCS_{i}" for i in EF.MACCS_BITS[k]] == list(cols), f"{k} 비트가 다르다"

    names_b = b184_names(root)
    t0 = time.perf_counter()
    mols = [Chem.MolFromSmiles(smi[i]) for i in idx]
    assert all(m is not None for m in mols)

    d18 = np.array([[EF.desc18(m)[c] for c in S.DESC18] for m in mols])
    d12 = d18[:, [S.DESC18.index(c) for c in S.DESC12]]
    flg = np.array([[EF.flags(m)[c] for c in S.FLAG7] for m in mols], float)
    mac = np.array([EF.maccs(m) for m in mols], float)
    mora = np.array([EF.morgan_a(m) for m in mols], float)
    print(f"  밀집·지문 {time.perf_counter() - t0:.0f}초 · D_B 계산 시작", flush=True)

    db = np.array([EF.desc_b(m, names_b) for m in mols])
    print(f"  D_B 포함 전체 {time.perf_counter() - t0:.0f}초", flush=True)

    col = {c: i for i, c in enumerate(S.MACCS_CT)}
    rows = [
        cmp_block("D_A (12)", d12, bd.blocks["D_A"][idx], tol=5e-5),
        cmp_block("D_CT (18)", d18, bd.blocks["D_CT"][idx], tol=5e-5),
        cmp_block("D_B (185)", db, bd.blocks["D_B"][idx], tol=1e-6),
        cmp_block("F (7)", flg, bd.blocks["F"][idx]),
        cmp_block("M_A (150)", mac[:, [col[c] for c in S.MACCS_A]],
                  bd.blocks["M_A"][idx]),
        cmp_block("M_B (156)", mac[:, [col[c] for c in S.MACCS_B]],
                  bd.blocks["M_B"][idx]),
        cmp_block("M_CT (167)", mac, bd.blocks["M_CT"][idx]),
        cmp_block("MOR_A (2048)", mora, bd.blocks["MOR_A"][idx]),
    ]

    # Morgan 희소환경 — MOR_B 어휘의 원재료. 분자별 환경 집합이 같은지 본다
    env_bad = 0
    for k, i in enumerate(idx):
        want = np.sort(bd.env_id[bd.env_row == i])
        got = np.sort(EF.morgan_envs(mols[k]))
        if got.size != want.size or not np.array_equal(got, want):
            env_bad += 1
    rows.append({"블록": "Morgan 희소환경", "셀": len(idx), "불일치_셀": env_bad,
                 "불일치_행": env_bad, "최대오차": 0.0,
                 "판정": "일치" if env_bad == 0 else "불일치"})

    d = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print()
    print(d.to_string(index=False))

    out = root / "outputs" / "최종모델_7종"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "추론재현_검증.csv", index=False, encoding="utf-8-sig")
    (out / "추론재현_검증.json").write_text(json.dumps({
        "구현": "edc_screening_app/core/endpoint_features.py",
        "rdkit_추론": rdkit.__version__, "rdkit_번들": bd.built_on["rdkit"],
        "번들_signature": bd.signature,
        "표본": int(len(idx)), "전체": int(len(smi)), "시드": S.SEED,
        "허용오차": {"D_A": 5e-5, "D_CT": 5e-5, "D_B": 1e-6, "그외": 0},
        "결과": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    bad = d[d.판정 == "불일치"]
    print(f"\n불일치 블록 {len(bad)} / {len(d)}")
    if len(bad):
        print("  " + ", ".join(bad.블록))
    print(f"저장 · {out / '추론재현_검증.csv'}")


if __name__ == "__main__":
    main()
