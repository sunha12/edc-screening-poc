"""번들 생성 — 머신 B 가 RDKit 없이 돌 수 있게 행렬을 전부 만들어 묶는다.

이 스크립트만 RDKit·pyarrow 를 쓴다. 이 노트북에서 한 번 돌리고, 결과
`bundle/` 폴더를 머신 B 로 옮기면 그쪽은 numpy · pandas · scikit-learn 만
있으면 된다.

왜 행렬을 실어 보내는가
  머신 B 가 SMILES 에서 지문을 다시 만들면 RDKit 버전 차이가 MACCS·Morgan
  비트를 바꿀 수 있다. 그러면 같은 SVM 이 다른 입력을 받은 셈이 되고
  두 머신 결과를 합칠 수 없다. 행렬을 고정해 보내고 해시로 대조한다.

Mor_B(1024) 는 (엔드포인트 × fold) 학습부에서 어휘를 뽑으므로 35벌이 필요하다.
행렬을 다 보내는 대신 **raw Morgan environment 희소쌍**만 보내고 머신 B 가
numpy 로 어휘를 다시 고른다 — 빈도 내림차순, 동일 빈도는 env_id 오름차순.
RDKit 이 만드는 것은 환경 ID 목록까지이고 그 뒤는 순수 정렬이라 재현된다.

사용
  python code/build_bundle.py                 번들 생성
  python code/build_bundle.py --out <경로>     위치 지정
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import platform
import time

import numpy as np
import pandas as pd

import registry as R
import spec as S

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent

#: 원본은 이 폴더 안에만 있다. 다른 폴더를 참조하지 않는다 — 출처는 data/원본/출처.md
SRC = ROOT / "data" / "원본"
FOLD_FILE = SRC / "random_cv_fold_assignment_v1.csv"
PREPARED = SRC / "prepared.parquet"
B_DESC = SRC / "B_디스크립터184_계산값.parquet"
B_LIST = SRC / "B_디스크립터184_목록.csv"


def digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str).encode("utf-8")


def b_descriptor_names() -> list[str]:
    t = pd.read_csv(B_LIST, encoding="utf-8-sig")
    names = t[t.columns[0]].tolist()
    assert len(names) == 184, f"B 목록이 184종이 아니다 · {len(names)}"
    return names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "bundle"))
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    # ── 1. 행 명단 — fold 배정 파일이 Train 명단 그 자체다 ──────────────
    rows = pd.read_csv(FOLD_FILE)
    assert len(rows) == S.N_TRAIN, f"fold 파일이 {S.N_TRAIN}행이 아니다 · {len(rows)}"
    rows[S.KEY] = rows[S.KEY].astype(str)
    assert rows[S.KEY].is_unique
    assert set(rows[S.FOLD]) == set(S.FOLDS)
    print(f"[1] 행 명단 {len(rows):,} · fold {sorted(set(rows[S.FOLD]))}")

    # ── 2. prepared.parquet — 명단 순서로 정렬 ─────────────────────────
    need = ([S.KEY, S.SMILES] + list(S.ENDPOINTS) + S.DESC18 + S.FLAG7
            + S.MACCS_CT + S.MORGAN_A_COLS)
    p = pd.read_parquet(PREPARED, columns=need)
    p[S.KEY] = p[S.KEY].astype(str)
    p = p.drop_duplicates(subset=[S.KEY])
    p = rows[[S.KEY]].merge(p, on=S.KEY, how="left", validate="one_to_one")
    assert len(p) == S.N_TRAIN
    assert p[S.SMILES].notna().all(), "SMILES 결측"
    print(f"[2] prepared 조인 {p.shape}")

    # ── 3. B 디스크립터 185 ────────────────────────────────────────────
    bn = b_descriptor_names()
    b = pd.read_parquet(B_DESC, columns=[S.KEY] + bn + ["desc_imputed"])
    b[S.KEY] = b[S.KEY].astype(str)
    b = rows[[S.KEY]].merge(b, on=S.KEY, how="left", validate="one_to_one")
    assert len(b) == S.N_TRAIN
    print(f"[3] B 디스크립터 {len(bn)} + desc_imputed")

    # ── 4. 엔드포인트 라벨 ────────────────────────────────────────────
    lab = p[list(S.ENDPOINTS)].to_numpy(dtype=np.int8)
    assert set(np.unique(lab)) <= {-1, 0, 1}, "라벨에 -1/0/1 아닌 값"
    print("[4] 엔드포인트 라벨")
    for j, ep in enumerate(S.ENDPOINTS):
        v = lab[:, j]
        used = int((v != S.MISSING).sum())
        pos = int((v == 1).sum())
        print(f"    {ep:16} 유효 {used:,} · 양성 {pos:,} "
              f"({pos / used * 100:.2f}%) · 미측정 {S.N_TRAIN - used:,}")

    # ── 5. RDKit 분자 · 입체중심 보정 ─────────────────────────────────
    #
    # `prepared.parquet` 의 `desc_Stereocenters` 는
    # `CalcNumAtomStereoCenters(AddHs(mol))` 로 계산된 값이다 (RF 시절 정의).
    # 오버럴 exhaustive 는 `Modeling_07` 셀 7-3 에서 이 열만
    # `FindMolChiralCenters(mol, includeUnassigned=True)` 로 덮어쓰고 돌렸고,
    # 현재 PoC 최종 XGB 도 같은 정의를 쓴다 (`core/predict.py`).
    # 조건을 맞추려면 여기서도 덮어써야 한다. 원본 파일은 고치지 않는다.
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")

    mols = []
    for i, smi in enumerate(p[S.SMILES].tolist()):
        m = Chem.MolFromSmiles(smi)
        assert m is not None, f"SMILES 파싱 실패 · 행 {i}"
        mols.append(m)

    before = p["desc_Stereocenters"].to_numpy(dtype=float)
    after = np.asarray([float(len(Chem.FindMolChiralCenters(
        m, includeUnassigned=True))) for m in mols])
    p["desc_Stereocenters"] = after
    n_diff = int((before != after).sum())
    print(f"[5] 입체중심 보정 · FindMolChiralCenters(includeUnassigned=True)")
    print(f"    prepared.parquet 값과 다른 행 {n_diff:,} / {S.N_TRAIN:,}"
          f" · 합계 {before.sum():,.0f} → {after.sum():,.0f}")

    # ── 6. 밀집 블록 ──────────────────────────────────────────────────
    blocks: dict[str, np.ndarray] = {
        "D_A": p[S.DESC12].to_numpy(dtype=np.float64),
        "D_B": b[bn + ["desc_imputed"]].to_numpy(dtype=np.float64),
        "D_CT": p[S.DESC18].to_numpy(dtype=np.float64),
        "F": p[S.FLAG7].to_numpy(dtype=np.float64),
        "M_A": p[S.MACCS_A].to_numpy(dtype=np.uint8),
        "M_B": p[S.MACCS_B].to_numpy(dtype=np.uint8),
        "M_CT": p[S.MACCS_CT].to_numpy(dtype=np.uint8),
        "MOR_A": p[S.MORGAN_A_COLS].to_numpy(dtype=np.uint8),
    }
    want = {"D_A": 12, "D_B": 185, "D_CT": 18, "F": 7,
            "M_A": 150, "M_B": 156, "M_CT": 167, "MOR_A": 2048}
    for k, m in blocks.items():
        assert m.shape == (S.N_TRAIN, want[k]), (k, m.shape)
    for k in ("M_A", "M_B", "M_CT", "MOR_A"):
        assert np.isin(blocks[k], (0, 1)).all(), f"{k} 가 이진값이 아니다"
    assert np.array_equal(
        blocks["D_A"][:, S.DESC12.index("desc_Stereocenters")], after)
    assert np.array_equal(
        blocks["D_CT"][:, S.DESC18.index("desc_Stereocenters")], after)
    print("[6] 밀집 블록 " + " · ".join(f"{k} {v}" for k, v in want.items()))

    # ── 7. raw Morgan environment ─────────────────────────────────────
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=S.MORGAN_RADIUS, includeChirality=S.MORGAN_CHIRALITY)

    env_rows, env_ids = [], []
    for i, mol in enumerate(mols):
        keys = sorted(gen.GetSparseCountFingerprint(mol).GetNonzeroElements())
        env_rows.extend([i] * len(keys))
        env_ids.extend(int(k) for k in keys)
    env_row = np.asarray(env_rows, dtype=np.int32)
    env_id = np.asarray(env_ids, dtype=np.int64)
    uniq = len(np.unique(env_id))
    print(f"[7] Morgan environment · 쌍 {len(env_id):,} · 고유 {uniq:,}"
          f" · 분자당 평균 {len(env_id) / S.N_TRAIN:.1f}")
    assert uniq >= S.MORGAN_B_NBITS, "고유 환경이 1,024개 미만"

    # ── 8. 레지스트리 ─────────────────────────────────────────────────
    reg = R.build()
    for c in reg.itertuples(index=False):
        n = 0
        if c.descriptor != "NONE":
            n += blocks[f"D_{c.descriptor}"].shape[1]
        if c.structure != "NONE":
            n += blocks["F"].shape[1]
        if c.maccs != "NONE":
            n += blocks[f"M_{c.maccs}"].shape[1]
        if c.morgan == "A":
            n += blocks["MOR_A"].shape[1]
        elif c.morgan == "B":
            n += S.MORGAN_B_NBITS
        assert n == c.n_features, (c.endpoint_combination_id, n, c.n_features)
    print(f"[8] 레지스트리 {len(reg)}조합 · 실제 행렬 열 수와 전부 일치")

    # ── 9. 저장 ───────────────────────────────────────────────────────
    packed = {}
    meta_pack = {}
    for k, m in blocks.items():
        if m.dtype == np.uint8:
            packed[k] = np.packbits(m, axis=1)
            meta_pack[k] = int(m.shape[1])
        else:
            packed[k] = m
    np.savez_compressed(out / "blocks.npz", **packed,
                        endpoint_labels=lab,
                        folds=rows[S.FOLD].to_numpy(dtype=np.int8),
                        morgan_env_row=env_row, morgan_env_id=env_id)
    rows[[S.KEY, S.GROUP, S.FOLD]].to_csv(out / "rows.csv",
                                          index=False, encoding="utf-8")
    reg.to_csv(out / "registry.csv", index=False, encoding="utf-8")

    digests = {k: digest(m) for k, m in blocks.items()}
    digests["endpoint_labels"] = digest(lab)
    digests["folds"] = digest(rows[S.FOLD].to_numpy(dtype=np.int8))
    digests["morgan_env_row"] = digest(env_row)
    digests["morgan_env_id"] = digest(env_id)
    digests["mol_id_order"] = hashlib.sha256(
        canonical(rows[S.KEY].tolist())).hexdigest()

    bundle_spec = {
        "experiment_id": "endpoint_7_exhaustive_v1",
        "endpoints": list(S.ENDPOINTS),
        "n_train": S.N_TRAIN,
        "missing_code": S.MISSING,
        "n_combinations": int(len(reg)),
        "block_widths": want | {"MOR_B": S.MORGAN_B_NBITS},
        "packed_widths": meta_pack,
        "baseline_params": S.BASELINE_PARAMS,
        "random_state": S.SEED,
        "folds": list(S.FOLDS),
        "cv_design": "RANDOM (받은 random_cv_fold 배정 · 재분할 없음)",
        "missing_row_rule": "엔드포인트별로 라벨이 -1 인 행만 제외 · fold 배정은 불변",
        "stereocenters": ("FindMolChiralCenters(mol, includeUnassigned=True)"
                          " · prepared.parquet 의 "
                          "CalcNumAtomStereoCenters(AddHs) 값을 덮어씀 — "
                          "오버럴 Modeling_07 셀 7-3 과 동일"),
        "preprocessing": S.PREPROCESSING,
        "morgan_b": S.MORGAN_B_NOTE,
        "morgan": {"radius": S.MORGAN_RADIUS,
                   "include_chirality": S.MORGAN_CHIRALITY},
        "primary_metric": "auprc",
        "decision_threshold": S.DECISION_THRESHOLD,
        "input_digests": digests,
    }
    # 서명에 환경(라이브러리 버전)은 넣지 않는다 — 두 머신 결과를 합치기 위해서다.
    # 환경은 job 별 manifest 에 기록되므로 어디서 돌았는지는 남는다.
    signature = hashlib.sha256(canonical(bundle_spec)).hexdigest()
    (out / "spec.json").write_text(json.dumps(
        {"run_signature": signature,
         "specification": bundle_spec,
         "built_on": {"host": platform.node(),
                      "python": platform.python_version(),
                      "numpy": np.__version__,
                      "pandas": pd.__version__,
                      "rdkit": rdBase.rdkitVersion,
                      "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}},
        indent=2, ensure_ascii=False), encoding="utf-8")

    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    print(f"\n[9] 저장 · {out}")
    for f in sorted(out.iterdir()):
        if f.is_file():
            print(f"    {f.name:16} {f.stat().st_size / 1e6:7.2f} MB")
    print(f"    합계 {size / 1e6:.1f} MB")
    print(f"\nrun_signature {signature}")
    print(f"소요 {time.perf_counter() - t0:.0f}초")


if __name__ == "__main__":
    main()
