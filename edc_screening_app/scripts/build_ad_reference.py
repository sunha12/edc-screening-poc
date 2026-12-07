# -*- coding: utf-8 -*-
"""적용범위(AD) 판정 기준값 생성 — 산출물 B3 · B5 · E2 · E4

AD 5개 방법을 전부 계산하려면 학습셋에서 미리 뽑아둬야 하는 값들이 있다.
기획서 09-1 결정 3(5방법 계산 후 조합 선택)을 실행하기 위한 준비 작업이다.

생성 파일
---------
models/scaler.json          B5 · Descriptor 표준화 평균·표준편차 + 대치값
models/maccs_matrix.npz     B3 · 유사물질 검색용 MACCS 행렬
models/ad_reference.json    E2 · E4 · Leverage 역행렬 · 유사도 분위 · Euclidean 기준

판정 공간
---------
AD 판정은 표준화 값 기준으로 한다 (기획서 09-1 결정 1).
ProtoPRED QPRF 6.1.b가 "standardised value outside the range" 방식이다.
단 QMRF 5.4 기재는 원값으로 하므로 descriptor_stats.json을 함께 쓴다.
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RDLogger.DisableLog("rdApp.*")

from core import featurize as F  # noqa: E402

SRC = pathlib.Path(
    r"C:\Users\user\OneDrive\바탕 화면\claude\캡스톤"
    r"\data\EDC_PredDB\processed\with_descriptors.csv"
)
OUT = ROOT / "models"

#: 학습에 실제로 쓴 5,631건의 명단. 예전에는 label_confidence != "Low" 로
#: 7,039건을 전부 썼는데 거기에는 Test1·Test2 가 섞여 있었다. 평가용
#: 물질이 「학습 분포」에 들어가면 적용범위가 실제보다 넓어진다.
SPLIT = (SRC.parents[3] / "모델링" / "스캐폴드_모델링" / "data" / "train"
         / "random_cv_fold_assignment_v1.csv")
SIM_PERCENTILE = 10.0  # 기획서 09-1 결정 4 · 최근접 유사도 분포 하위 10%


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    meta = {"generated_at": stamp, "generated_from": str(SRC),
            "status": "확정 · Train 5,631 · 모델 기술자 12개",
            "basis": "학습셋은 random_cv_fold_assignment_v1.csv 의 Train, "
                     "기술자는 최종모델 파이프라인이 쓰는 열"}

    df = pd.read_csv(SRC, usecols=["mol_id", "smiles_canonical", "label_confidence"])
    keep = set(pd.read_csv(SPLIT, usecols=["mol_id"]).mol_id)
    train = df[df.mol_id.isin(keep)].reset_index(drop=True)
    print(f"학습셋 {len(train)}건 (전처리 {len(df)}건 중 Train 만)")
    assert len(train) == len(keep), f"명단 {len(keep)} 과 다릅니다 · {len(train)}"

    # ------------------------------------------------ feature 계산
    print("feature 계산 중...")
    mol_ids, smiles, desc_rows, maccs_list = [], [], [], []
    for i, (mid, smi) in enumerate(zip(train.mol_id, train.smiles_canonical)):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        d, _ = F.compute_descriptors(mol)
        mol_ids.append(mid)
        smiles.append(smi)
        desc_rows.append(d)
        maccs_list.append(MACCSkeys.GenMACCSKeys(mol))
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(train)}")
    n = len(desc_rows)
    print(f"  완료 {n}건")

    # 적용범위는 **이 모델이** 판단할 자격이 있는지를 묻는 것이므로 모델이
    # 실제로 보는 기술자만 쓴다. 예전에는 featurize 가 계산할 수 있는 18개를
    # 전부 넣어, 모델이 보지도 않는 TPSA·logS 때문에 물질이 탈락할 수 있었다.
    # 목록은 저장된 파이프라인에서 직접 읽는다 — 적어 두면 어긋난다.
    from core import predict as P
    model_desc = {c for c in P.dense_columns() if c.startswith("desc_")}
    cols = [c for c in F.DESCRIPTOR_COLUMNS if c in model_desc]
    assert len(cols) == len(model_desc), (
        f"모델 기술자 {len(model_desc)}개 중 {len(cols)}개만 계산됩니다")
    print(f"기술자 {len(cols)}개 · {[c[5:] for c in cols]}")
    X_raw = np.array([[r[c] for c in cols] for r in desc_rows], dtype=float)

    # ------------------------------------------------ B5 · 대치 + 표준화
    median = np.nanmedian(X_raw, axis=0)
    n_imputed = int(np.isnan(X_raw).sum())
    X = np.where(np.isnan(X_raw), median, X_raw)
    mean, std = X.mean(axis=0), X.std(axis=0, ddof=1)
    std_safe = np.where(std == 0, 1.0, std)
    Z = (X - mean) / std_safe

    (OUT / "scaler.json").write_text(json.dumps({
        **meta, "columns": cols, "n_molecules": n,
        "mean": mean.round(8).tolist(), "std": std.round(8).tolist(),
        "impute_median": median.round(8).tolist(),
        "n_imputed_cells": n_imputed,
        "note": "결측은 학습셋 중앙값으로 대치하고 QPRF 3.2.사에 대치 사실을 표시한다",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nB5 scaler · 대치 셀 {n_imputed}개 · 분산 0 컬럼 "
          f"{[cols[i] for i in np.flatnonzero(std == 0)] or '없음'}")

    # ------------------------------------------------ B3 · MACCS 행렬
    M = np.zeros((n, F.MACCS_NBITS), dtype=np.uint8)
    for i, fp in enumerate(maccs_list):
        DataStructs.ConvertToNumpyArray(fp, M[i])
    np.savez_compressed(OUT / "maccs_matrix.npz",
                        maccs=np.packbits(M, axis=1),
                        mol_id=np.array(mol_ids, dtype=object),
                        smiles=np.array(smiles, dtype=object),
                        n_bits=np.array([F.MACCS_NBITS]))
    print(f"B3 maccs_matrix · {M.shape} · "
          f"{(OUT / 'maccs_matrix.npz').stat().st_size / 1024:.0f} KB")

    # ------------------------------------------------ E4 · Leverage
    # h_i = z_i' (Z'Z)^-1 z_i · 표준화 공간 · 임계값 3p/n (ProtoPRED 방식)
    p = Z.shape[1]
    ZtZ = Z.T @ Z
    ZtZ_inv = np.linalg.pinv(ZtZ)          # 다중공선성 대비 pseudo-inverse
    h_train = np.einsum("ij,jk,ik->i", Z, ZtZ_inv, Z)
    lev_thr = 3.0 * p / n
    print(f"\nE4 Leverage · p={p} n={n} 임계값 3p/n={lev_thr:.6f}")
    print(f"  학습셋 leverage  mean {h_train.mean():.6f}  "
          f"median {np.median(h_train):.6f}  max {h_train.max():.6f}")
    print(f"  임계값 초과 학습셋 물질 {int((h_train > lev_thr).sum())}건 "
          f"({(h_train > lev_thr).mean() * 100:.1f}%)")

    # ------------------------------------------------ E4 · Euclidean
    # ProtoPRED 기준 · 입력물질의 '가장 먼 학습셋 물질과의 거리'가
    # 학습셋 내 최대 쌍거리보다 작으면 적용범위 내
    print("Euclidean 쌍거리 계산 중...")
    sq = (Z ** 2).sum(axis=1)
    max_pair, dist_sum, dist_cnt = 0.0, 0.0, 0
    CH = 512
    for s in range(0, n, CH):
        e = min(s + CH, n)
        d2 = sq[s:e, None] + sq[None, :] - 2.0 * (Z[s:e] @ Z.T)
        np.maximum(d2, 0.0, out=d2)
        d = np.sqrt(d2)
        max_pair = max(max_pair, float(d.max()))
        dist_sum += float(d.sum())
        dist_cnt += d.size
    mean_pair = (dist_sum - 0.0) / (dist_cnt - n)   # 대각(0) 제외
    print(f"  최대 쌍거리 {max_pair:.2f} · 평균 쌍거리 {mean_pair:.2f}")

    # ------------------------------------------------ E2 · 유사도 임계값
    #
    # 두 가지 분포를 계산한다.
    #   nn_all   · 학습셋 내 최근접 유사도 (자기 자신만 제외)
    #   nn_novel · 같은 Murcko scaffold를 제외한 최근접 유사도
    #
    # 임계값은 nn_novel에서 산출한다. Tox21은 7,039건에 고유 scaffold가
    # 약 2,084개뿐인 밀집 데이터셋이라 nn_all 분포가 위로 치우쳐 있다.
    # 그 분포의 하위 10%를 외부 신규 물질 판정에 쓰면 과도하게 엄격해진다.
    # ProtoPRED이 '외부셋의 10%' 기준을 쓰는 것과 같은 취지를 우리 데이터로
    # 구현한 것이 scaffold 제외 분포다.
    print("최근접 유사도 분포 계산 중 (scaffold 제외 분포 포함)...")
    scaffolds = []
    for smi in smiles:
        try:
            scaffolds.append(MurckoScaffold.MurckoScaffoldSmiles(smi))
        except Exception:  # noqa: BLE001
            scaffolds.append("")
    scaf_arr = np.array(scaffolds, dtype=object)
    print(f"  고유 scaffold {len(set(scaffolds))}개")

    nn_all = np.empty(n, dtype=float)
    nn_novel = np.empty(n, dtype=float)
    for i in range(n):
        sims = np.array(DataStructs.BulkTanimotoSimilarity(maccs_list[i], maccs_list))
        sims[i] = -1.0
        nn_all[i] = sims.max()
        mask = scaf_arr != scaf_arr[i]
        nn_novel[i] = sims[mask].max() if mask.any() else -1.0
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{n}")

    def _pct(a: np.ndarray) -> dict[str, float]:
        return {f"p{q}": round(float(np.percentile(a, q)), 4)
                for q in (1, 5, 10, 25, 50, 75, 90)}

    pct_all, pct_novel = _pct(nn_all), _pct(nn_novel[nn_novel >= 0])
    sim_thr = float(np.percentile(nn_novel[nn_novel >= 0], SIM_PERCENTILE))
    pct = pct_novel
    print(f"  전체 기준       {pct_all}")
    print(f"  scaffold 제외   {pct_novel}")
    print(f"  임계값 (scaffold 제외 분포 하위 {SIM_PERCENTILE:.0f}%) = {sim_thr:.4f}")
    print(f"    · 전체 기준으로 잡으면 {float(np.percentile(nn_all, SIM_PERCENTILE)):.4f} "
          f"(과도하게 엄격) · 참고 ProtoPRED 0.528")
    for t in (0.528, 0.60, sim_thr, 0.70):
        print(f"    임계값 {t:.4f} → scaffold 제외 기준 탈락 "
              f"{float((nn_novel[nn_novel >= 0] < t).mean()) * 100:.1f}%")

    (OUT / "ad_reference.json").write_text(json.dumps({
        **meta, "n_molecules": n, "columns": cols,
        "space": "standardized",
        "leverage": {
            "p": int(p), "n": int(n), "threshold": round(lev_thr, 8),
            "threshold_formula": "3p/n",
            "ZtZ_inv": np.round(ZtZ_inv, 10).tolist(),
            "train_mean": round(float(h_train.mean()), 8),
            "train_max": round(float(h_train.max()), 8),
            "train_exceed_ratio": round(float((h_train > lev_thr).mean()), 4),
        },
        "euclidean": {
            "train_max_pairwise": round(max_pair, 4),
            "train_mean_pairwise": round(mean_pair, 4),
            "criterion": "입력물질의 최대 거리가 train_max_pairwise 이하이면 적용범위 내",
        },
        "similarity": {
            "fingerprint": "MACCS", "metric": "Tanimoto",
            "percentile_used": SIM_PERCENTILE,
            "threshold": round(sim_thr, 4),
            "basis": "same-scaffold-excluded nearest-neighbour distribution",
            "nn_percentiles_scaffold_excluded": pct_novel,
            "nn_percentiles_all": pct_all,
            "threshold_if_all_basis": round(float(np.percentile(nn_all, SIM_PERCENTILE)), 4),
            "n_unique_scaffolds": len(set(scaffolds)),
            "note": "Tox21은 고유 scaffold가 적은 밀집 데이터셋이라 전체 기준 "
                    "최근접 유사도 분포가 위로 치우친다. 외부 신규 물질 판정에는 "
                    "같은 scaffold를 제외한 분포를 써야 한다. ProtoPRED이 외부셋 "
                    "10% 기준을 쓰는 것과 같은 취지.",
        },
        "methods_default": ["descriptor_range", "fragments", "similarity", "leverage"],
        "methods_available": ["descriptor_range", "fragments", "similarity",
                             "leverage", "euclidean"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nE2·E4 ad_reference.json · "
          f"{(OUT / 'ad_reference.json').stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
