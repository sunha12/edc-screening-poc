"""PoC 추론 경로가 학습 때와 같은 입력·같은 확률을 내는지 끝에서 끝까지 대조한다.

`추론재현_검증.py` 는 블록 값을 쌓아 비교한다. 이 스크립트는 한 단계 더
가서 **PoC 가 실제로 쓰는 코드**(`core.endpoint_features.build_row` →
`core.predict_endpoints.score`)로 돌린다. 블록 값이 같아도 조립 순서나
MACCS 비트 선택, Mor_B 어휘 순서가 어긋나면 여기서 잡힌다.

두 경로
  A · 번들 행렬에서 조립한 입력 (학습이 쓴 그 행)
  B · SMILES → PoC 모듈이 만든 입력

A 와 B 가 셀 단위로 같고, 두 입력에 대한 `predict_proba` 가 같아야 한다.

사용 · python code/PoC_추론_대조.py <ROOT> <edc_screening_app 경로> [--n 200]
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("app")
ap.add_argument("--n", type=int, default=200)
a = ap.parse_args()

ROOT = pathlib.Path(a.root)
APP = pathlib.Path(a.app)
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(APP))

import blocks as BL                              # noqa: E402
import spec as S                                 # noqa: E402
from core import endpoint_features as EF         # noqa: E402
from core import predict_endpoints as PE         # noqa: E402


def bundle_row(bd: BL.Bundle, ep: str, sp: dict, i: int) -> np.ndarray:
    """경로 A · 번들 행렬에서 사양의 블록 순서대로 조립한다."""
    parts = []
    for b in sp["블록"]:
        if b == "MOR_B":
            vocab = np.asarray(sp["MorB_어휘"], dtype=np.int64)
            e = bd.env_id[bd.env_row == i]
            x = np.zeros(len(vocab), dtype=np.uint8)
            if e.size:
                j = np.searchsorted(vocab, e)
                ok = (j < len(vocab)) & (vocab[np.minimum(j, len(vocab) - 1)] == e)
                x[j[ok]] = 1
            parts.append(x.astype(np.float64))
        else:
            parts.append(bd.blocks[b][i].astype(np.float64))
    return np.concatenate(parts).reshape(1, -1)


def main() -> None:
    bd = BL.Bundle(ROOT / "bundle")
    if not PE.available():
        raise SystemExit(f"엔드포인트 모델 7종이 없다 · {PE.MODEL_DIR}")

    prep = pd.read_parquet(ROOT / "data" / "원본" / "prepared.parquet",
                           columns=[S.KEY, S.SMILES])
    prep[S.KEY] = prep[S.KEY].astype(str)
    prep = prep.drop_duplicates(subset=[S.KEY])
    j = bd.rows[[S.KEY]].merge(prep, on=S.KEY, how="left", validate="one_to_one")
    smi, mid = j[S.SMILES].tolist(), j[S.KEY].tolist()

    rng = np.random.default_rng(S.SEED)
    rows = []
    for ep in PE.ORDER:
        sp = PE.specs()[ep]
        y = bd.label(ep)
        use = np.flatnonzero(y != S.MISSING)
        pick = np.sort(rng.choice(use, size=min(a.n, len(use)), replace=False))

        t0 = time.perf_counter()
        bad_x = bad_p = 0
        worst_x = worst_p = 0.0
        mdl = PE.model(ep)
        for i in pick:
            mol = Chem.MolFromSmiles(smi[i])
            xa = bundle_row(bd, ep, sp, int(i))
            xb = EF.build_row(mol, sp)
            dx = np.abs(np.nan_to_num(xa, nan=-9e9) - np.nan_to_num(xb, nan=-9e9))
            same_nan = np.isnan(xa) == np.isnan(xb)
            if not same_nan.all() or dx.max() > 0:
                bad_x += 1
                worst_x = max(worst_x, float(dx.max()))
            pa = float(mdl.predict_proba(xa)[:, 1][0])
            pb = float(mdl.predict_proba(xb)[:, 1][0])
            # 같은 값을 담은 배열이라도 메모리 배치가 달라 500그루 평균의
            # 합산 순서가 바뀐다. 기계 오차(~1e-16)는 불일치가 아니다.
            if abs(pa - pb) > 1e-12:
                bad_p += 1
            worst_p = max(worst_p, abs(pa - pb))

        # 판정이 임계값과 맞물리는지도 한 건 확인한다
        m0 = Chem.MolFromSmiles(smi[pick[0]])
        r0 = PE.score(ep, m0)
        rows.append({
            "endpoint": ep, "모델": f"{sp['모델']} {sp['조합']} {sp['설정']}",
            "열수": sp["열수"], "표본": len(pick),
            "입력_불일치": bad_x, "입력_최대오차": worst_x,
            "확률_불일치": bad_p, "확률_최대오차": worst_p,
            "판정": "일치" if bad_x == 0 and bad_p == 0 else "불일치",
            "예시_mol_id": mid[pick[0]],
            "예시_확률": round(r0["probability"], 6),
            "임계값": round(r0["threshold"], 6), "예시_판정": r0["label"],
            "초": round(time.perf_counter() - t0, 1),
        })
        print(f"  {ep:14} {rows[-1]['판정']} · 입력 불일치 {bad_x}/{len(pick)} · "
              f"확률 불일치 {bad_p}/{len(pick)} · {rows[-1]['초']}초", flush=True)

    d = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print()
    print(d.drop(columns=["초"]).to_string(index=False))
    out = ROOT / "outputs" / "최종모델_7종" / "PoC_추론_대조.csv"
    d.to_csv(out, index=False, encoding="utf-8-sig")
    nbad = int((d.판정 != "일치").sum())
    print(f"\n불일치 엔드포인트 {nbad} / {len(d)}")
    print(f"저장 · {out}")


if __name__ == "__main__":
    main()
