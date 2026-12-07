"""Test1 1,126개로 **최종 성능**을 낸다. 한 번만 돌린다.

왜 한 번인가
  Test1 은 선정에 전혀 쓰이지 않은 자료라서 「이 숫자는 고르는 데 쓰지 않았다」고
  말할 수 있다. 결과를 보고 모델이나 임계값을 바꾸면 그 문장을 쓸 수 없고, 보고한
  성능이 실제보다 높아진다. 그래서 **실수로 돌아가지 않도록 두 겹으로 막는다** —
  `--confirm` 없이는 Test1 을 읽지 않고, 결과 파일이 이미 있으면 거부한다.

무엇을 쓰는가
  **`outputs/모델/최종모델.joblib` 을 불러서 쓴다.** 여기서 다시 적합하지 않는다 —
  평가한 모델과 전달할 모델이 같아야 하기 때문이다. 그 파일은
  `build_final_model.py` 가 만들고, 설정은 `최종선정.xlsx` 「최종」 시트에서 온다
  (`select_final.py` 가 선언한 기준으로 뽑은 것). 그래서 이 파일이 결정을 바꿀
  여지가 없다. 설정과 저장본이 어긋나면 **멈춘다**.

무엇을 내는가
  **확정 설정 하나의 Test1 성능.** 그것뿐이다.

  **다른 모델은 올리지 않는다.** 어느 모델을 쓸지는 `select_final.py` 가 선언한
  기준으로 이미 끝났고(근거는 `임계값_확정_전체.pdf`), 여러 개를 올리면 Test1 이
  「선정에 쓰지 않은 자료」가 아니게 될 여지를 남긴다. 비교가 필요하면 Test2 결과
  (`test2_비교.xlsx`)를 쓴다 — 그 역할로 배정된 자료다.

  **쪼개 보지도 않는다.** 다만 분자별 예측을 parquet 으로 남기므로, 나중에 골격
  신규 여부 등으로 나눠 보고 싶으면 **Test1 을 다시 열지 않고** 그 파일로 계산하면
  된다.

출력 · outputs/보고서/test1_최종평가.xlsx (「환경」 시트 포함)
       outputs/예측/test1_예측.parquet
앞선 단계 · python code/build_final_model.py   (모델을 먼저 만들어 저장한다)
사용 · python code/eval_test1.py                 무엇을 돌릴지만 확인 (Test1 안 읽음)
       python code/eval_test1.py --confirm       실제 평가 · **한 번만**
환경 · README §11 의 조건 — 본 실행과 같아야 한다
"""
from __future__ import annotations

import os

#: 본 실행·튜닝과 같은 BLAS 스레드 수. pandas·numpy 를 들이기 전에 정해야 먹는다.
_T = os.environ.get("CAP_THREADS", "5")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _T)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score as ap  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import build_final_model as B  # noqa: E402
import common as C  # noqa: E402
import eval_test2 as T2  # noqa: E402
import featureset as F  # noqa: E402
import select_final as SF  # noqa: E402

SPLIT_CSV = C.DATA / "test" / "test1_test2_split_v1.csv"
FINAL_XLSX = C.REPORT / "최종선정.xlsx"
OUT_XLSX = C.REPORT / "test1_최종평가.xlsx"
OUT_PQ = C.PRED / "test1_예측.parquet"
N_TEST1 = 1126
N_JOBS = 5


# ══════════════════════════════════════════════════════════════════
#  1부 · 무엇을 돌릴지 — Test1 을 읽지 않고 정해진다
# ══════════════════════════════════════════════════════════════════

def plan() -> tuple[pd.Series, dict]:
    """확정 설정과 **저장된 모델의 설명표.** 둘이 어긋나면 멈춘다.

    왜 대조하는가 · 설정을 바꾸고 모델을 다시 만들지 않으면, 평가한 모델과 문서에
    적힌 설정이 달라진다. 그 상태로 Test1 을 쓰면 되돌릴 수 없다.
    """
    final = B.spec_of()
    if not B.MODEL_PKL.exists():
        raise SystemExit(f"{B.MODEL_PKL.name} 가 없다 — "
                         "python code/build_final_model.py 를 먼저")
    c = json.loads(B.MODEL_JSON.read_text(encoding="utf-8"))
    if not (c["모델"] == final.모델 and c["조합"] == final.조합
            and c["칸"] == int(final.칸)
            and abs(c["임계값"] - float(final.임계값)) < 1e-9):
        raise SystemExit(
            "저장된 모델이 최종선정.xlsx 와 다르다 — "
            "python code/build_final_model.py --force 로 다시 만들 것\n"
            f"  저장본 · {c['모델']} · {c['조합']} · 칸{c['칸']} · "
            f"{c['임계값']:.4f}\n"
            f"  최종선정 · {final.모델} · {final.조합} · 칸{int(final.칸)} · "
            f"{float(final.임계값):.4f}")
    return final, c


# ══════════════════════════════════════════════════════════════════
#  2부 · Test1 읽기 — `--confirm` 이 있을 때만 불린다
# ══════════════════════════════════════════════════════════════════

def load_test1() -> pd.DataFrame:
    """Test1 1,126 + 조합이 쓸 모든 열. `eval_test2.load_test2()` 의 Test1 판."""
    sp = pd.read_csv(SPLIT_CSV)
    sp = sp[sp.test_split_v2 == "test1"].copy()      # ← 여기서 test2 를 버린다
    assert len(sp) == N_TEST1, f"Test1 이 {N_TEST1} 이 아니다 · {len(sp)}"
    ids = set(sp[C.KEY])

    idx = C.load_index()
    smi = idx.loc[idx[C.KEY].isin(ids), [C.KEY, C.SMILES]]

    prep = pd.read_parquet(C.DATA / "features" / "prepared.parquet",
                           columns=[C.KEY] + F.prepared_columns())
    prep = prep[prep[C.KEY].isin(ids)]

    need = F.blocks()["D"]["D185"]
    d = pd.read_parquet(C.DATA / "features" / "B_디스크립터184_계산값.parquet",
                        columns=[C.KEY] + need)
    d = d[d[C.KEY].isin(ids)]

    out = sp.merge(smi, on=C.KEY).merge(prep, on=C.KEY).merge(d, on=C.KEY)
    assert len(out) == N_TEST1, f"조인으로 행이 바뀌었다 → {len(out)}"
    miss = [c for c in F.all_columns() if c not in out.columns]
    assert not miss, f"조합이 쓸 열이 빠졌다 · {miss[:5]}"
    return out.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════
#  3부 · 평가
# ══════════════════════════════════════════════════════════════════

def score(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    """임계값 하나에서의 지표 전부. 계산은 `select_final.at()` 한 곳에서."""
    return {"n": len(y), "양성": int(y.sum()),
            "AUPRC": ap(y, p), "AUROC": roc_auc_score(y, p),
            **{k: v for k, v in SF.at(y, p, t).items() if k != "임계값"}}


def boot_ci(y: np.ndarray, p: np.ndarray, n: int) -> tuple[float, float]:
    b = T2.boot_matrix(y, p[:, None], n)[:, 0]
    return tuple(np.percentile(b, [2.5, 97.5]))


def rethreshold(a) -> None:
    """**Test1 을 다시 열지 않고** 임계값 지표만 다시 계산한다.

    쓰는 것 · `test1_예측.parquet` (mol_id · 라벨 · 예측) 과 `최종선정.xlsx` 의
    새 임계값. 그것뿐이다 — 분할 파일도 피처도 모델도 읽지 않는다.
    """
    if not OUT_PQ.exists():
        raise SystemExit(f"{OUT_PQ.name} 가 없다 — Test1 을 아직 열지 않았다")
    if not OUT_XLSX.exists():
        raise SystemExit(f"{OUT_XLSX.name} 가 없다")
    final = B.spec_of()
    t = float(final.임계값)

    pr = pd.read_parquet(OUT_PQ)
    pcol = [c for c in pr.columns if c not in (C.KEY, "y")][0]
    y, p = pr["y"].to_numpy().astype(int), pr[pcol].to_numpy()

    old = pd.read_excel(OUT_XLSX, sheet_name="최종").iloc[0]
    run = pd.read_excel(OUT_XLSX, sheet_name="실행 기록")
    env = pd.read_excel(OUT_XLSX, sheet_name="환경")

    res = pd.DataFrame([{"모델": final.모델, "칸": int(final.칸),
                         "조합": final.조합, "임계값": t,
                         **score(y, p, t)}])
    # 순위 지표는 자르는 지점과 무관하다 — 전에 잰 값을 그대로 옮긴다
    for k in ("AUPRC", "AUROC", "AUPRC 95% 하한", "AUPRC 95% 상한"):
        res[k] = old[k]

    # 위쪽 기록은 **지금 값**으로 맞춘다 — 위에서부터 읽었을 때 옛 임계값이
    # 현재값처럼 보이면 안 된다. 바뀐 경위는 아래 이력에 남긴다.
    def _set(key: str, val: str) -> None:
        m = run["항목"] == key
        if m.any():
            run.loc[m, "값"] = val
    _set("임계값", f"{t:.4f}")
    _set("임계값 출처", "최종선정.xlsx 「최종」 · random OOF 에서 "
                       f"{final.get('임계값 기준', 'F-beta 최대')}")

    run = pd.concat([run, pd.DataFrame([
        {"항목": "임계값 변경", "값": f"{float(old.임계값):.4f} → {t:.4f} "
                                f"({final.get('임계값 기준', '')})"},
        {"항목": "변경 시각",
         "값": datetime.now().isoformat(timespec="seconds")},
        {"항목": "Test1 재개봉", "값": "없음 — 저장된 예측에서 다시 계산했다"},
        {"항목": "안 바뀐 것", "값": "AUPRC · AUROC (자르는 지점과 무관)"},
    ])], ignore_index=True)

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
        res.to_excel(w, sheet_name="최종", index=False)
        run.to_excel(w, sheet_name="실행 기록", index=False)
        env.to_excel(w, sheet_name="환경", index=False)

    print(f"Test1 {len(pr):,} · 저장된 예측에서 다시 계산 "
          f"(**Test1 을 열지 않았다**)")
    print(f"  임계값 {float(old.임계값):.4f} → {t:.4f}")
    show = ["임계값", "Recall", "Precision", "F1", "F2", "MCC",
            "예측 양성 비율", "TP", "FP", "FN", "TN"]
    cmp_ = pd.DataFrame([{"판": "전 (F2)", **{k: old[k] for k in show}},
                         {"판": "후 (F1)",
                          **{k: res.iloc[0][k] for k in show}}])
    print(cmp_.round(4).to_string(index=False))
    print(f"\n  AUPRC {float(res.iloc[0].AUPRC):.4f} · "
          f"AUROC {float(res.iloc[0].AUROC):.4f} — 그대로")
    print(f"\n{OUT_XLSX}")


def main(a) -> None:
    if getattr(a, "rethreshold", False):
        return rethreshold(a)
    final, c = plan()
    t = float(final.임계값)
    print("━━━ Test1 에 올릴 것 · 하나뿐이다")
    print(f"  {final.모델} · {final.조합} · 칸{int(final.칸)} · "
          f"{int(final.차원):,}차원 · 임계값 {t:.4f}")
    print(f"  {final.설정}")
    print(f"  모델 · {B.MODEL_PKL.name} ({c['만든_시각']} 적합) — "
          "여기서 다시 적합하지 않는다")

    if not a.confirm:
        print("\n  Test1 을 읽지 않았다. 실제로 평가하려면 --confirm 을 붙인다.")
        return
    if OUT_XLSX.exists() and not a.again:
        raise SystemExit(
            f"\n  {OUT_XLSX.name} 가 이미 있다 — Test1 은 한 번만 쓴다.\n"
            "  그래도 다시 돌리려면 --again 을 붙이고, **보고서에 두 번 열었다고 "
            "적을 것.**")

    te = load_test1()
    y = te[C.TARGET].to_numpy().astype(int)
    print(f"\nTest1 {len(te):,} (양성 {int(y.sum())} · {y.mean()*100:.2f}%)")

    mo, cell, cb = final.모델, int(final.칸), final.조합
    spec = {s["id"]: s for s in F.enumerate_combos()}[cb]
    X, _, _ = F.xy(te, spec)
    t0 = time.time()
    pipe = joblib.load(B.MODEL_PKL)          # ← 저장된 그 모델. 다시 적합하지 않는다
    p = pipe.predict_proba(X)[:, 1]
    print(f"  {mo} 칸{cell} · AUPRC {ap(y, p):.4f} ({time.time() - t0:.1f}초)")

    res = pd.DataFrame([{"모델": mo, "칸": cell, "조합": cb, "임계값": t,
                         **score(y, p, t)}])
    print(f"\n부트스트랩 {a.boot:,}회 …")
    res["AUPRC 95% 하한"], res["AUPRC 95% 상한"] = boot_ci(y, p, a.boot)

    C.REPORT.mkdir(parents=True, exist_ok=True)
    C.PRED.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
        res.to_excel(w, sheet_name="최종", index=False)
        pd.DataFrame([{"항목": "평가 일시",
                       "값": datetime.now().isoformat(timespec="seconds")},
                      {"항목": "Test1 n", "값": len(te)},
                      {"항목": "양성", "값": int(y.sum())},
                      {"항목": "확정 설정",
                       "값": f"{final.모델} · {final.조합} · 칸{int(final.칸)}"},
                      {"항목": "임계값", "값": f"{t:.4f}"},
                      {"항목": "임계값 출처",
                       "값": "최종선정.xlsx 「최종」 · random OOF 에서 "
                             f"{final.get('임계값 기준', 'F-beta 최대')}"},
                      {"항목": "쓴 모델", "값": str(B.MODEL_PKL)},
                      {"항목": "모델 적합 시각", "값": c["만든_시각"]},
                      ]).to_excel(w, sheet_name="실행 기록", index=False)
        T2.env_table().to_excel(w, sheet_name="환경", index=False)

    # 분자별 예측을 남긴다 — 나중에 무엇으로 쪼개 보든 Test1 을 다시 열 필요가 없다
    pd.DataFrame({C.KEY: te[C.KEY].to_numpy(), "y": y,
                  f"{mo}-c{cell:02d}": p}).to_parquet(OUT_PQ, index=False)

    show = ["모델", "칸", "n", "양성", "AUPRC",
            "AUPRC 95% 하한", "AUPRC 95% 상한", "AUROC",
            "Recall", "Precision", "F2", "MCC", "FN"]
    print("\n━━━ Test1 최종 평가")
    print(res[show].round(4).to_string(index=False))
    print(f"\n{OUT_XLSX}\n{OUT_PQ}")


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--confirm", action="store_true",
                     help="**Test1 을 실제로 연다.** 없으면 계획만 보여준다")
    ap_.add_argument("--again", action="store_true",
                     help="이미 평가했는데 다시 — 보고서에 적을 것")
    ap_.add_argument("--rethreshold", action="store_true",
                     help="**Test1 을 열지 않고** 저장된 예측에서 임계값 지표만 "
                          "다시 계산한다")
    ap_.add_argument("--boot", type=int, default=2000)
    main(ap_.parse_args())
