"""확정 설정으로 **최종 모델 하나**를 만들어 저장한다. Test 는 읽지 않는다.

왜 저장하는가
  CV 단계에서는 fold 마다 모델이 5개씩 × 476조합이라 저장이 무의미했고, 대신 OOF
  예측과 실행 조건을 남겨 「재학습 없이 다시 계산」할 수 있게 했다(README §5).
  그런데 **최종 모델은 하나**고, 그게 실제로 쓰일 물건이다. 저장해 두면
    · 「모델 주세요」에 줄 것이 생긴다 (코드·데이터를 주고 돌리게 하지 않아도 된다)
    · 판본이 달라 다른 모델이 될 위험이 없어진다 (xgboost 3.2.0↔3.4.1 에서
      같은 설정의 점수가 0.0100 움직인 적이 있다 · README §11)
  **Test1 평가는 이 파일을 불러서 한다** — 평가한 모델과 저장된 모델이 같아야 한다.

무엇을 만드나
  Train 5,631 **전체**로 적합한 `Pipeline` 하나. 전처리(중앙값 대치 · 분산 필터 ·
  Morgan 어휘 · xgb 의 scale_pos_weight)가 통째로 들어 있어, 새 분자의 표를 넣으면
  바로 확률이 나온다. CV 와 달리 fold 가 없으므로 scale_pos_weight 는 Train 전체에서
  계산된다 (`evaluate.SPW_SCOPE` 의 'train').

설정은 **`outputs/보고서/최종선정.xlsx` 「최종」 시트에서 읽는다** — 여기서 고르지 않는다.

출력 · outputs/모델/최종모델.joblib  ·  최종모델.json (설정 · 임계값 · 판본 · 입력 md5)
사용 · python code/build_final_model.py            만들어 저장
       python code/build_final_model.py --check    저장된 것이 설정과 맞는지만 확인
환경 · README §11 의 조건 — 다르면 다른 모델이 된다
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
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
import featureset as F  # noqa: E402
import hyperparams as HP  # noqa: E402
import pipeline as P  # noqa: E402
import runner as R  # noqa: E402

FINAL_XLSX = C.REPORT / "최종선정.xlsx"
MODEL_DIR = C.OUT / "모델"
MODEL_PKL = MODEL_DIR / "최종모델.joblib"
MODEL_JSON = MODEL_DIR / "최종모델.json"
N_JOBS = 5


def spec_of() -> pd.Series:
    """확정 설정. **최종선정.xlsx 에서 읽는다 — 여기서 고르지 않는다.**"""
    if not FINAL_XLSX.exists():
        raise SystemExit(f"{FINAL_XLSX.name} 가 없다 — "
                         "python code/select_final.py 를 먼저")
    return pd.read_excel(FINAL_XLSX, sheet_name="최종").iloc[0]


def params_of(model: str, cell: int) -> dict:
    for c in HP.cells(model):
        if c["no"] == cell:
            return dict(c["params"])
    raise SystemExit(f"{model} 격자에 칸 {cell} 이 없다")


def card(final: pd.Series, n: int, pos: int, sec: float) -> dict:
    """모델과 함께 남기는 설명표. 이것만 봐도 무엇인지 알 수 있어야 한다."""
    return {
        "모델": str(final.모델), "조합": str(final.조합), "칸": int(final.칸),
        "명목차원": int(final.차원), "설정": str(final.설정),
        "임계값": float(final.임계값),   # 반올림하지 않는다 — 대조에 쓴다
        "임계값_기준": f"random OOF 에서 {final.get('임계값 기준', 'F-beta 최대')} · "
                 "F2 = 5·TP / (5·TP + 4·FN + FP) — 분모에서 FN 에 4, FP 에 1 가중",
        "선정_기준": "random OOF AUPRC 최대 → 부트스트랩 동점 → 재현성 → AUPRC",
        "선정_근거문서": "outputs/보고서/임계값_확정_전체.pdf",
        "학습": {"자료": "Train 전체", "n": n, "양성": pos,
                "scale_pos_weight": "Train 전체에서 계산 (fold 없음)"},
        "쓰는_법": "joblib.load(...).predict_proba(X)[:, 1] >= 임계값 → EDC 후보. "
                 "X 는 featureset.xy(df, spec) 가 주는 표와 같은 모양이어야 한다",
        "Test_접근": "이 파일을 만들 때 Test1·Test2 를 읽지 않았다",
        "만든_시각": datetime.now().isoformat(timespec="seconds"),
        "적합_초": round(sec, 1),
        "n_jobs": N_JOBS, "SEED": C.SEED,
        "BLAS_스레드": os.environ.get("OMP_NUM_THREADS", "?"),
        "판본": R.versions(),
        "입력파일_md5": {
            name: R.md5(C.DATA / sub / name) for sub, name in (
                ("features", "prepared.parquet"),
                ("features", "B_디스크립터184_계산값.parquet"),
                ("train", "random_cv_fold_assignment_v1.csv"))},
    }


def check() -> None:
    """저장된 모델이 지금 설정과 맞는지. 설정을 바꾼 뒤 다시 만드는 것을 잊지 않도록."""
    final = spec_of()
    if not MODEL_JSON.exists():
        raise SystemExit(f"{MODEL_PKL.name} 가 없다 — "
                         "python code/build_final_model.py 로 먼저 만들 것")
    c = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
    같음 = (c["모델"] == final.모델 and c["조합"] == final.조합
           and c["칸"] == int(final.칸)
           and abs(c["임계값"] - float(final.임계값)) < 1e-9)
    print(f"저장본 · {c['모델']} · {c['조합']} · 칸{c['칸']} · "
          f"임계값 {c['임계값']:.4f} · {c['만든_시각']}")
    print(f"최종선정 · {final.모델} · {final.조합} · 칸{int(final.칸)} · "
          f"임계값 {float(final.임계값):.4f}")
    print("\n" + ("일치한다." if 같음 else
                  "★ 다르다 — 설정이 바뀌었으니 다시 만들 것"))
    now = R.versions()
    diff = {k: (v, now.get(k)) for k, v in c["판본"].items() if now.get(k) != v}
    print("판본 " + ("동일" if not diff else f"★ 다름 · {diff}"))


def rethreshold() -> None:
    """**임계값만** 갱신한다. 모델은 건드리지 않는다.

    모델은 (조합 · 칸 · Train) 으로 정해진다 — 임계값은 그 출력을 어디서 자를지
    정하는 메타데이터다. 셋이 그대로면 다시 적합할 이유가 없다. 셋 중 하나라도
    달라졌으면 멈추고 다시 만들라고 한다.
    """
    final = spec_of()
    if not MODEL_JSON.exists():
        raise SystemExit(f"{MODEL_JSON.name} 가 없다 — 먼저 만들 것")
    c = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
    같은_모델 = (c["모델"] == final.모델 and c["조합"] == final.조합
               and c["칸"] == int(final.칸))
    if not 같은_모델:
        raise SystemExit(
            f"모델 설정이 달라졌다 — 임계값만 갱신할 수 없다\n"
            f"  저장본 {c['모델']} · {c['조합']} · 칸{c['칸']}\n"
            f"  최종선정 {final.모델} · {final.조합} · 칸{int(final.칸)}\n"
            "  python code/build_final_model.py --force 로 다시 만들 것")
    old = float(c["임계값"])
    new = float(final.임계값)
    c["임계값"] = new
    c["임계값_기준"] = str(final.get("임계값 기준", ""))
    c["임계값_갱신"] = datetime.now().isoformat(timespec="seconds")
    MODEL_JSON.write_text(json.dumps(c, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print(f"{c['모델']} · {c['조합']} · 칸{c['칸']} — 모델은 그대로")
    print(f"  임계값 {old:.4f} → {new:.4f}  ({c['임계값_기준']})")
    print(f"  {MODEL_JSON}")


def main(a) -> None:
    if a.rethreshold:
        return rethreshold()
    if a.check:
        return check()
    final = spec_of()
    if MODEL_PKL.exists() and not a.force:
        raise SystemExit(f"{MODEL_PKL.name} 가 이미 있다 — 덮어쓰려면 --force")

    print(f"확정 설정 (최종선정.xlsx) · {final.모델} · {final.조합} · "
          f"칸{int(final.칸)} · {int(final.차원):,}차원")
    print(f"  {final.설정}")
    print(f"  임계값 {float(final.임계값):.4f}")

    spec = {s["id"]: s for s in F.enumerate_combos()}[final.조합]
    tr = F.load()
    X, y, mor = F.xy(tr, spec)
    params = params_of(final.모델, int(final.칸))
    if final.모델 in R.TAKES_N_JOBS:
        params["n_jobs"] = N_JOBS

    print(f"\nTrain {len(tr):,} 전체로 적합 … (Test 는 읽지 않는다)")
    t0 = time.time()
    pipe = P.make_pipeline(final.모델, X, mor, params=params)
    pipe.fit(X, y)
    sec = time.time() - t0

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PKL, compress=3)
    info = card(final, len(tr), int(y.sum()), sec)
    MODEL_JSON.write_text(json.dumps(info, ensure_ascii=False, indent=2),
                          encoding="utf-8")

    # 저장본이 실제로 불러와 쓰이는지 그 자리에서 확인한다.
    # **완전 일치를 요구하지 않는다** — rf 의 predict_proba 는 스레드가 트리 투표를
    # 합산하는 순서 때문에 같은 객체를 두 번 불러도 1e-16 수준에서 달라진다.
    # 보고 자릿수(소수 4자리)에는 영향이 없다. 1e-12 를 넘으면 진짜 문제다.
    back = joblib.load(MODEL_PKL)
    p0 = pipe.predict_proba(X.head(200))[:, 1]
    p1 = back.predict_proba(X.head(200))[:, 1]
    gap = float(abs(p0 - p1).max())
    print(f"  적합 {sec:.1f}초 · 저장 {MODEL_PKL.stat().st_size / 1e6:.1f}MB")
    print(f"  불러오기 점검 · 200개 예측 최대차 {gap:.1e} "
          f"{'(머신 입실론 수준 · 정상)' if gap < 1e-12 else '★ 너무 크다'}")
    if gap >= 1e-12:
        raise SystemExit("저장본이 원본과 다르다 — 쓰면 안 된다")
    info["예측_재현성"] = (
        f"rf 의 predict_proba 는 스레드 합산 순서 때문에 호출마다 "
        f"{gap:.0e} 수준에서 달라진다. 보고 자릿수(소수 4자리)에는 영향이 없다. "
        "비트 단위로 같게 하려면 불러온 뒤 n_jobs=1 로 두면 된다")
    MODEL_JSON.write_text(json.dumps(info, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print(f"\n{MODEL_PKL}\n{MODEL_JSON}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rethreshold", action="store_true",
                    help="임계값만 갱신 · 모델은 다시 적합하지 않는다")
    ap.add_argument("--check", action="store_true", help="저장본이 설정과 맞는지만")
    ap.add_argument("--force", action="store_true", help="있어도 다시 만든다")
    main(ap.parse_args())
