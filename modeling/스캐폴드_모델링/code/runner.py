"""119개 조합 × 모델을 scaffold fold 로 돌리는 공용 실행부.

쓰는 쪽 · run_lrrfxgb.py · run_svm.py — 둘 다 이 모듈의 `execute()` 한 줄이다.

**모델을 저장하지 않는다.** 대신 다시 돌려도 같은 값이 나오도록 이것을 남긴다.
  ① OOF 예측 원본   outputs/oof/{모델}__{조합}.parquet  (mol_id · fold · y · p)
                     → 지표 정의가 바뀌어도 **재학습 없이** 다시 계산된다
  ② 실행 조건       outputs/{태그}_meta.json
                     변이형별 열 이름 전체 · SEED · 모델 파라미터 · n_jobs ·
                     입력 파일 md5 · 라이브러리 판본
  ③ 실행 기록       outputs/{태그}_log.jsonl   조합 하나당 한 줄 (중단 복구의 근거)

지표
  pooled OOF   5,631건 OOF 를 한 번에 모아 계산 — **119개 순위 기준**
  fold 별      fold 5개 원값 + mean·SD·min·max·range — 같이 적되 순위 근거로 쓰지 않는다
  이유 · scaffold fold 는 양성비가 10.67~34.33% 로 벌어져 fold 평균이 조합 간
         비교에서 흔들린다. pooled 는 양성비가 전체 25.41% 로 고정된다.

n_jobs 를 기록하는 이유 · **xgboost 는 스레드 수가 바뀌면 부동소수점 합산 순서가
바뀌어 결과가 미세하게 달라질 수 있다.** 같은 값을 다시 얻으려면 같은 n_jobs 로
돌려야 한다. rf 는 트리마다 시드가 박혀 n_jobs 와 무관하게 결정적이고 lr·svm 도
결정적이다.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

import common as C
import evaluate as E
import featureset as F
import pipeline as P

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SCHEME = "scaffold"                       # 기본값 · execute(scheme=) 로 바꾼다

#: 방식 → (fold 파일, 그 파일을 만든 코드). meta.json 에 그대로 적는다.
FOLD_SRC = {
    "scaffold": ("scaffold_cv_fold_assignment_v1.csv",
                 "code/build_scaffold_folds.py"),
    "random":   ("random_cv_fold_assignment_v1.csv", "받은 파일 — 생성하지 않음"),
}
OOF_DIR = C.PRED / "oof"                   # 기본값 · execute(oof_subdir=) 로 바꾼다

#: n_jobs 를 받는 모델. lr·svm 은 인자가 없다 — SVC 는 애초에 단일 스레드다.
TAKES_N_JOBS = {"rf", "xgb"}


# ══════════════════════════════════════════════════════════════════
#  1부 · 기록 — 재현에 필요한 모든 것
# ══════════════════════════════════════════════════════════════════

def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def versions() -> dict:
    """라이브러리 판본. 판본이 다르면 같은 값이 안 나올 수 있다."""
    import sklearn
    out = {"python": sys.version.split()[0], "platform": platform.platform(),
           "numpy": np.__version__, "pandas": pd.__version__,
           "scikit-learn": sklearn.__version__}
    for name in ("xgboost", "rdkit"):
        try:
            out[name] = __import__(name).__version__
        except Exception as e:                             # noqa: BLE001
            out[name] = f"(불명 · {type(e).__name__})"
    return out


def write_meta(tag: str, models: list[str], combos: list[dict],
               n_jobs: int, df: pd.DataFrame, folds: list,
               scheme: str = SCHEME) -> Path:
    """실행 조건 전량을 한 파일에 적는다. 모델 피클을 남기지 않는 대신이다."""
    bl = F.blocks()
    meta = {
        "태그": tag,
        "작성": datetime.now().isoformat(timespec="seconds"),
        "SEED": C.SEED,
        "n_jobs": n_jobs,
        "모델": models,
        "CV": {
            "방식": scheme,
            "fold파일": FOLD_SRC[scheme][0],
            "fold파일_md5": md5(C.DATA / "train" / FOLD_SRC[scheme][0]),
            "생성코드": FOLD_SRC[scheme][1],
            "검증부_크기": [len(v) for _, v in folds],
            "검증부_양성비": [round(float(df.loc[v, C.TARGET].mean()), 6)
                           for _, v in folds],
        },
        "입력파일_md5": {
            name: md5(C.DATA / sub / name) for sub, name in (
                ("features", "prepared.parquet"),
                ("features", "B_디스크립터184_계산값.parquet"),
                ("features", "B_디스크립터184_목록.csv"),
                ("index", "modeling_dataset_v1_index.csv"),
                ("train", "random_cv_fold_assignment_v1.csv"),
            )
        },
        # 이 프로세스가 돌린 모델만 적으면 기록이 반쪽이 된다 — 4종 전부 남긴다.
        "모델_파라미터": {m: {k: str(v) for k, v in prm.items()}
                     for m, prm in P.MODEL_PARAMS.items()},
        "모델_n_jobs_실제": {m: (n_jobs if m in TAKES_N_JOBS else 1)
                        for m in P.MODEL_PARAMS},
        "변이형_열이름": {grp: {k: v for k, v in g.items() if v}
                      for grp, g in bl.items()},
        "변이형_Morgan": {k: v for k, v in F.MORGAN.items() if v},
        "조합": [{"no": s["no"], "id": s["id"], "D": s["D"], "F": s["F"],
                "M": s["M"], "Mor": s["Mor"], "명목차원": F.nominal_dim(s)}
               for s in combos],
        "판본": versions(),
    }
    path = C.LOG / f"{tag}_meta.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path


def done_keys(tag: str) -> set[str]:
    """이미 끝난 (모델, 조합). 중단 복구에 쓴다."""
    path = C.LOG / f"{tag}_log.jsonl"
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue                                       # 중단으로 잘린 마지막 줄
        if r.get("ok"):
            out.add(f"{r['model']}|{r['combo']}")
    return out


# ══════════════════════════════════════════════════════════════════
#  2부 · 조합 하나 돌리기
# ══════════════════════════════════════════════════════════════════

def run_combo(model: str, spec: dict, df: pd.DataFrame, folds: list,
              n_jobs: int, oof_label: str | None = None,
              oof_dir: Path | None = None) -> dict:
    """조합 하나 × 모델 하나를 5-fold 로 돌린다.

    반환 · 로그 한 줄이 될 dict. `folds` 키에 fold 별 지표, `oof` 에 pooled 지표.
    인자 · oof_label · OOF 파일명 앞부분. 기본은 모델 이름.
                       **같은 모델을 다른 설정으로 또 돌릴 때 반드시 바꿔야 한다** —
                       안 바꾸면 앞 실행의 예측을 덮어써 비교할 것이 없어진다.
    주의 · 누출 방지 장치는 전부 Pipeline 안에 있다 — 대치·분산필터·스케일링·
           Morgan 어휘·scale_pos_weight 가 모두 fold 학습부만 본다.
    """
    oof_label = oof_label or model
    oof_dir = oof_dir or OOF_DIR
    X, y, mor = F.xy(df, spec)
    t0 = time.time()
    fold_metrics, oof_rows, n_cols = [], [], []

    for k, (fit_idx, val_idx) in enumerate(folds, start=1):
        pipe = P.make_pipeline(model, X, mor)
        if model in TAKES_N_JOBS:
            pipe.set_params(model__n_jobs=n_jobs)
        pipe.fit(X.loc[fit_idx], y.loc[fit_idx])
        # 예측만은 단일 스레드로 — rf 의 predict_proba 는 트리별 확률을 병렬로
        # 누적해 합산 순서가 스레드 스케줄링에 따라 바뀐다. 끝자리(1e-16)가
        # 흔들려 두 번 돌린 값이 bit 단위로 달라졌다(결정성 점검에서 잡았다).
        # 학습은 n_jobs 그대로 두니 속도 손실은 거의 없다.
        # xgb 는 래퍼가 self.model_ 로 예측해 여기서 바꿀 것이 없고,
        # 점검에서도 두 번 돌린 값이 완전히 일치했다.
        if model == "rf":
            pipe.named_steps["model"].n_jobs = 1
        p = pipe.predict_proba(X.loc[val_idx])[:, 1]

        m = E.metrics(y.loc[val_idx], p)
        m["fold"] = k
        fold_metrics.append(m)
        n_cols.append(int(pipe.named_steps["pre"].transform(
            X.loc[val_idx].head(2)).shape[1]))
        oof_rows.append(pd.DataFrame({C.KEY: df.loc[val_idx, C.KEY].to_numpy(),
                                      "fold": k,
                                      "y": y.loc[val_idx].to_numpy(),
                                      "p": p}))

    oof = pd.concat(oof_rows, ignore_index=True)
    assert len(oof) == len(df), f"OOF 가 {len(df)}행이 아니다 · {len(oof)}"
    assert oof[C.KEY].is_unique, "OOF 에 같은 분자가 두 번 있다"

    oof_dir.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(oof_dir / f"{oof_label}__{spec['id']}.parquet", index=False)

    return {
        "ok": True, "model": model, "oof_label": oof_label,
        "combo": spec["id"], "no": spec["no"],
        "D": spec["D"], "F": spec["F"], "M": spec["M"], "Mor": spec["Mor"],
        "n_dense": len(F.columns(spec)), "명목차원": F.nominal_dim(spec),
        "변환열_fold별": n_cols,
        "morgan": F.MORGAN[spec["Mor"]],
        "n_jobs": n_jobs if model in TAKES_N_JOBS else 1,
        "seconds": round(time.time() - t0, 2),
        "ts": datetime.now().isoformat(timespec="seconds"),
        "oof": E.metrics(oof["y"], oof["p"]),              # ← 순위 기준
        "agg": E.aggregate(fold_metrics),
        "folds": fold_metrics,
    }


# ══════════════════════════════════════════════════════════════════
#  3부 · 표로 펴기 — 로그가 유일한 원본이다
# ══════════════════════════════════════════════════════════════════

def load_results(scheme: str | None = None) -> pd.DataFrame:
    """results.csv 를 **방식별로 가려** 읽는다.

    왜 필요한가 · 한 outputs 폴더에 scaffold 실행과 random 실행이 같이 있다.
                 `*_results.csv` 를 전부 긁으면 같은 (모델, 조합) 이 두 번 들어온다.
    어떻게 가리나 · 태그마다 `{태그}_meta.json` 의 `CV.방식` 을 읽는다.
                   파일명 규칙에 기대지 않으므로 태그를 어떻게 지어도 맞는다.
    """
    parts = []
    for f in sorted(C.LOG.glob("*_results.csv")):
        tag = f.name[: -len("_results.csv")]
        meta = C.LOG / f"{tag}_meta.json"
        if not meta.exists():
            raise SystemExit(f"meta 가 없어 방식을 알 수 없다 · {f.name}")
        sc = json.loads(meta.read_text(encoding="utf-8"))["CV"]["방식"]
        if scheme and sc != scheme:
            continue
        d = pd.read_csv(f, encoding="utf-8-sig")
        d["cv"] = sc
        d["태그"] = tag
        parts.append(d)
    if not parts:
        raise SystemExit(f"읽을 results 가 없다 · 방식 {scheme}")
    df = pd.concat(parts, ignore_index=True)
    dup = df.duplicated(["cv", "model", "combo"]).sum()
    if dup:
        raise SystemExit(f"방식×모델×조합 중복 {dup}건")
    return df


def rebuild_tables(tag: str) -> tuple[int, int]:
    """로그를 읽어 results.csv · folds.csv 를 다시 만든다.

    역할 · 중간에 끊겨도 있는 만큼 표가 나온다.
    """
    path = C.LOG / f"{tag}_log.jsonl"
    rows, frows = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not r.get("ok"):
            continue
        base = {k: r[k] for k in ("model", "combo", "no", "D", "F", "M", "Mor",
                                  "n_dense", "명목차원", "n_jobs", "seconds", "ts")}
        base["morgan_bits"] = (r["morgan"] or {}).get("n_bits", 0)
        base["morgan_mode"] = (r["morgan"] or {}).get("mode", "—")
        rows.append({**base,
                     **{f"oof_{k}": v for k, v in r["oof"].items()},
                     **r["agg"]})
        for m in r["folds"]:
            frows.append({**{k: base[k] for k in ("model", "combo", "no")}, **m})

    res = pd.DataFrame(rows).sort_values(["model", "no"])
    res.to_csv(C.LOG / f"{tag}_results.csv", index=False, encoding="utf-8-sig")
    fl = pd.DataFrame(frows).sort_values(["model", "no", "fold"])
    fl.to_csv(C.LOG / f"{tag}_folds.csv", index=False, encoding="utf-8-sig")
    return len(res), len(fl)


# ══════════════════════════════════════════════════════════════════
#  4부 · 실행
# ══════════════════════════════════════════════════════════════════

def execute(tag: str, models: list[str], n_jobs: int = 1,
            slice_spec: str | None = None, resume: bool = True,
            limit: int | None = None, oof_label: str | None = None,
            scheme: str = SCHEME, subset: str | None = None,
            oof_subdir: str = "oof") -> None:
    """모델 목록 × 조합을 돌린다.

    인자 · tag        · 출력 파일 접두어. 프로세스마다 달라야 겹쳐 쓰지 않는다
           models     · ['lr','rf','xgb'] 같은 목록. 적힌 순서로 돈다
           n_jobs     · rf·xgb 에만 전달된다
           slice_spec · 'k/n' · 조합을 n 등분해 k 번째만 돈다 (k 는 0 부터)
           resume     · 로그에 있는 (모델,조합) 을 건너뛴다
           limit      · 앞에서 이만큼만 돈다 (시험용)
           oof_label  · OOF 파일명 앞부분. 같은 모델 재실행 시 덮어쓰기를 막는다
           scheme     · 'scaffold' 또는 'random'. fold 배정을 가른다
           subset     · featureset.SUBSETS 의 이름. 비우면 119조합 전부
           oof_subdir · OOF 를 쓸 하위 폴더. **방식이 다르면 반드시 바꾼다** —
                        파일명이 {모델}__{조합} 이라 안 바꾸면 앞 실행을 덮어쓴다
    """
    for _d in (C.LOG, C.PRED, C.MID):
        _d.mkdir(parents=True, exist_ok=True)
    allc = F.subset(subset) if subset else F.enumerate_combos()
    oof_dir = C.PRED / oof_subdir
    combos = allc
    if slice_spec:
        k, n = (int(x) for x in slice_spec.split("/"))
        if not 0 <= k < n:
            raise ValueError(f"slice 는 'k/n' · 0 <= k < n · 받은 값 {slice_spec!r}")
        # 돌아가며 나눈다 — 차원이 큰 조합이 한 프로세스에 몰리지 않는다
        combos = [s for i, s in enumerate(allc) if i % n == k]

    df = F.load()
    folds = C.cv_folds(df, scheme)
    write_meta(tag, models, allc, n_jobs, df, folds, scheme)
    skip = done_keys(tag) if resume else set()

    todo = [(m, s) for m in models for s in combos
            if f"{m}|{s['id']}" not in skip]
    if limit:
        todo = todo[:limit]

    print(f"[{tag}] 모델 {models} · 조합 {len(combos)}개"
          + (f"/{subset}" if subset else "")
          + (f" (slice {slice_spec})" if slice_spec else "")
          + f" · 할 일 {len(todo)}건" + (f" · 건너뜀 {len(skip)}건" if skip else ""))
    print(f"  CV={scheme} ({FOLD_SRC[scheme][0]}) · n_jobs={n_jobs}"
          f" · fold {[len(v) for _, v in folds]}")
    print(f"  출력 {C.LOG} · OOF {oof_dir}", flush=True)

    log = C.LOG / f"{tag}_log.jsonl"
    t_start = time.time()
    for i, (model, spec) in enumerate(todo, start=1):
        try:
            rec = run_combo(model, spec, df, folds, n_jobs, oof_label,
                            oof_dir)
            line = json.dumps(rec, ensure_ascii=False, default=float)
            msg = (f"oof_AUPRC {rec['oof']['AUPRC']:.4f} · "
                   f"fold평균 {rec['agg']['AUPRC_mean']:.4f}"
                   f"±{rec['agg']['AUPRC_sd']:.4f}")
        except Exception as e:                             # noqa: BLE001
            rec = {"ok": False, "model": model, "combo": spec["id"],
                   "no": spec["no"], "error": f"{type(e).__name__}: {e}",
                   "ts": datetime.now().isoformat(timespec="seconds")}
            line = json.dumps(rec, ensure_ascii=False)
            msg = f"실패 · {rec['error'][:70]}"

        with open(log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

        el = time.time() - t_start
        eta = el / i * (len(todo) - i) / 60
        print(f"  [{i:3}/{len(todo)}] {model:4} C{spec['no']:03d} "
              f"{spec['id']:26} {rec.get('seconds', 0):6.1f}s  {msg}"
              f"   남은 {eta:5.0f}분", flush=True)

        if i % 10 == 0 or i == len(todo):
            rebuild_tables(tag)

    n_res, n_fold = rebuild_tables(tag)
    print(f"[{tag}] 끝 · {(time.time() - t_start) / 60:.1f}분 · "
          f"results {n_res}행 · folds {n_fold}행")


def selftest(models: list[str], n_jobs: int = 1) -> bool:
    """**같은 조건이면 같은 값이 나오는가.** 본 실행 전에 확인한다.

    Morgan frequency 는 문서빈도 1,024등 경계에서 동점이 생길 수 있어
    동점 처리가 결정적인지 특히 확인한다.
    """
    df = F.load()
    folds = C.cv_folds(df, SCHEME)
    combos = {s["id"]: s for s in F.enumerate_combos()}
    ok = True
    for cid in ("D12_F7_M150_Mor0", "D185_F0_M0_MorF1024"):
        for model in models:
            run_combo(model, combos[cid], df, folds, n_jobs, "_selftest")
            pa = pd.read_parquet(OOF_DIR / f"_selftest__{cid}.parquet")
            run_combo(model, combos[cid], df, folds, n_jobs, "_selftest")
            pb = pd.read_parquet(OOF_DIR / f"_selftest__{cid}.parquet")
            same = bool(pa.equals(pb))
            d = float(np.abs(pa["p"].to_numpy() - pb["p"].to_numpy()).max())
            print(f"  {model:4} {cid:22} 2회 비교 · "
                  + ("완전 일치" if same else f"불일치 · 최대차 {d:.3e}"), flush=True)
            ok &= same
    return ok
