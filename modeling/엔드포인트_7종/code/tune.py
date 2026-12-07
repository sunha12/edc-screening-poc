"""2단계 — 엔드포인트별 상위 후보만 하이퍼파라미터 튜닝.

1단계(조합 탐색) 결과에서 엔드포인트마다 후보 (모델 × 조합) 를 골라
오버럴과 같은 격자(`spec.SEARCH_SPACES` · LR 7 · RF 18 · XGB 24 · SVM 12)를
돌린다. 피처 조합과 전처리·fold·seed 는 1단계와 **똑같고 바뀌는 것은
하이퍼파라미터뿐**이다.

`CFG000` 이 네 모델 모두 baseline 과 같으므로 1단계 결과가 튜닝의 기준점이 된다.

왜 비용을 먼저 보여주는가
  RF 격자 18개 중 6개가 `max_features` 0.3·0.5 다. `sqrt` 는 1,186열에서
  분할마다 34개를 보는데 0.3 은 356개를 본다 — 열 개 넘게 비싸다. 그래서
  「설정 수 × baseline 시간」 으로는 한참 과소추정된다. `--probe` 로 설정별
  상대비용을 **실측**하고, `--estimate` 가 1단계에 기록된 실제 fold 시간에
  그 비율을 곱해 예상 시간을 낸다. 숫자를 보고 돌릴지 정한다.

사용
  python code/tune.py --select                   후보만 보기
  python code/tune.py --probe                    설정별 상대비용 실측
  python code/tune.py --estimate                 예상 소요
  python code/tune.py --workers 10               본 실행
  python code/tune.py --merge                    결과 집계
"""
from __future__ import annotations

import os

# runner 와 같은 이유로 numpy import 전에 스레드를 묶는다. runner 를 import 하면
# 그 모듈의 환경 설정이 먼저 돌지만, 이 파일이 직접 실행될 때를 위해 둔다.
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _v in _THREAD_VARS:
    os.environ[_v] = "1"

import argparse                                                  # noqa: E402
import json                                                      # noqa: E402
import pathlib                                                   # noqa: E402
import platform                                                  # noqa: E402
import shutil                                                    # noqa: E402
import time                                                      # noqa: E402
import uuid                                                      # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
import sklearn                                                   # noqa: E402

import models as M                                               # noqa: E402
import runner as RUN                                             # noqa: E402
import spec as S                                                 # noqa: E402
from blocks import Bundle                                        # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent

STAGE1 = "엔드포인트7종_조합결과.csv"
FACTORS = "tuning_cost_factors.json"

#: 1단계에서 실측한 병렬 배수 (i5-1135G7 · 4코어/8스레드 · 워커 6).
#: XGB 95조합 1 fold 를 직렬 환산 16.5분 → 8.1분. 코어 수만큼 선형으로
#: 빨라지지 않는다 — `hist` 가 메모리 대역폭에 먼저 걸린다.
LAPTOP_SPEEDUP_REF = 2.0

_BUNDLE: Bundle | None = None
_JOBROOT: pathlib.Path | None = None
_NJOBS = 1

#: 격자에서 **빼는** 설정. `--exclude-configs` 로 넣는다. 격자 자체는
#: `spec.SEARCH_SPACES` 에 오버럴 그대로 남겨 두고, 돌리지 않을 칸만 여기 적는다 —
#: 산출물에 어느 칸을 왜 뺐는지 남기기 위해서다.
_EXCLUDE: dict[str, set[int]] = {}
_EXCLUDE_WHY = ""


def parse_exclude(s: str) -> dict[str, set[int]]:
    """"RF:CFG012,CFG013;XGB:CFG009" → {'RF': {12,13}, 'XGB': {9}}"""
    out: dict[str, set[int]] = {}
    for part in (x.strip() for x in s.split(";") if x.strip()):
        model, _, cfgs = part.partition(":")
        model = model.strip().upper()
        if model not in S.SEARCH_SPACES:
            raise SystemExit(f"모르는 모델 · {model}")
        ids = set()
        for c in (y.strip().upper() for y in cfgs.split(",") if y.strip()):
            if not c.startswith("CFG"):
                raise SystemExit(f"설정 표기가 CFG000 꼴이 아니다 · {c}")
            i = int(c[3:])
            if not 0 <= i < len(S.SEARCH_SPACES[model]):
                raise SystemExit(f"{model} 에 없는 설정 · {c}")
            if i == 0:
                raise SystemExit("CFG000 은 baseline 기준점이라 뺄 수 없다")
            ids.add(i)
        out.setdefault(model, set()).update(ids)
    return out


def kept(model: str) -> list[int]:
    """돌릴 설정 번호. CFG000 은 항상 들어간다."""
    drop = _EXCLUDE.get(model, set())
    return [i for i in range(len(S.SEARCH_SPACES[model])) if i not in drop]


def n_kept(model: str) -> int:
    return len(kept(model))


def environment() -> dict:
    env = {"host": platform.node(), "python": platform.python_version(),
           "numpy": np.__version__, "pandas": pd.__version__,
           "scikit_learn": sklearn.__version__, "n_jobs": _NJOBS}
    try:
        import xgboost
        env["xgboost"] = xgboost.__version__
    except ImportError:
        pass
    return env


def job_id(endpoint: str, combo: str, model: str, cfg: int, fold: int) -> str:
    return f"{endpoint}_{combo}_{model}_{S.config_id(cfg)}_F{fold}"


# ══════════════════════════════════════════════════════════════════
#  1부 · 후보 고르기 — 설계 §6-1 규칙
# ══════════════════════════════════════════════════════════════════

def read_stage1(out: pathlib.Path) -> pd.DataFrame:
    p = out / STAGE1
    if not p.is_file():
        raise SystemExit(f"1단계 결과가 없다 · {p}\n"
                         "먼저 python code/merge.py 를 돌린다.")
    t = pd.read_csv(p, keep_default_na=False, na_values=[""])
    need = {"endpoint", "endpoint_combination_id", "model", "n_features",
            "fold_mean_auprc", "fold_sd_auprc", "range_auprc", "status",
            "total_seconds", "n_folds"}
    miss = need - set(t.columns)
    if miss:
        raise SystemExit(f"1단계 결과에 없는 열 · {sorted(miss)}")
    return t


def candidates(t: pd.DataFrame, top: int = 2, exclude: tuple[str, ...] = (),
               range_cut: float | None = None,
               per_model: bool = False) -> pd.DataFrame:
    """후보. ① AUPRC 상위 ② 단순성 후보 ③ 불안정 제외.

    설계 §6-1 과 같은 규칙이다. 단순성 후보(0.5 × max(SD_최고, SD_후보) 안에서
    열 수가 가장 적은 것)는 상위 N 에 없더라도 **반드시 한 자리를 받는다** —
    그 자리에서 열 수를 줄일 수 있는지가 이 단계의 질문 중 하나다.

    `per_model=True` 면 엔드포인트 **안에서 모델별로** 같은 규칙을 적용한다.
    모델마다 상위 N 자리 + 단순성 1 자리를 받으므로 엔드포인트당 4 × (N+1) 개가
    된다. 비교의 단위가 「엔드포인트의 최고」에서 「모델별 최고」로 바뀐다 —
    어떤 알고리즘이 튜닝으로 어디까지 올라오는지를 보려는 모드다.
    """
    rows = []
    done = t[(t.status == "COMPLETE") & (~t.model.isin(exclude))]
    gkeys = ["endpoint", "model"] if per_model else ["endpoint"]
    for gk, g in done.groupby(gkeys, sort=False):
        ep = gk[0] if isinstance(gk, tuple) else gk
        g = g.sort_values("fold_mean_auprc", ascending=False)
        if range_cut is not None:
            keep = g[g.range_auprc <= range_cut]
            dropped = len(g) - len(keep)
            g = keep if len(keep) else g
        else:
            dropped = 0
        if not len(g):
            continue
        best = g.iloc[0]
        sd_b = float(best.fold_sd_auprc) if pd.notna(best.fold_sd_auprc) else 0.0
        sd_c = g.fold_sd_auprc.fillna(0.0).to_numpy(dtype=float)
        tol = 0.5 * np.maximum(sd_b, sd_c)
        near = g[(best.fold_mean_auprc - g.fold_mean_auprc.to_numpy()) <= tol]
        simple = near.sort_values(["n_features", "fold_mean_auprc"],
                                  ascending=[True, False]).iloc[0]

        scope = f"{g.model.iloc[0]} 안" if per_model else "엔드포인트 안"
        picked: list[tuple[pd.Series, str]] = []
        for _, r in g.head(top).iterrows():
            picked.append((r, f"AUPRC 상위 {len(picked) + 1}위 · {scope}"))
        key = (simple.model, simple.endpoint_combination_id)
        if key not in [(p.model, p.endpoint_combination_id) for p, _ in picked]:
            picked.append((simple,
                           f"단순성 후보 (0.5×SD 안 · 최소 열 수) · {scope}"))

        for r, why in picked:
            rows.append({
                "endpoint": ep, "model": r.model,
                "endpoint_combination_id": r.endpoint_combination_id,
                "feature_blocks": r.feature_blocks,
                "n_features": int(r.n_features),
                "stage1_auprc": float(r.fold_mean_auprc),
                "stage1_sd": float(r.fold_sd_auprc)
                if pd.notna(r.fold_sd_auprc) else np.nan,
                "stage1_range": float(r.range_auprc),
                "stage1_fold_seconds": float(r.total_seconds) / max(int(r.n_folds), 1),
                "n_configs": n_kept(r.model),
                "사유": why,
                "제외된_불안정후보": dropped,
            })
    return pd.DataFrame(rows)


def fixed_combos(t: pd.DataFrame, combos: list[str],
                 exclude: tuple[str, ...] = ()) -> pd.DataFrame:
    """조합을 지정해 그 칸만 튜닝한다 — 상위 N·단순성 규칙을 쓰지 않는다.

    후보를 1단계 성적으로 고르는 대신 `--combos EP090` 처럼 **피처 조합을
    고정**하고, 그 조합의 (엔드포인트 × 모델) 을 전부 격자에 올린다.
    「이 블록 구성만 썼을 때 네 알고리즘이 각각 어디까지 가는가」 를 보려는
    모드다. 1단계 성적이 낮아 후보에 못 들었을 칸도 들어간다.
    """
    done = t[(t.status == "COMPLETE") & (~t.model.isin(exclude))
             & (t.endpoint_combination_id.isin(combos))]
    rows = []
    for r in done.sort_values(["endpoint", "model"]).itertuples(index=False):
        rows.append({
            "endpoint": r.endpoint, "model": r.model,
            "endpoint_combination_id": r.endpoint_combination_id,
            "feature_blocks": r.feature_blocks,
            "n_features": int(r.n_features),
            "stage1_auprc": float(r.fold_mean_auprc),
            "stage1_sd": float(r.fold_sd_auprc)
            if pd.notna(r.fold_sd_auprc) else np.nan,
            "stage1_range": float(r.range_auprc),
            "stage1_fold_seconds": float(r.total_seconds) / max(int(r.n_folds), 1),
            "n_configs": n_kept(r.model),
            "사유": f"지정 조합 {r.endpoint_combination_id} · 모델 전수",
            "제외된_불안정후보": 0,
        })
    missing = sorted(set(combos) - set(done.endpoint_combination_id))
    if missing:
        print(f"1단계에 없는 조합 · {', '.join(missing)}")
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
#  2부 · 설정별 상대비용 실측과 예상 소요
# ══════════════════════════════════════════════════════════════════

def probe(bd: Bundle, cand: pd.DataFrame, out: pathlib.Path,
          endpoint: str | None = None, reprobe: bool = False) -> dict:
    """설정별 상대비용을 **한 fold 로 실측**한다.

    후보에 등장한 (모델, Morgan 블록) 조합마다 격자 전체를 fold 하나로 재고
    `CFG000` 대비 배수를 남긴다. 격자 전체를 5 fold 로 돌리는 비용의 1/5 이다.

    **증분 측정이다.** 이미 재둔 쌍은 건너뛰고 기존 파일에 덧붙인다. 1단계가
    모델별로 나뉘어 끝나는 상황(노트북 RF·XGB / 머신B LR·SVM)에서 먼저 잰
    배수를 나중 측정이 지우지 않게 하기 위한 것이다. 다시 재려면 `reprobe`.
    """
    reg = bd.registry.set_index("endpoint_combination_id")
    pairs = {}
    for r in cand.itertuples(index=False):
        mor = reg.loc[r.endpoint_combination_id, "morgan"]
        pairs.setdefault((r.model, mor), r.endpoint_combination_id)

    # 가장 작은 엔드포인트에서 잰다 — 비율만 쓰므로 절대 크기는 상관없다
    if endpoint is None:
        sizes = {ep: int((bd.label(ep) != S.MISSING).sum()) for ep in bd.endpoints}
        endpoint = min(sizes, key=sizes.get)

    fp = out / FACTORS
    if fp.is_file() and not reprobe:
        doc = json.loads(fp.read_text(encoding="utf-8"))
        doc.setdefault("factors", {})
        doc.setdefault("runs", [])
    else:
        doc = {"fold": 1, "factors": {}, "runs": []}
    doc["runs"].append({"measured_on": endpoint, "host": platform.node(),
                        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "njobs": _NJOBS})

    have = [k for k in sorted(pairs) if f"{k[0]}|{k[1]}" in doc["factors"]]
    todo = {k: v for k, v in pairs.items() if f"{k[0]}|{k[1]}" not in doc["factors"]}
    print(f"상대비용 실측 · {endpoint} fold 1 · 쌍 {len(pairs)}개 "
          f"(기측정 건너뜀 {len(have)} · 측정 {len(todo)})")
    for k in have:
        e = doc["factors"][f"{k[0]}|{k[1]}"]
        print(f"  {k[0]:4} Mor_{k[1]:4} 건너뜀 · 합 {e['sum_factor']:6.1f}")
    for (model, mor), cid in sorted(todo.items()):
        X_tr, X_va, y_tr, y_va, _, _ = bd.xy(endpoint, cid, 1)
        secs = []
        for i, params in enumerate(S.SEARCH_SPACES[model]):
            t0 = time.perf_counter()
            M.make_pipeline(model, y_tr, params, n_jobs=_NJOBS).fit(X_tr, y_tr)
            secs.append(time.perf_counter() - t0)
        base = secs[0] if secs[0] > 0 else 1e-9
        f = [s / base for s in secs]
        doc["factors"][f"{model}|{mor}"] = {
            "n_features": int(X_tr.shape[1]),
            "measured_combination_id": cid,
            "measured_on": endpoint,
            "host": platform.node(),
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "cfg000_seconds": round(base, 3),
            "factors": [round(x, 4) for x in f],
            "sum_factor": round(float(sum(f)), 3),
        }
        print(f"  {model:4} Mor_{mor:4} {X_tr.shape[1]:5}열 · CFG000 {base:6.1f}초"
              f" · 배수 최소 {min(f):.2f} 최대 {max(f):.2f}"
              f" · 합 {sum(f):6.1f} (설정 {len(f)}개)", flush=True)
        fp.write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                      encoding="utf-8")
    fp.write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                  encoding="utf-8")
    print(f"\n저장 · {fp} · 쌍 {len(doc['factors'])}개 누적")
    return doc


def estimate(bd: Bundle, cand: pd.DataFrame, out: pathlib.Path,
             workers: int, speedup: float | None) -> pd.DataFrame:
    """1단계에 기록된 실제 fold 시간 × 설정별 배수 = 예상 소요."""
    reg = bd.registry.set_index("endpoint_combination_id")
    fp = out / FACTORS
    doc = json.loads(fp.read_text(encoding="utf-8")) if fp.is_file() else None
    if doc is None:
        print(f"※ {FACTORS} 가 없다 — 설정마다 baseline 과 같은 비용으로 셈한다.\n"
              f"  RF 의 max_features 0.3·0.5 설정이 훨씬 비싸므로 "
              f"**과소추정**이다. python code/tune.py --probe 로 실측한다.\n")

    rows = []
    for r in cand.itertuples(index=False):
        mor = reg.loc[r.endpoint_combination_id, "morgan"]
        key = f"{r.model}|{mor}"
        if doc and key in doc["factors"]:
            f_all = doc["factors"][key]["factors"]
            sumf = float(sum(f_all[i] for i in kept(r.model)))
            how = "실측 배수" + (" (일부 설정 제외)" if _EXCLUDE.get(r.model)
                               else "")
        else:
            sumf = float(r.n_configs)
            how = "배수 1.0 가정"
        secs = r.stage1_fold_seconds * sumf * len(S.FOLDS)
        rows.append({
            "endpoint": r.endpoint, "model": r.model,
            "endpoint_combination_id": r.endpoint_combination_id,
            "n_features": r.n_features, "n_configs": r.n_configs,
            "fold_seconds_cfg000": round(r.stage1_fold_seconds, 2),
            "sum_factor": round(sumf, 2), "근거": how,
            "n_jobs": r.n_configs * len(S.FOLDS),
            "직렬_시간": round(secs / 3600, 3),
        })
    t = pd.DataFrame(rows)
    serial = t.직렬_시간.sum()
    print(t.to_string(index=False))
    print(f"\njob {int(t.n_jobs.sum()):,}건 · 직렬 {serial:.2f}시간")
    if speedup:
        print(f"워커 {workers} · 병렬 배수 {speedup:.2f} → "
              f"**약 {serial / speedup:.1f}시간**")
    else:
        # 공식을 쓰지 않는다. 노트북에서 실측한 2.0 배가 유일한 근거이고,
        # 코어 수만큼 선형으로 빨라지지 않는다(메모리 대역폭에 걸린다).
        print(f"워커 {workers} 기준 예상")
        print(f"  배수 2.0 (노트북 6워커 실측) → {serial / 2.0:5.1f}시간")
        print(f"  배수 {LAPTOP_SPEEDUP_REF:.1f} 는 i5-1135G7 · 4코어에서 재 값이다. "
              f"코어가 더 많은 머신은 이보다 높다")
        print("  **그 머신에서 --probe 를 돌린 뒤 --speedup 으로 실제 배수를 "
              "넣어야 쓸 만한 숫자가 된다**")
    t.to_csv(out / "엔드포인트7종_튜닝_예상.csv", index=False, encoding="utf-8-sig")
    return t


# ══════════════════════════════════════════════════════════════════
#  3부 · 실행
# ══════════════════════════════════════════════════════════════════

def init_worker(bundle_path: str, job_root: str, n_jobs: int) -> None:
    global _BUNDLE, _JOBROOT, _NJOBS
    _NJOBS = n_jobs
    _JOBROOT = pathlib.Path(job_root)
    _BUNDLE = Bundle(bundle_path, verify=False)


def run_job(job: dict) -> dict:
    bd, root = _BUNDLE, _JOBROOT
    jid = job["job_id"]
    t0 = time.perf_counter()
    params = S.SEARCH_SPACES[job["model"]][job["config"]]

    X_tr, X_va, y_tr, y_va, va_pos, bnames = bd.xy(
        job["endpoint"], job["endpoint_combination_id"], job["fold"])

    pipe = M.make_pipeline(job["model"], y_tr, params, n_jobs=_NJOBS)
    t_fit = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    fit_seconds = time.perf_counter() - t_fit
    score = pipe.predict_proba(X_va)[:, 1]
    met = M.evaluate(y_va, score)

    metrics = {
        "job_id": jid, "run_signature": bd.signature,
        "experiment_id": bd.spec["experiment_id"] + "_tuning",
        "stage": 2,
        "endpoint": job["endpoint"],
        "endpoint_combination_id": job["endpoint_combination_id"],
        "model": job["model"], "config_id": S.config_id(job["config"]),
        "config_params": params, "fold": job["fold"], "cv_design": "RANDOM",
        "feature_blocks": list(bnames),
        "n_features_input": int(X_tr.shape[1]),
        "n_features_model": int(pipe.named_steps["variance"].get_support().sum()),
        "n_train": int(len(y_tr)), "n_valid": int(len(y_va)),
        "n_train_positive": int((y_tr == 1).sum()),
        "n_valid_positive": int((y_va == 1).sum()),
        "valid_prevalence": float((y_va == 1).mean()),
        "threshold_for_descriptive_metrics": S.DECISION_THRESHOLD,
        **met,
        "auprc_lift": float(met["auprc"] / (y_va == 1).mean()),
        "fit_seconds": fit_seconds,
        "total_seconds": time.perf_counter() - t0,
        "environment": environment(),
    }

    tmp = root / f".tmp_{jid}_{uuid.uuid4().hex}"
    tmp.mkdir(parents=True, exist_ok=False)
    try:
        (tmp / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame({"job_id": jid, "mol_id": bd.mol_id[va_pos],
                      "y_true": y_va, "y_score": score}).to_csv(
            tmp / "predictions.csv", index=False, encoding="utf-8")
        (tmp / "manifest.json").write_text(json.dumps({
            "job_id": jid, "status": "COMPLETE",
            "run_signature": bd.signature, "stage": 2,
            "environment": environment(),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "sha256": {"metrics.json": RUN.sha256_file(tmp / "metrics.json"),
                       "predictions.csv": RUN.sha256_file(tmp / "predictions.csv")},
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        final = root / jid
        if final.exists():
            shutil.rmtree(final)
        tmp.replace(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {"job_id": jid, "auprc": met["auprc"]}


def build_jobs(cand: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in cand.itertuples(index=False):
        for cfg in kept(r.model):
            for fold in S.FOLDS:
                rows.append({
                    "job_id": job_id(r.endpoint, r.endpoint_combination_id,
                                     r.model, cfg, fold),
                    "endpoint": r.endpoint,
                    "endpoint_combination_id": r.endpoint_combination_id,
                    "model": r.model, "config": cfg, "fold": fold,
                })
    # 비싼 것을 뒤로 — 중간에 끊겨도 완주한 (후보, 설정) 이 많이 남는다
    order = {"LR": 0, "XGB": 1, "RF": 2, "SVM": 3}
    t = pd.DataFrame(rows)
    t["_o"] = t.model.map(order)
    return t.sort_values(["_o", "endpoint", "endpoint_combination_id",
                          "config", "fold"], kind="stable").drop(
        columns="_o").reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════
#  4부 · 집계
# ══════════════════════════════════════════════════════════════════

def merge(out: pathlib.Path, signature: str) -> None:
    job_root = out / "tuning_jobs"
    rows, rejected = [], []
    for d in sorted(job_root.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        st = RUN.validate(job_root, d.name, signature)
        if st != "ok":
            rejected.append((d.name, st))
            continue
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        rows.append({k: m.get(k) for k in (
            "endpoint", "endpoint_combination_id", "model", "config_id", "fold",
            "n_features_input", "n_valid_positive", "valid_prevalence",
            "auprc", "auroc", "auprc_lift", "precision_05", "recall_05",
            "f1_05", "total_seconds")}
            | {"job_id": m["job_id"],
               "config_params": json.dumps(m["config_params"], ensure_ascii=False),
               "host": m.get("environment", {}).get("host", "")})
    if not rows:
        raise SystemExit(f"쓸 수 있는 튜닝 job 이 없다 · {job_root}")
    fold = pd.DataFrame(rows)
    fold.to_csv(out / "엔드포인트7종_튜닝_fold.csv", index=False,
                encoding="utf-8-sig")
    if rejected:
        (out / "튜닝_거부된_job.txt").write_text(
            "\n".join(f"{a}\t{b}" for a, b in rejected), encoding="utf-8")
        print(f"거부 {len(rejected)}건 · {out / '튜닝_거부된_job.txt'}")

    keys = ["endpoint", "endpoint_combination_id", "model", "config_id"]
    agg = []
    for k, g in fold.groupby(keys, sort=False):
        a = g.auprc.to_numpy(dtype=float)
        agg.append(dict(zip(keys, k)) | {
            "n_folds": len(g),
            "n_features": int(g.n_features_input.iloc[0]),
            "config_params": g.config_params.iloc[0],
            "fold_mean_auprc": float(a.mean()),
            "fold_sd_auprc": float(a.std(ddof=1)) if len(a) > 1 else np.nan,
            "fold_min_auprc": float(a.min()), "fold_max_auprc": float(a.max()),
            "range_auprc": float(a.max() - a.min()),
            "fold_mean_auroc": float(g.auroc.mean()),
            "auprc_lift": float(g.auprc_lift.mean()),
            "total_seconds": float(g.total_seconds.sum()),
            "host": " · ".join(sorted(set(g.host))),
            "status": "COMPLETE" if len(g) == len(S.FOLDS)
                      else f"PARTIAL {len(g)}/{len(S.FOLDS)}",
        })
    t = pd.DataFrame(agg).sort_values(
        ["endpoint", "fold_mean_auprc"], ascending=[True, False]).reset_index(drop=True)
    t.to_csv(out / "엔드포인트7종_튜닝결과.csv", index=False, encoding="utf-8-sig")

    # 엔드포인트별 확정.
    #   ① 최고  · fold mean AUPRC 1위. §6-3 의 판정은 이 행으로 한다
    #   ② 확정  · §6-1 ②의 단순성 규칙을 **튜닝 결과에 다시 적용**한 행.
    #            1단계 선정과 같은 규칙이라야 두 단계의 답이 하나로 모인다
    def cfg000_of(g, row):
        return g[(g.model == row.model)
                 & (g.endpoint_combination_id == row.endpoint_combination_id)
                 & (g.config_id == "CFG000")]

    fin = []
    for ep, g in t[t.status == "COMPLETE"].groupby("endpoint", sort=False):
        best = g.iloc[0]

        # 단순성 — 허용폭의 SD 는 비교하는 두 쪽 중 큰 쪽 (1단계와 같다)
        sd_best = float(best.fold_sd_auprc) if pd.notna(best.fold_sd_auprc) else 0.0
        sd_c = g.fold_sd_auprc.fillna(0.0).to_numpy(dtype=float)
        tol = 0.5 * np.maximum(sd_best, sd_c)
        near = g[(best.fold_mean_auprc - g.fold_mean_auprc.to_numpy()) <= tol]
        pick = near.sort_values(["n_features", "fold_mean_auprc"],
                                ascending=[True, False]).iloc[0]

        rows = {}
        for tag, row in (("최고", best), ("확정", pick)):
            same = cfg000_of(g, row)
            base = float(same.fold_mean_auprc.iloc[0]) if len(same) else np.nan
            # 두 가지를 구분해 적는다.
            #   sd_row   · 그 행 자신의 fold SD
            #   sd_judge · §6-3 판정에 쓰는 SD — 비교하는 두 쪽(그 행과 CFG000)
            #              중 큰 쪽. 이름이 같아서 지난번에 섞여 적혔다
            sd_row = float(row.fold_sd_auprc) if pd.notna(row.fold_sd_auprc) else 0.0
            sd_0 = (float(same.fold_sd_auprc.iloc[0])
                    if len(same) and pd.notna(same.fold_sd_auprc.iloc[0]) else 0.0)
            sd_judge = max(sd_row, sd_0)
            gain = row.fold_mean_auprc - base if np.isfinite(base) else np.nan
            rows[tag] = {
                f"{tag}_model": row.model,
                f"{tag}_조합": row.endpoint_combination_id,
                f"{tag}_설정": row.config_id,
                f"{tag}_config_params": row.config_params,
                f"{tag}_AUPRC": round(float(row.fold_mean_auprc), 4),
                f"{tag}_SD": round(sd_row, 4),
                f"{tag}_CFG000_SD": round(sd_0, 4),
                f"{tag}_판정_SD": round(sd_judge, 4),
                f"{tag}_lift": round(float(row.auprc_lift), 2),
                f"{tag}_열수": int(row.n_features),
                f"{tag}_CFG000_AUPRC": round(base, 4) if np.isfinite(base) else None,
                f"{tag}_개선폭": round(float(gain), 4) if np.isfinite(gain) else None,
                f"{tag}_판정": ("튜닝 효과 있음"
                              if np.isfinite(gain) and gain >= 0.5 * sd_judge
                              else "0.5×SD 미만 — baseline 과 구분 안 됨"),
            }
        같음 = (pick.model == best.model
               and pick.endpoint_combination_id == best.endpoint_combination_id
               and pick.config_id == best.config_id)
        # 허용폭은 후보마다 다르다 — 0.5 × max(SD_최고, SD_후보). 확정 행에
        # **실제로 적용된** 값을 적는다. 지난번에는 0.5 × SD_최고 하나만 적어서
        # 확정 행의 SD 가 더 큰 엔드포인트에서 실제 허용폭보다 작게 보였다
        sd_pick = float(pick.fold_sd_auprc) if pd.notna(pick.fold_sd_auprc) else 0.0
        fin.append({"endpoint": ep} | rows["최고"] | rows["확정"]
                   | {"확정이_최고와_같음": 같음,
                      "최고와_차이": round(float(best.fold_mean_auprc
                                            - pick.fold_mean_auprc), 4),
                      "단순성_허용폭": round(0.5 * max(sd_best, sd_pick), 4),
                      "단순성_허용폭_근거": "0.5 × max(SD_최고, SD_확정)",
                      "후보_설정수": int(len(g))})
    f = pd.DataFrame(fin)
    f.to_csv(out / "엔드포인트7종_튜닝_확정.csv", index=False, encoding="utf-8-sig")

    격자 = " · ".join(
        f"{m} {n_kept(m)}/{len(S.SEARCH_SPACES[m])}"
        if _EXCLUDE.get(m) else f"{m} {len(S.SEARCH_SPACES[m])}"
        for m in S.SEARCH_SPACES)
    L = ["# 엔드포인트 7종 — 2단계 하이퍼파라미터 튜닝", "",
         f"집계 {len(t):,}건 (엔드포인트 × 조합 × 모델 × 설정) · "
         f"완주 {(t.status == 'COMPLETE').sum():,} · job {len(fold):,}", "",
         f"격자는 오버럴 `tuning_8_shortlist_random_v1` 과 같다 — {격자}. "
         "`CFG000` 이 1단계 baseline 이다."]
    if _EXCLUDE:
        L += ["", f"**돌리지 않은 설정이 있다.** {_EXCLUDE_WHY or '(사유 미기재)'} "
                  "— 제외한 설정의 전체 파라미터는 `튜닝_제외설정.json` 에 있다."]
    L += ["", "## 엔드포인트별 확정 — 단순성 규칙 적용 (설계 §6-1 ②)", "",
          "1단계 선정과 같은 규칙이다. 최고와의 차이가 "
          "`0.5 × max(SD_최고, SD_후보)` 안이면 열 수가 적은 쪽을 택한다. "
          "허용폭은 후보마다 다르다 — 확정 행에 적용된 값은 "
          "`엔드포인트7종_튜닝_확정.csv` 의 `단순성_허용폭` 열에 있다.", "",
          "| 엔드포인트 | 모델 | 조합 | 설정 | AUPRC | SD | 판정SD | lift | 열수 | CFG000 | 개선폭 | 판정 |",
          "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in f.itertuples(index=False):
        L.append(f"| {r.endpoint} | {r.확정_model} | {r.확정_조합} | {r.확정_설정} | "
                 f"{r.확정_AUPRC:.4f} | {r.확정_SD:.4f} | {r.확정_판정_SD:.4f} | "
                 f"{r.확정_lift:.2f} | {r.확정_열수:,} | "
                 f"{'—' if r.확정_CFG000_AUPRC is None else f'{r.확정_CFG000_AUPRC:.4f}'} | "
                 f"{'—' if r.확정_개선폭 is None else f'{r.확정_개선폭:+.4f}'} | "
                 f"{r.확정_판정} |")
    L += ["", "## 최고 성능 설정 — 열 수를 보지 않은 1위 (설계 §6-3 판정 대상)", "",
          "| 엔드포인트 | 모델 | 조합 | 설정 | AUPRC | SD | 판정SD | 열수 | CFG000 | 개선폭 | 판정 | 확정과 같은가 |",
          "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for r in f.itertuples(index=False):
        L.append(f"| {r.endpoint} | {r.최고_model} | {r.최고_조합} | {r.최고_설정} | "
                 f"{r.최고_AUPRC:.4f} | {r.최고_SD:.4f} | {r.최고_판정_SD:.4f} | "
                 f"{r.최고_열수:,} | "
                 f"{'—' if r.최고_CFG000_AUPRC is None else f'{r.최고_CFG000_AUPRC:.4f}'} | "
                 f"{'—' if r.최고_개선폭 is None else f'{r.최고_개선폭:+.4f}'} | "
                 f"{r.최고_판정} | {'같음' if r.확정이_최고와_같음 else '다름'} |")
    L += ["", "**SD 와 판정SD** · `SD` 는 그 행 자신의 fold SD 다. `판정SD` 는 "
          "판정에 쓰는 값 — 그 행과 `CFG000` 중 SD 가 큰 쪽이다. 둘은 다를 수 "
          "있으므로 따로 적는다.", "",
          "**판정 기준** · 개선폭이 `0.5 × 판정SD` 에 못 미치면 baseline 과 "
          "구분하지 않는다. 통계 검정이 아니라 1단계와 같은 자체 기준이다.", ""]
    for ep, g in t.groupby("endpoint", sort=False):
        L += [f"### {ep}", "",
              "| 모델 | 조합 | 설정 | 열수 | AUPRC | SD | range | 설정값 |",
              "|---|---|---|---:|---:|---:|---:|---|"]
        for r in g.head(5).itertuples(index=False):
            L.append(f"| {r.model} | {r.endpoint_combination_id} | {r.config_id} "
                     f"| {r.n_features:,} | {r.fold_mean_auprc:.4f} | "
                     f"{r.fold_sd_auprc:.4f} | {r.range_auprc:.4f} | "
                     f"`{r.config_params}` |")
        L.append("")
    (out / "엔드포인트7종_튜닝요약.md").write_text("\n".join(L), encoding="utf-8")

    print(f"집계 {len(t):,}행 · 완주 {(t.status == 'COMPLETE').sum():,}")
    if len(f):
        print()
        print(f[["endpoint", "확정_model", "확정_조합", "확정_설정",
                 "확정_AUPRC", "확정_열수", "확정_개선폭", "확정_판정",
                 "확정이_최고와_같음"]].to_string(index=False))
    print(f"\n요약 · {out / '엔드포인트7종_튜닝요약.md'}")


# ══════════════════════════════════════════════════════════════════
#  메인
# ══════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(ROOT / "bundle"))
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--top", type=int, default=2, help="엔드포인트별 상위 후보 수")
    ap.add_argument("--exclude-models", default="",
                    help="튜닝에서 뺄 모델 · 예 SVM")
    ap.add_argument("--range-cut", type=float, default=None,
                    help="fold range 가 이 값을 넘는 후보 제외")
    ap.add_argument("--per-model", action="store_true",
                    help="엔드포인트 안에서 모델별로 상위 N + 단순성 1 을 뽑는다")
    ap.add_argument("--combos", default="",
                    help="피처 조합을 지정해 그 칸의 모델 전수를 튜닝한다 · "
                         "예 EP090. 상위 N·단순성 규칙을 쓰지 않는다")
    ap.add_argument("--endpoints", default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--njobs", type=int, default=1)
    ap.add_argument("--speedup", type=float, default=None,
                    help="--estimate 의 병렬 배수 가정")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--reprobe", action="store_true",
                    help="이미 잰 쌍도 다시 측정 — 기존 배수 파일을 버린다")
    ap.add_argument("--exclude-configs", default="",
                    help='격자에서 뺄 설정. "RF:CFG012,CFG013" 꼴. '
                         'CFG000 은 뺄 수 없다')
    ap.add_argument("--exclude-why", default="",
                    help="왜 뺐는지 — 산출물에 남긴다")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    global _NJOBS, _EXCLUDE, _EXCLUDE_WHY
    _NJOBS = a.njobs
    _EXCLUDE = parse_exclude(a.exclude_configs)
    _EXCLUDE_WHY = a.exclude_why
    out = pathlib.Path(a.out)
    if _EXCLUDE:
        print("격자에서 제외한 설정")
        for m, ids in sorted(_EXCLUDE.items()):
            for i in sorted(ids):
                print(f"  {m:4} {S.config_id(i)}  {S.SEARCH_SPACES[m][i]}")
        print(f"  사유 · {_EXCLUDE_WHY or '(미기재)'}")
        print("  남는 설정 · " + " · ".join(
            f"{m} {n_kept(m)}/{len(S.SEARCH_SPACES[m])}"
            for m in S.SEARCH_SPACES))
        print()
        out.mkdir(parents=True, exist_ok=True)
        (out / "튜닝_제외설정.json").write_text(json.dumps({
            "사유": _EXCLUDE_WHY,
            "기록시각": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "제외": {m: [{"config_id": S.config_id(i),
                        "params": S.SEARCH_SPACES[m][i]}
                       for i in sorted(ids)]
                   for m, ids in sorted(_EXCLUDE.items())},
            "남는_설정수": {m: n_kept(m) for m in S.SEARCH_SPACES},
            "격자_전체": {m: len(v) for m, v in S.SEARCH_SPACES.items()},
        }, indent=2, ensure_ascii=False), encoding="utf-8")
    bd = Bundle(a.bundle)
    print(f"번들 OK · signature {bd.signature[:16]}…")

    if a.merge:
        merge(out, bd.signature)
        return

    t1 = read_stage1(out)
    excl = tuple(x.strip() for x in a.exclude_models.split(",") if x.strip())
    if a.combos:
        cand = fixed_combos(t1, [x.strip() for x in a.combos.split(",")
                                 if x.strip()], exclude=excl)
    else:
        cand = candidates(t1, top=a.top, exclude=excl, range_cut=a.range_cut,
                          per_model=a.per_model)
    if a.endpoints:
        keep = {x.strip() for x in a.endpoints.split(",")}
        cand = cand[cand.endpoint.isin(keep)]
    if not len(cand):
        raise SystemExit("후보가 없다 — 1단계에서 완주한 조합이 있는지 확인한다.")

    print(f"\n후보 {len(cand)}개 (엔드포인트 {cand.endpoint.nunique()}개 · "
          f"상위 {a.top}" + (" · 모델별" if a.per_model else "")
          + (f" · {excl} 제외" if excl else "") + ")")
    print(cand[["endpoint", "model", "endpoint_combination_id", "feature_blocks",
                "n_features", "stage1_auprc", "stage1_sd", "n_configs",
                "사유"]].to_string(index=False))
    cand.to_csv(out / "엔드포인트7종_튜닝_후보.csv", index=False,
                encoding="utf-8-sig")
    if a.select:
        return

    if a.probe:
        probe(bd, cand, out, reprobe=a.reprobe)
        return

    if a.estimate:
        print()
        estimate(bd, cand, out, a.workers, a.speedup)
        return

    jobs = build_jobs(cand)
    job_root = out / "tuning_jobs"
    job_root.mkdir(parents=True, exist_ok=True)

    todo, foreign = [], []
    skipped = 0
    for j in jobs.to_dict("records"):
        st = RUN.validate(job_root, j["job_id"], bd.signature)
        if st == "ok":
            skipped += 1
            continue
        if st == "foreign":
            foreign.append(j["job_id"])
            continue
        if st == "broken":
            shutil.rmtree(job_root / j["job_id"], ignore_errors=True)
        todo.append(j)
    if foreign:
        (out / "튜닝_다른번들_job.txt").write_text("\n".join(foreign),
                                                 encoding="utf-8")
        raise SystemExit(f"다른 번들의 결과 {len(foreign)}건이 섞여 있다 — "
                         f"{out / '튜닝_다른번들_job.txt'} 확인 후 다시 실행한다.")

    print(f"\njob {len(jobs):,}건 · 건너뜀 {skipped:,} · 실행 {len(todo):,}")
    print(jobs.groupby("model").size().rename("job").to_string())
    if a.dry_run or not todo:
        return

    t0 = time.perf_counter()
    done = fail = 0
    errors: list[tuple[str, str]] = []

    def report(k: int) -> None:
        el = time.perf_counter() - t0
        rate = el / max(k, 1)
        print(f"  {k:,}/{len(todo):,} · 경과 {el / 60:6.1f}분 · "
              f"건당 {rate:5.1f}초 · 남은 예상 "
              f"{(len(todo) - k) * rate / 3600:5.2f}시간", flush=True)

    if a.workers <= 1:
        init_worker(a.bundle, str(job_root), a.njobs)
        for j in todo:
            try:
                run_job(j)
                done += 1
            except Exception as e:                       # noqa: BLE001
                fail += 1
                errors.append((j["job_id"], repr(e)))
            if (done + fail) % 25 == 0:
                report(done + fail)
    else:
        with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker,
                                 initargs=(a.bundle, str(job_root),
                                           a.njobs)) as ex:
            futs = {ex.submit(run_job, j): j for j in todo}
            for k, fu in enumerate(as_completed(futs), 1):
                try:
                    fu.result()
                    done += 1
                except Exception as e:                   # noqa: BLE001
                    fail += 1
                    errors.append((futs[fu]["job_id"], repr(e)))
                if k % 25 == 0 or k == len(todo):
                    report(k)

    print(f"\n완료 {done:,} · 실패 {fail} · "
          f"소요 {(time.perf_counter() - t0) / 3600:.2f}시간")
    if errors:
        p = out / f"튜닝_errors_{time.strftime('%Y%m%d_%H%M%S')}.txt"
        p.write_text("\n".join(f"{x}\t{y}" for x, y in errors), encoding="utf-8")
        print(f"실패 목록 · {p}")
        for jid, msg in errors[:5]:
            print(f"  {jid} · {msg[:160]}")


if __name__ == "__main__":
    main()
