"""job 폴더 → 결과 표. 두 머신 결과를 한 폴더에 모아 두고 한 번 돌리면 된다.

산출
  엔드포인트7종_fold.csv      job 단위 원시 지표 (어느 머신에서 돌았는지 포함)
  엔드포인트7종_조합결과.csv   (엔드포인트 × 조합 × 모델) 집계
  엔드포인트7종_요약.md        엔드포인트별 선정 조합과 근거

선정 규칙 — **같은 엔드포인트 안에서만** 비교한다
  ① fold mean AUPRC 상위
  ② 단순성 · 최고와의 차이가 0.5 × SD(둘 중 큰 쪽) 안이면 열 수가 적은 쪽
  ③ 안정성 · fold range 가 유독 큰 후보는 사유를 적어 제외
  통계 검정이 아니라 자체 기준이다.

사용
  python code/merge.py                 집계 + 요약
  python code/merge.py --no-oof        pooled OOF 생략 (빠름)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import spec as S

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent

FOLD_COLS = ["endpoint", "endpoint_combination_id", "overall_combination_id",
             "model", "fold", "n_features_input", "n_features_model",
             "n_train", "n_valid", "n_train_positive", "n_valid_positive",
             "valid_prevalence", "auprc", "auroc", "auprc_lift",
             "precision_05", "recall_05", "f1_05", "fit_seconds",
             "total_seconds"]


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jobs(job_root: pathlib.Path, signature: str | None = None,
              verify: bool = True) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """job 폴더를 읽는다.

    `verify` 면 manifest 의 `status: COMPLETE` 와 두 파일의 SHA-256 을 대조하고,
    `signature` 가 주어지면 run_signature 까지 본다. 통과하지 못한 job 은
    **집계에 넣지 않고 사유와 함께 돌려준다** — 조용히 섞이면 안 된다.
    """
    rows, rejected = [], []
    for d in sorted(job_root.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        f, mf, mp = d / "metrics.json", d / "manifest.json", d / "predictions.csv"
        if not f.is_file():
            rejected.append((d.name, "metrics.json 없음"))
            continue
        if verify:
            if not (mf.is_file() and mp.is_file()):
                rejected.append((d.name, "manifest 또는 predictions 없음"))
                continue
            try:
                man = json.loads(mf.read_text(encoding="utf-8"))
            except Exception as e:                           # noqa: BLE001
                rejected.append((d.name, f"manifest 읽기 실패 · {e!r}"))
                continue
            if man.get("status") != "COMPLETE":
                rejected.append((d.name, f"status {man.get('status')!r}"))
                continue
            if signature and man.get("run_signature") != signature:
                rejected.append((d.name, "run_signature 불일치 — 다른 번들의 결과"))
                continue
            bad = [n for n, p in (("metrics.json", f), ("predictions.csv", mp))
                   if sha256_file(p) != man.get("sha256", {}).get(n)]
            if bad:
                rejected.append((d.name, "해시 불일치 · " + ", ".join(bad)))
                continue
        m = json.loads(f.read_text(encoding="utf-8"))
        r = {k: m.get(k) for k in FOLD_COLS}
        r["job_id"] = m["job_id"]
        r["feature_blocks"] = " + ".join(m.get("feature_blocks", []))
        env = m.get("environment", {})
        r["host"] = env.get("host", "")
        r["sklearn"] = env.get("scikit_learn", "")
        r["python"] = env.get("python", "")
        rows.append(r)
    if not rows:
        raise SystemExit(f"쓸 수 있는 job 이 없다 · {job_root}"
                         + (f"\n거부 {len(rejected)}건" if rejected else ""))
    return pd.DataFrame(rows), rejected


def pooled_oof(job_root: pathlib.Path, g: pd.DataFrame) -> tuple[float, float]:
    """fold 5개 예측을 이어 붙여 한 번에 계산한 AUPRC·AUROC."""
    ys, ss = [], []
    for jid in g.job_id:
        p = pd.read_csv(job_root / jid / "predictions.csv",
                        float_precision="round_trip")
        ys.append(p.y_true.to_numpy(dtype=int))
        ss.append(p.y_score.to_numpy(dtype=float))
    y = np.concatenate(ys)
    s = np.concatenate(ss)
    return (float(average_precision_score(y, s)), float(roc_auc_score(y, s)))


def aggregate(fold: pd.DataFrame, job_root: pathlib.Path,
              oof: bool = True) -> pd.DataFrame:
    keys = ["endpoint", "endpoint_combination_id", "model"]
    rows = []
    for (ep, cid, model), g in fold.groupby(keys, sort=False):
        g = g.sort_values("fold")
        a = g.auprc.to_numpy(dtype=float)
        r = {
            "endpoint": ep, "endpoint_combination_id": cid, "model": model,
            "overall_combination_id": g.overall_combination_id.iloc[0] or "",
            "feature_blocks": g.feature_blocks.iloc[0],
            "n_features": int(g.n_features_input.iloc[0]),
            "n_folds": int(len(g)),
            "n_valid_positive": int(g.n_valid_positive.sum()),
            "prevalence": float(g.n_valid_positive.sum() / g.n_valid.sum()),
            "fold_mean_auprc": float(a.mean()),
            "fold_sd_auprc": float(a.std(ddof=1)) if len(a) > 1 else np.nan,
            "fold_min_auprc": float(a.min()), "fold_max_auprc": float(a.max()),
            "range_auprc": float(a.max() - a.min()),
            "fold_mean_auroc": float(g.auroc.mean()),
            "fold_mean_recall_05": float(g.recall_05.mean()),
            "fold_mean_precision_05": float(g.precision_05.mean()),
            "fold_mean_f1_05": float(g.f1_05.mean()),
            "total_seconds": float(g.total_seconds.sum()),
            "host": " · ".join(sorted(set(g.host))),
            "status": "COMPLETE" if len(g) == len(S.FOLDS) else
                      f"PARTIAL {len(g)}/{len(S.FOLDS)}",
        }
        r["auprc_lift"] = (r["fold_mean_auprc"] / r["prevalence"]
                           if r["prevalence"] else np.nan)
        if oof and len(g) == len(S.FOLDS):
            r["oof_auprc"], r["oof_auroc"] = pooled_oof(job_root, g)
        else:
            r["oof_auprc"] = r["oof_auroc"] = np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    return t.sort_values(["endpoint", "fold_mean_auprc"],
                         ascending=[True, False]).reset_index(drop=True)


SELECT_COLS = ["endpoint", "prevalence", "최고", "최고_AUPRC", "최고_열수",
               "선정", "선정_조합", "선정_AUPRC", "선정_lift", "선정_SD",
               "선정_열수", "허용폭", "동급_후보수", "사유"]


def select(t: pd.DataFrame) -> pd.DataFrame:
    """엔드포인트별 선정. ① 상위 → ② 0.5×SD 안이면 열 수 적은 쪽.

    허용폭은 **후보마다 따로** 계산한다 — `0.5 × max(SD_최고, SD_후보)`.
    엔드포인트 전체의 최대 SD 를 한 번에 쓰면 허용폭이 과하게 넓어져
    「열 수가 가장 적은 조합」이 무조건 뽑힌다.
    """
    out = []
    for ep, g in t[t.status == "COMPLETE"].groupby("endpoint", sort=False):
        g = g.sort_values("fold_mean_auprc", ascending=False)
        best = g.iloc[0]
        sd_best = float(best.fold_sd_auprc) if pd.notna(best.fold_sd_auprc) else 0.0
        sd_c = g.fold_sd_auprc.fillna(0.0).to_numpy(dtype=float)
        tol_each = 0.5 * np.maximum(sd_best, sd_c)
        near = g[(best.fold_mean_auprc - g.fold_mean_auprc.to_numpy()) <= tol_each]
        pick = near.sort_values(["n_features", "fold_mean_auprc"],
                                ascending=[True, False]).iloc[0]
        tol = float(0.5 * max(sd_best, float(pick.fold_sd_auprc)
                              if pd.notna(pick.fold_sd_auprc) else 0.0))
        out.append({
            "endpoint": ep, "prevalence": round(best.prevalence, 4),
            "최고": f"{best.model} {best.endpoint_combination_id}",
            "최고_AUPRC": round(best.fold_mean_auprc, 4),
            "최고_열수": int(best.n_features),
            "선정": f"{pick.model} {pick.endpoint_combination_id}",
            "선정_조합": pick.feature_blocks,
            "선정_AUPRC": round(pick.fold_mean_auprc, 4),
            "선정_lift": round(pick.auprc_lift, 2),
            "선정_SD": round(float(pick.fold_sd_auprc), 4),
            "선정_열수": int(pick.n_features),
            "허용폭": round(tol, 4),
            "동급_후보수": int(len(near)),
            "사유": ("최고 그대로" if pick.endpoint_combination_id ==
                    best.endpoint_combination_id and pick.model == best.model
                    else f"0.5×SD({tol:.4f}) 안에서 열 수 적은 쪽"),
        })
    # 완주한 조합이 하나도 없으면 빈 표를 돌려준다. 열 이름은 유지해야
    # 호출부가 그대로 쓸 수 있다 (중간 집계에서 실제로 생기는 상황이다).
    return pd.DataFrame(out, columns=SELECT_COLS)


def write_summary(t: pd.DataFrame, sel: pd.DataFrame, out: pathlib.Path,
                  fold: pd.DataFrame) -> None:
    L = ["# 엔드포인트 7종 — 조합 탐색 결과", ""]
    done = (t.status == "COMPLETE").sum()
    L += [f"집계 {len(t):,}건 (엔드포인트 × 조합 × 모델) · 완주 {done:,} · "
          f"job {len(fold):,}", ""]
    hosts = fold.groupby("host").size()
    if len(hosts) > 1:
        L += ["실행 머신", ""] + [f"- `{h}` {n:,} job" for h, n in hosts.items()] + [""]
    vers = fold.groupby(["host", "sklearn", "python"]).size()
    if fold.sklearn.nunique() > 1:
        L += ["**scikit-learn 버전이 머신마다 다르다.** 아래 분포를 보고 "
              "같은 모델이 섞여 있지 않은지 확인해야 한다.", ""]
        L += [f"- `{h}` sklearn {s} · python {p} — {n:,} job"
              for (h, s, p), n in vers.items()] + [""]

    L += ["## 엔드포인트별 선정", "",
          "| 엔드포인트 | 양성비 | 최고 | AUPRC | 선정 | 조합 | AUPRC | lift | 열수 | 사유 |",
          "|---|---:|---|---:|---|---|---:|---:|---:|---|"]
    for r in sel.itertuples(index=False):
        L.append(f"| {r.endpoint} | {r.prevalence:.4f} | {r.최고} | "
                 f"{r.최고_AUPRC:.4f} | {r.선정} | {r.선정_조합} | "
                 f"{r.선정_AUPRC:.4f} | {r.선정_lift:.2f} | {r.선정_열수:,} | "
                 f"{r.사유} |")
    if not len(sel):
        L.append("| — | — | — | — | — | — | — | — | — | fold 5개를 다 채운 "
                 "조합이 아직 없다 |")
    L += ["", "선정 규칙 · ① fold mean AUPRC 상위 → ② 최고와의 차이가 "
          "0.5 × SD 안이면 열 수가 적은 쪽. **통계 검정이 아니라 자체 기준이다.**", ""]

    L += ["## 엔드포인트별 상위 5", ""]
    for ep, g in t.groupby("endpoint", sort=False):
        L += [f"### {ep}", "",
              "| 모델 | 조합 | 블록 | 열수 | AUPRC | SD | range | lift | OOF | 상태 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
        for r in g.head(5).itertuples(index=False):
            L.append(f"| {r.model} | {r.endpoint_combination_id} | "
                     f"{r.feature_blocks} | {r.n_features:,} | "
                     f"{r.fold_mean_auprc:.4f} | {r.fold_sd_auprc:.4f} | "
                     f"{r.range_auprc:.4f} | {r.auprc_lift:.2f} | "
                     f"{'—' if pd.isna(r.oof_auprc) else f'{r.oof_auprc:.4f}'} | "
                     f"{r.status} |")
        L.append("")

    part = t[t.status != "COMPLETE"]
    if len(part):
        L += ["## 미완주", "",
              f"{len(part):,}건이 fold 5개를 다 채우지 못했다.", ""]
        L += ["| 엔드포인트 | 조합 | 모델 | 상태 |", "|---|---|---|---|"]
        for r in part.head(40).itertuples(index=False):
            L.append(f"| {r.endpoint} | {r.endpoint_combination_id} | "
                     f"{r.model} | {r.status} |")
        L.append("")

    missing = []
    for ep in S.ENDPOINTS:
        for m in S.MODELS:
            n = len(t[(t.endpoint == ep) & (t.model == m)])
            if n < 95:
                missing.append((ep, m, n))
    if missing:
        L += ["## 미실행", "",
              "아래는 조합 95개를 다 돌지 못한 (엔드포인트, 모델)이다. "
              "결과 표에서 빈 칸으로 남는다.", "",
              "| 엔드포인트 | 모델 | 돈 조합 |", "|---|---|---:|"]
        L += [f"| {e} | {m} | {n}/95 |" for e, m, n in missing] + [""]

    (out / "엔드포인트7종_요약.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--bundle", default=str(ROOT / "bundle"))
    ap.add_argument("--no-oof", action="store_true")
    ap.add_argument("--no-verify", action="store_true",
                    help="manifest·해시 대조 생략 (권장하지 않는다)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    job_root = out / "jobs"

    signature = None
    sp = pathlib.Path(a.bundle) / "spec.json"
    if sp.is_file():
        signature = json.loads(sp.read_text(encoding="utf-8"))["run_signature"]

    fold, rejected = read_jobs(job_root, signature, verify=not a.no_verify)
    fold.to_csv(out / "엔드포인트7종_fold.csv", index=False,
                encoding="utf-8-sig")
    print(f"job {len(fold):,}건 읽음 · 머신 {sorted(set(fold.host))}")
    if rejected:
        p = out / "거부된_job.txt"
        p.write_text("\n".join(f"{j}\t{r}" for j, r in rejected),
                     encoding="utf-8")
        print(f"\n거부 {len(rejected):,}건 · {p}")
        for j, r in rejected[:10]:
            print(f"  {j} · {r}")
        print("  거부된 job 은 집계에 넣지 않았다.")

    t = aggregate(fold, job_root, oof=not a.no_oof)
    t.to_csv(out / "엔드포인트7종_조합결과.csv", index=False,
             encoding="utf-8-sig")
    print(f"집계 {len(t):,}행 · 완주 {(t.status == 'COMPLETE').sum():,}")

    sel = select(t)
    sel.to_csv(out / "엔드포인트7종_선정.csv", index=False, encoding="utf-8-sig")
    write_summary(t, sel, out, fold)
    if len(sel):
        print()
        print(sel[["endpoint", "선정", "선정_AUPRC", "선정_lift",
                   "선정_열수"]].to_string(index=False))
    else:
        print("\nfold 5개를 다 채운 조합이 아직 없어 선정은 비어 있다"
              " — 중간 집계에서는 정상이다.")
    print(f"\n요약 · {out / '엔드포인트7종_요약.md'}")


if __name__ == "__main__":
    main()
