"""확정 7종 — Train 전체로 최종 모델을 학습해 PoC 에 올릴 산출물로 저장한다.

폴드 모델은 성능을 재는 데 쓴 것이고, 운영에 올릴 모델은 **Train 전체**로
한 번 더 학습한 것이다. 오버럴 모델(`xgb_c023_train5631`)과 같은 방식이다.

지키는 것
  · 조합 · 설정 · 전처리 · 시드는 `엔드포인트7종_튜닝_확정.csv` 와
    `spec.py` 에 적힌 것을 그대로 쓴다. 여기서 다시 고르지 않는다.
  · 블록 조립 순서는 `blocks.Bundle.xy` 와 같다 (D → F → M → Mor).
  · Mor_B 어휘는 **그 엔드포인트의 유효 행 전체**에서 다시 고른다. 폴드
    모델은 학습부에서만 골랐지만, 최종 모델의 학습부는 유효 행 전체다.
  · 임계값은 오버럴과 같은 **유병률 기준** — 폴드 OOF 점수를 내림차순으로
    세워 실제 양성 개수만큼 내려간 자리의 점수다. 모델을 고른 뒤 자르는
    값이라 재튜닝이 아니다.

출력 · outputs/최종모델_7종/<endpoint>.joblib          학습된 Pipeline
       outputs/최종모델_7종/<endpoint>.json            조합·열 이름·어휘·임계값
       outputs/최종모델_7종/최종모델_7종.csv              한 장 요약

사용 · python code/최종모델_7종_학습.py <ROOT>
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap
from sklearn.metrics import roc_auc_score as auc

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import blocks as BL          # noqa: E402
import models as M           # noqa: E402
import spec as S             # noqa: E402

ROOT = pathlib.Path(sys.argv[1])
OUT = ROOT / "outputs" / "최종모델_7종"
JOBS = ROOT / "outputs" / "후보3종_jobs"
BUNDLE = ROOT / "bundle"

#: 작업 PC 부하 — 논리 코어 8개의 절반까지만 쓴다.
N_JOBS = 4


def lower_priority() -> None:
    """작업 PC 가 느려지지 않게 우선순위를 한 단계 낮춘다 (Windows)."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(
            ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:  # noqa: BLE001
        pass


def b_names() -> list[str]:
    t = pd.read_csv(ROOT / "data" / "원본" / "B_디스크립터184_목록.csv",
                    encoding="utf-8-sig")
    names = t[t.columns[0]].tolist()
    assert len(names) == 184, len(names)
    return names + ["desc_imputed"]


COLS = {
    "D_A": S.DESC12, "D_CT": S.DESC18, "F": S.FLAG7,
    "M_A": S.MACCS_A, "M_B": S.MACCS_B, "M_CT": S.MACCS_CT,
    "MOR_A": S.MORGAN_A_COLS,
}


def morgan_b_all(bd: BL.Bundle, use: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """유효 행 전체에서 1,024 어휘를 고르고 그 행렬을 만든다.

    규칙은 `Bundle.morgan_b` 와 같다 — 분자 빈도 내림차순, 동일 빈도는
    env_id 오름차순. 뽑은 뒤 env_id 오름차순으로 칸을 배정하는 것까지 같다.
    """
    n = len(bd.folds)
    mask = np.zeros(n, dtype=bool)
    mask[use] = True
    sel = mask[bd.env_row]
    ids, counts = np.unique(bd.env_id[sel], return_counts=True)
    if len(ids) < S.MORGAN_B_NBITS:
        raise ValueError(f"고유 환경 {len(ids)} < {S.MORGAN_B_NBITS}")
    order = np.lexsort((ids, -counts))[:S.MORGAN_B_NBITS]
    vocab = ids[order]

    srt = np.argsort(vocab, kind="stable")
    vocab_sorted = vocab[srt]
    col_of = np.arange(S.MORGAN_B_NBITS)[srt]

    local = np.full(n, -1, dtype=np.int64)
    local[use] = np.arange(len(use))
    s = mask[bd.env_row]
    r, e = bd.env_row[s], bd.env_id[s]
    j = np.searchsorted(vocab_sorted, e)
    ok = (j < S.MORGAN_B_NBITS) & (
        vocab_sorted[np.minimum(j, S.MORGAN_B_NBITS - 1)] == e)
    X = np.zeros((len(use), S.MORGAN_B_NBITS), dtype=np.uint8)
    X[local[r[ok]], col_of[j[ok]]] = 1
    # 칸 순서 = env_id 오름차순이므로 어휘도 그 순서로 내보낸다
    return X, vocab_sorted


def oof(ep: str, combo: str, model: str, cfg: str,
        원래조합: str | None = None) -> pd.DataFrame:
    """폴드 OOF — 내 작업 폴더에 없으면 팀원이 보낸 OOF 에서 읽는다.

    임계값은 그 설정의 폴드 OOF 에서 뽑으므로, 팀원 모델을 운영에 올릴 때는
    팀원이 돌린 그 OOF 를 써야 한다. 여기서 다시 5폴드를 돌리지 않는다.
    """
    parts = []
    for d in sorted(JOBS.glob(f"{ep}_{combo}_{model}_{cfg}_F*")):
        q = d / "predictions.csv"
        if q.exists():
            x = pd.read_csv(q)
            x["fold"] = int(d.name.rsplit("_F", 1)[1])
            parts.append(x)
    if len(parts) == 5:
        return pd.concat(parts, ignore_index=True)

    import gzip
    key = f"{ep.replace('-', '_')}__{원래조합 or combo}__{model}__{cfg}"
    for f in range(1, 6):
        g = ROOT / "outputs" / "팀원_OOF" / f"{key}__F{f}.json.gz"
        o = json.loads(gzip.decompress(g.read_bytes()))
        assert o["task_key"] == f"{key}__F{f}", g.name
        parts.append(pd.DataFrame({"mol_id": o["mol_id"], "y_true": o["y_true"],
                                   "y_score": o["score"], "fold": f}))
    assert len(parts) == 5, f"{ep} 폴드 예측 {len(parts)}개"
    return pd.concat(parts, ignore_index=True)


def prevalence_threshold(y: np.ndarray, s: np.ndarray) -> dict:
    """유병률 기준 임계값 — 점수 내림차순으로 실제 양성 수만큼 내려간 자리.

    오버럴 `core/predict.py` 의 THRESHOLD 와 같은 규칙이다. 예측 양성 수가
    실제 양성 수와 같아지므로 FP 와 FN 이 같고 Precision 과 Recall 이 일치한다.
    """
    k = int(y.sum())
    t = float(np.sort(s)[::-1][k - 1])
    pred = (s >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    return {
        # 운영 규칙은 **고정 점수**다 — 오버럴 모델과 같다. 폴드 OOF 점수를
        # 내림차순으로 세워 학습 양성 비율만큼 내려간 자리의 점수를 박아 둔다.
        "규칙": "학습 양성 비율 지점의 고정 점수",
        "threshold": t,
        # 그 점수가 어디서 나왔는지 — 자른 자리의 비율. 설명용이다.
        "상위비율": round(k / len(y), 6),
        "k_양성": k, "예측_양성": int(pred.sum()),
        "recall": round(tp / k, 6),
        "precision": round(tp / max(int(pred.sum()), 1), 6)}


def main() -> None:
    lower_priority()
    OUT.mkdir(parents=True, exist_ok=True)
    bd = BL.Bundle(BUNDLE)
    cols = dict(COLS, D_B=b_names())
    # 환경변수 EDC_학습표 로 출전 모델 표를 바꿔 끼울 수 있다.
    import os
    name_ = os.environ.get("EDC_학습표", "엔드포인트7종_튜닝_확정.csv")
    conf = pd.read_csv(ROOT / "outputs" / name_,
                       encoding="utf-8-sig").set_index("endpoint")
    print(f"출전표 · {name_}")

    print(f"번들 signature {bd.signature[:16]}… · 행 {len(bd.rows):,}")
    rows = []
    for ep in S.ENDPOINTS:
        t0 = time.perf_counter()
        r = conf.loc[ep]
        combo, name, cfg = r.확정_조합, r.확정_model, r.확정_설정
        params = json.loads(r.확정_config_params)
        c = bd.combo(combo)

        y_all = bd.label(ep)
        use = np.flatnonzero(y_all != S.MISSING)
        y = y_all[use].astype(int)

        # ── 블록 조립 · Bundle.xy 와 같은 순서 ────────────────────────
        parts, names, colnames, vocab = [], [], [], None
        if c.descriptor != "NONE":
            k = f"D_{c.descriptor}"
            parts.append(bd.blocks[k][use]); names.append(k)
            colnames += cols[k]
        if c.structure != "NONE":
            parts.append(bd.blocks["F"][use]); names.append("F")
            colnames += cols["F"]
        if c.maccs != "NONE":
            k = f"M_{c.maccs}"
            parts.append(bd.blocks[k][use]); names.append(k)
            colnames += cols[k]
        if c.morgan == "A":
            parts.append(bd.blocks["MOR_A"][use]); names.append("MOR_A")
            colnames += cols["MOR_A"]
        elif c.morgan == "B":
            X, vocab = morgan_b_all(bd, use)
            parts.append(X); names.append("MOR_B")
            colnames += [f"MorB_{i}" for i in range(S.MORGAN_B_NBITS)]

        X = np.concatenate([p.astype(np.float64, copy=False) for p in parts],
                           axis=1)
        assert X.shape == (len(use), int(c.n_features)), (ep, X.shape)
        assert len(colnames) == X.shape[1]

        # ── 학습 ────────────────────────────────────────────────────
        pipe = M.make_pipeline(name, y, params, n_jobs=N_JOBS)
        pipe.fit(X, y)
        kept = pipe.named_steps["variance"].get_support()
        n_kept = int(kept.sum())

        # ── 임계값 · 폴드 OOF 에서 유병률 기준 ───────────────────────
        o = oof(ep, combo, name, cfg,
                원래조합=str(r.원래_조합) if "원래_조합" in conf.columns else None)
        th = prevalence_threshold(o.y_true.to_numpy(int),
                                  o.y_score.to_numpy(float))
        oof_ap = float(ap(o.y_true, o.y_score))
        oof_auc = float(auc(o.y_true, o.y_score))

        # ── 저장 ────────────────────────────────────────────────────
        import joblib
        jp = OUT / f"{ep}.joblib"
        # PoC 서버로 함께 올라가는 파일이라 압축해 저장한다. 압축은 저장
        # 형식만 바꾸고 모델은 그대로다.
        joblib.dump(pipe, jp, compress=3)
        side = {
            "endpoint": ep,
            "모델": name, "조합": combo, "설정": cfg, "설정_params": params,
            "블록": names, "블록_구성": c.feature_blocks,
            "열수": int(c.n_features), "분산0_제거후": n_kept,
            "열이름": colnames,
            "MorB_어휘": [int(v) for v in vocab] if vocab is not None else None,
            "학습": {"n": int(len(use)), "양성": int(y.sum()),
                   "양성비": round(float(y.mean()), 6),
                   "미측정_제외": int(S.N_TRAIN - len(use))},
            "임계값": th,
            "폴드OOF": {"auprc": round(oof_ap, 6), "auroc": round(oof_auc, 6),
                      "n": int(len(o))},
            "전처리": S.PREPROCESSING,
            "시드": S.SEED,
            "입체중심": "FindMolChiralCenters(mol, includeUnassigned=True)",
            "Morgan": {"radius": S.MORGAN_RADIUS,
                       "include_chirality": S.MORGAN_CHIRALITY,
                       "MorB": S.MORGAN_B_NOTE.replace(
                           "each (endpoint, fold) training rows only",
                           "all usable rows of this endpoint")},
            "번들_signature": bd.signature,
            "만든_시각": dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (OUT / f"{ep}.json").write_text(
            json.dumps(side, ensure_ascii=False, indent=2), encoding="utf-8")

        rows.append({"endpoint": ep, "모델": name, "조합": combo, "설정": cfg,
                     "블록": c.feature_blocks, "열수": int(c.n_features),
                     "분산0_제거후": n_kept, "학습_n": len(use),
                     "양성": int(y.sum()),
                     "임계값": th["threshold"], "임계_recall": th["recall"],
                     "OOF_AUPRC": round(oof_ap, 6),
                     "OOF_AUROC": round(oof_auc, 6),
                     "파일_MB": round(jp.stat().st_size / 1e6, 2),
                     "초": round(time.perf_counter() - t0, 1)})
        print(f"  {ep:14} {name:3} {combo} {cfg}  열 {c.n_features:>4} → "
              f"{n_kept:>4} · 학습 {len(use):,}(양성 {int(y.sum()):,}) · "
              f"임계 {th['threshold']:.6f} · OOF AP {oof_ap:.4f} · "
              f"{jp.stat().st_size / 1e6:.1f}MB · {time.perf_counter() - t0:.0f}초")

    d = pd.DataFrame(rows)
    d.to_csv(OUT / "최종모델_7종.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장 · {OUT}")
    print(f"  joblib 7개 합계 {d.파일_MB.sum():.1f} MB · 총 {d.초.sum():.0f}초")


if __name__ == "__main__":
    main()
