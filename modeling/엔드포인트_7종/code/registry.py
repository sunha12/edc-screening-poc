"""95조합 레지스트리와 job 레지스트리.

조합 ID · EP001~EP095. `spec.BLOCK_ORDER` 의 중첩 순서(D → F → M → MOR)로
붙이고 전부 NONE 인 한 칸만 뺀다.

오버럴 53조합과의 대조는 `overall_combination_id` 열에 담는다. 대조표는
오버럴 결정 CSV 에서 읽으며, 그 파일이 없는 머신(머신 B)에서는 번들에
들어 있는 `registry.csv` 를 그대로 읽는다 — 재생성하지 않는다.

사용
  python code/registry.py              격자 점검 (오버럴 CSV 가 있을 때만 대조)
"""
from __future__ import annotations

import pathlib

import pandas as pd

import spec as S

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent                                   # 모델링/엔드포인트_7종

#: 오버럴 53조합 대조표. 폴더 안의 사본을 쓴다 — 출처는 data/원본/출처.md
OVERALL_DECISION = (ROOT / "data" / "원본"
                    / "EDC_Exhaustive_Selection_Decision_20261015.csv")


def _blocks_label(d: str, f: str, m: str, mo: str) -> str:
    parts = []
    if d != "NONE":
        parts.append(f"D_{d}")
    if f != "NONE":
        parts.append("F")
    if m != "NONE":
        parts.append(f"M_{m}")
    if mo != "NONE":
        parts.append(f"Mor_{mo}")
    return " + ".join(parts)


def overall_map() -> dict[tuple[str, str, str, str], str]:
    """오버럴 53조합의 (d, f, m, mor) → C-id. 파일이 없으면 빈 dict."""
    if not OVERALL_DECISION.exists():
        return {}
    t = pd.read_csv(OVERALL_DECISION,
                    usecols=["combination_id", "descriptor", "structure",
                             "maccs", "morgan", "n_features"]).drop_duplicates()
    out = {}
    for r in t.itertuples(index=False):
        key = (r.descriptor, r.structure, r.maccs, r.morgan)
        out[key] = r.combination_id
        want = (S.BLOCK_WIDTH["D"][r.descriptor] + S.BLOCK_WIDTH["F"][r.structure]
                + S.BLOCK_WIDTH["M"][r.maccs] + S.BLOCK_WIDTH["MOR"][r.morgan])
        assert int(r.n_features) == want, (
            f"{r.combination_id} 열 수 불일치 · 기록 {r.n_features} vs 계산 {want}")
    return out


def build() -> pd.DataFrame:
    """95조합 레지스트리를 만든다."""
    omap = overall_map()
    rows = []
    for d in S.BLOCK_ORDER["D"]:
        for f in S.BLOCK_ORDER["F"]:
            for m in S.BLOCK_ORDER["M"]:
                for mo in S.BLOCK_ORDER["MOR"]:
                    if d == f == m == mo == "NONE":
                        continue
                    n = (S.BLOCK_WIDTH["D"][d] + S.BLOCK_WIDTH["F"][f]
                         + S.BLOCK_WIDTH["M"][m] + S.BLOCK_WIDTH["MOR"][mo])
                    rows.append({
                        "endpoint_combination_id": f"EP{len(rows) + 1:03d}",
                        "descriptor": d, "structure": f,
                        "maccs": m, "morgan": mo,
                        "n_features": n,
                        "feature_blocks": _blocks_label(d, f, m, mo),
                        "n_active_blocks": sum(x != "NONE" for x in (d, f, m, mo)),
                        "overall_combination_id": omap.get((d, f, m, mo), ""),
                        "is_new": "" if (d, f, m, mo) in omap else "NEW",
                    })
    t = pd.DataFrame(rows)
    assert len(t) == 95, f"조합이 95개가 아니다 · {len(t)}"
    if omap:
        assert (t.overall_combination_id != "").sum() == 53, "오버럴 53조합 대조 실패"
    return t


def load(bundle: pathlib.Path | None = None) -> pd.DataFrame:
    """레지스트리를 읽는다. 번들이 주어지면 **번들 것을 쓴다**(재생성 금지)."""
    if bundle is not None:
        t = pd.read_csv(bundle / "registry.csv", keep_default_na=False)
        assert len(t) == 95, f"번들 레지스트리가 95행이 아니다 · {len(t)}"
        return t
    return build()


# ══════════════════════════════════════════════════════════════════
#  job 레지스트리와 실행 우선순위
# ══════════════════════════════════════════════════════════════════

def job_id(endpoint: str, combo: str, model: str, fold: int) -> str:
    return f"{endpoint}_{combo}_{model}_F{fold}"


def phase(model: str, morgan: str) -> int:
    """우선순위. 작을수록 먼저 돈다.

    비싼 SVM 을 Morgan 블록 크기순으로 뒤로 밀어, 중간에 끊겨도
    비는 칸이 한곳(SVM × Mor_A)에 모이게 한다.
    """
    if model != "SVM":
        return 1
    return {"NONE": 2, "B": 3, "A": 4}[morgan]


def jobs(registry: pd.DataFrame, models=S.MODELS,
         endpoints=S.ENDPOINTS) -> pd.DataFrame:
    """실행할 job 목록을 우선순위 순으로 돌려준다."""
    rows = []
    for c in registry.itertuples(index=False):
        for model in models:
            for ep in endpoints:
                for fold in S.FOLDS:
                    rows.append({
                        "job_id": job_id(ep, c.endpoint_combination_id, model, fold),
                        "endpoint": ep,
                        "endpoint_combination_id": c.endpoint_combination_id,
                        "model": model, "fold": fold,
                        "n_features": c.n_features,
                        "feature_blocks": c.feature_blocks,
                        "phase": phase(model, c.morgan),
                    })
    t = pd.DataFrame(rows)
    return t.sort_values(["phase", "model", "endpoint",
                          "endpoint_combination_id", "fold"],
                         kind="stable").reset_index(drop=True)


def main() -> None:
    t = build()
    print(f"조합 {len(t)} · 오버럴 대조 {(t.overall_combination_id != '').sum()}"
          f" · 신규 {(t.is_new == 'NEW').sum()}")
    print("\nMorgan 별 조합 수")
    print(t.groupby("morgan").size().to_string())

    j = jobs(t)
    print(f"\njob {len(j):,}건")
    print(j.groupby("phase").agg(건수=("job_id", "size"),
                                 모델=("model", lambda s: sorted(set(s)))).to_string())

    for cid, label in (("C023", "오버럴 최종 모델"), (None, "켐토피아 재현")):
        if cid:
            sel = t[t.overall_combination_id == cid]
        else:
            sel = t[(t.descriptor == "CT") & (t.structure == "F")
                    & (t.maccs == "CT") & (t.morgan == "NONE")]
        if len(sel):
            r = sel.iloc[0]
            print(f"\n{label} · {r.endpoint_combination_id} · "
                  f"{r.feature_blocks} · {r.n_features}열")


if __name__ == "__main__":
    main()
