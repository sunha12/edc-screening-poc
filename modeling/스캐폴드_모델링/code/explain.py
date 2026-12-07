"""2·3층 — 예측을 피처 기여로 쪼개고, 그 조각을 부분구조로 되짚는다.

**전역과 국소는 다른 질문이고 쓰는 자료가 다르다.**

  전역  「이 모델은 **무엇을 배웠나**」   → **Train 5,631** 에 돌린다
        어떤 부분구조가 양성 쪽으로 미는가. 발표와 보고서에 실리는 그림이 이것이다.
        Test1 에서 평균을 내면 「Test1 에서 어떻게 행동했나」가 되지
        「무엇을 배웠나」가 아니다. **그래서 Train 이어야 한다.**
  국소  「**이 분자**는 왜 이렇게 나왔나」 → 설명하려는 그 분자 하나
        실제 운영에서는 켐토피아가 넣는 새 물질이 대상이다.

  2층 Faithful Local Evidence   TreeSHAP 으로 예측을 1,186개 기여로
  3층 Chemical Interpretation   Morgan 비트 기여 → 부분구조 SMILES

**Test 자료를 읽지 않는다.** 전역은 Train 만 쓰고, 국소 시연도 Train 분자로 한다.
성능을 재는 일이 아니라 모델의 속을 들여다보는 일이라 Test 가 필요 없다.

**왜 SHAP 인가 · 불순도 중요도는 쓰지 않는다.**
최종 모델의 `feature_importances_` 상위 15개 중 10개가 연속형 디스크립터이고
(logP · MW · FractionCSP3 · MaxPartialCharge · QED …), 올라온 Morgan 비트 둘은
되짚어 보니 **가장 흔한 「방향족 탄소 하나」**였다. Strobl 2007·2008 이 말하는
편향이다 — 분할점이 많은 변수(연속형 · 고카디널리티)가 우연히 좋아 보일 확률이
높다. TreeSHAP 은 **분자 하나에 대한 기여**라 그 편향을 받지 않고, 기여의 합이
예측과 맞는다(가산성). 이 모듈이 그 가산성을 매번 확인한다.

**읽는 순서 · 묶어서 먼저, 비트는 그다음.**
문헌에 개별 Morgan 비트 수준의 SHAP 설명이 불안정하다는 보고가 있다. 그래서
① 블록별 합(디스크립터 / MACCS / 모건)을 먼저 보고 ② 그다음 상위 조각을 본다.
비트 하나를 단독 근거로 쓰지 않는다.

**3층이 가능한 이유 · frequency 접기.**
어휘 1,024비트가 해시→비트 **충돌 0** 이라 비트 하나가 부분구조 하나에 대응한다.
반지름 0 이 45비트(4.4%) · 1 이 546비트(53.3%) · 2 가 433비트(42.3%) 로
**95.6% 가 진짜 부분구조**다. modulo 였으면 불가능했다.

**3층의 한계 · 피복률 0.7168.**
서로 다른 부분구조 21,709개 중 상위 1,024개만 어휘에 있다. 새 분자 부분구조의
약 28% 는 모델이 아예 보지 않는다. 「이 구조 때문」이라고 말할 때 같이 적는다.

endpoint 축 · `endpoints.py` 의 3단 구조를 읽는다. 지금 모델이 있는 것은 1차
스크리닝 하나라 그것만 돈다. 모델이 늘면 `endpoints.MODELLED` 에 추가하면 된다.

검증 규율 · `docs/XAI_설계.md` §5. **이 모듈은 Test 를 아예 읽지 않는다.**

출력 · outputs/보고서/설명.xlsx
       outputs/중간/shap_train_{endpoint}.npy   (기여 캐시 · 지워도 다시 만든다)
앞선 단계 · python code/build_final_model.py
사용 · python code/explain.py                 전역 · Train 5,631 (약 30분 · 캐시됨)
       python code/explain.py --limit 1500    전역 · 앞의 N개만 (빠른 확인용)
       python code/explain.py --mol <mol_id>  국소 · Train 분자 하나
환경 · README §11 · shap 0.54.1
"""
from __future__ import annotations

import os

_T = os.environ.get("CAP_THREADS", "5")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _T)

import argparse  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ad as A  # noqa: E402
import build_final_model as B  # noqa: E402
import common as C  # noqa: E402
import endpoints as E  # noqa: E402
import featureset as F  # noqa: E402

#: 피처 이름 앞가지 → 블록 이름. `get_feature_names_out()` 이 붙이는 것이다.
BLOCK = {"num__desc_": "디스크립터", "num__MACCS_": "MACCS",
         "mor__Mor_freq_": "모건"}
N_TOP = 8                      # 분자 하나에 보여줄 상위 기여 수
N_GLOBAL = 25                  # 전역 표에 보여줄 수
MIN_ON = 30                    # 전역 비트 표에 넣을 최소 분자 수
ADD_TOL = 1e-4                 # 가산성 허용차 (shap 은 float32 로 센다)
OUT_XLSX = C.REPORT / "설명.xlsx"


def shap_npy(endpoint: str):
    return C.MID / f"shap_train_{endpoint}.npy"


# ══════════════════════════════════════════════════════════════════
#  1부 · 기여 계산 — 가산성을 매번 확인한다
# ══════════════════════════════════════════════════════════════════

def block_of(name: str) -> str:
    for p, b in BLOCK.items():
        if name.startswith(p):
            return b
    return "기타"


def load_model(endpoint: str):
    """그 endpoint 의 저장된 모델. 지금은 1차 스크리닝 하나뿐이다."""
    if not E.modelled(endpoint):
        raise SystemExit(f"{endpoint} 모델이 아직 없다 — "
                         f"지금 있는 것 · {sorted(E.MODELLED)}")
    return joblib.load(B.MODEL_PKL)


def contrib(Z: np.ndarray, rf, check: bool = True) -> tuple[np.ndarray, float]:
    """TreeSHAP 기여 (n, 피처) 와 기준값. **양성 클래스 쪽만 쓴다.**

가산성 · `기준값 + 기여의 합 == 예측 확률` 이어야 한다. 이것이 「faithful」의
뜻이다 — 맞지 않으면 그 기여표는 모델이 한 일을 설명하지 않는다.
"""
    import shap

    ex = shap.TreeExplainer(rf)
    sv = np.asarray(ex.shap_values(Z, check_additivity=False))
    if sv.ndim == 3:
        sv, base = sv[:, :, 1], float(np.asarray(ex.expected_value)[1])
    else:
        base = float(np.asarray(ex.expected_value))
    if check:
        p = rf.predict_proba(Z)[:, 1]
        gap = float(np.abs(base + sv.sum(axis=1) - p).max())
        if gap > ADD_TOL:
            raise SystemExit(f"가산성이 깨졌다 · 최대차 {gap:.2e} — 쓰면 안 된다")
    return sv, base


# ══════════════════════════════════════════════════════════════════
#  2부 · 읽기 — 묶어서 먼저, 비트는 그다음
# ══════════════════════════════════════════════════════════════════

def by_block(sv: np.ndarray, names: list[str]) -> pd.DataFrame:
    """블록별 기여 합. **이것을 먼저 읽는다.**"""
    b = np.array([block_of(n) for n in names])
    out = {}
    for blk in ("디스크립터", "MACCS", "모건"):
        m = b == blk
        out[blk] = sv[:, m].sum(axis=1)
    return pd.DataFrame(out)


def top_features(sv_one: np.ndarray, names: list[str],
                 n: int = N_TOP) -> pd.DataFrame:
    """분자 하나의 상위 기여. 부호를 살려 둔다 — 밀어올린 것과 끌어내린 것."""
    o = np.argsort(np.abs(sv_one))[::-1][:n]
    return pd.DataFrame([{
        "피처": names[i].split("__", 1)[1], "블록": block_of(names[i]),
        "기여": float(sv_one[i]),
        "방향": "양성 쪽" if sv_one[i] > 0 else "음성 쪽"} for i in o])


def bit_no(name: str) -> int | None:
    """`mor__Mor_freq_37` → 37. 모건 비트가 아니면 None."""
    p = "mor__Mor_freq_"
    return int(name[len(p):]) if name.startswith(p) else None


# ══════════════════════════════════════════════════════════════════
#  3부 · 3층 — 비트를 부분구조로
# ══════════════════════════════════════════════════════════════════

class Chem3:
    """어휘 비트 ↔ 부분구조. 되짚기는 `fingerprint.substructure()` 가 한다."""

    def __init__(self, pipe, pool_smiles: list[str]) -> None:
        self.mor = dict(pipe.named_steps["pre"]
                        .named_transformers_["mor"].steps)["fp"]
        self.pool = pool_smiles
        self._cache: dict[int, str] = {}

    @property
    def coverage(self) -> float:
        return float(self.mor.coverage_)

    def smiles(self, bit: int) -> str:
        """그 비트가 가리키는 부분구조 SMILES. 못 찾으면 빈 문자열."""
        if bit in self._cache:
            return self._cache[bit]
        try:
            s = self.mor.substructure(bit, self.pool)
        except Exception:
            s = ""
        self._cache[bit] = s
        return s

    def table(self, sv_one: np.ndarray, names: list[str],
              n: int = N_TOP) -> pd.DataFrame:
        """모건 비트 기여 상위 n개를 부분구조로 되짚은 표."""
        rows = []
        for i in np.argsort(np.abs(sv_one))[::-1]:
            b = bit_no(names[i])
            if b is None or sv_one[i] == 0:
                continue
            rows.append({"비트": b, "기여": float(sv_one[i]),
                         "부분구조": self.smiles(b) or "(되짚기 실패)",
                         "방향": "양성 쪽" if sv_one[i] > 0 else "음성 쪽"})
            if len(rows) >= n:
                break
        return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
#  3.5부 · 전역 — 이 모델이 무엇을 배웠나
# ══════════════════════════════════════════════════════════════════

def global_blocks(sv: np.ndarray, names: list[str]) -> pd.DataFrame:
    """블록이 전체적으로 얼마나 일을 하는가. **평균 |기여| 로 본다.**

부호 있는 평균은 상쇄되어 0 에 가까워진다 — 크기를 보려면 절댓값이다.
"""
    b = np.array([block_of(n) for n in names])
    rows = []
    for blk in ("디스크립터", "MACCS", "모건"):
        m = b == blk
        rows.append({"블록": blk, "피처 수": int(m.sum()),
                     "평균 |기여| 합": float(np.abs(sv[:, m]).sum(axis=1).mean()),
                     "피처당 평균 |기여|": float(np.abs(sv[:, m]).mean()),
                     "평균 기여 합": float(sv[:, m].sum(axis=1).mean())})
    d = pd.DataFrame(rows)
    d["일의 비중"] = d["평균 |기여| 합"] / d["평균 |기여| 합"].sum()
    return d


def global_bits(sv: np.ndarray, Z: np.ndarray, names: list[str],
                ch, n: int = 25) -> pd.DataFrame:
    """**이 모듈의 핵심 표** — 어떤 부분구조가 양성 쪽으로 미는가.

비트마다 켜진 분자에서의 평균 기여를 본다. 평균 |기여| 로 순위를 매기면
「많이 쓰인다」만 알 수 있고 방향을 모른다. 그래서 **켜졌을 때 평균 기여**를
같이 낸다 — 그 값이 양수면 「이 부분구조가 있으면 양성 쪽으로 민다」가 된다.

흔한 비트일수록 기여가 작게 나오는 경향이 있다(많은 분자가 공유하므로).
그래서 켜진 분자 수를 같이 적어 읽는 사람이 판단하게 한다.
"""
    rows = []
    for i, nm in enumerate(names):
        bit = bit_no(nm)
        if bit is None:
            continue
        on = Z[:, i] > 0
        n_on = int(on.sum())
        if n_on < MIN_ON:
            continue
        rows.append({"비트": bit, "켜진 분자": n_on,
                     "켜진 비율": n_on / len(Z),
                     "켜졌을 때 평균 기여": float(sv[on, i].mean()),
                     "꺼졌을 때 평균 기여": float(sv[~on, i].mean()),
                     "평균 |기여|": float(np.abs(sv[:, i]).mean())})
    d = pd.DataFrame(rows)
    d = d.reindex(d["켜졌을 때 평균 기여"].abs().sort_values(
        ascending=False).index).head(n).reset_index(drop=True)
    d["부분구조"] = [ch.smiles(int(b)) or "(되짚기 실패)" for b in d.비트]
    d["방향"] = np.where(d["켜졌을 때 평균 기여"] > 0, "양성 쪽", "음성 쪽")
    return d


def global_features(sv: np.ndarray, names: list[str],
                    n: int = 25) -> pd.DataFrame:
    """전역 상위 피처 — 블록을 가리지 않고. 불순도 중요도와 대조하려고 둔다."""
    m = np.abs(sv).mean(axis=0)
    o = np.argsort(m)[::-1][:n]
    return pd.DataFrame([{"피처": names[i].split("__", 1)[1],
                          "블록": block_of(names[i]),
                          "평균 |기여|": float(m[i]),
                          "평균 기여": float(sv[:, i].mean())} for i in o])


def vs_impurity(sv: np.ndarray, rf, names: list[str],
                n: int = 15) -> pd.DataFrame:
    """SHAP 순위 ↔ 불순도 중요도 순위. **왜 불순도를 안 쓰는지가 여기 보인다.**"""
    sh = np.abs(sv).mean(axis=0)
    im = rf.feature_importances_
    r_sh = pd.Series(sh).rank(ascending=False)
    r_im = pd.Series(im).rank(ascending=False)
    o = np.argsort(im)[::-1][:n]
    return pd.DataFrame([{"피처": names[i].split("__", 1)[1],
                          "블록": block_of(names[i]),
                          "불순도 순위": int(r_im[i]), "불순도": float(im[i]),
                          "SHAP 순위": int(r_sh[i]),
                          "SHAP 평균 |기여|": float(sh[i])} for i in o])


#: 비트가 켜진 분자에서 찾아볼 작용기. **이름을 손으로 붙이지 않으려고 둔다** —
#: 되짚은 조각 `cccc(c)O` 만으로는 페놀인지 아릴에테르인지 알 수 없다.
SMARTS = {
    "페놀": "[c][OX2H]",
    "아릴에테르": "[c][OX2][#6;!$([CX3]=[OX1])]",
    "방향족 아민": "[c][NX3;H2,H1,H0;!$(N=*);!$(N[CX3]=[OX1])]",
    "티오인산": "[PX4]=[SX1]",
    "아릴 포스페이트": "[c][OX2][PX4]",
    "스테로이드 골격": "C1CC2CCC3CCCCC3C2C1",
    "할로겐화 방향족": "[c][F,Cl,Br,I]",
    "카보닐": "[CX3]=[OX1]",
}
MIN_SHARE = 0.50               # 켜진 분자의 이 비율을 넘어야 이름을 붙인다


def identify(bits, Z: np.ndarray, names: list[str],
             smiles: list[str]) -> pd.DataFrame:
    """비트마다 켜진 분자를 SMARTS 로 훑어 **무엇인지 세어** 붙인다.

    `MIN_SHARE` 를 넘는 작용기만 적는다. 아무것도 안 넘으면 빈칸이다 —
    억지로 이름을 붙이지 않는다.
    """
    from rdkit import Chem

    pats = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
    mols = [Chem.MolFromSmiles(x) for x in smiles]
    col = {bit_no(n): i for i, n in enumerate(names) if bit_no(n) is not None}
    rows = []
    for b in bits:
        i = col[int(b)]
        on = np.where(Z[:, i] > 0)[0]
        hit = []
        for name, pm in pats.items():
            if pm is None or len(on) == 0:
                continue
            c = sum(1 for j in on if mols[j] is not None
                    and mols[j].HasSubstructMatch(pm))
            if c / len(on) >= MIN_SHARE:
                hit.append((name, c / len(on)))
        hit.sort(key=lambda x: -x[1])
        rows.append({"비트": int(b), "켜진 분자": len(on),
                     "무엇인가": " · ".join(f"{k} {v*100:.0f}%" for k, v in hit)
                     or "(이름 붙일 만한 것 없음)"})
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
#  4부 · 돌리기
# ══════════════════════════════════════════════════════════════════

def prepare(endpoint: str):
    """모델 · 변환된 **Train** · 피처 이름. **Test 를 읽지 않는다.**

전역 설명은 「이 모델이 무엇을 배웠나」라서 모델이 배운 자료에 돌려야 한다.
성능을 재는 일이 아니므로 학습에 쓴 분자에 돌리는 것이 맞다 —
이 표에서 나오는 숫자는 성능이 아니라 **모델의 속**이다.
"""
    pipe = load_model(endpoint)
    pre, rf = pipe.named_steps["pre"], pipe.named_steps["model"]
    names = list(pre.get_feature_names_out())
    spec = {s["id"]: s for s in F.enumerate_combos()}[B.spec_of().조합]
    tr = F.load()
    X, y, _ = F.xy(tr, spec)
    return pipe, pre, rf, names, tr, X, y


def main(a) -> None:
    ep = a.endpoint
    t = float(B.spec_of().임계값)
    pipe, pre, rf, names, tr, X, y = prepare(ep)
    Z = pre.transform(X)
    p_hat = rf.predict_proba(Z)[:, 1]
    print(f"Train {Z.shape[0]:,} × {Z.shape[1]:,}피처 · endpoint {ep}")
    print("Test 자료는 읽지 않았다 — 전역 설명은 모델이 배운 자료에서 나온다")

    pool = list(tr[C.SMILES])
    ch = Chem3(pipe, pool)

    if a.mol:                                     # ── 국소
        k = tr.index[tr[C.KEY] == a.mol]
        if not len(k):
            raise SystemExit(f"Train 에 없는 mol_id · {a.mol}")
        k = int(tr.index.get_loc(k[0]))
        sv1, base = contrib(Z[k:k + 1], rf)
        print(f"\n━━━ {a.mol} · 점수 {p_hat[k]:.4f} "
              f"({'양성' if p_hat[k] >= t else '음성'} · 임계 {t:.4f}) · "
              f"실제 {'양성' if y.iloc[k] == 1 else '음성'}")
        blk = by_block(sv1, names).iloc[0]
        print(f"\n① 블록별 기여 (기준값 {base:.4f} 에서 출발)")
        for n_, v in blk.items():
            print(f"   {n_:8} {v:+.4f}")
        print(f"   {'합':8} {blk.sum():+.4f}  →  {base + blk.sum():.4f}")
        print(f"\n② 상위 기여 {N_TOP}개")
        print(top_features(sv1[0], names).round(4).to_string(index=False))
        print(f"\n③ 모건 비트를 부분구조로")
        print(ch.table(sv1[0], names).round(4).to_string(index=False))
        return

    # ── 전역
    npy = shap_npy(ep)
    C.MID.mkdir(parents=True, exist_ok=True)
    if a.limit:
        Z, y, p_hat = Z[:a.limit], y.iloc[:a.limit], p_hat[:a.limit]
    if npy.exists() and not a.again and not a.limit:
        sv = np.load(npy)
        print(f"캐시를 쓴다 · {npy.name}")
    else:
        print(f"TreeSHAP 계산 중 … {Z.shape[0]:,}개 "
              f"(분자당 약 0.33초 · 전체 약 {Z.shape[0] * 0.33 / 60:.0f}분)")
        sv, base = contrib(Z, rf)
        print(f"가산성 확인 통과 · 기준값 {base:.4f}")
        if not a.limit:
            np.save(npy, sv)

    gb = global_blocks(sv, names)
    gbit = global_bits(sv, Z, names, ch, N_GLOBAL)
    gf = global_features(sv, names, N_GLOBAL)
    gbit = gbit.merge(identify(gbit.비트, Z, names, list(tr[C.SMILES])),
                      on=["비트", "켜진 분자"], how="left")
    vi = vs_impurity(sv, rf, names)

    print(f"\n━━━ ① 블록이 하는 일의 비중 (Train {len(sv):,})")
    print(gb.round(4).to_string(index=False))
    print(f"\n━━━ ② 어떤 부분구조가 미는가 · 상위 12 "
          f"(켜진 분자 {MIN_ON}개 이상인 비트만)")
    print(gbit.head(12)[["비트", "켜진 분자", "켜졌을 때 평균 기여",
                         "부분구조", "무엇인가"]].round(4).to_string(index=False))
    print(f"\n━━━ ③ 불순도 중요도와 대조 (불순도 상위 8)")
    print(vi.head(8).round(4).to_string(index=False))
    print(f"      ↑ 불순도는 연속형으로 쏠린다 (Strobl 2007·2008) — "
          f"그래서 SHAP 으로 읽는다")
    print(f"\n모건 어휘 피복률 {ch.coverage:.4f} — "
          f"새 분자 부분구조의 약 {(1 - ch.coverage) * 100:.0f}%는 모델이 보지 않는다")

    C.REPORT.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
        gb.to_excel(w, sheet_name="블록 비중", index=False)
        gbit.to_excel(w, sheet_name="부분구조 기여", index=False)
        gf.to_excel(w, sheet_name="전역 상위피처", index=False)
        vi.to_excel(w, sheet_name="불순도 대조", index=False)
        pd.DataFrame([
            {"항목": "대상", "값": f"Train {len(sv):,} · **Test 를 읽지 않았다**"},
            {"항목": "질문", "값": "이 모델이 무엇을 배웠나 (전역) — 성능이 아니다"},
            {"항목": "방법", "값": "TreeSHAP (shap 0.54.1) · 양성 클래스"},
            {"항목": "가산성", "값": f"기준값 + 기여합 = 예측 · 허용차 {ADD_TOL:g}"},
            {"항목": "불순도 중요도", "값": "쓰지 않는다 — 연속형으로 쏠리는 편향 "
                                       "(Strobl 2007·2008) · 「불순도 대조」 시트"},
            {"항목": "모건 어휘 피복률", "값": f"{ch.coverage:.4f} · 새 분자 부분구조의 "
                                          "약 28%는 모델이 보지 않는다"},
            {"항목": "비트 되짚기", "값": "frequency 접기 · 해시→비트 충돌 0 · "
                                      "95.6%가 반지름 1~2"},
            {"항목": "읽는 순서", "값": "블록 비중 먼저 · 비트 하나를 단독 근거로 "
                                     "쓰지 않는다 (문헌에 비트 수준 불안정 보고)"},
            {"항목": "비트 표 조건", "값": f"켜진 분자 {MIN_ON}개 이상 · "
                                       "흔한 비트일수록 기여가 작게 나온다"},
            {"항목": "endpoint", "값": f"{ep} · {E.TIER[ep][1]}"},
        ]).to_excel(w, sheet_name="방법", index=False)
        E.shape().to_excel(w, sheet_name="Target 3단", index=False)
        A.sources().to_excel(w, sheet_name="출처", index=False)
    print(f"\n{OUT_XLSX}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mol", help="국소 · Train 분자 하나만 자세히")
    ap.add_argument("--endpoint", default=E.SCREEN, choices=list(E.TIER))
    ap.add_argument("--limit", type=int,
                    help="전역을 앞의 N개로 줄여 빠르게 (캐시에 쓰지 않는다)")
    ap.add_argument("--again", action="store_true", help="캐시를 버리고 다시")
    main(ap.parse_args())
