# -*- coding: utf-8 -*-
"""전역 XAI 재생성 — `models/global_xai.json`.

이 모델이 **무엇을 배웠나**를 학습셋 전체 평균으로 적는다. 성능 지표가
아니다. 화면 세 군데가 이 파일을 읽는다.

  · 판정 결과의 「주요 디스크립터」 게이지 — `상위피처` 에서 고른다
  · 판정 결과의 「구조 신호」 — `작용기` 의 전역 방향을 옮겨 적는다
  · 분석가의 「피처 기여도」 화면 — 블록·상위피처·부분구조 전부

모델을 바꾸면 **반드시 다시 돌려야 한다.** 안 돌리면 이전 모델이 배운
것을 새 모델의 설명인 양 보여 주게 된다.

검산 · 팀원이 같은 모델로 돌린 블록 비중(Descriptor 35.7% / MACCS 35.3%
/ Morgan 29.0%)과 맞대어 본다. 표본이 달라 소수점은 어긋나지만 순서와
대략의 비중이 맞아야 한다.

실행 · python scripts/build_global_xai.py
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

from core import featurize as F   # noqa: E402
from core import predict as P     # noqa: E402

REF = ROOT / "data" / "tox21_reference.parquet"
OOF = ROOT / "models" / "oof_errors.parquet"   # 학습 5,631 의 mol_id 출처
OUT = ROOT / "models" / "global_xai.json"

#: 표본 크기 · 학습셋 전체를 쓴다.
#
#  처음에는 팀원 SHAP 과 같은 1,200건으로 돌려 블록 비중을 대조했고
#  (내 35.5/35.4/29.0 vs 팀원 35.7/35.3/29.0) 같은 모델임을 확인했다.
#  대조가 끝났으므로 이제 전체를 쓴다 — 표본이 작으면 희귀 작용기가
#  「켜진 분자 30개 이상」 조건을 못 넘겨 표에서 사라진다. 1,200건에서는
#  티오인산·아릴 포스페이트·스테로이드 골격 셋이 빠졌다.
N_SAMPLE = 0      # 0 이면 전체
SEED = 42

#: 비트 표에 올릴 조건. 드물게 켜지는 비트는 기여 추정이 흔들린다.
MIN_ON = 30

#: 비트에 작용기 이름을 붙이는 조건.
#
#  보유율만 보면 **흔한 작용기가 아무 비트에나 붙는다.** 카보닐은 학습셋
#  5,631건 중 2,841건(50.5%)에 들어 있어, 구조와 상관없이 어느 비트를
#  잡아도 켜진 분자의 절반쯤은 카보닐을 갖고 있다. 실제로 `C`(탄소 하나)
#  비트가 「카보닐 52%」로 이름을 받고 있었다.
#
#  그래서 전체 보유율 대비 몇 배인지를 함께 본다. 페놀(9.3%)·티오인산
#  (0.9%) 처럼 드문 작용기는 비트에 몰리면 배수가 크게 나오고, 카보닐은
#  75.7% 를 넘겨야 이름을 받는다 — `CC(=O)O` 같은 진짜 카보닐 비트는
#  100% 라 그대로 남는다.
MIN_RATE = 0.5
MIN_LIFT = 1.5
TOP_FEATURES = 25
TOP_BITS = 25

#: 손으로 고른 작용기. EDC 와 관련지어 설명할 수 있는 것들이라
#: 모델이 바뀌어도 목록은 그대로 두고 **방향과 기여만 다시 잰다.**
GROUPS = [
    ("티오인산", "[PX4]=[SX1]"),
    ("아릴 포스페이트", "[cX3][OX2][PX4]"),
    ("페놀", "[OX2H][cX3]"),
    ("카보닐", "[CX3]=[OX1]"),
    ("스테로이드 골격", "C1CC2CCC3C(CCC4CCCCC34)C2C1"),
    ("방향족 아민", "[NX3;H2,H1,H0][cX3]"),
]


def train_ids() -> list[str]:
    if not OOF.exists():
        raise SystemExit(f"학습셋 목록이 없습니다 · {OOF}")
    return pd.read_parquet(OOF)["mol_id"].astype(str).tolist()


def main() -> None:
    ref = pd.read_parquet(REF).set_index("mol_id")
    ids = train_ids()
    if N_SAMPLE and N_SAMPLE < len(ids):
        rng = np.random.default_rng(SEED)
        pick = rng.choice(len(ids), size=N_SAMPLE, replace=False)
        sample = [ids[i] for i in sorted(pick.tolist())]
        print(f"학습 {len(ids):,}건 중 {len(sample):,}건 표본 (seed {SEED})")
    else:
        sample = ids
        print(f"학습 {len(ids):,}건 전체")

    mols, rows = [], []
    for mid in sample:
        mol = Chem.MolFromSmiles(str(ref.at[mid, "smiles_canonical"]))
        if mol is None:
            continue
        mols.append(mol)
        # 추론과 **같은 경로**로 만든다. 여기서 따로 조립하면 설명과
        # 판정이 다른 입력을 보게 된다.
        rows.append(P.transform(P.features(mol), mol))
    Z = np.vstack(rows)
    clf = P.model()
    print(f"입력 행렬 {Z.shape}")

    # ── 모건 어휘 피복률 ─────────────────────────────────────────
    #  어휘 1,024비트가 이 분자들의 (분자, 부분구조) 쌍 중 몇 %를 덮는가.
    #  나머지는 모델이 아예 보지 않는 구조다. 「이 구조 때문」이라고
    #  말할 때 같이 적어야 하는 한계라 화면이 이 값을 읽는다.
    #  모델이 아니라 **어휘**의 성질이므로 모델을 바꿔도 어휘가 같으면
    #  값은 같다. 그래도 하드코딩하지 않고 매번 다시 잰다.
    from rdkit.Chem import rdFingerprintGenerator as _rfg
    _V = {int(h) for h in P.prep()["vocab_hashes"]}
    _gen = _rfg.GetMorganGenerator(radius=P.prep()["morgan_radius"])
    _hit = _tot = 0
    _uniq: set[int] = set()
    for _m in mols:
        _hs = set(_gen.GetSparseCountFingerprint(_m).GetNonzeroElements())
        _uniq |= _hs
        _tot += len(_hs)
        _hit += len(_hs & _V)
    coverage = _hit / _tot if _tot else 0.0
    print(f"모건 어휘 피복률 {coverage:.4f} · 쌍 {_tot:,} · 고유 부분구조 {len(_uniq):,}")

    import shap
    sv = shap.TreeExplainer(clf).shap_values(Z)
    v = np.asarray(sv)
    if v.ndim == 3:            # (n, feat, class)
        v = v[:, :, 1]
    print(f"SHAP {v.shape} · shap {shap.__version__}")

    # ── 열 이름 · 추론 쪽과 같은 것을 쓴다 ───────────────────────
    from core import xai_local as XL

    names = list(XL.feature_names())
    assert len(names) == v.shape[1], (len(names), v.shape[1])

    def block_of(n: str) -> str:
        return ("디스크립터" if n.startswith("desc_")
                else "MACCS" if n.startswith("MACCS_") else "Morgan")

    mean_abs = np.abs(v).mean(axis=0)
    mean_signed = v.mean(axis=0)
    blocks = ["디스크립터", "MACCS", "Morgan"]
    bidx = {b: [i for i, n in enumerate(names) if block_of(n) == b] for b in blocks}
    tot = float(sum(mean_abs[ix].sum() for ix in bidx.values())) or 1.0

    block_rows = [{
        "블록": b, "피처 수": len(bidx[b]),
        "평균 |기여| 합": round(float(mean_abs[bidx[b]].sum()), 5),
        "피처당 평균 |기여|": round(float(mean_abs[bidx[b]].mean()), 6),
        "일의 비중": round(float(mean_abs[bidx[b]].sum()) / tot, 6),
    } for b in blocks]
    for r in block_rows:
        print(f"  {r['블록']:<7} {r['일의 비중'] * 100:5.1f}%  (피처 {r['피처 수']:,})")

    labels = {d.column: d.name_ko for d in F.DESCRIPTORS}
    order = np.argsort(-mean_abs)
    top_feat = [{
        "피처": names[i], "블록": block_of(names[i]),
        "평균 |기여|": round(float(mean_abs[i]), 6),
        "평균 기여": round(float(mean_signed[i]), 6),
        **({"이름": labels[names[i]]} if names[i] in labels else {}),
    } for i in order[:TOP_FEATURES]]

    # ── 비트 표 · 켜졌을 때와 꺼졌을 때를 갈라 본다 ──────────────
    inv = {i: h for h, i in P._vocab().items()}
    mor_cols = {i: names.index(f"Mor_{i}") for i in range(1024)
                if f"Mor_{i}" in names}
    Zb = np.asarray(Z)

    bits = []
    for bit, col in mor_cols.items():
        on = Zb[:, col] > 0
        n_on = int(on.sum())
        if n_on < MIN_ON:
            continue
        bits.append({
            "비트": bit, "켜진 분자": n_on,
            "켜진 비율": round(n_on / len(Zb), 6),
            "켜졌을 때 평균 기여": round(float(v[on, col].mean()), 6),
            "꺼졌을 때 평균 기여": round(float(v[~on, col].mean()), 6) if (~on).any() else 0.0,
            "평균 |기여|": round(float(mean_abs[col]), 6),
            "조각": _fragment(inv[bit], mols),
            "방향": "양성 쪽" if v[on, col].mean() >= 0 else "음성 쪽",
        })
    bits.sort(key=lambda r: -r["평균 |기여|"])
    bits = bits[:TOP_BITS]

    # ── 작용기 · 그 구조를 가진 분자가 켜는 비트를 찾는다 ────────
    by_bit = {b["비트"]: b for b in bits}
    #  비트 하나에 여러 작용기가 걸린다. 비트 표의 「무엇인가」 열이
    #  이것을 받는다 — 조각 SMILES 만으로는 페놀인지 아릴에테르인지
    #  알 수 없으므로, 그 비트가 켜진 분자에서 실제로 무엇을 찾았는지
    #  적어 준다. 채우지 않으면 열 제목만 있고 칸이 빈다.
    what: dict[int, list[tuple[str, int]]] = {}
    groups = []
    for gname, smarts in GROUPS:
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            continue
        has = np.array([m.HasSubstructMatch(patt) for m in mols])
        if has.sum() < 5:
            continue
        base = float(has.mean())               # 학습셋 전체 보유율
        found = []
        for bit, col in mor_cols.items():
            on = Zb[:, col] > 0
            if on.sum() < MIN_ON:
                continue
            rate = float(has[on].mean())       # 이 비트가 켜진 분자 중 작용기 보유율
            if rate < MIN_RATE or rate < MIN_LIFT * base:
                continue
            if bit in by_bit:                  # 비트 표에 오른 것만 적는다
                what.setdefault(bit, []).append((gname, round(rate * 100)))
            found.append({"비트": bit, "조각": _fragment(inv[bit], mols),
                          "일치율": round(rate * 100),
                          "켜졌을 때 평균 기여": round(float(v[on, col].mean()), 6)})
        if not found:
            continue
        found.sort(key=lambda r: -abs(r["켜졌을 때 평균 기여"]))
        found = found[:3]
        top = max(found, key=lambda r: abs(r["켜졌을 때 평균 기여"]))
        groups.append({
            "작용기": gname, "smarts": smarts, "비트": found,
            "방향": "양성 쪽" if top["켜졌을 때 평균 기여"] >= 0 else "음성 쪽",
            "최대기여": top["켜졌을 때 평균 기여"],
        })

    #  비트 표에 되돌려 적는다. 걸린 작용기가 없으면 빈 문자열이다 —
    #  이름을 붙이지 못했다는 뜻이고, 그대로 두는 것이 맞다.
    for b in bits:
        hit = sorted(what.get(b["비트"], []), key=lambda t: -t[1])
        b["무엇인가"] = " · ".join(f"{n} {r}%" for n, r in hit)
    print(f"비트 이름 붙음 {sum(1 for b in bits if b['무엇인가']):,} / {len(bits)}")

    # ── Gain 대조 · SHAP 과 **다른 지표**임을 적어 둔다 ──────────
    gain = getattr(clf, "feature_importances_", None)
    gain_rows = []
    if gain is not None and len(gain) == len(names):
        g_rank = {i: r for r, i in enumerate(np.argsort(-gain), 1)}
        s_rank = {i: r for r, i in enumerate(order, 1)}
        for i in np.argsort(-gain)[:15]:
            gain_rows.append({
                "피처": names[i], "블록": block_of(names[i]),
                "Gain 순위": g_rank[i], "SHAP 순위": s_rank[i],
                "Gain": round(float(gain[i]), 6),
                "SHAP 평균 |기여|": round(float(mean_abs[i]), 6),
            })

    doc = {
        "생성": dt.date.today().isoformat(),
        "출처": "scripts/build_global_xai.py · models/최종모델.joblib",
        "방법": {
            "모델": "xgb C023 / CFG007 · D12_F0_M150_MorF1024 · 1,186차원",
            "대상": f"Train 5,631 중 {len(mols):,}건 · **Test 를 읽지 않았다**",
            "질문": "이 모델이 무엇을 배웠나 (전역) — 성능이 아니다",
            "방법": f"TreeSHAP (shap {shap.__version__}) · 양성 클래스 · 로그오즈 단위",
            "Gain 대조": "XGB 의 Gain 은 SHAP 과 다른 지표다. 순위만 견주고 수치를 비교하지 않는다",
            "비트 되짚기": "frequency 접기 · 해시→비트 충돌 0",
            "읽는 순서": "블록 비중 먼저 · 비트 하나를 단독 근거로 쓰지 않는다",
            "비트 표 조건": f"켜진 분자 {MIN_ON}개 이상 · 흔한 비트일수록 기여가 작게 나온다",
            "endpoint": "1차스크리닝 · 우선 선별 · Priority",
        },
        "대상건수": len(mols),
        "모건어휘피복률": round(float(coverage), 4),
        "모건부분구조수": len(_uniq),
        "블록": block_rows,
        "상위피처": top_feat,
        "부분구조": bits,
        "Gain대조": gain_rows,
        "작용기": groups,
    }
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n상위피처 {len(top_feat)} · 부분구조 {len(bits)} · 작용기 "
          f"{[g['작용기'] for g in groups]}")
    print(f"→ {OUT}")


def _fragment(h: int, mols: list) -> str:
    """해시 하나를 그 해시를 켠 분자에서 잘라 내 조각 SMILES 로."""
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2)
    for m in mols:
        ao = rdFingerprintGenerator.AdditionalOutput()
        ao.AllocateBitInfoMap()
        gen.GetSparseCountFingerprint(m, additionalOutput=ao)
        envs = (ao.GetBitInfoMap() or {}).get(h)
        if not envs:
            continue
        a, r = int(envs[0][0]), int(envs[0][1])
        if r == 0:
            return m.GetAtomWithIdx(a).GetSymbol()
        bonds = Chem.FindAtomEnvironmentOfRadiusN(m, r, a)
        if not bonds:
            return m.GetAtomWithIdx(a).GetSymbol()
        try:
            return Chem.MolToSmiles(Chem.PathToSubmol(m, bonds), canonical=True)
        except Exception:  # noqa: BLE001
            return ""
    return ""


if __name__ == "__main__":
    main()
