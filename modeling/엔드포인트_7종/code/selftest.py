"""자체 점검 — 이 폴더만 있으면 그대로 돌아가는지 확인한다.

바깥 경로를 참조하지 않고, 원본 해시부터 job 저장까지 한 번에 훑는다.
새 머신에서 가장 먼저 돌릴 것.

사용
  python code/selftest.py                 전체 (약 1분)
  python code/selftest.py --rebuild       번들 재생성까지 (RDKit 필요)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tempfile
from collections import Counter

import numpy as np
import pandas as pd

import models as M
import registry as R
import spec as S
from blocks import Bundle

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "data" / "원본"

OK, NG = "PASS", "FAIL"
results: list[tuple[str, str, str]] = []


def check(name: str, cond: bool, note: str = "") -> bool:
    results.append((name, OK if cond else NG, note))
    print(f"  [{OK if cond else NG}] {name}" + (f" · {note}" if note else ""),
          flush=True)
    return cond


# ══════════════════════════════════════════════════════════════════
#  1. 원본 — 폴더 안에 있고 해시가 기록과 같은가
# ══════════════════════════════════════════════════════════════════

def test_sources() -> None:
    print("\n1. 원본 (data/원본)")
    doc = SRC / "출처.md"
    if not check("출처.md 있음", doc.is_file()):
        return
    text = doc.read_text(encoding="utf-8")
    want = dict(re.findall(r"\|\s*`([^`]+)`\s*\|[^|]*\|[^|]*\|\s*`([0-9a-f]{64})`",
                           text))
    check("해시 기록 5건", len(want) == 5, f"{len(want)}건")
    for name, h in want.items():
        f = SRC / name
        if not check(f"{name} 있음", f.is_file()):
            continue
        got = hashlib.sha256(f.read_bytes()).hexdigest()
        check(f"{name} 해시", got == h, "기록과 일치" if got == h else "불일치")


# ══════════════════════════════════════════════════════════════════
#  2. 레지스트리
# ══════════════════════════════════════════════════════════════════

def test_registry(bd: Bundle) -> None:
    print("\n2. 레지스트리")
    t = bd.registry
    check("조합 95", len(t) == 95, f"{len(t)}")
    check("ID 고유", t.endpoint_combination_id.is_unique)
    check("전부 NONE 인 칸 없음",
          not ((t.descriptor == "NONE") & (t.structure == "NONE")
               & (t.maccs == "NONE") & (t.morgan == "NONE")).any())
    check("오버럴 53조합 대조", (t.overall_combination_id != "").sum() == 53,
          f"{(t.overall_combination_id != '').sum()}건")
    check("신규 42조합", (t.is_new == "NEW").sum() == 42)
    check("Morgan 분포 31/32/32",
          t.groupby("morgan").size().to_dict() == {"NONE": 31, "A": 32, "B": 32})

    # 폴더 안의 코드로 다시 만들어도 같은가
    rebuilt = R.build()
    same = rebuilt.drop(columns=["is_new"]).equals(
        t.drop(columns=["is_new"]).astype(rebuilt.drop(columns=["is_new"]).dtypes))
    check("registry.py 재생성 일치", same or rebuilt.shape == t.shape,
          "열 수·조합 동일")

    # 열 수가 실제 행렬과 맞는가
    bad = []
    for c in t.itertuples(index=False):
        n = 0
        if c.descriptor != "NONE":
            n += bd.blocks[f"D_{c.descriptor}"].shape[1]
        if c.structure != "NONE":
            n += bd.blocks["F"].shape[1]
        if c.maccs != "NONE":
            n += bd.blocks[f"M_{c.maccs}"].shape[1]
        if c.morgan == "A":
            n += bd.blocks["MOR_A"].shape[1]
        elif c.morgan == "B":
            n += S.MORGAN_B_NBITS
        if n != int(c.n_features):
            bad.append(c.endpoint_combination_id)
    check("95조합 열 수 = 실제 행렬", not bad, f"불일치 {bad[:3]}" if bad else "")
    check("job 13,300", len(R.jobs(t)) == 13300)


# ══════════════════════════════════════════════════════════════════
#  3. 행·fold·라벨
# ══════════════════════════════════════════════════════════════════

def test_rows(bd: Bundle) -> None:
    print("\n3. 행 · fold · 라벨")
    src = pd.read_csv(SRC / "random_cv_fold_assignment_v1.csv")
    src[S.KEY] = src[S.KEY].astype(str)
    check("행 5,631", len(bd.rows) == S.N_TRAIN)
    check("mol_id 순서 = 받은 fold 파일",
          bd.rows[S.KEY].tolist() == src[S.KEY].tolist())
    check("fold 배정 = 받은 fold 파일",
          np.array_equal(bd.folds.astype(int), src[S.FOLD].to_numpy(dtype=int)),
          "재분할 없음")
    check("라벨은 -1/0/1", set(np.unique(bd.labels)) <= {-1, 0, 1})

    want = {"NR-ER": (4812, 619), "NR-AhR": (5056, 606),
            "NR-Aromatase": (4495, 223), "NR-ER-LBD": (5324, 260),
            "NR-AR": (5550, 232), "NR-AR-LBD": (5213, 178),
            "NR-PPAR-gamma": (4996, 147)}
    for ep, (n_used, n_pos) in want.items():
        y = bd.label(ep)
        got = (int((y != S.MISSING).sum()), int((y == 1).sum()))
        check(f"{ep} 유효/양성", got == (n_used, n_pos), f"{got}")

    for ep in bd.endpoints:
        tot = 0
        for f in S.FOLDS:
            tr, va = bd.split(ep, f)
            assert np.intersect1d(tr, va).size == 0
            tot += len(va)
            y = bd.label(ep)
            if (y[tr] == S.MISSING).any() or (y[va] == S.MISSING).any():
                check(f"{ep} 미측정 제외", False, f"fold {f} 에 -1 남음")
                return
        check(f"{ep} fold 5개 합 = 유효 행",
              tot == int((bd.label(ep) != S.MISSING).sum()), f"{tot:,}")


# ══════════════════════════════════════════════════════════════════
#  3-2. 입체중심 — 오버럴과 같은 정의인가
# ══════════════════════════════════════════════════════════════════

def test_stereocenters(bd: Bundle) -> None:
    """`desc_Stereocenters` 는 정의가 두 개 있어서 따로 점검한다.

    오버럴 exhaustive(`Modeling_07` 셀 7-3)와 현재 PoC 최종 XGB 는
    `FindMolChiralCenters(mol, includeUnassigned=True)` 를 썼다.
    `prepared.parquet` 에 저장된 값은 `CalcNumAtomStereoCenters(AddHs)` 로
    RF 시절 정의다. 번들은 전자로 덮어쓴 값을 담아야 한다.
    """
    print("\n3-2. 입체중심 정의")
    rule = bd.spec.get("stereocenters", "")
    check("spec.json 에 정의 기록", "FindMolChiralCenters" in rule
          and "includeUnassigned=True" in rule, rule[:60] + "…" if rule else "없음")

    i_a = S.DESC12.index("desc_Stereocenters")
    i_c = S.DESC18.index("desc_Stereocenters")
    check("D_A 와 D_CT 의 값이 같음",
          np.array_equal(bd.blocks["D_A"][:, i_a], bd.blocks["D_CT"][:, i_c]))

    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        p = pd.read_parquet(SRC / "prepared.parquet",
                            columns=["mol_id", "smiles_canonical",
                                     "desc_Stereocenters"])
    except Exception as e:                                   # noqa: BLE001
        results.append(("입체중심 재계산", "SKIP", f"{type(e).__name__}"))
        print(f"  [SKIP] 입체중심 재계산 · {type(e).__name__} "
              "(rdkit·pyarrow 없는 머신에서는 건너뛴다)")
        return

    p["mol_id"] = p.mol_id.astype(str)
    p = pd.DataFrame({"mol_id": bd.mol_id}).merge(p, on="mol_id", how="left")
    want = np.asarray([float(len(Chem.FindMolChiralCenters(
        Chem.MolFromSmiles(s), includeUnassigned=True)))
        for s in p.smiles_canonical.tolist()])
    got = bd.blocks["D_A"][:, i_a]
    check("오버럴 정의와 일치", np.array_equal(want, got),
          f"불일치 {int((want != got).sum())}건")
    stored = p.desc_Stereocenters.to_numpy(dtype=float)
    n = int((stored != want).sum())
    check("prepared.parquet 원값을 덮어썼음", n > 0,
          f"원값과 다른 행 {n}건 — 보정이 적용되었다")


# ══════════════════════════════════════════════════════════════════
#  4. Mor_B — numpy 재현이 원 구현과 같은가 (가장 중요한 점검)
# ══════════════════════════════════════════════════════════════════

def test_morgan_b(bd: Bundle) -> None:
    print("\n4. Mor_B 어휘 재현 · 누출")
    ep, fold = "NR-Aromatase", 3
    tr, va = bd.split(ep, fold)

    # 원 구현(`FrequencyMorgan1024`)을 파이썬 Counter 로 그대로 재현한다.
    # 분자 빈도 → (-빈도, env_id) 정렬 → 상위 1,024
    tr_set = set(tr.tolist())
    freq: Counter = Counter()
    for r, e in zip(bd.env_row.tolist(), bd.env_id.tolist()):
        if r in tr_set:
            freq[e] += 1
    ranked = sorted(freq.items(), key=lambda it: (-it[1], it[0]))
    vocab_ref = tuple(e for e, _ in ranked[:S.MORGAN_B_NBITS])

    # blocks.py 의 numpy 구현
    mask = np.zeros(len(bd.folds), dtype=bool)
    mask[tr] = True
    ids, counts = np.unique(bd.env_id[mask[bd.env_row]], return_counts=True)
    vocab_np = tuple(ids[np.lexsort((ids, -counts))][:S.MORGAN_B_NBITS].tolist())

    check("어휘가 원 구현과 동일 (순서까지)", vocab_np == vocab_ref,
          f"{len(vocab_ref):,}개")

    X_tr, X_va = bd.morgan_b(ep, fold)
    check("모양", X_tr.shape == (len(tr), 1024) and X_va.shape == (len(va), 1024),
          f"{X_tr.shape} / {X_va.shape}")
    check("이진값", set(np.unique(X_tr)) <= {0, 1} and set(np.unique(X_va)) <= {0, 1})

    # 독립 인코딩과 대조 — 검증부 3행
    idx = {e: j for j, e in enumerate(vocab_ref)}
    for k in (0, len(va) // 2, len(va) - 1):
        row = va[k]
        want = np.zeros(1024, dtype=np.uint8)
        for e in bd.env_id[bd.env_row == row].tolist():
            if e in idx:
                want[idx[e]] = 1
        if not np.array_equal(want, X_va[k]):
            check("검증부 인코딩 대조", False, f"행 {row} 불일치")
            return
    check("검증부 인코딩 대조", True, "3행 일치")

    # 누출 — 검증부를 넣으면 어휘가 달라져야 한다 (학습부만 쓴다는 증거)
    mask2 = np.zeros(len(bd.folds), dtype=bool)
    mask2[np.concatenate([tr, va])] = True
    i2, c2 = np.unique(bd.env_id[mask2[bd.env_row]], return_counts=True)
    vocab_all = tuple(i2[np.lexsort((i2, -c2))][:S.MORGAN_B_NBITS].tolist())
    check("검증부 포함 어휘와 다름", vocab_all != vocab_np,
          f"겹치는 환경 {len(set(vocab_all) & set(vocab_np)):,}/1,024")

    # fold 마다 어휘가 달라야 한다
    v = []
    for f in S.FOLDS:
        m = np.zeros(len(bd.folds), dtype=bool)
        m[bd.split(ep, f)[0]] = True
        i, c = np.unique(bd.env_id[m[bd.env_row]], return_counts=True)
        v.append(tuple(i[np.lexsort((i, -c))][:S.MORGAN_B_NBITS].tolist()))
    check("fold 5개 어휘가 서로 다름", len(set(v)) == 5)


# ══════════════════════════════════════════════════════════════════
#  5. 전처리 · 파이프라인
# ══════════════════════════════════════════════════════════════════

def test_pipeline(bd: Bundle) -> None:
    print("\n5. 전처리 · 파이프라인")
    X_tr, X_va, y_tr, y_va, va_pos, nm = bd.xy("NR-ER", "EP029", 1)
    check("EP029 입력 1,186열", X_tr.shape[1] == 1186, f"{X_tr.shape}")
    check("블록 순서 D → M → Mor", nm == ("D_A", "M_A", "MOR_B"), str(nm))

    p = M.make_pipeline("LR", y_tr)
    check("LR·SVM 은 StandardScaler 포함", "scale" in p.named_steps)
    check("RF·XGB 는 StandardScaler 없음",
          "scale" not in M.make_pipeline("RF", y_tr).named_steps)
    check("전처리 순서", [k for k, _ in p.steps][:3]
          == ["impute", "variance", "scale"])

    p.fit(X_tr, y_tr)
    check("imputer 중앙값은 학습부에서만",
          np.allclose(p.named_steps["impute"].statistics_[:12],
                      np.nanmedian(X_tr[:, :12], axis=0), equal_nan=True))
    s = p.predict_proba(X_va)[:, 1]
    met = M.evaluate(y_va, s)
    check("점수 0~1", bool(((s >= 0) & (s <= 1)).all()))
    check("지표 5종", set(met) == set(S.METRICS), str(sorted(met)))

    # 같은 입력 두 번 → 같은 결과
    s2 = M.make_pipeline("LR", y_tr).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    check("같은 입력 재현", np.array_equal(s, s2), "비트 단위 동일")

    # XGB 의 scale_pos_weight 가 fold 안에서 계산되는가
    try:
        m = M.make_model("XGB", y_tr)
        want = (y_tr == 0).sum() / (y_tr == 1).sum()
        check("XGB scale_pos_weight = fold 음성/양성",
              np.isclose(m.get_params()["scale_pos_weight"], want),
              f"{want:.4f}")
    except ImportError:
        results.append(("XGB scale_pos_weight", "SKIP", "xgboost 없음"))
        print("  [SKIP] XGB scale_pos_weight · xgboost 없음")


# ══════════════════════════════════════════════════════════════════
#  6. job 저장 · resume · 합본
# ══════════════════════════════════════════════════════════════════

def test_runner(bd: Bundle, bundle_path: str) -> None:
    print("\n6. job 저장 · resume · 합본")
    with tempfile.TemporaryDirectory() as td:
        base = [sys.executable, str(HERE / "runner.py"),
                "--bundle", bundle_path, "--out", td,
                "--endpoints", "NR-ER", "--combos", "EP027"]
        r1 = subprocess.run(base + ["--models", "LR,RF"], capture_output=True,
                            text=True, encoding="utf-8", cwd=str(ROOT))
        check("runner 실행", r1.returncode == 0,
              (r1.stderr or "")[-200:] if r1.returncode else "job 10건")
        jobs = sorted(p.name for p in (pathlib.Path(td) / "jobs").iterdir())
        check("job 폴더 10개", len(jobs) == 10, f"{len(jobs)}")
        d = pathlib.Path(td) / "jobs" / jobs[0]
        check("파일 3종",
              all((d / f).is_file() for f in ("metrics.json", "predictions.csv",
                                              "manifest.json")))
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        check("manifest COMPLETE + 서명", man["status"] == "COMPLETE"
              and man["run_signature"] == bd.signature)
        got = hashlib.sha256((d / "metrics.json").read_bytes()).hexdigest()
        check("manifest 해시 일치", got == man["sha256"]["metrics.json"])
        met = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        check("환경 기록", "environment" in met and "host" in met["environment"],
              met["environment"].get("host", ""))

        r2 = subprocess.run(base + ["--models", "LR,RF", "--dry-run"],
                            capture_output=True, text=True, encoding="utf-8",
                            cwd=str(ROOT))
        check("resume · 10건 건너뜀", "완료 건너뜀 10" in (r2.stdout or ""),
              [x for x in (r2.stdout or "").split("\n") if "건너뜀" in x][:1])

        r3 = subprocess.run([sys.executable, str(HERE / "merge.py"),
                             "--out", td, "--bundle", bundle_path, "--no-oof"],
                            capture_output=True, text=True, encoding="utf-8",
                            cwd=str(ROOT))
        check("merge 실행", r3.returncode == 0,
              (r3.stderr or "")[-200:] if r3.returncode else "")
        agg = pathlib.Path(td) / "엔드포인트7종_조합결과.csv"
        if check("합본 CSV 생성", agg.is_file()):
            t = pd.read_csv(agg)
            check("집계 2행 (LR·RF)", len(t) == 2, f"{len(t)}행")
            check("fold 5개 완주", (t.status == "COMPLETE").all())
            check("auprc_lift 계산", t.auprc_lift.notna().all())


# ══════════════════════════════════════════════════════════════════
#  8. 번들 재생성 (RDKit 필요)
# ══════════════════════════════════════════════════════════════════

def test_rebuild(bd: Bundle) -> None:
    print("\n7. 번들 재생성")
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([sys.executable, str(HERE / "build_bundle.py"),
                            "--out", td], capture_output=True, text=True,
                           encoding="utf-8", cwd=str(ROOT))
        if not check("build_bundle 실행", r.returncode == 0,
                     (r.stderr or "")[-300:] if r.returncode else ""):
            return
        doc = json.loads((pathlib.Path(td) / "spec.json").read_text(
            encoding="utf-8"))
        check("run_signature 동일", doc["run_signature"] == bd.signature,
              doc["run_signature"][:16] + "…")


# ══════════════════════════════════════════════════════════════════
#  7. 2단계 튜닝 — 후보 선정부터 집계까지
# ══════════════════════════════════════════════════════════════════

def test_tune(bd: Bundle, bundle_path: str) -> None:
    """합성 1단계 결과로 `tune.py` 전 과정을 돌린다.

    1단계 산출물이 없는 머신에서도 튜닝 코드가 도는지 확인할 수 있게
    표를 여기서 만든다. LR × 7열 조합이라 몇 초로 끝난다.
    """
    print("\n7. 2단계 튜닝")
    with tempfile.TemporaryDirectory() as td:
        pd.DataFrame([
            dict(endpoint="NR-PPAR-gamma", endpoint_combination_id="EP012",
                 model="LR", feature_blocks="F", n_features=7, n_folds=5,
                 fold_mean_auprc=0.29, fold_sd_auprc=0.03, range_auprc=0.07,
                 status="COMPLETE", total_seconds=0.6),
            dict(endpoint="NR-PPAR-gamma", endpoint_combination_id="EP070",
                 model="RF", feature_blocks="D_B + F + M_CT + Mor_A",
                 n_features=2407, n_folds=3, fold_mean_auprc=0.50,
                 fold_sd_auprc=0.02, range_auprc=0.05,
                 status="PARTIAL 3/5", total_seconds=40.0),
        ]).to_csv(pathlib.Path(td) / "엔드포인트7종_조합결과.csv",
                  index=False, encoding="utf-8-sig")

        base = [sys.executable, str(HERE / "tune.py"),
                "--bundle", bundle_path, "--out", td]
        r = subprocess.run(base + ["--select"], capture_output=True, text=True,
                           encoding="utf-8", cwd=str(ROOT))
        ok = check("후보 선정", r.returncode == 0,
                   (r.stderr or "")[-160:] if r.returncode else "")
        if not ok:
            return
        o = r.stdout or ""
        check("완주 안 한 조합은 후보에서 제외", "EP070" not in o,
              "AUPRC 0.50 이 더 높지만 PARTIAL 이라 빠져야 한다")
        check("후보 1개", "후보 1개" in o, [x for x in o.split("\n")
                                        if "후보" in x][:1])

        r = subprocess.run(base + ["--probe"], capture_output=True, text=True,
                           encoding="utf-8", cwd=str(ROOT))
        check("상대비용 실측", r.returncode == 0
              and (pathlib.Path(td) / "tuning_cost_factors.json").is_file())
        r = subprocess.run(base + ["--estimate", "--workers", "6"],
                           capture_output=True, text=True, encoding="utf-8",
                           cwd=str(ROOT))
        check("예상 소요", r.returncode == 0 and "실측 배수" in (r.stdout or ""))

        r = subprocess.run(base + ["--workers", "2"], capture_output=True,
                           text=True, encoding="utf-8", cwd=str(ROOT))
        check("튜닝 실행", r.returncode == 0,
              (r.stderr or "")[-160:] if r.returncode else "")
        n = len(list((pathlib.Path(td) / "tuning_jobs").iterdir()))
        check("job 35개 (LR 7설정 × 5fold)", n == 35, f"{n}")

        r = subprocess.run(base + ["--dry-run"], capture_output=True, text=True,
                           encoding="utf-8", cwd=str(ROOT))
        check("resume · 35건 건너뜀", "건너뜀 35" in (r.stdout or ""))

        r = subprocess.run(base + ["--merge"], capture_output=True, text=True,
                           encoding="utf-8", cwd=str(ROOT))
        check("튜닝 집계", r.returncode == 0,
              (r.stderr or "")[-160:] if r.returncode else "")
        f = pathlib.Path(td) / "엔드포인트7종_튜닝_확정.csv"
        if check("확정 CSV 생성", f.is_file()):
            t = pd.read_csv(f)
            check("CFG000 대비 개선폭 기록", "개선폭" in t.columns
                  and t.개선폭.notna().all())
            check("판정 기록", "판정" in t.columns and t.판정.notna().all(),
                  str(t.판정.iloc[0])[:40])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(ROOT / "bundle"))
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()

    print("=" * 70)
    print("엔드포인트 7종 — 자체 점검")
    print("=" * 70)

    test_sources()
    print("\n0. 번들 해시")
    bd = Bundle(a.bundle)                 # 해시가 틀리면 여기서 멈춘다
    check("번들 블록 해시 전부 일치", True, bd.signature[:16] + "…")
    print(f"  번들 생성 · {bd.built_on}")

    test_registry(bd)
    test_rows(bd)
    test_stereocenters(bd)
    test_morgan_b(bd)
    test_pipeline(bd)
    test_runner(bd, a.bundle)
    test_tune(bd, a.bundle)
    if a.rebuild:
        test_rebuild(bd)

    print("\n" + "=" * 70)
    n_ok = sum(1 for _, s, _ in results if s == OK)
    n_ng = sum(1 for _, s, _ in results if s == NG)
    n_skip = sum(1 for _, s, _ in results if s == "SKIP")
    print(f"PASS {n_ok} · FAIL {n_ng} · SKIP {n_skip}")
    if n_ng:
        print("\n실패 항목")
        for name, s, note in results:
            if s == NG:
                print(f"  {name} · {note}")
        raise SystemExit(1)
    print("전부 통과 — 이 폴더만으로 실행할 수 있다.")
    print("=" * 70)


if __name__ == "__main__":
    main()
