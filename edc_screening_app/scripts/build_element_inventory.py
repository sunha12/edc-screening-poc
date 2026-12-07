# -*- coding: utf-8 -*-
"""학습셋 원소 인벤토리 — 구조 단편 영역(AD ii번) 보강용

배경
----
AD ii번 판정을 MACCS 미출현 비트로 하면 사실상 작동하지 않는다.
학습셋이 162/167 비트를 이미 덮고, 미출현 5개 비트는 플레이스홀더(0·1·166),
초중원소 [#104], 악티늄족뿐이다. 실제 상업 물질에서는 발동하지 않는다.

대안으로 원소 출현 빈도를 본다. Tox21은 39개 원소를 포함하지만 상당수가
1~3건뿐이다. 학습셋에 1건만 있는 원소를 포함한 물질은 원소가 '있다'고 해도
모델이 학습한 근거가 사실상 없다.
"""
import collections, json, pathlib, datetime as dt
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = pathlib.Path(r"C:\Users\user\OneDrive\바탕 화면\claude\캡스톤\data\EDC_PredDB\processed\with_descriptors.csv")

df = pd.read_csv(SRC, usecols=["smiles_canonical", "label_confidence"])
tr = df[df.label_confidence != "Low"].smiles_canonical.tolist()
cnt, n_iso, n_ok = collections.Counter(), 0, 0
for s in tr:
    m = Chem.MolFromSmiles(s)
    if m is None:
        continue
    n_ok += 1
    cnt.update({a.GetSymbol() for a in m.GetAtoms()})
    if any(a.GetIsotope() for a in m.GetAtoms()):
        n_iso += 1

out = ROOT / "models" / "element_inventory.json"
out.write_text(json.dumps({
    "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
    "generated_from": str(SRC),
    "status": "잠정본 · 최종 전처리 확정 후 재생성 필요",
    "n_molecules": n_ok,
    "n_elements": len(cnt),
    "n_isotope_labeled_molecules": n_iso,
    "counts": dict(cnt.most_common()),
    "note": "rare_element 판정 기준 후보. 임계값(min_count)은 수치를 보고 정한다.",
}, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"물질 {n_ok}건 · 원소 {len(cnt)}종 · 아이소토프 표지 물질 {n_iso}건")
for thr in (2, 3, 5, 10, 20):
    rare = {e for e, c in cnt.items() if c < thr}
    hit = sum(1 for s in tr
              if (m := Chem.MolFromSmiles(s)) is not None
              and {a.GetSymbol() for a in m.GetAtoms()} & rare)
    print(f"  min_count {thr:2d} → 희소 원소 {len(rare):2d}종 · "
          f"학습셋 탈락 {hit}건 ({hit / n_ok * 100:.2f}%)")
print(f"\n→ {out.name}")
