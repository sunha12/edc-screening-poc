# -*- coding: utf-8 -*-
"""전역 XAI 를 앱이 읽을 JSON 으로 옮긴다.

왜 따로 두나
  `설명.xlsx` 는 보고서용이다. 앱이 엑셀을 읽게 하면 열 이름이 바뀔 때
  화면이 조용히 깨진다. **읽는 쪽이 쓰는 모양으로** 한 번 고정해 둔다.

무엇을 담나 (XAI 설계 Level 1 · Technical XAI)
  블록 비중 · 전역 상위피처 · 부분구조 비트 · 불순도 대조 · 방법과 한계.

작용기 묶음 (Level 3 · Chemical Interpretation 의 재료)
  비트는 그대로 쓰기 어렵다 — `cccc(c)O` 를 사람에게 보여 줄 수 없다.
  `explain.py` 가 비트에 붙여 둔 작용기 이름을 **작용기 기준으로 다시
  모아** 둔다. 새 분자에서는 비트를 되짚는 대신 **같은 SMARTS 로 직접
  찾는다** — 그래야 앱이 내는 근거가 검증 가능한 사실이 된다.

  담는 것은 **전역 방향**이다. 「이 물질의 기여도」가 아니다. 앱은
  2048 modulo 로 비트를 뽑고 모델은 1024 빈도 접기로 뽑으므로 비트
  번호가 서로 다른 공간에 있다. 번호를 옮기지 않고 작용기만 옮긴다.

실행 · python code/export_xai_json.py
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

import pandas as pd

# `-I` 로 돌리면 스크립트 폴더가 경로에 들어오지 않는다. 직접 넣는다.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from explain import SMARTS

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "보고서" / "설명.xlsx"
OUT = ROOT.parents[1] / "edc_screening_app" / "models" / "global_xai.json"


def sheet(name: str) -> pd.DataFrame:
    return pd.read_excel(SRC, sheet_name=name)


def num(x) -> float | None:
    return None if pd.isna(x) else round(float(x), 6)


def groups_from_bits(bits: pd.DataFrame) -> list[dict]:
    """작용기 → 그 작용기가 붙은 비트들. 방향이 갈리면 갈린다고 적는다."""
    acc: dict[str, dict] = {}
    for _, r in bits.iterrows():
        what = str(r["무엇인가"])
        if "이름 붙일" in what:
            continue
        for part in what.split("·"):
            m = re.match(r"\s*(.+?)\s+(\d+)%\s*$", part)
            if not m:
                continue
            name, share = m.group(1).strip(), int(m.group(2))
            if name not in SMARTS:          # explain.py 가 보지 않은 이름은 버린다
                continue
            g = acc.setdefault(name, {"작용기": name, "smarts": SMARTS[name],
                                      "비트": [], "방향": set(), "최대기여": 0.0})
            g["비트"].append({"비트": int(r["비트"]), "조각": str(r["부분구조"]),
                              "일치율": share,
                              "켜졌을 때 평균 기여": num(r["켜졌을 때 평균 기여"])})
            g["방향"].add(str(r["방향"]))
            g["최대기여"] = max(g["최대기여"], abs(float(r["켜졌을 때 평균 기여"])))

    out = []
    for g in acc.values():
        d = sorted(g["방향"])
        g["방향"] = d[0] if len(d) == 1 else "갈림"
        g["비트"].sort(key=lambda b: -abs(b["켜졌을 때 평균 기여"] or 0))
        g["최대기여"] = round(g["최대기여"], 6)
        out.append(g)
    out.sort(key=lambda g: -g["최대기여"])
    return out


def main() -> None:
    blocks = sheet("블록 비중")
    tops = sheet("전역 상위피처")
    bits = sheet("부분구조 기여")
    imp = sheet("불순도 대조")
    method = sheet("방법")

    doc = {
        "생성": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "출처": "스캐폴드_모델링/outputs/보고서/설명.xlsx",
        "방법": {str(r["항목"]): str(r["값"]) for _, r in method.iterrows()},
        "블록": [{"블록": str(r["블록"]), "피처 수": int(r["피처 수"]),
                 "평균 |기여| 합": num(r["평균 |기여| 합"]),
                 "피처당 평균 |기여|": num(r["피처당 평균 |기여|"]),
                 "일의 비중": num(r["일의 비중"])} for _, r in blocks.iterrows()],
        "상위피처": [{"피처": str(r["피처"]), "블록": str(r["블록"]),
                   "평균 |기여|": num(r["평균 |기여|"]),
                   "평균 기여": num(r["평균 기여"])} for _, r in tops.iterrows()],
        "부분구조": [{"비트": int(r["비트"]), "켜진 분자": int(r["켜진 분자"]),
                  "켜진 비율": num(r["켜진 비율"]),
                  "켜졌을 때 평균 기여": num(r["켜졌을 때 평균 기여"]),
                  "꺼졌을 때 평균 기여": num(r["꺼졌을 때 평균 기여"]),
                  "평균 |기여|": num(r["평균 |기여|"]),
                  "조각": str(r["부분구조"]), "방향": str(r["방향"]),
                  "무엇인가": str(r["무엇인가"])} for _, r in bits.iterrows()],
        "불순도대조": [{"피처": str(r["피처"]), "블록": str(r["블록"]),
                   "불순도 순위": int(r["불순도 순위"]),
                   "SHAP 순위": int(r["SHAP 순위"]),
                   "불순도": num(r["불순도"]),
                   "SHAP 평균 |기여|": num(r["SHAP 평균 |기여|"])}
                  for _, r in imp.iterrows()],
        "작용기": groups_from_bits(bits),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"적음 · {OUT}")
    print(f"  블록 {len(doc['블록'])} · 상위피처 {len(doc['상위피처'])} · "
          f"부분구조 {len(doc['부분구조'])} · 불순도대조 {len(doc['불순도대조'])} · "
          f"작용기 {len(doc['작용기'])}")
    for g in doc["작용기"]:
        print(f"  {g['작용기']:>10}  {g['방향']}  비트 {len(g['비트'])}개  "
              f"최대 {g['최대기여']:.4f}  {g['smarts']}")


if __name__ == "__main__":
    main()
