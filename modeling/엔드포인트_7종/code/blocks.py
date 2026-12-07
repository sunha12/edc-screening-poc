"""번들 읽기와 조합 행렬 조립. **numpy · pandas 만 쓴다** (RDKit·xgboost 없음).

머신 B 는 이 모듈로 입력을 만든다. 번들의 해시를 로드 직후 대조하므로
두 머신이 같은 행렬을 쓰는 것이 숫자로 확인된다.

Mor_B 재현
  번들에 든 raw Morgan environment 희소쌍에서 (엔드포인트 × fold) 학습부의
  **분자 빈도**를 세고, 빈도 내림차순 · 동일 빈도는 env_id 오름차순으로
  상위 1,024개를 어휘로 삼는다. 오버럴 `FrequencyMorgan1024` 와 같은 규칙이다.
  검증부에는 그 어휘를 고정 적용한다 — 검증부는 어휘 선정에 참여하지 않는다.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from functools import lru_cache

import numpy as np
import pandas as pd

import spec as S


def _digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


class Bundle:
    """번들 하나. 워커 프로세스마다 한 번 만든다."""

    def __init__(self, path: str | pathlib.Path, verify: bool = True):
        self.path = pathlib.Path(path)
        doc = json.loads((self.path / "spec.json").read_text(encoding="utf-8"))
        self.signature: str = doc["run_signature"]
        self.spec: dict = doc["specification"]
        self.built_on: dict = doc["built_on"]

        z = np.load(self.path / "blocks.npz")
        pw = self.spec["packed_widths"]
        self.blocks: dict[str, np.ndarray] = {}
        for k in ("D_A", "D_B", "D_CT", "F", "M_A", "M_B", "M_CT", "MOR_A"):
            a = z[k]
            self.blocks[k] = (np.unpackbits(a, axis=1, count=pw[k]) if k in pw
                              else a)
        self.labels = z["endpoint_labels"]
        self.folds = z["folds"]
        self.env_row = z["morgan_env_row"]
        self.env_id = z["morgan_env_id"]
        z.close()

        self.rows = pd.read_csv(self.path / "rows.csv", dtype={S.KEY: str})
        self.registry = pd.read_csv(self.path / "registry.csv",
                                    keep_default_na=False)
        self.mol_id = self.rows[S.KEY].to_numpy()
        self.endpoints = tuple(self.spec["endpoints"])

        if verify:
            self.verify()

    # ── 무결성 ────────────────────────────────────────────────────────
    def verify(self) -> None:
        """번들의 입력 해시를 대조한다. 여기서 막히면 머지하면 안 된다."""
        d = self.spec["input_digests"]
        bad = []
        for k, m in self.blocks.items():
            if _digest(m) != d[k]:
                bad.append(k)
        for k, m in (("endpoint_labels", self.labels), ("folds", self.folds),
                     ("morgan_env_row", self.env_row),
                     ("morgan_env_id", self.env_id)):
            if _digest(m) != d[k]:
                bad.append(k)
        order = hashlib.sha256(json.dumps(
            self.mol_id.tolist(), sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
        if order != d["mol_id_order"]:
            bad.append("mol_id_order")
        if bad:
            raise SystemExit("번들 해시 불일치 · " + ", ".join(bad)
                             + "\n입력이 다르므로 실행하지 않는다.")
        assert len(self.rows) == self.spec["n_train"]
        assert len(self.registry) == self.spec["n_combinations"]

    # ── 엔드포인트별 행 ───────────────────────────────────────────────
    def label(self, endpoint: str) -> np.ndarray:
        return self.labels[:, self.endpoints.index(endpoint)]

    @lru_cache(maxsize=64)
    def split(self, endpoint: str, fold: int) -> tuple[np.ndarray, np.ndarray]:
        """(train_pos, valid_pos). 라벨이 -1 인 행만 빼고 fold 배정은 그대로."""
        y = self.label(endpoint)
        used = y != S.MISSING
        tr = np.flatnonzero(used & (self.folds != fold))
        va = np.flatnonzero(used & (self.folds == fold))
        assert np.intersect1d(tr, va).size == 0
        for name, pos in (("학습부", tr), ("검증부", va)):
            yy = y[pos]
            if set(np.unique(yy)) != {0, 1}:
                raise ValueError(
                    f"{endpoint} fold {fold} {name} 에 한 클래스만 있다")
        return tr, va

    def y(self, endpoint: str, pos: np.ndarray) -> np.ndarray:
        return self.label(endpoint)[pos].astype(int)

    # ── Mor_B 어휘 ───────────────────────────────────────────────────
    @lru_cache(maxsize=8)
    def morgan_b(self, endpoint: str, fold: int
                 ) -> tuple[np.ndarray, np.ndarray]:
        """(X_train, X_valid) 이진 1,024열. 어휘는 학습부에서만 뽑는다."""
        tr, va = self.split(endpoint, fold)
        n = len(self.folds)

        mask = np.zeros(n, dtype=bool)
        mask[tr] = True
        sel = mask[self.env_row]
        ids, counts = np.unique(self.env_id[sel], return_counts=True)
        if len(ids) < S.MORGAN_B_NBITS:
            raise ValueError(f"{endpoint} fold {fold} 학습부 고유 환경 "
                             f"{len(ids)} < {S.MORGAN_B_NBITS}")
        # 빈도 내림차순 · 동일 빈도는 env_id 오름차순
        order = np.lexsort((ids, -counts))[:S.MORGAN_B_NBITS]
        vocab = ids[order]

        srt = np.argsort(vocab, kind="stable")
        vocab_sorted = vocab[srt]
        col_of = np.arange(S.MORGAN_B_NBITS)[srt]

        def encode(pos: np.ndarray) -> np.ndarray:
            local = np.full(n, -1, dtype=np.int64)
            local[pos] = np.arange(len(pos))
            m = np.zeros(n, dtype=bool)
            m[pos] = True
            s = m[self.env_row]
            r, e = self.env_row[s], self.env_id[s]
            j = np.searchsorted(vocab_sorted, e)
            ok = (j < S.MORGAN_B_NBITS) & (vocab_sorted[np.minimum(
                j, S.MORGAN_B_NBITS - 1)] == e)
            X = np.zeros((len(pos), S.MORGAN_B_NBITS), dtype=np.uint8)
            X[local[r[ok]], col_of[j[ok]]] = 1
            return X

        return encode(tr), encode(va)

    # ── 조합 조립 ────────────────────────────────────────────────────
    def combo(self, combination_id: str) -> pd.Series:
        sel = self.registry[
            self.registry.endpoint_combination_id == combination_id]
        if len(sel) != 1:
            raise KeyError(f"모르는 조합 · {combination_id}")
        return sel.iloc[0]

    def xy(self, endpoint: str, combination_id: str, fold: int):
        """조합 하나의 (X_train, X_valid, y_train, y_valid, valid_pos, blocks)."""
        c = self.combo(combination_id)
        tr, va = self.split(endpoint, fold)

        tr_parts, va_parts, names = [], [], []
        if c.descriptor != "NONE":
            m = self.blocks[f"D_{c.descriptor}"]
            tr_parts.append(m[tr]); va_parts.append(m[va])
            names.append(f"D_{c.descriptor}")
        if c.structure != "NONE":
            m = self.blocks["F"]
            tr_parts.append(m[tr]); va_parts.append(m[va])
            names.append("F")
        if c.maccs != "NONE":
            m = self.blocks[f"M_{c.maccs}"]
            tr_parts.append(m[tr]); va_parts.append(m[va])
            names.append(f"M_{c.maccs}")
        if c.morgan == "A":
            m = self.blocks["MOR_A"]
            tr_parts.append(m[tr]); va_parts.append(m[va])
            names.append("MOR_A")
        elif c.morgan == "B":
            a, b = self.morgan_b(endpoint, fold)
            tr_parts.append(a); va_parts.append(b)
            names.append("MOR_B")

        assert tr_parts, "블록이 하나도 없다"
        X_tr = np.concatenate([p.astype(np.float64, copy=False)
                               for p in tr_parts], axis=1)
        X_va = np.concatenate([p.astype(np.float64, copy=False)
                               for p in va_parts], axis=1)
        assert X_tr.shape[1] == int(c.n_features), (combination_id,
                                                    X_tr.shape, c.n_features)
        assert X_va.shape[1] == int(c.n_features)
        return (X_tr, X_va, self.y(endpoint, tr), self.y(endpoint, va),
                va, tuple(names))


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(pathlib.Path(__file__).resolve()
                                            .parent.parent / "bundle"))
    a = ap.parse_args()
    bd = Bundle(a.bundle)
    print(f"번들 OK · signature {bd.signature[:16]}…")
    print(f"행 {len(bd.rows):,} · 조합 {len(bd.registry)} · "
          f"엔드포인트 {len(bd.endpoints)}")
    print(f"생성 {bd.built_on}")
    print("\n엔드포인트별 fold 1 분할")
    for ep in bd.endpoints:
        tr, va = bd.split(ep, 1)
        y = bd.label(ep)
        print(f"  {ep:16} 학습 {len(tr):,} (양성 {int((y[tr] == 1).sum()):,})"
              f" · 검증 {len(va):,} (양성 {int((y[va] == 1).sum()):,})")
    print("\nMor_B 재현 점검 · NR-ER fold 1")
    a1, b1 = bd.morgan_b("NR-ER", 1)
    print(f"  학습 {a1.shape} · 검증 {b1.shape} · "
          f"학습 평균 활성비트 {a1.sum(1).mean():.2f}")
    X_tr, X_va, y_tr, y_va, _, names = bd.xy("NR-ER", "EP029", 1)
    print(f"\nEP029 (D_A + M_A + Mor_B) · X_train {X_tr.shape} · "
          f"블록 {names}")


if __name__ == "__main__":
    main()
