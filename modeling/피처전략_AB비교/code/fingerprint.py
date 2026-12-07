"""Morgan fingerprint 1,024 — frequency / modulo 두 후보. Strategy B · B-Mor.

이 모듈이 하는 일
  SMILES 를 받아 1,024 차원 이진 벡터로 바꾸는 **sklearn transformer** 하나를 정의한다.
  접는 방식 두 가지를 `mode` 로 갈아 끼운다.

    B-Mor1  mode='frequency'  fit 에서 본 분자들의 **문서빈도 상위 1,024** 해시를 골라
                              각각 한 열에 1:1 배정한다. 충돌이 구조적으로 0 이고
                              비트를 부분구조로 되짚을 수 있다. 어휘 밖은 버린다.
    B-Mor2  mode='modulo'     hash % 1024. 데이터를 보지 않으므로 fit 이 어휘를
                              만들지 않는다. 여러 부분구조가 같은 열에 겹친다.

이 모듈이 하지 않는 일
  · fold 를 나누지 않는다. **fold 규율은 sklearn 이 강제한다** —
    `fit` 은 학습부에만 호출되고 검증부·Test 에는 `transform` 만 호출되므로,
    파이프라인에 넣기만 하면 가이드의
    「vocabulary fit 은 반드시 training data 내부에서만」이 지켜진다.
  · 결과를 파일로 저장하지 않는다. 어휘는 fold 마다 달라지는 것이 정상이다.

사용
  python code/fingerprint.py                    두 방식 대조 출력
  MorganFolder(mode='frequency').fit(smiles)    어휘 생성
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.base import BaseEstimator, TransformerMixin

RDLogger.DisableLog("rdApp.*")

RADIUS = 2                                          # 가이드 B-Mor · ECFP4 에 해당
N_BITS = 1024

#: SMILES → 부분구조 해시 집합 캐시.
#: fold 마다 같은 분자를 다시 파싱하지 않으려고 둔다. 라벨을 보지 않는 순수 계산이라
#: 전역 캐시여도 누출이 아니다 — 어휘 선정은 캐시가 아니라 fit 이 받은 분자로만 한다.
_CACHE: dict[str, frozenset[int]] = {}
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS)


# ══════════════════════════════════════════════════════════════════
#  1부 · 입력 정리와 해시 추출
# ══════════════════════════════════════════════════════════════════

def _as_smiles(X) -> list[str]:
    """입력을 SMILES 문자열 리스트로 통일한다.

    역할 · ColumnTransformer 는 같은 열을 Series 로도 (n,1) DataFrame 으로도 넘긴다.
           호출부가 어느 쪽이든 받아들이게 한다.
    """
    if isinstance(X, pd.DataFrame):
        if X.shape[1] != 1:
            raise ValueError(f"SMILES 열 하나만 받는다 · 받은 열 {X.shape[1]}개")
        X = X.iloc[:, 0]
    return [("" if s is None else str(s)) for s in np.asarray(X).ravel()]


def hashes(smiles: str) -> frozenset[int]:
    """분자 하나의 unfolded Morgan 해시 집합.

    역할 · 접기 **이전**의 원재료를 뽑는다. 여기서 나온 해시를 어떻게 1,024칸에
           넣을지가 frequency / modulo 의 차이다.
    주의 · 횟수가 아니라 **있고 없음**만 본다 (가이드 B-Mor 는 이진 표현).
    """
    got = _CACHE.get(smiles)
    if got is not None:
        return got
    m = Chem.MolFromSmiles(smiles)
    out = frozenset() if m is None else frozenset(
        _GEN.GetSparseCountFingerprint(m).GetNonzeroElements())
    _CACHE[smiles] = out
    return out


# ══════════════════════════════════════════════════════════════════
#  2부 · transformer 본체
# ══════════════════════════════════════════════════════════════════

class MorganFolder(BaseEstimator, TransformerMixin):
    """Morgan 을 n_bits 로 접는다. mode 로 frequency / modulo 를 고른다.

    적합 후 남는 정보
      vocab_      해시 → 열 번호 사전 (modulo 면 None)
      n_env_      fit 에서 본 서로 다른 부분구조 수
      coverage_   상위 n_bits 가 덮는 (분자,부분구조) 쌍의 비율
      floor_      마지막 비트의 출현율 — 희소 비트 하한이 자동으로 정해진 값
    """

    def __init__(self, n_bits: int = N_BITS, radius: int = RADIUS,
                 mode: str = "frequency"):
        self.n_bits = n_bits
        self.radius = radius
        self.mode = mode

    # ── fit · 어휘를 정한다 (학습부에서만 호출되어야 한다)
    def fit(self, X, y=None):
        """받은 분자들로 어휘를 만든다.

        역할 · frequency 면 문서빈도 상위 n_bits 를 골라 `vocab_` 에 저장한다.
               modulo 면 고를 것이 없어 통계만 남긴다.
        주의 · 라벨 y 를 쓰지 않는다. 그래도 **학습부에서만** 불러야 한다 —
               검증부 분자가 어휘 선정에 끼면 그 fold 의 점수가 낙관적으로 치우친다.
        """
        if self.mode not in ("frequency", "modulo"):
            raise ValueError(f"mode 는 'frequency' 또는 'modulo' · 받은 값 {self.mode!r}")
        if self.radius != RADIUS:
            raise NotImplementedError("반지름은 2 로 고정돼 있다")

        smi = _as_smiles(X)
        self.n_fit_ = len(smi)

        # modulo · 해시를 나머지 연산으로 배치하므로 데이터를 볼 필요가 없다
        if self.mode == "modulo":
            self.vocab_ = None
            self.n_env_ = len({h for s in smi for h in hashes(s)})
            self.coverage_ = 1.0                 # 버리는 것이 없다
            self.floor_ = 0.0
            return self

        # frequency · 분자 단위(문서빈도)로 세어 상위 n_bits 를 고른다.
        #   빈도가 같으면 해시값 순으로 정렬해 실행마다 결과가 같게 한다.
        df_count: dict[int, int] = {}
        for s in smi:
            for h in hashes(s):
                df_count[h] = df_count.get(h, 0) + 1
        top = sorted(df_count.items(), key=lambda kv: (-kv[1], kv[0]))[:self.n_bits]

        self.vocab_ = {h: i for i, (h, _) in enumerate(top)}
        self.n_env_ = len(df_count)
        total = sum(df_count.values())
        self.coverage_ = (sum(c for _, c in top) / total) if total else 0.0
        self.floor_ = (top[-1][1] / len(smi)) if top else 0.0
        return self

    # ── transform · 저장된 어휘를 그대로 적용한다
    def transform(self, X) -> np.ndarray:
        """분자들을 (n, n_bits) 이진 행렬로 바꾼다.

        역할 · 학습부·검증부·Test 모두 **같은 어휘**로 변환한다.
               frequency 에서 어휘에 없는 부분구조는 조용히 버린다 —
               그 비율이 `vocab_coverage()` 로 보고되는 적용범위 지표다.
        """
        if not hasattr(self, "vocab_"):
            raise RuntimeError("fit 을 먼저 불러야 한다")
        smi = _as_smiles(X)
        out = np.zeros((len(smi), self.n_bits), dtype=np.uint8)

        if self.mode == "modulo":
            for r, s in enumerate(smi):
                for h in hashes(s):
                    out[r, h % self.n_bits] = 1      # 겹치면 덮어쓴다 = 충돌
        else:
            v = self.vocab_
            for r, s in enumerate(smi):
                for h in hashes(s):
                    c = v.get(h)
                    if c is not None:                # 어휘 밖은 버린다
                        out[r, c] = 1
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """열 이름. 결과 파일에서 어느 방식이었는지 구분되게 접두를 다르게 둔다."""
        tag = "freq" if self.mode == "frequency" else "mod"
        return np.array([f"Mor_{tag}_{i}" for i in range(self.n_bits)], dtype=object)

    # ── 보고용 · 모델링에는 쓰지 않는다
    def vocab_coverage(self, X) -> float:
        """X 의 부분구조 중 어휘에 있는 것의 비율 — 적용범위(AD) 지표.

        역할 · 「이 분자들이 우리가 학습한 화학 공간 안에 있나」를 수치로 준다.
               검증부·Test 에 대해 재면 분포가 얼마나 다른지 보인다.
        """
        if self.mode == "modulo":
            return 1.0                               # 버리는 것이 없어 항상 1
        v, hit, tot = self.vocab_, 0, 0
        for s in _as_smiles(X):
            hs = hashes(s)
            tot += len(hs)
            hit += sum(1 for h in hs if h in v)
        return hit / tot if tot else 0.0

    def substructure(self, bit: int, smiles_pool: list[str]) -> str:
        """어휘 비트 하나를 예시 부분구조 SMILES 로 되짚는다.

        역할 · SHAP 상위 비트를 QPRF 3.4 의 예측 근거로 옮겨 적을 때 쓴다.
               frequency 라서 가능한 일이다 — modulo 는 여러 부분구조가 겹쳐 있어
               「이 비트가 무엇인지」를 답할 수 없다.
        인자 · smiles_pool · 그 비트가 켜진 분자를 찾을 후보들(보통 학습부)
        """
        if self.mode == "modulo":
            raise ValueError("modulo 는 여러 부분구조가 겹쳐 되짚을 수 없다")
        target = next((h for h, i in self.vocab_.items() if i == bit), None)
        if target is None:
            raise KeyError(f"어휘에 없는 비트 · {bit}")

        for s in smiles_pool:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            # bitInfo 로 그 해시를 만든 (중심원자, 반지름) 을 받는다
            ao = rdFingerprintGenerator.AdditionalOutput()
            ao.AllocateBitInfoMap()
            _GEN.GetSparseCountFingerprint(m, additionalOutput=ao)
            envs = ao.GetBitInfoMap().get(target)
            if not envs:
                continue
            a, r = envs[0]
            if r == 0:                               # 반지름 0 = 원자 하나
                return Chem.MolFragmentToSmiles(m, atomsToUse=[int(a)], canonical=True)
            bonds = Chem.FindAtomEnvironmentOfRadiusN(m, int(r), int(a))
            if not bonds:
                return Chem.MolFragmentToSmiles(m, atomsToUse=[int(a)], canonical=True)
            return Chem.MolToSmiles(Chem.PathToSubmol(m, bonds), canonical=True)
        return ""


# ══════════════════════════════════════════════════════════════════
#  3부 · 동작 점검 — python code/fingerprint.py 로 실행
# ══════════════════════════════════════════════════════════════════

def main() -> None:
    """fold 0 학습부로 어휘를 만들어 B-Mor1 vs B-Mor2 를 대조한다."""
    import common as C
    import data_b as B

    df = B.load()                      # Train 만 — Test 는 섞이지 않는다
    fit_idx, val_idx = C.cv_folds(df, "random")[0]
    col = C.SMILES

    print(f"Train {len(df):,} · fold0 학습부 {len(fit_idx):,} / 검증부 {len(val_idx):,}\n")

    for mode in ("frequency", "modulo"):
        f = MorganFolder(mode=mode).fit(df.loc[fit_idx, col])     # 학습부로만 fit
        Xf = f.transform(df.loc[fit_idx, col])
        Xv = f.transform(df.loc[val_idx, col])

        per_col = Xf.sum(axis=0)
        print(f"[{mode}]  어휘 적합 {f.n_fit_:,}건 · 서로 다른 부분구조 {f.n_env_:,}개")
        print(f"  학습부 {Xf.shape} · 검증부 {Xv.shape}")
        print(f"  피복률 {f.coverage_*100:.1f}%  하한 출현율 {f.floor_*100:.3f}%")
        print(f"  학습부에서 0 인 열 {int((per_col == 0).sum())}개"
              f" · 열당 평균 {per_col.mean():.1f}건")
        print(f"  검증부 어휘 피복률 {f.vocab_coverage(df.loc[val_idx, col])*100:.1f}%")
        if mode == "frequency":
            pool = df.loc[fit_idx, col].tolist()
            ex = [f"{b}:{f.substructure(b, pool)}" for b in (0, 5, 1023)]
            print(f"  예시 비트 · {' · '.join(ex)}")
        print()

    # 어휘가 학습부에서만 만들어지는지 확인 · fold 마다 달라야 정상이다
    folds = C.cv_folds(df, "random")
    v = [set(MorganFolder().fit(df.loc[fi, col]).vocab_) for fi, _ in folds]
    print("fold 별 어휘 차이 (정상 · 학습부가 다르므로)")
    print(f"  fold0 ∩ fold1 {len(v[0] & v[1]):,} / {len(v[0]):,}"
          f" · 전 fold 공통 {len(set.intersection(*v)):,}")

    # A 쪽 후보(2048 · 4096 modulo)도 같은 클래스로 돌아가는지
    import data_a as A
    print("\nStrategy A 후보도 같은 클래스로 생성된다")
    for name, spec in A.MOR_CANDIDATES.items():
        f = MorganFolder(**spec).fit(df.loc[fit_idx, col])
        X = f.transform(df.loc[val_idx, col])
        per = X.sum(axis=0)
        print(f"  {name:<8}{spec['n_bits']:>5} {spec['mode']:<10}"
              f" 검증부 {X.shape} · 0 인 열 {int((per == 0).sum()):>4}개")


if __name__ == "__main__":
    main()
