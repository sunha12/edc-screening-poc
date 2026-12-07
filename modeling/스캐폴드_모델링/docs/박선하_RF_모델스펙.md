# 박선하 · RF 후보 모델 스펙

3모델 비교용 전달 자료 · 2026-10-22
대상 · `three_model_comparison_split` v1 규칙에 맞춰 작성

---

## 1. 알고리즘과 하이퍼파라미터

```
알고리즘        RandomForestClassifier   (scikit-learn 1.8.0)
n_estimators    300
max_depth       None
min_samples_leaf 2
max_features    sqrt
class_weight    balanced
random_state    42
n_jobs          5        ← 비교 실행에서는 1 로 고정
```

**불균형 처리** · `class_weight="balanced"` 를 쓴다. XGB 의 `scale_pos_weight`
에 대응하는 자리이며, 해당 fit 의 음성/양성 비율에서 sklearn 이 자동
계산한다 — `n / (2 × 각 클래스 건수)`.

Sub-train 4,504 (양성 1,144 · 음성 3,360) 에서는

```
양성 가중  4504 / (2 × 1144) = 1.9685
음성 가중  4504 / (2 × 3360) = 0.6702
비         1.9685 / 0.6702  = 2.9371   ← XGB 의 scale_pos_weight 와 같은 뜻
```

켐토피아 재현 후보가 `scale_pos_weight = 3.14` 로 **고정**인 것과 달리,
이 값은 해당 fit 의 건수에서 자동으로 나온다.

**명시적 고정값** · `criterion='gini'` · `bootstrap=True` ·
`min_samples_split=2` · `max_leaf_nodes=None` (전부 sklearn 기본값)

### 재현성 주의

`predict_proba` 는 스레드 합산 순서 때문에 호출마다 **2e-16 수준**에서
달라진다. 보고 자릿수(소수 4자리)에는 영향이 없다. 비트 단위로 같게 하려면
`n_jobs=1` 로 둔다 — **비교 실행에서는 1 로 맞춘다.**

---

## 2. Feature — 1,186 (명목)

```
조합 표기   D12_F0_M150_MorF1024
```

| 블록 | 개수 | 내용 |
|---|---|---|
| D12 | 12 | RDKit 디스크립터 |
| F0 | 0 | **Structure Flag 안 씀** |
| M150 | 150 | MACCS (전 분자 동일값 비트 제외 후) |
| MorF1024 | 1,024 | Morgan 빈도폴딩 |

전체 열 이름과 순서는 별첨 **`박선하_RF_피처목록.csv`** (1,186행 ·
`순서 / 블록 / 열이름 / 처리`) 에 있다.

### D12 — 디스크립터 12개 (이 순서)

```
desc_MW                desc_logP              desc_HBD
desc_HBA               desc_RotBonds          desc_AromaticRings
desc_NumAliphaticRings desc_FractionCSP3      desc_Stereocenters
desc_QED               desc_MaxPartialCharge  desc_MinPartialCharge
```

### M150 — MACCS

원본 167비트에서 **17비트를 뺀** 150개. 열 이름은 원본 인덱스를 유지한다
(`MACCS_3`, `MACCS_5`, `MACCS_7`, …).

**뺀 17비트** · `0, 1, 2, 4, 6, 10, 24, 32, 35, 51, 55, 56, 61, 110, 118, 127, 166`

성격이 둘로 갈린다.

| | 비트 | 비고 |
|---|---|---|
| 상수 (전 건 0) | `0, 1, 2, 4, 166` — **5개** | 정보 없음 |
| high-redundancy cluster | 나머지 **12개** | 값은 있다. `MACCS_118` 0.438 · `MACCS_127` 0.414 · `MACCS_110` 0.239 |

> **이 17비트 목록은 Strategy A 가이드 1절 표에 적힌 사전 정의다.**
> 이번 Sub-train 에서 다시 고르지 않고, 7,039건을 보고 새로 뽑은 것도
> 아니다. 켐토피아의 「MACCS 원본 167」 과 같은 성격의 **피처 정의**이지
> 데이터 기반 변수 선택이 아니다. 민경님 안내 §5 의 *"이미 선정한
> Feature 는 임의로 바꾸지 않는다"* 에 해당한다.
>
> 별첨 `박선하_RF_피처목록.csv` 의 `M150` 행 150개를 그대로 쓰면 된다.

**계산법**

```python
from rdkit.Chem import MACCSkeys
fp = MACCSkeys.GenMACCSKeys(mol)      # 167비트 · 전부 기본값
MACCS_3  = int(fp[3])                 # 열 이름의 숫자 = 비트 인덱스
```

열 이름의 숫자가 **RDKit 비트 인덱스 그대로**다. 800건으로 대조했을 때
`GenMACCSKeys` 와 **100% 일치**한다.

### MorF1024 — Morgan 빈도폴딩

```
radius        2              (ECFP4 에 해당)
n_bits        1,024
mode          frequency      ← modulo 아님
입력 열        smiles_canonical
```

**해시 뽑는 법 — 여기가 어긋나면 어휘가 통째로 달라진다**

```python
from rdkit.Chem import rdFingerprintGenerator

_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2)   # 나머지 전부 기본값

def hashes(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return frozenset()
    return frozenset(_GEN.GetSparseCountFingerprint(m).GetNonzeroElements())
```

- **unfolded** 해시를 쓴다. 접기 전 원재료다
- `GetNonzeroElements()` 의 **키**만 쓴다 — 횟수가 아니라 **있고 없음**
- `frozenset` 이라 한 분자 안에서 같은 해시는 한 번만 센다
- `GetMorganFingerprintAsBitVect` 나 `GetCountFingerprint` 를 쓰면
  **해시값 자체가 달라진다.** 같은 "빈도폴딩 1,024" 라도 다른 피처가 된다
- `includeChirality` 등은 전부 RDKit 기본값
- 파싱 실패(`None`)는 빈 집합으로 둔다 — 그 분자의 Morgan 열은 전부 0

**어휘 만드는 법**

1. 학습부 분자 각각에서 위 `hashes()` 로 해시 집합을 뽑는다
2. **문서빈도**(그 해시를 가진 분자 수)를 센다
3. 빈도 내림차순 상위 1,024개를 고른다.
   **빈도가 같으면 해시값 오름차순**으로 정렬해 실행마다 같게 한다
4. 고른 해시를 0~1023 열에 1:1 배정한다. 어휘 밖 해시는 버린다

```python
df_count = {}
for s in smiles:                      # 학습부만
    for h in hashes(s):               # frozenset — 분자당 중복 없음
        df_count[h] = df_count.get(h, 0) + 1
top = sorted(df_count.items(), key=lambda kv: (-kv[1], kv[0]))[:1024]
vocab_ = {h: i for i, (h, _) in enumerate(top)}
```

**충돌이 구조적으로 0** 이다. 한 열이 한 부분구조만 가리키므로 SHAP 에서
"이 비트 때문에 양성" 이라고 말할 때 그 비트를 구조로 되짚을 수 있다.

Train 5,631 전체로 fit 했을 때 · 전체 환경 21,709개 중 1,024개 선택,
**coverage 0.7168** · radius 0/1/2 = 45 / 546 / 433 (4.4% / 53.3% / 42.3%)
→ Sub-train 4,504 로 다시 fit 하면 어휘가 달라진다. **그래야 맞다.**

---

## 3. 전처리

```
밀집 열 (D12 + M150)   SimpleImputer(median) → VarianceThreshold(0)
SMILES                 MorganFolder(frequency, 1024) → VarianceThreshold(0)
스케일링                없음   ← RF / XGB 는 쓰지 않는다 (LR · SVM 만)
```

ColumnTransformer 가지는 **둘**이다. D12 와 M150 은 한 덩어리로 묶여 같은
`SimpleImputer` 를 지난다 — M150 에는 결측이 없어 아무 일도 일어나지 않는다.

**누수 방지** · 중앙값과 Morgan 어휘는 모두 sklearn `Pipeline` 안에 있어
`fit` 이 학습부에만 호출된다. Validation 에는 `transform` 만 적용된다.

**결측이 나는 열** · D12 중 `desc_MaxPartialCharge` · `desc_MinPartialCharge`
두 개뿐이고, 7,039건 중 **각각 80건**이다. Gasteiger 전하 계산이 실패하는
분자에서 생긴다. 나머지 10개와 M150 · Morgan 에는 결측이 없다.
대치는 **Sub-train 중앙값**으로 한다.

**명목 1,186 vs 실제** · `VarianceThreshold(0)` 는 밀집 덩어리(162)와
Morgan 덩어리(1,024)에 **각각 한 번씩** 걸린다. Sub-train 에서 분산 0 인 열이
떨어지므로 실제 입력 차원은 1,186보다 작아진다. 이 수는 Sub-train 에 따라
달라지므로 **실행 후 기록한다.**

### 열 순서 — RF 는 순서가 결과를 바꾼다

최종 행렬은 이 순서로 이어 붙인다.

```
[ D12 12개 ]  [ M150 150개 ]  [ MorganFreq_0 … MorganFreq_1023 ]
└──── 밀집 열 (ColumnTransformer 'num') ────┘  └──── 'mor' ────┘
```

별첨 `박선하_RF_피처목록.csv` 의 `순서` 열이 이것이다.

RandomForest 는 분기마다 `max_features='sqrt'` 만큼을 **열 인덱스로**
무작위 추출한다. 따라서 열 순서가 다르면 `random_state=42` 가 같아도
**다른 나무가 자란다.** 순서를 맞춰야 한다.

### SMILES

입력은 `smiles_canonical` 열이다. 같은 분자라면 SMILES 문자열이 달라도
RDKit 이 같은 `Mol` 로 읽으므로 Morgan 해시와 MACCS 는 같게 나온다.
다만 **염 제거·중성화·호변이성 처리 같은 표준화가 다르면 분자 자체가
달라져** 값이 갈린다. 이 단계를 어떻게 했는지는 서로 맞춰야 한다.

### D12 계산 정의

열 이름만으로는 값이 같아지지 않는다. RDKit 에는 같은 양을 재는 함수가
여러 개 있어서, `desc_HBA` 하나만 해도 `NumHAcceptors` 와 `NOCount` 가
다른 숫자를 낸다. 쓰는 함수를 그대로 적는다.

```python
from rdkit.Chem import Descriptors, Crippen, QED
```

| 열 | 함수 |
|---|---|
| `desc_MW` | `Descriptors.MolWt` |
| `desc_logP` | `Crippen.MolLogP` |
| `desc_HBD` | `Descriptors.NumHDonors` |
| `desc_HBA` | `Descriptors.NumHAcceptors` |
| `desc_RotBonds` | `Descriptors.NumRotatableBonds` |
| `desc_AromaticRings` | `Descriptors.NumAromaticRings` |
| `desc_NumAliphaticRings` | `Descriptors.NumAliphaticRings` |
| `desc_FractionCSP3` | `Descriptors.FractionCSP3` |
| `desc_Stereocenters` | `len(Chem.FindMolChiralCenters(m, includeUnassigned=True))` |
| `desc_QED` | `QED.qed` |
| `desc_MaxPartialCharge` | `Descriptors.MaxPartialCharge` (Gasteiger) |
| `desc_MinPartialCharge` | `Descriptors.MinPartialCharge` (Gasteiger) |

**`desc_Stereocenters` 를 특히 맞춰야 한다.** 원본 데이터의 같은 이름 열은
**전 건이 0** 이다 (계산 파이프라인 문제). 우리는 RDKit 으로 다시 계산한
값을 쓰고, 7,039건 중 **32.7%가 0이 아니다.**

`includeUnassigned=True` 가 핵심이다. 7,039건 전수 대조 결과,
기본값(`False`)이면 우리 값과 **82.0%만 일치**하고 `True` 면 **100%** 일치한다.

---

## 별첨

| 파일 | 내용 |
|---|---|
| `박선하_RF_피처목록.csv` | 1,186행 · 순서 / 블록 / 열이름 / 처리 |

실행 환경 · Python 3.12.0 · numpy 2.5.3 · pandas 3.0.6 ·
scikit-learn 1.8.0 · rdkit 2026.03.3 · Windows 11
