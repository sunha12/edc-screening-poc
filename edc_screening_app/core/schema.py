# -*- coding: utf-8 -*-
"""판정 결과 데이터 계약

보고서 템플릿(QPRF · Screening Report)이 읽는 유일한 자료 구조.
predict.py · ad.py · similarity.py · uncertainty.py · grade.py 가
이 객체를 채우고, render.py 가 이것만 보고 문서를 만든다.

이 파일이 곧 모델링 쪽과의 인터페이스 명세다. 모델링 산출물
(EDA/모델링_산출물_명세.pdf)의 항목이 여기 필드에 1:1로 대응한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

NO_INFO = "No Information"

# Tox21 endpoint 표기 — ProTox 3.0과 동일한 명칭·약어를 쓴다
NR_ENDPOINTS = {
    "NR-ER": ("nr_er", "Estrogen Receptor Alpha (ER)"),
    "NR-AR": ("nr_ar", "Androgen Receptor (AR)"),
    "NR-Aromatase": ("nr_aromatase", "Aromatase"),
    "NR-AhR": ("nr_ahr", "Aryl hydrocarbon Receptor (AhR)"),
    "NR-PPAR-gamma": ("nr_ppar_gamma", "Peroxisome Proliferator Activated Receptor Gamma"),
}
LBD_ENDPOINTS = {
    "NR-ER-LBD": ("nr_er_lbd", "Estrogen Receptor Ligand Binding Domain (ER-LBD)"),
    "NR-AR-LBD": ("nr_ar_lbd", "Androgen Receptor Ligand Binding Domain (AR-LBD)"),
}

CLASSIFICATION_NR = "Tox21 Nuclear receptor signalling pathways"


# ---------------------------------------------------------------- endpoint
@dataclass
class EndpointPrediction:
    """endpoint 하나의 예측 결과. QPRF 3.1 · 3.2에 대응."""

    endpoint: str                 # "NR-ER"
    shorthand: str                # "nr_er"
    target_full: str              # "Estrogen Receptor Alpha (ER)"
    label: str                    # "Active" / "Inactive"
    probability: float
    model_name: str               # "EDC-Screen NR-ER XGBoost v1.0"
    is_lbd: bool = False
    classification: str = CLASSIFICATION_NR

    @property
    def potency(self) -> str:
        """확률에 정성 등급을 병기한다.

        CompTox Dashboard가 CERAPP Potency Level을 Weak/Strong으로
        병기하는 방식을 차용했다. 비전문가 전달력이 크게 올라간다.
        """
        p = self.probability
        if p >= 0.75:
            return "High"
        if p >= 0.5:
            return "Moderate"
        if p >= 0.25:
            return "Low"
        return "Very Low"

    @property
    def is_active(self) -> bool:
        return self.label == "Active"


# ---------------------------------------------------------------- 적용범위
@dataclass
class ADResult:
    """적용범위 판정. QPRF 3.3.가 — 켐토피아 양식의 4개 영역 구조.

    i  분자기술자 영역  : descriptor_range_ok
    ii 구조 단편 영역    : fragments_covered
    iii 메카니즘 영역    : No Information (켐토피아 실물도 비움)
    iv 물질대사 영역     : No Information (in vitro 기반이라는 한계와 일치)
    """

    # i. 분자기술자 영역
    descriptor_range_ok: bool = True
    out_of_range: list[str] = field(default_factory=list)

    # ii. 구조 단편 영역
    fragments_covered: bool = True
    novel_bits: list[int] = field(default_factory=list)
    #: 이 물질이 켠 MACCS 조각 수. novel_bits 의 **분모**다 —
    #: 「새 조각 2개」만으로는 그게 전체의 3%인지 50%인지 모른다.
    n_fragments: int = 0

    # 유사도 (판정보류 기준 ③)
    max_similarity: float = 0.0
    similarity_threshold: float = 0.0

    # Leverage — Descriptor 공간에서만 계산해야 의미가 있다. 단 18개 전부가 아니다.
    #  · desc_Rings 제외 : Rings = AromaticRings + NumAliphaticRings 가 7,581건 전부에서
    #    성립해(어긋난 건 0) rank 가 17/18 이 된다. 특이행렬인데 inv() 는 오류를 내지 않고
    #    틀린 값을 돌려준다 — Leverage 합계는 p 와 같아야 하는 항등식인데 18 이 안 나온다.
    #    **그 값은 여기에 적지 않는다.** 특이행렬의 inv() 결과는 부동소수점 누적 순서의
    #    부산물이라 행 순서만 바꿔도 변한다(실측 16.93~17.04). 17개면 정확히 17.000,
    #    15개면 15.000 으로 안정적이다. 3p/n 임계도 p 를 18 로 잘못 센다. (EDA 4-3-C)
    #    같은 이유로 조건수·최소 고유값도 적지 않는다 — 음수(수치적으로 0)라는 것까지만
    #    말할 수 있다. rank 17/18 만 기재한다.
    #  · MaxPartialCharge · MinPartialCharge 제외 : 계산 실패 80건을 중앙값으로 대치하면
    #    그 물질이 인공적으로 분포 정중앙에 놓여 '적용범위 내'로 잘못 판정된다.
    #  → 15개로 계산한다. 임계 3p/n = 3*15/7039 = 0.00639
    #    참고 · 임계 초과 건수는 17개 278건 / 15개 296건, 두 판정이 달라지는 물질 38건.
    #    이 수치들은 재현된다(2026-10-01 실측).
    leverage: Optional[float] = None
    leverage_threshold: Optional[float] = None

    # Euclidean — 계산은 하되 기본 적용에서 제외
    euclidean_max: Optional[float] = None
    euclidean_train_max: Optional[float] = None

    # 희소 원소 — 구조 단편 영역 보강 후보 (기본 적용 안 함)
    rare_elements: list[str] = field(default_factory=list)
    rare_element_min_count: Optional[int] = None

    # 계산 실패로 학습셋 중앙값으로 대치한 Descriptor. ProtoPRED QPRF 5.2처럼
    # 대치 사실을 문서에 드러내야 하므로 판정 결과에 함께 싣는다.
    imputed_descriptors: list[str] = field(default_factory=list)

    # 적용 중인 방법 목록. QMRF 5.2에 기재한 조합과 일치해야 한다.
    methods_applied: list[str] = field(
        default_factory=lambda: ["descriptor_range", "fragments", "similarity", "leverage"]
    )

    @property
    def similarity_ok(self) -> bool:
        return self.max_similarity >= self.similarity_threshold

    @property
    def leverage_ok(self) -> bool:
        if self.leverage is None or self.leverage_threshold is None:
            return True
        return self.leverage <= self.leverage_threshold

    @property
    def euclidean_ok(self) -> bool:
        if self.euclidean_max is None or self.euclidean_train_max is None:
            return True
        return self.euclidean_max <= self.euclidean_train_max

    @property
    def rare_element_ok(self) -> bool:
        return not self.rare_elements

    def failed_methods(self) -> list[str]:
        """적용 중인 방법 가운데 탈락한 것. 하나라도 있으면 Outside."""
        checks = {
            "descriptor_range": self.descriptor_range_ok,
            "fragments": self.fragments_covered,
            "similarity": self.similarity_ok,
            "leverage": self.leverage_ok,
            "euclidean": self.euclidean_ok,
            "rare_element": self.rare_element_ok,
        }
        return [m for m in self.methods_applied if not checks.get(m, True)]

    @property
    def within(self) -> bool:
        return not self.failed_methods()

    @property
    def verdict_ko(self) -> str:
        return "적용범위 내" if self.within else "적용범위 외"

    @property
    def verdict_en(self) -> str:
        """QPRF 4.3 결과 칸에 쓰는 표기. 켐토피아 실물 형식을 따른다."""
        return "Within Applicability Domain" if self.within else "Outside Applicability Domain"

    def reason_sentences(self) -> list[str]:
        """탈락 사유를 문장으로. 판정보류 화면과 QPRF 3.4에 쓴다."""
        out = []
        if not self.descriptor_range_ok:
            names = ", ".join(self.out_of_range[:6]) or "일부 기술자"
            out.append(f"분자기술자 {len(self.out_of_range)}개가 학습셋 범위를 벗어났습니다 ({names}).")
        if not self.fragments_covered:
            out.append(
                f"학습 데이터에 나타나지 않은 구조 단편 {len(self.novel_bits)}개가 발견되었습니다."
            )
        if not self.similarity_ok:
            out.append(
                f"최근접 유사물질과의 Tanimoto 유사도가 {self.max_similarity:.3f}로 "
                f"기준값 {self.similarity_threshold:.3f}에 미달합니다."
            )
        if not self.leverage_ok:
            out.append(
                f"Leverage가 {self.leverage:.4f}로 기준값 {self.leverage_threshold:.4f}를 "
                f"초과합니다. 기술자별 범위는 만족하나 조합이 학습셋에 없는 위치입니다."
            )
        if "euclidean" in self.methods_applied and not self.euclidean_ok:
            out.append("학습셋과의 Euclidean 거리가 기준을 초과합니다.")
        if "rare_element" in self.methods_applied and not self.rare_element_ok:
            out.append(
                f"학습 데이터에 {self.rare_element_min_count}건 미만으로 출현한 원소를 "
                f"포함합니다 ({', '.join(self.rare_elements)}). 해당 원소에 대한 "
                f"학습 근거가 사실상 없습니다."
            )
        return out


# ---------------------------------------------------------------- 유사물질
@dataclass
class SimilarAnalog:
    """QPRF 3.3.나 유사 구조 물질. 켐토피아 6필드 + ProtoPRED의 Correct 필드.

    predicted는 반드시 out-of-fold 예측이어야 한다. 학습에 쓴 물질의
    in-sample 예측을 넣으면 거의 모두 일치로 나와 국소 정확도가 1.0에
    붙고 판정 기준으로 쓸 수 없게 된다.
    모델이 아직 없으면 NO_INFO로 두고 국소 정확도는 산출하지 않는다.
    """

    smiles: str
    actual: str                      # Tox21 실측 Label
    in_training_set: bool
    similarity: float                # Tanimoto (클수록 유사)
    label_confidence: str            # Low / Medium / High
    predicted: str = NO_INFO         # OOF 예측 (in-sample 금지)
    reference: str = NO_INFO         # "Tox21 (PubChem BioAssay AID ...)"
    mol_id: Optional[str] = None
    name: Optional[str] = None
    cas: Optional[str] = None
    svg: str = ""
    is_self: bool = False            # 입력 물질 자신 (유사도 1.000)

    @property
    def has_prediction(self) -> bool:
        return self.predicted not in (NO_INFO, None, "")

    @property
    def correct(self) -> Optional[bool]:
        if not self.has_prediction or self.actual == NO_INFO:
            return None
        return self.actual == self.predicted

    @property
    def correct_ko(self) -> str:
        c = self.correct
        return "미산출" if c is None else ("일치" if c else "불일치")


# ---------------------------------------------------------------- 불확실성
@dataclass
class Uncertainty:
    """QPRF 3.4 예측의 불확실성.

    켐토피아 실물에서 No Information으로 비어 있던 칸.
    우리가 채우는 것이 OECD Principle 4 대응의 차별점이다.
    """

    analog_confidence_counts: dict[str, int] = field(default_factory=dict)  # {"High":4,...}
    endpoint_recall: Optional[float] = None
    endpoint_auprc: Optional[float] = None
    #: (2) 문장의 괄호에 들어가는 말. **지표를 낸 분할을 그대로 적는다.**
    #: 기본값을 특정 분할로 두면 아무도 안 넘겼을 때 틀린 말이 조용히
    #: 들어간다 — 실제로 random OOF 수치에 "Scaffold Split 기준"이
    #: 붙어 나가고 있었다. 비워 두면 문장에서 괄호가 빠진다.
    split_used: str = ""
    local_accuracy: Optional[float] = None      # 유사물질에서의 OOF 정확도
    analog_agreement: Optional[float] = None    # 유사물질 실측값 동질성
    in_training_set: bool = False
    training_actual_label: Optional[str] = None
    risk_flag_consistent: bool = True
    unassigned_stereocenter: bool = False

    def sentences(self) -> list[str]:
        """QPRF 3.4 본문. 확정된 5개 항목 템플릿(기획서 04-1)."""
        out = []

        c = self.analog_confidence_counts
        if c:
            parts = [f"{n}건이 Label Confidence {k}" for k, n in c.items() if n]
            total = sum(c.values())
            out.append(f"(1) 예측 근거가 된 유사 물질 {total}건 중 " + ", ".join(parts) + "이다.")
        else:
            out.append("(1) 유사 물질의 Label Confidence 정보를 확인할 수 없다.")

        if self.endpoint_recall is not None:
            basis = f" ({self.split_used} 기준)" if self.split_used else ""
            out.append(
                f"(2) 해당 endpoint 모델의 검증셋 Recall은 {self.endpoint_recall:.2f}, "
                f"AUPRC는 {self.endpoint_auprc:.2f}이다{basis}."
            )
        else:
            out.append("(2) 해당 endpoint 모델의 검증 지표를 확인할 수 없다.")

        if self.local_accuracy is not None:
            agree = (
                f", 이 중 {self.analog_agreement * 100:.0f}%가 예측값과 동일한 실측값을 가진다"
                if self.analog_agreement is not None
                else ""
            )
            out.append(f"(3) 유사 물질에서 계산한 국소 정확도는 {self.local_accuracy:.2f}이며{agree}.")
        else:
            out.append("(3) 국소 정확도를 계산할 수 없다.")

        if self.in_training_set:
            lbl = self.training_actual_label or NO_INFO
            out.append(f"(4) 본 물질은 학습 데이터에 포함되어 있으며 실측 Label은 {lbl}이다.")
        else:
            out.append("(4) 본 물질은 학습 데이터에 포함되지 않았다.")

        if self.risk_flag_consistent:
            out.append("(5) Pathway 신호와 LBD 신호가 일치한다.")
        else:
            out.append(
                "(5) Pathway 신호와 LBD 신호가 불일치하므로 본 결과는 불확실한 것으로 "
                "간주하고 추가 검토가 필요하다."
            )

        if self.unassigned_stereocenter:
            out.append(
                "(6) 입체중심이 SMILES에 지정되지 않았다. 입체이성질체에 따라 활성이 "
                "달라질 수 있으므로 해석에 유의가 필요하다."
            )
        return out


# ---------------------------------------------------------------- Risk Flag
RISK_FLAG_TABLE = {
    (True, True): ("High Risk", "Pathway 반응과 LBD 결합이 모두 확인되어 높은 주의가 필요합니다."),
    (True, False): ("추가 검토", "Pathway 반응은 확인되나 LBD 결합 신호가 없습니다. 비수용체 경로 가능성을 검토해야 합니다."),
    (False, True): ("Caution", "LBD 결합 가능성은 있으나 Pathway 반응이 확인되지 않았습니다. 농도·조건에 따른 활성화 가능성을 검토해야 합니다."),
    (False, False): ("낮은 주의", "두 신호 모두 확인되지 않았습니다."),
}


# ---------------------------------------------------------------- 종합 판정
@dataclass
class Assessment:
    """물질 하나에 대한 종합 판정. 보고서 두 종이 모두 이 객체를 읽는다."""

    identity: object                              # identify.Identity
    overall_label: str                            # "Active" / "Inactive"
    overall_probability: float
    endpoints: list[EndpointPrediction]
    ad: ADResult
    analogs: list[SimilarAnalog]
    uncertainty: Uncertainty

    grade: Optional[str] = None                   # High/Medium/Low · 판정보류면 None
    withheld: bool = False                        # 판정보류
    t_low: float = 0.0
    t_high: float = 0.0
    overall_model_name: str = "EDC-Screen Overall XGBoost v1.0"
    qmrf_id: str = NO_INFO
    is_dummy: bool = False                        # 더미 모델 여부 — 문서에 경고 표시
    #: endpoint 7종만 더미인가. EDC Overall은 실제 모델로 냈지만 endpoint
    #: 별 모델은 아직 없는 상태를 가리킨다. `is_dummy` 와 축이 다르다 —
    #: 전체가 가짜인 것과 일부가 미산출인 것은 다른 이야기다.
    endpoints_dummy: bool = False

    # ---------------------------------------------------------- 파생 속성
    @property
    def nr_endpoints(self) -> list[EndpointPrediction]:
        return [e for e in self.endpoints if not e.is_lbd]

    @property
    def lbd_endpoints(self) -> list[EndpointPrediction]:
        return [e for e in self.endpoints if e.is_lbd]

    @property
    def n_active_nr(self) -> int:
        return sum(1 for e in self.nr_endpoints if e.is_active)

    @property
    def pathway_positive(self) -> bool:
        return self.n_active_nr > 0

    @property
    def lbd_positive(self) -> bool:
        return any(e.is_active for e in self.lbd_endpoints)

    @property
    def risk_flag(self) -> tuple[str, str]:
        return RISK_FLAG_TABLE[(self.pathway_positive, self.lbd_positive)]

    @property
    def grade_display(self) -> str:
        """등급 표기. 음성이면 등급이 없다 — NO_INFO 가 아니라 그 사실을
        적는다. 값이 비어서 못 적는 것과 애초에 매기지 않는 것은 다르다.
        """
        if self.withheld:
            return "판정 보류"
        return self.grade or "등급 없음"

    @property
    def action(self) -> str:
        """등급에 대응하는 권고 행동."""
        if self.withheld:
            return "전문가 수동 검토"
        # 등급이 없으면 음성이다. 셋 다 양성이므로 Low 도 검토 대상이다.
        return {
            "High": "즉시 정밀검토",
            "Medium": "축약 검토",
            "Low": "근거 확인 후 판단",
        }.get(self.grade or "", "기록 보관")

    @property
    def qprf_predicted_value(self) -> str:
        """QPRF 3.2.라. 판정보류면 예측값을 쓰지 않는다."""
        return "판정 보류 (적용범위 외)" if self.withheld else self.overall_label

    @property
    def qprf_probability(self) -> str:
        """QPRF 3.2.마. 판정보류면 참고값임을 명시한다."""
        if self.withheld:
            return (
                f"참고값 {self.overall_probability:.2f} · "
                f"적용범위 외이므로 판정 근거로 사용할 수 없습니다"
            )
        return f"{self.overall_probability:.2f}"

    @property
    def qprf_result(self) -> str:
        """QPRF 4.3 결과. 켐토피아 실물은 판정과 AD를 한 줄에 쓴다."""
        head = "판정 보류" if self.withheld else self.overall_label
        return f"{head} / {self.ad.verdict_en}"

    def withheld_reasons(self) -> list[str]:
        return self.ad.reason_sentences()
