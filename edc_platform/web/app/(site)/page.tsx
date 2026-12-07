"use client";

/** 서비스 소개 · 랜딩
 *
 * 건당 과금 서비스를 전제로 무엇을 하는가 · 어떻게 동작하는가 ·
 * 무엇이 다른가 · 요금 · 신뢰 근거 순으로 배치한다.
 */
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { ModelInfo } from "@/lib/types";
import {
  Disclaimer, GradeBadge, Note, Section,
} from "@/components/ui";

export default function Home() {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [infoErr, setInfoErr] = useState<string | null>(null);

  useEffect(() => {
    api.modelInfo().then(setInfo).catch((e: Error) => setInfoErr(e.message));
  }, []);

  const nRaw = info?.preprocess.steps?.[0]?.n_in ?? 7581;    // Tox21 원본
  const nTotal = info?.descriptorStats.nMolecules ?? 7039;   // Low Confidence 제외 후
  const nTrain = info?.model?.trainedOn ?? 5631;              // 학습에만 쓴 것
  const nHeld = nTotal - nTrain;                              // Test1 1,126 + Test2 282
  const overall = info?.activeRatio.endpoints?.["label_EDC_overall"];
  const simThr = info?.adReference.similarity?.threshold ?? 0.5918;

  return (
    <>
      {/* ── 1. 무대형 히어로 · 화면 하나를 통째로 쓴다 ───────────────
          12칼럼 중 6칼럼만 쓰고 오른쪽은 육각 모티프로 비워 둔다.
          제목 clamp(34→64px) 과 꼬리표 12px 을 한 화면에 둬서 대비를 만든다. */}
      <section className="stage">
        <HexArt />
        <div className="grid-12" style={{ width: "100%" }}>
          <div className="col-6">
            <span className="t-eyebrow">
              Tox21 데이터 기반 학습 · OECD QSAR 5원칙 대응
            </span>
            <h1 className="t-h1">
              AI 기반<br />내분비계 교란물질<br />스크리닝
            </h1>
            <p className="t-body hero-x__desc">
              화학물질의 내분비계 교란 가능성을 예측하고, 그 판단 근거를 <b>규제 문서 양식</b>으로 산출합니다.
            </p>
            <div className="hero-x__acts">
              <Link href="/assess" className="hexbtn">
                <span className="hexbtn__icon"><span className="hexbtn__glyph">↗</span></span>
                <span className="hexbtn__text">물질 등록</span>
              </Link>
              <Link href="/model" className="hexbtn hexbtn--stroke">
                <span className="hexbtn__icon"><span className="hexbtn__glyph">↗</span></span>
                <span className="hexbtn__text">모델 정보</span>
              </Link>
            </div>
          </div>
        </div>
      </section>

      {infoErr ? <div className="err">모델 정보를 불러올 수 없습니다 · {infoErr}</div> : null}

      {/* ── 2. 숫자 띠 · 어두운 면으로 전폭을 터뜨린다 ─────────────────
          숫자를 clamp(38→84px) 로 키워 앞뒤 흰 면과 대비를 만든다. */}
      <section className="bleed band-dark block">
        <div className="container">
          <div className="figs">
            {[
              ["학습 데이터", nTrain.toLocaleString(),
                `Tox21 ${nRaw.toLocaleString()}건 → 선별 ${nTotal.toLocaleString()}건 · `
                + `평가용 ${nHeld.toLocaleString()}건 분리`],
              ["평가 Endpoint", "8종",
                "EDC Overall · NR 5종 · LBD 2종"],
              ["EDC Active 비율",
                overall?.active_ratio ? (overall.active_ratio * 100).toFixed(1) + "%" : "25.4%",
                "불균형 데이터 · Recall 우선 설계"],
              ["적용범위 기준", String(simThr), "가장 근접한 물질과의 유사도 하한"],
            ].map(([k, v, n]) => (
              <div key={k} className="fig">
                <span className="fig__k">{k}</span>
                <div className="fig__v">{v}</div>
                <p className="fig__n">{n}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── 3. 무엇이 다른가 · 비대칭 ─────────────────────────────────
          왼쪽 4칼럼에 제목을 붙박고 오른쪽 7칼럼에 목록을 흘린다.
          상자를 없애고 선으로만 나눈다 — 카드 격자보다 읽는 속도가 빠르다. */}
      <section className="block">
        <div className="grid-12">
          <div className="col-4">
            <div className="aside-title">
              <span className="t-eyebrow t-eyebrow--asis">EDC Screening이란?</span>
              <h2 className="t-h2">
                분자 구조를 기반으로<br />
                <b>내분비계 교란 가능성</b>을 예측하는<br />
                계산 도구입니다
              </h2>
            </div>
          </div>
          <div className="col-7 start-6">
            <ul className="numlist">
              {[
                ["01", "분자 구조 입력",
                  "SMILES나 CAS 번호만으로도 분석 진행이 가능합니다."],
                ["02", "Tox21 실험 데이터 학습",
                  "미국 NIH·EPA·FDA가 공동으로 수행한 공개 실험 데이터입니다."],
                ["03", "적용범위 판정",
                  "모델의 적용 범위(AD) 내에 속하지 않는 물질은 판정 보류"],
                ["04", "모델 해석 근거 제시",
                  "유사 물질 Top 5 · 피처 기여도를 함께 제시"],
              ].map(([i, t, d]) => (
                <li key={i}>
                  <span className="idx">{i}</span>
                  <div>
                    <h4 className="t-h4">{t}</h4>
                    <p>{d}</p>
                  </div>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </section>

      {/* ── 4. 동작 방식 · 가로로 흐르는 띠 ──────────────────────────── */}
      <section className="bleed band-soft block">
        <div className="container">
          <h2 className="t-h2" style={{ marginBottom: "clamp(24px,2.4vw,44px)" }}>
            동작 방식 5 단계
          </h2>
          <div className="flow">
            {[
              ["1", "물질 등록", "SMILES · CAS · 물질명 · 인식된 구조를 그림으로 확인"],
              ["2", "적용범위 판정", "모델의 적용 범위(AD) 내 물질 여부 확인"],
              ["3", "AI Screening", "NR 5종 + LBD 2종 예측 · 검토 등급 산정"],
              ["4", "근거 제시", "유사물질 Top 5 · 피처 기여도"],
              ["5", "문서 산출", "Screening Report · 켐토피아 최종 문서 완성"],
            ].map(([n, t, d]) => (
              <div key={n}>
                <div className="idx">{n}</div>
                <b>{t}</b>
                <p>{d}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <Section label="판정 등급" />
      <table className="rt">
        <thead>
          <tr>
            <th style={{ width: "13%" }}>등급</th>
            <th style={{ width: "27%" }}>의미</th>
            <th style={{ width: "40%" }}>권고 행동</th>
            <th>검토 비용</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><GradeBadge grade="High" /></td>
            <td>양성 중 상위 20% · 모델 확신이 가장 높은 구간</td>
            <td>즉시 정밀검토 — 문헌조사 · 자료구매</td>
            <td>높음</td>
          </tr>
          <tr>
            <td><GradeBadge grade="Medium" /></td>
            <td>양성 중 상위 50% 까지</td>
            <td>축약 검토 — 기존 자료 · 공개 DB 확인</td>
            <td>중간</td>
          </tr>
          <tr>
            <td><GradeBadge grade="Low" /></td>
            <td>양성 중 나머지 · 모델 확신이 낮은 구간</td>
            <td>근거 확인 후 판단 — 유사물질 · 공개 자료 대조</td>
            <td>낮음</td>
          </tr>
          <tr>
            <td><GradeBadge grade={null} /></td>
            <td>양성 기준에 들지 않은 물질 · 등급을 매기지 않습니다</td>
            <td>기록 보관 — 검토 결과를 문서로 남김</td>
            <td>없음</td>
          </tr>
          <tr>
            <td><GradeBadge grade={null} withheld /></td>
            <td><b>모델이 판단할 수 없는 물질</b></td>
            <td>전문가 수동 검토 — 예측값 제시 안 함</td>
            <td>높음 · 절감 효과 없음</td>
          </tr>
        </tbody>
      </table>
      <Note className="note-top">
        등급은 <b>양성으로 판정된 건에만</b> 매깁니다. 양성 판정 기준은
        확률 {(info?.model?.threshold ?? 0.5524).toFixed(4)} 이고, 그 위에서
        <b>High</b> 는 양성 중 상위 20%(확률{" "}
        {(info?.model?.tHigh ?? 0.8661).toFixed(4)} 이상),{" "}
        <b>Medium</b> 은 상위 50% 까지(확률{" "}
        {(info?.model?.tLow ?? 0.7381).toFixed(4)} 이상), 나머지가{" "}
        <b>Low</b> 입니다.
      </Note>

      {/* 요금 · 건당 과금 보류 — 크레딧 기능과 함께 내렸다.
          되살릴 때 아래 블록을 통째로 푼다.

      <Section label="요금" hint="건당 과금" />
      <div className="price">
        <div className="pc on">
          <div className="nm">체험</div>
          <div className="pr">무료<small> · 20건</small></div>
          <ul>
            <li>가입 시 자동 지급</li>
            <li>전체 기능 사용</li>
            <li>Screening Report · QPRF 산출</li>
            <li>신용카드 등록 불필요</li>
          </ul>
        </div>
        <div className="pc">
          <div className="nm">건당</div>
          <div className="pr">협의<small> / 1건</small></div>
          <ul>
            <li>사용한 만큼만 과금</li>
            <li>분석 내역 보관</li>
            <li>문서 재발급 무료</li>
            <li>최소 약정 없음</li>
          </ul>
        </div>
        <div className="pc">
          <div className="nm">기업 · 정액</div>
          <div className="pr">협의<small> / 월</small></div>
          <ul>
            <li>다건 일괄 등록</li>
            <li>사용자 계정 다수</li>
            <li>켐토피아 규제정보 DB 연계</li>
            <li>양식 맞춤</li>
          </ul>
        </div>
      </div>
      <Note>
        요금은 확정되지 않았습니다. 실제 단가는 켐토피아의 검토 시간·비용 정보를
        반영해 산정할 예정입니다.
      </Note>
      */}

      <Section label="모델 신뢰성" />
      <div className="tdef">
          <div className="tblk">
            <h4>학습 데이터</h4>
            <p>
              Tox21 공개 실험 데이터. 미국 NIH·EPA·FDA·NCATS 공동 프로그램의
              고속 스크리닝 결과입니다. 측정된 endpoint가 0~1개뿐인 물질 542건을
              원본 {nRaw.toLocaleString()}건에서 제외한{" "}
              <b>{nTotal.toLocaleString()}건</b>을 모델 설계에 활용, 그중{" "}
              <b>{nTrain.toLocaleString()}건</b>으로 학습했습니다. 나머지{" "}
              {nHeld.toLocaleString()}건은 평가용으로 분리해 모델 성능 평가에
              사용되었습니다.
            </p>
          </div>
          <div className="tblk">
            <h4>적용범위 판정</h4>
            <ul className="tlist">
              <li><b>분자기술자 영역</b> · 모델이 쓰는 기술자{" "}
                {info?.adReference.columns?.length ?? 12}개의 학습 자료 범위 포함 여부</li>
              <li><b>구조 단편 영역</b> · 구조 조각의 학습 자료 포함 여부</li>
              <li><b>Tanimoto 유사도</b> · 가장 닮은 학습 물질과 {simThr} 이상 닮았는가</li>
              <li><b>Leverage</b> · 기술자 공간에서 학습 분포의 중심에 가까운가</li>
            </ul>
            <p>
              유사도 기준 {simThr}은 같은 Murcko scaffold를 제외한 최근접 유사도
              분포에서 산출했습니다.
            </p>
          </div>
          <div className="tblk">
            <h4>문서 표준</h4>
            <p>
              OECD QSAR 5원칙에 대응하는 QMRF·QPRF 양식을 따릅니다.
            </p>
          </div>
      </div>

      <Disclaimer />
    </>
  );
}

/** 히어로 오른쪽 육각 모티프.
 *
 * ambiq 는 빈 칼럼을 제품 렌더링으로 채운다. 우리는 아직 그런 이미지가 없고,
 * 육각형은 분자 고리와도 겹치는 모티프라 도형만으로 둔다. 장식이므로
 * aria-hidden 으로 읽히지 않게 한다.
 */
function HexArt() {
  const hex = "M50 3 L91 26 L91 74 L50 97 L9 74 L9 26 Z";

  /** 화면에 들어올 때마다 다시 떠오르게 한다.
   *
   * 한 번만 보여 주면 히어로를 지나친 뒤 다시 올라왔을 때 정지 화면이
   * 된다. 나갈 때 클래스를 떼서 애니메이션을 처음으로 되돌리고, 들어올
   * 때 다시 붙인다. threshold 0.2 는 모서리만 걸쳤을 때 시작해 버리는
   * 것을 막는다. */
  const ref = useRef<SVGSVGElement>(null);
  const [inView, setInView] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(
      ([e]) => setInView(e.isIntersecting),
      { threshold: 0.2 },
    );
    io.observe(el);
    return () => io.disconnect();
  }, []);

  return (
    <svg
      ref={ref}
      className={inView ? "hexart is-in" : "hexart"}
      viewBox="0 0 320 300" aria-hidden fill="none"
    >
      <g className="hexart__i" style={{ animationDelay: "0.66s" }}>
        <g transform="translate(110 10) scale(1.9)" stroke="var(--lav)" strokeWidth="1.2">
          <path d={hex} fill="var(--tint)" />
        </g>
      </g>
      <g className="hexart__i" style={{ animationDelay: "0.44s" }}>
        <g transform="translate(20 92) scale(1.25)" stroke="var(--brand)" strokeWidth="1.4">
          <path d={hex} fill="none" />
        </g>
      </g>
      <g className="hexart__i" style={{ animationDelay: "0.22s" }}>
        <g transform="translate(150 150) scale(1.5)" stroke="var(--lav)" strokeWidth="1.2">
          <path d={hex} fill="#fff" />
        </g>
      </g>
      <g className="hexart__i" style={{ animationDelay: "0s" }}>
        <g transform="translate(78 196) scale(0.85)" fill="var(--brand)">
          <path d={hex} />
        </g>
      </g>
    </svg>
  );
}
