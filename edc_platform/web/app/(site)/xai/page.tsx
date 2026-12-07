"use client";

/** 전역 XAI · 분석가 화면 · XAI 설계 **Level 1 (Technical XAI)**
 *
 * 왜 이 화면이 바뀌었나
 *   여기에 원래 「진단 데이터」가 있었다. 적용범위 × 등급, 확률 히스토그램,
 *   보류 사유 — 전부 **이 서비스의 사용 통계**였다. 판정 몇 건을 모아 놓고
 *   모델에 대해 말할 수 있는 것이 없었고, 정답 라벨이 없어 성능 이야기도
 *   못 했다. 설계가 Level 1 에서 요구하는 것은 **Global SHAP 과 중요
 *   descriptor·fingerprint** 다. 그것으로 바꿨다.
 *
 * 무엇을 보나
 *   이 모델이 **무엇을 배웠나**. 성능이 아니다. 성능은 모델 정보 화면의
 *   Test1 지표가 답한다.
 *
 * 숫자를 지어내지 않는다
 *   전부 학습셋 Train 5,631 건의 TreeSHAP 결과다. **Test 를 읽지 않았다.**
 */
import Link from "next/link";
import { useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { GlobalXai } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { Figures, Note, PageTitle, Section } from "@/components/ui";

export default function XaiPage() {
  const { user, loading } = useAuth();
  const [d, setD] = useState<GlobalXai | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!user) return;
    api.xaiGlobal().then(setD)
      .catch((e: unknown) =>
        setErr(e instanceof ApiError ? e.message : "전역 XAI 자료를 불러올 수 없습니다."));
  }, [user]);

  if (loading) return <div className="center"><span className="spin" /> 확인 중</div>;

  if (!user) {
    return (
      <>
        <PageTitle eyebrow="Global XAI" title="피처 기여도" sub="로그인이 필요합니다" />
        <Link href="/login" className="btn btn-p">로그인</Link>
      </>
    );
  }

  const maxBlock = d ? Math.max(...d.블록.map((b) => b["평균 |기여| 합"])) : 1;
  const maxFeat = d ? Math.max(...d.상위피처.map((f) => f["평균 |기여|"])) : 1;

  return (
    <>
      <PageTitle
        eyebrow="Global XAI · Level 1"
        title="피처 기여도"
        sub="어떤 피처와 구조가 판단을 끌고 가는지 · 학습셋 전체 SHAP"
      />
      {/* 짝이 되는 화면을 가리킨다. 성능과 학습 조건은 저쪽에 있다. */}
      <Note>
        이 화면은 <b>무엇을 근거로 삼나</b>에 답합니다. <b>어떻게 만들었고
        얼마나 맞는지</b>는{" "}
        <Link href="/model" className="linkish">모델 정보</Link>에 있습니다
        (학습 데이터 · 성능 지표 · 적용범위 · 한계).
      </Note>

      {err ? <div className="err">{err}</div> : null}

      {d ? (
        <>
          <Figures items={[
            { t: "대상", v: `${(d.대상건수 ?? 0).toLocaleString()}건`,
              n: "학습셋 Train · Test 미사용" },
            { t: "피처",
              v: `${d.블록.reduce((s, b) => s + b["피처 수"], 0).toLocaleString()}개`,
              n: d.블록.map((b) => `${b.블록} ${b["피처 수"].toLocaleString()}`).join(" · ") },
            // 수치는 global_xai.json 에서 읽는다. 하드코딩하면 모델을
            // 바꿔도 안 따라온다 — 실제로 이전 모델 값이 남아 있었다.
            ...(d.모건어휘피복률 != null ? [{
              t: "모건 어휘 피복률",
              v: `${(d.모건어휘피복률 * 100).toFixed(1)}%`,
              n: `새 분자 부분구조의 약 ${Math.round((1 - d.모건어휘피복률) * 100)}%는 미관측`
                 + (d.모건부분구조수 != null
                    ? ` · 고유 ${d.모건부분구조수.toLocaleString()}개`
                    : ""),
            }] : []),
          ]} />

          {/* ── 1. 블록 비중 · 「방법」이 이것부터 보라고 적어 둔 순서다 */}
          <Section label="어느 블록이 일을 하는가"
                   hint="피처 수가 많은 블록이 일을 많이 하는 것은 아니다" />
          <table className="rt">
            <thead>
              <tr>
                <th style={{ width: "16%" }}>블록</th>
                <th className="num">피처 수</th>
                <th className="num">평균 |기여| 합</th>
                <th className="num">피처당</th>
                <th style={{ width: "26%" }}>비중</th>
              </tr>
            </thead>
            <tbody>
              {d.블록.map((b) => (
                <tr key={b.블록}>
                  <td><b>{b.블록}</b></td>
                  <td className="num">{b["피처 수"].toLocaleString()}</td>
                  <td className="num">{b["평균 |기여| 합"].toFixed(4)}</td>
                  <td className="num">{b["피처당 평균 |기여|"].toFixed(6)}</td>
                  <td>
                    <div className="meter">
                      <div className="meter__fill"
                           style={{ width: `${(b["평균 |기여| 합"] / maxBlock) * 100}%` }} />
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {(() => {
            // 숫자는 global_xai.json 에서 그대로 읽는다. 모델을 바꾸면
            // 표와 함께 이 문장도 따라 바뀐다 — 하드코딩하지 말 것.
            const bd = d.블록.find((b) => b.블록 === "디스크립터");
            const bm = d.블록.find((b) => b.블록.startsWith("모"))
                    ?? d.블록.find((b) => b.블록 === "Morgan");
            if (!bd || !bm) return null;
            const pd = bd["피처당 평균 |기여|"], pm = bm["피처당 평균 |기여|"];
            return (
              <Note>
                <b>디스크립터 {bd["피처 수"].toLocaleString()}개가 모건{" "}
                {bm["피처 수"].toLocaleString()}개와 비슷한 양의 일을 합니다.</b>{" "}
                피처당 기여로 보면 디스크립터가 모건의 약 {Math.round(pd / pm)}배입니다
                ({pd.toFixed(6)} 대 {pm.toFixed(6)}). 지문은 넓게 조금씩,
                디스크립터는 좁게 많이 기여합니다.
              </Note>
            );
          })()}

          {/* ── 2. 전역 상위 피처 */}
          <Section label="전역 상위 피처 25" hint="평균 |기여| 내림차순" />
          <table className="rt">
            <thead>
              <tr>
                <th className="num" style={{ width: "6%" }}>#</th>
                <th>피처</th>
                <th style={{ width: "12%" }}>블록</th>
                <th className="num">평균 |기여|</th>
                <th className="num">평균 기여</th>
                <th style={{ width: "20%" }} />
              </tr>
            </thead>
            <tbody>
              {d.상위피처.map((f, i) => (
                <tr key={f.피처}>
                  <td className="num">{i + 1}</td>
                  <td className="mono">{f.피처}</td>
                  <td>{f.블록}</td>
                  <td className="num">{f["평균 |기여|"].toFixed(5)}</td>
                  <td className="num">
                    {f["평균 기여"] >= 0 ? "+" : ""}{f["평균 기여"].toFixed(5)}
                  </td>
                  <td>
                    <div className="meter">
                      <div className="meter__fill"
                           style={{ width: `${(f["평균 |기여|"] / maxFeat) * 100}%` }} />
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <Note>
            <b>평균 |기여|</b> 는 세기, <b>평균 기여</b> 는 방향입니다. 방향이
            음수인 피처는 학습셋 전반에서 확률을 낮추는 쪽으로 작용했습니다 —
            어떤 물질에서나 그렇다는 뜻은 아닙니다.
          </Note>

          {/* ── 3. 부분구조 비트 */}
          <Section label="부분구조 비트"
                   hint="되짚은 조각과, 그 조각이 켜진 분자에서 실제로 찾은 것" />
          <table className="rt">
            <thead>
              <tr>
                <th className="num" style={{ width: "7%" }}>비트</th>
                <th style={{ width: "17%" }}>조각</th>
                <th className="num">켜진 분자</th>
                <th className="num">켜졌을 때</th>
                <th style={{ width: "8%" }}>방향</th>
                <th>무엇인가</th>
              </tr>
            </thead>
            <tbody>
              {d.부분구조.map((b) => (
                <tr key={b.비트}>
                  <td className="num mono">{b.비트}</td>
                  <td className="mono">{b.조각}</td>
                  <td className="num">
                    {b["켜진 분자"]}
                    <span className="t-dim"> ({(b["켜진 비율"] * 100).toFixed(1)}%)</span>
                  </td>
                  <td className="num">
                    {b["켜졌을 때 평균 기여"] >= 0 ? "+" : ""}
                    {b["켜졌을 때 평균 기여"].toFixed(4)}
                  </td>
                  <td>
                    <span className={"bdg " + (b.방향 === "양성 쪽" ? "b-high" : "b-low")}>
                      {b.방향.replace(" 쪽", "")}
                    </span>
                  </td>
                  <td>{b.무엇인가}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="warn" style={{ marginTop: "var(--block-sm)" }}>
            <b>비트 하나를 단독 근거로 쓰지 않습니다.</b> 비트 수준 기여는
            문헌에서 불안정하다고 보고됩니다. 블록 비중을 먼저 보고 작용기
            묶음으로 읽으십시오. 또한 <b>흔한 비트일수록 기여가 작게</b> 나옵니다 —
            이 표의 조건은 「켜진 분자 30건 이상」입니다.
          </div>

          {/* ── 4. 작용기 묶음 · 판정 화면의 「구조 신호」가 여기서 어휘를 받는다 */}
          <Section label="작용기 묶음"
                   hint="판정 결과 화면의 「구조 신호」가 쓰는 어휘" />
          <table className="rt">
            <thead>
              <tr>
                <th style={{ width: "14%" }}>작용기</th>
                <th style={{ width: "8%" }}>방향</th>
                <th className="num" style={{ width: "9%" }}>비트 수</th>
                <th className="num" style={{ width: "11%" }}>최대 기여</th>
                <th>SMARTS</th>
              </tr>
            </thead>
            <tbody>
              {d.작용기.map((g) => (
                <tr key={g.작용기}>
                  <td><b>{g.작용기}</b></td>
                  <td>
                    <span className={"bdg " + (g.방향 === "양성 쪽" ? "b-high" : "b-low")}>
                      {g.방향.replace(" 쪽", "")}
                    </span>
                  </td>
                  <td className="num">{g.비트.length}</td>
                  <td className="num">{g.최대기여.toFixed(4)}</td>
                  <td className="mono mono-1">{g.smarts}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <Note>
            조각(<span className="mono">cccc(c)O</span>)만으로는 페놀인지
            아릴에테르인지 알 수 없습니다. 그래서 <b>이름을 손으로 붙이지 않고</b>{" "}
            비트가 켜진 분자를 SMARTS 로 훑어 실제로 무엇이 들어 있는지
            세었습니다. 이름을 받는 조건은 <b>켜진 분자의 50% 초과</b>이면서{" "}
            <b>학습셋 전체 보유율의 1.5배 이상</b>입니다. 배수 조건이 없으면
            흔한 작용기가 아무 비트에나 붙습니다 — 카보닐은 학습셋의 절반이
            갖고 있어 비율만으로는 늘 50%를 넘습니다.
          </Note>
          {/* 스테로이드 골격은 비트 보유율 50% 를 못 넘으면 이름을 받지
              못해 위 표에서 빠진다. 표에 없을 때 이 경고를 띄우면 없는
              항목을 설명하게 된다 — 있을 때만 띄우고, SMARTS 도 표와 같은
              자료에서 읽는다. */}
          {(() => {
            const st = d.작용기.find((g) => g.작용기.startsWith("스테로이드"));
            if (!st) return null;
            return (
              <div className="warn">
                <b>스테로이드 골격 SMARTS 는 지방족 고리만 찾습니다.</b>{" "}
                <span className="mono">{st.smarts}</span> 이므로 A-고리가
                방향족인 에스트로겐(에스트라디올 등)은 이 작용기로 잡히지 않고
                페놀로 잡힙니다. 모델 보고서와 같은 정의를 쓰기 위해 그대로 둡니다.
              </div>
            );
          })()}

          {/* ── 5. 불순도 대조 */}
          <Section label="불순도 중요도와 대조"
                   hint="왜 불순도 중요도를 쓰지 않는가" />
          <table className="rt">
            <thead>
              <tr>
                <th>피처</th>
                <th style={{ width: "12%" }}>블록</th>
                <th className="num">불순도 순위</th>
                <th className="num">SHAP 순위</th>
                <th className="num">차이</th>
              </tr>
            </thead>
            <tbody>
              {d.Gain대조.map((r) => {
                const gap = r["Gain 순위"] - r["SHAP 순위"];
                return (
                  <tr key={r.피처}>
                    <td className="mono">{r.피처}</td>
                    <td>{r.블록}</td>
                    <td className="num">{r["Gain 순위"]}</td>
                    <td className="num">{r["SHAP 순위"]}</td>
                    <td className="num">{gap === 0 ? "—" : (gap > 0 ? "+" : "") + gap}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <Note>
            불순도 기반 중요도는 <b>값의 종류가 많은 연속형 피처로 쏠리는 편향</b>이
            있습니다(Strobl 2007·2008). 보고서 수치는 SHAP 으로 내고, 이 표는 두
            방법이 어디서 갈리는지 보기 위해서만 둡니다.
          </Note>

          {/* ── 6. 방법과 한계 */}
          <Section label="방법과 한계" />
          <table className="rt">
            <tbody>
              {Object.entries(d.방법).map(([k, v]) => (
                <tr key={k}>
                  <td style={{ width: "22%" }}><b>{k}</b></td>
                  <td>{bold(v)}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <div className="warn" style={{ marginTop: "var(--block-sm)" }}>
            <b>이 화면은 성능을 말하지 않습니다.</b> 학습셋에서 모델이 무엇을
            근거로 삼았는지만 봅니다. 성능 지표는{" "}
            <Link href="/model" className="linkish">모델 정보</Link> 의 Test1
            결과를 보십시오.
          </div>

          <Note>
            자료 생성 {d.생성} · 출처 <span className="mono">{d.출처}</span>
          </Note>
        </>
      ) : !err ? (
        <div className="center"><span className="spin" /> 불러오는 중</div>
      ) : null}
    </>
  );
}

/** 모델 쪽 문구에 `**강조**` 가 섞여 온다. 별표를 화면에 내보내지 않고
 *  굵게 바꾼다 — 출처 문구를 우리가 고쳐 쓰지 않으려고 둔 처리다. */
function bold(text: string) {
  return text.split("**").map((part, i) =>
    i % 2 ? <b key={i}>{part}</b> : <span key={i}>{part}</span>);
}
