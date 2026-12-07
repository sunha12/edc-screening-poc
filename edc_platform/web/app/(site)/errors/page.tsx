"use client";

/** 모델 진단 · 분석가 화면
 *
 * 분석가는 모델을 **개발하고 고치는** 사람이다. 그 사람에게 필요한
 * 것은 판정 한 건의 결론이 아니라 「이 모델이 왜 이렇게 예측했나,
 * 틀렸다면 왜 틀렸나」다. 성능 지표는 비율을 말할 뿐 다음에 볼
 * 물질을 짚어 주지 않는다.
 *
 * 기준이 둘이다
 *   학습 라벨  Tox21 in vitro 실측. 5,631건 **전부**에 붙어 있어
 *              모델의 판단을 재는 본줄기가 된다. out-of-fold 예측과
 *              맞대어 혼동행렬을 만든다.
 *   ECHA      규제기관이 자료 전체를 보고 내린 결론. 축이 달라
 *              서로를 검증하지만 19건뿐이라 곁가지다.
 *   같은 질문(모델 판단 vs 기준)이라 **한 화면에 두고 기준만 바꾼다.**
 *   표도 목록도 원인 창도 그대로 쓴다.
 *
 * 왜 FN 이 먼저인가
 *   스크리닝에서 가장 비싼 오류는 **놓친 양성**이다. 과잉은 사람이 한
 *   번 더 보면 걸러지지만 놓친 건은 아무도 다시 보지 않는다. 기본
 *   정렬도 크게 틀린 순이다 — 아슬아슬하게 빗나간 건보다 확률 0.03
 *   으로 음성이라 한 건이 구조적인 원인을 품고 있다.
 */
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type {
  ErrorList, MeasuredSubstance, Regulatory, RegulatoryItem,
} from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { Figures, Note, PageTitle, Section } from "@/components/ui";

type Basis = "label" | "echa" | "measured";
type Cell = "FN" | "FP" | "TP" | "TN";

const BASIS: Array<{ k: Basis; label: string; hint: string }> = [
  { k: "label", label: "학습 라벨 검증", hint: "Tox21 세포 수준 in vitro 실측 · out-of-fold 예측과 대조" },
  { k: "echa", label: "ECHA 규제 결론", hint: "규제기관이 자료 전체를 보고 내린 결론 · 외부 검증" },
  { k: "measured", label: "모델 예측 검증", hint: "" },
];

/** 누가 한 일인가 · 이름이 아니라 **층위**로 적는다. 읽는 쪽이 알아야
 *  하는 것은 「누가」가 아니라 「고객 쪽인가 켐토피아 쪽인가」다. */
function tierKo(t: string | null): string {
  return t === "customer" ? "고객" : t === "analyst" ? "분석가" : "컨설턴트";
}

/** 표의 행 이름 · **무엇을 정답 자리에 두는가.** */
function basisKo(b: Basis): string {
  return b === "echa" ? "ECHA" : "실측";
}

/** 실측이 어디서 왔나. 자동으로 붙은 것과 사람이 올린 것을 가른다. */
function sourceKo(src: string | null): string {
  return src === "submitted" ? "제출" : src === "reference" ? "Tox21" : "—";
}

const CELL_KO: Record<Cell, { label: string; hint: (b: Basis) => string }> = {
  FN: { label: "놓친 양성", hint: (b) => `${basisKo(b)} Active · 모델 Inactive` },
  FP: { label: "과잉 양성", hint: (b) => `${basisKo(b)} Inactive · 모델 Active` },
  TP: { label: "맞힌 양성", hint: (b) => `${basisKo(b)} Active · 모델 Active` },
  TN: { label: "맞힌 음성", hint: (b) => `${basisKo(b)} Inactive · 모델 Inactive` },
};

const PER_PAGE = 10;

export default function ErrorsPage() {
  const { user, loading } = useAuth();
  const [basis, setBasis] = useState<Basis>("label");
  const [cell, setCell] = useState<Cell>("FN");
  const [sort, setSort] = useState<"asc" | "desc">("asc");
  // 「우리 판정 기록」에서 실측이 없는 건을 볼 때. 혼동행렬 밖이다.
  const [openCell, setOpenCell] = useState(false);
  const [page, setPage] = useState(1);

  const [d, setD] = useState<ErrorList | null>(null);
  const [reg, setReg] = useState<Regulatory | null>(null);
  const [meas, setMeas] = useState<MeasuredSubstance[] | null>(null);
  const [err, setErr] = useState<string | null>(null);


  const load = useCallback(() => {
    if (basis !== "label") return;
    api.errors({ cell, sort, limit: PER_PAGE, offset: (page - 1) * PER_PAGE })
      .then(setD)
      .catch((e: unknown) =>
        setErr(e instanceof ApiError ? e.message : "오분류 자료를 불러올 수 없습니다."));
  }, [basis, cell, sort, page]);

  useEffect(() => { if (user) load(); }, [user, load]);

  // ECHA 자료는 **처음부터** 받아 둔다. 탭을 눌러야 받게 두었더니
  // 그 전까지 탭의 건수가 0 으로 보였다 — 자료가 없다는 뜻으로 읽힌다.
  useEffect(() => {
    if (!user) return;
    api.regulatory().then(setReg).catch(() => { /* 곁가지라 없어도 화면은 선다 */ });
    api.measuredSubstances().then((r) => setMeas(r.items)).catch(() => setMeas([]));
  }, [user]);

  if (loading) return <div className="center"><span className="spin" /> 확인 중</div>;
  if (!user) {
    return (
      <>
        <PageTitle title="모델 진단" sub="로그인이 필요합니다" />
        <Link href="/login" className="btn btn-p">로그인</Link>
      </>
    );
  }
  if (err) {
    return (
      <>
        <PageTitle title="모델 진단" sub="자료를 불러올 수 없습니다" />
        <div className="err">{err}</div>
      </>
    );
  }

  const pickBasis = (k: Basis) => {
    setBasis(k); setCell("FN"); setPage(1); setOpenCell(false);
  };
  const pick = (k: Cell) => { setCell(k); setPage(1); setOpenCell(false); };

  // ── ECHA 기준 · 같은 네 칸으로 접는다 ──────────────────────────
  const rItems: RegulatoryItem[] = reg?.items ?? [];
  const judged = rItems.filter((x) => x.agree !== null);
  const rCell = (k: Cell) => judged.filter((x) =>
    k === "TP" ? x.echa === "양성" && x.model === "양성"
      : k === "FN" ? x.echa === "양성" && x.model === "음성"
      : k === "FP" ? x.echa === "음성" && x.model === "양성"
      : x.echa === "음성" && x.model === "음성");

  // ── 고객 실측 기준 · 같은 네 칸으로 접는다 ─────────────────────
  const mItems: MeasuredSubstance[] = meas ?? [];
  // 판정 보류 건은 모델이 답을 내지 않았으므로 맞다/틀리다로 셀 수 없다.
  const mJudged = mItems.filter((x) => !x.withheld && x.actual != null);
  // 실측이 아직 없는 건 — 참조표에도 없고 올린 사람도 없다. 표에는
  // 못 들어가지만 **목록에는 있어야 한다.**
  const mOpen = mItems.filter((x) => x.actual == null);
  const THR = d?.threshold ?? 0.5523809790611267;
  const mModel = (x: MeasuredSubstance) => (x.probability >= THR ? "Active" : "Inactive");
  const mCell = (k: Cell) => mJudged.filter((x) =>
    k === "TP" ? x.actual === "Active" && mModel(x) === "Active"
      : k === "FN" ? x.actual === "Active" && mModel(x) === "Inactive"
      : k === "FP" ? x.actual === "Inactive" && mModel(x) === "Active"
      : x.actual === "Inactive" && mModel(x) === "Inactive");

  const counts: Record<Cell, number> = basis === "label"
    ? {
      TP: d?.counts?.TP ?? 0, FP: d?.counts?.FP ?? 0,
      FN: d?.counts?.FN ?? 0, TN: d?.counts?.TN ?? 0,
    }
    : basis === "echa"
    ? { TP: rCell("TP").length, FP: rCell("FP").length, FN: rCell("FN").length, TN: rCell("TN").length }
    : { TP: mCell("TP").length, FP: mCell("FP").length, FN: mCell("FN").length, TN: mCell("TN").length };

  const waiting = basis === "label" ? !d : basis === "echa" ? !reg : !meas;
  if (waiting) return <div className="center"><span className="spin" /> 불러오는 중</div>;

  const m = d?.metrics;
  const total = basis === "label" ? (d?.total ?? 0)
    : basis === "measured" && openCell ? mOpen.length
    : counts[cell];
  const pages = Math.max(1, Math.ceil(total / PER_PAGE));
  const cur = Math.min(page, pages);
  const rPage = rCell(cell).slice((cur - 1) * PER_PAGE, cur * PER_PAGE);
  const mPage = (openCell ? mOpen : mCell(cell))
    .slice((cur - 1) * PER_PAGE, cur * PER_PAGE);

  return (
    <>
      <PageTitle title="모델 진단" />

      {/* 기준 · **무엇과 맞대어 재는가.** 이것이 바뀌면 아래 전부가 바뀐다. */}
      <div className="tabs">
        {BASIS.map((b) => (
          <button key={b.k}
                  className={basis === b.k ? "on" : undefined}
                  onClick={() => pickBasis(b.k)}>
            {b.label}
            <span className="tabs__n">
              {b.k === "label"
                ? (d?.nTotal ?? 0).toLocaleString()
                : b.k === "echa"
                ? (reg ? judged.length : "…")
                // 탭의 수는 **그 기준이 다루는 전체**다. 판정 기록은
                // 실측 유무와 무관하게 다 올라오므로 전체 건수를 적는다.
                : (meas ? mItems.length : "…")}
            </span>
          </button>
        ))}
      </div>
      {BASIS.find((b) => b.k === basis)!.hint ? (
        <Note className="note-top">{BASIS.find((b) => b.k === basis)!.hint}</Note>
      ) : null}

      {basis === "label" ? (
        <Figures items={[
          { t: "학습 물질", v: (d?.nTotal ?? 0).toLocaleString(), n: d?.split },
          {
            // 아래 혼동행렬의 두 칸으로 바로 검산되게 적는다.
            t: "Recall", v: m ? m.recall.toFixed(4) : "—",
            n: `실제 양성 ${(counts.TP + counts.FN).toLocaleString()}건 중 ${counts.TP.toLocaleString()}건`,
          },
          { t: "놓친 양성", v: counts.FN.toLocaleString(), n: "FN · 먼저 볼 자리" },
          { t: "과잉 양성", v: counts.FP.toLocaleString(), n: "FP" },
        ]} />
      ) : basis === "measured" ? (
        <Figures items={[
          { t: "판정 기록", v: String(mItems.length), n: "이 서비스에서 돌린 전부" },
          { t: "실측 대조", v: `${mJudged.length} / ${mItems.length}`, n: "실측값이 있는 건" },
          { t: "일치", v: mJudged.length ? `${counts.TP + counts.TN} / ${mJudged.length}` : "—", n: "같은 답" },
          { t: "놓친 양성", v: String(counts.FN), n: "실측 Active · 모델 Inactive" },
        ]} />
      ) : (
        <Figures items={[
          { t: "대조한 물질", v: String(judged.length), n: "ECHA 가 결론을 낸 건" },
          { t: "일치", v: `${counts.TP + counts.TN} / ${judged.length}`, n: "같은 답" },
          { t: "놓친 양성", v: String(counts.FN), n: "ECHA 양성 · 모델 음성" },
          { t: "결론 보류", v: String((reg?.pending ?? 0)), n: "ECHA inconclusive · 셀 수 없음" },
        ]} />
      )}

      {/* 혼동행렬 · **눌러서 고르는 표**다. 숫자만 보여 주고 목록을 따로
          두면 어느 칸을 보고 있는지 놓친다. */}
      <Section
        label="혼동행렬"
        hint={basis === "label"
          ? `임계값 ${d?.threshold?.toFixed(4) ?? "—"} · 학습셋 out-of-fold 예측`
          : basis === "measured"
          ? `임계값 ${THR.toFixed(4)} · 실측값이 있는 ${mJudged.length}건만`
          : `임계값 ${reg?.threshold?.toFixed(4) ?? "—"} · ECHA 결론이 있는 건만`}
      />
      <table className="mtx cmx">
        <thead>
          <tr>
            <th style={{ width: "24%" }} />
            <th>모델 Active</th>
            <th>모델 Inactive</th>
          </tr>
        </thead>
        <tbody>
          {([["Active", ["TP", "FN"]], ["Inactive", ["FP", "TN"]]] as Array<[string, Cell[]]>)
            .map(([row, ks]) => (
              <tr key={row}>
                <th>{basisKo(basis)} {row}</th>
                {ks.map((k) => (
                  <td key={k} className={cell === k ? "on" : undefined}>
                    <button type="button" onClick={() => pick(k)}>
                      <b>{counts[k].toLocaleString()}</b>
                      <span>{CELL_KO[k].label}</span>
                    </button>
                  </td>
                ))}
              </tr>
            ))}
        </tbody>
      </table>

      {basis === "label" ? (
        <Note>
          위 표는 교차검증에서 <b>자기 폴드가 학습에서 빠진 채로</b> 낸
          예측(out-of-fold)입니다.
          {m ? ` Recall · Precision 모두 ${m.recall.toFixed(4)} · MCC ${m.mcc.toFixed(4)}.` : ""}
        </Note>
      ) : basis === "measured" ? (
        <Note>
          실측값은 <b>자동으로</b> 붙습니다. 돌린 물질이 Tox21 참조표에
          있으면 그 실측 라벨이, 고객·컨설턴트가 올린 시험 결과가 있으면
          그 값이 들어갑니다(올린 값이 우선). 둘 다 없는 {mOpen.length}건은
          맞다/틀리다로 셀 수 없어 표에서 뺐습니다.
        </Note>
      ) : (
        <Note>
          ECHA 가 아직 판단을 내리지 않은 <b>{reg?.pending ?? 0}건</b>은 맞다/틀리다로
          셀 수 없어 표에서 뺐습니다. 이 수치는 <b>모델 성능이 아닙니다</b> —
          {judged.length}건은 평가에 너무 적고 ECHA 가 평가 대상으로 고른
          물질이라 무작위 표본이 아닙니다. <b>다음에 볼 물질을 짚는</b> 용도입니다.
        </Note>
      )}

      {/* 아래 목록을 고르는 띠. 위 표와 연동된다 — 표의 칸을 눌러도
          따라 바뀐다. 모델 예측 검증에는 한 칸이 더 붙는다. 참조표에도
          없고 올라온 시험 결과도 없어 맞다/틀리다를 가릴 수 없는
          건으로, 혼동행렬 밖이지만 **목록에는 있어야 한다.** */}
      <div className="tabs" style={{ marginTop: 22 }}>
        {(["FN", "FP", "TP", "TN"] as Cell[]).map((k) => (
          <button key={k}
                  className={!openCell && cell === k ? "on" : undefined}
                  onClick={() => pick(k)}>
            {CELL_KO[k].label}
            <span className="tabs__n">{counts[k]}</span>
          </button>
        ))}
        {basis === "measured" ? (
          <button className={openCell ? "on" : undefined}
                  onClick={() => { setOpenCell(true); setPage(1); }}>
            실측 없음
            <span className="tabs__n">{mOpen.length}</span>
          </button>
        ) : null}
      </div>

      {basis === "label" ? (
        <>
          {/* 한 칸의 행은 전부 임계값의 같은 쪽에 있다. 그래서 「임계값
              에서 먼 순」은 확률 정렬과 같은 말이고, 굳이 다른 이름을
              붙이면 무엇을 세운 것인지만 흐려진다. */}
          <div className="row" style={{ marginBottom: 10 }}>
            <label className="fl" style={{ alignSelf: "center" }}>확률</label>
            <button className={"btn btn-sm" + (sort === "asc" ? " on" : "")}
                    onClick={() => { setSort("asc"); setPage(1); }}>
              낮은 순
            </button>
            <button className={"btn btn-sm" + (sort === "desc" ? " on" : "")}
                    onClick={() => { setSort("desc"); setPage(1); }}>
              높은 순
            </button>
          </div>

          <table className="rt">
            <thead>
              <tr>
                <th style={{ width: "13%" }}>물질</th>
                <th>구조 (SMILES)</th>
                <th style={{ width: "12%" }}>확률</th>
                <th style={{ width: "10%" }} />
              </tr>
            </thead>
            <tbody>
              {(d?.items ?? []).map((x) => (
                <tr key={x.molId}>
                  <td className="mono">{x.molId}</td>
                  <td className="mono" style={{ wordBreak: "break-all" }}>{x.smiles}</td>
                  <td className="num">{x.probability.toFixed(4)}</td>
                  <td>
                    <Link className="btn btn-sm"
                          href={`/errors/why?mol=${encodeURIComponent(x.molId)}`
                                 + `&t=${encodeURIComponent(x.molId)}`}>
                      분석 원인
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      ) : basis === "measured" ? (
        <table className="rt">
          <thead>
            <tr>
              <th style={{ width: "23%" }}>물질</th>
              <th style={{ width: "10%" }}>CAS</th>
              <th style={{ width: "15%" }}>실측</th>
              <th style={{ width: "9%" }}>모델</th>
              <th style={{ width: "9%" }}>확률</th>
              <th style={{ width: "13%" }}>판정 요청</th>
              <th style={{ width: "8%" }} />
            </tr>
          </thead>
          <tbody>
            {mPage.map((x) => (
              <tr key={x.analysisId}>
                <td>
                  {x.chemicalName ?? <span className="mono">{x.smiles.slice(0, 24)}</span>}
                  {x.molId ? (
                    <div className="mono" style={{ marginTop: 4 }}>
                      {x.molId}
                      {x.inTrainingSet ? " · 학습셋" : ""}
                    </div>
                  ) : null}
                </td>
                <td className="mono">{x.cas ?? "—"}</td>
                <td>
                  {x.actual ? (
                    <>
                      <span className={"bdg " + (x.actual === "Active" ? "b-high" : "b-low")}>
                        {x.actual}
                      </span>
                      {/* 어디서 온 값인가. 자동으로 붙은 참조표 값과
                          사람이 올린 값은 **무게가 다르다.** */}
                      <div className="mono" style={{ marginTop: 4 }}>
                        {x.actualSource === "submitted"
                          ? x.measuredBy.map(tierKo).join(" · ") || "제출"
                          : sourceKo(x.actualSource)}
                        {x.actualSource === "reference" && x.measuredCount != null
                          ? ` · ${x.measuredCount}종`
                          : ""}
                      </div>
                    </>
                  ) : <span className="t-dim">—</span>}
                </td>
                <td>
                  {x.withheld ? <span className="bdg b-hold">판정 보류</span> : (
                    <span className={"bdg " + (mModel(x) === "Active" ? "b-high" : "b-low")}>
                      {mModel(x)}
                    </span>
                  )}
                </td>
                <td className="num">{x.probability.toFixed(4)}</td>
                <td>
                  <span className={"bdg " + (x.ownerTier === "customer" ? "b-med" : "b-na")}>
                    {tierKo(x.ownerTier)}
                  </span>
                  <div className="mono" style={{ marginTop: 4 }}>
                    {x.createdAt.slice(0, 10)}
                  </div>
                </td>
                <td>
                  <Link className="btn btn-sm"
                        href={`/errors/why?smiles=${encodeURIComponent(x.smiles)}`
                               + `&t=${encodeURIComponent(x.chemicalName ?? x.cas ?? x.smiles)}`}>
                    분석 원인
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <table className="rt">
          <thead>
            <tr>
              <th style={{ width: "30%" }}>물질</th>
              <th style={{ width: "12%" }}>CAS</th>
              <th style={{ width: "10%" }}>ECHA</th>
              <th style={{ width: "10%" }}>모델</th>
              <th style={{ width: "10%" }}>확률</th>
              <th>구조 (SMILES)</th>
              <th style={{ width: "10%" }} />
            </tr>
          </thead>
          <tbody>
            {rPage.map((x) => (
              <tr key={x.smiles + x.cas}>
                <td>{x.substance ?? <span className="t-dim">—</span>}</td>
                <td className="mono">{x.cas ?? "—"}</td>
                <td>
                  <span className={"bdg " + (x.echa === "양성" ? "b-high" : "b-low")}>
                    {x.echa}
                  </span>
                </td>
                <td>
                  <span className={"bdg " + (x.model === "양성" ? "b-high" : "b-low")}>
                    {x.model}
                  </span>
                </td>
                <td className="num">{x.probability.toFixed(4)}</td>
                <td className="mono" style={{ wordBreak: "break-all" }}>{x.smiles}</td>
                <td>
                  <Link className="btn btn-sm"
                        href={`/errors/why?smiles=${encodeURIComponent(x.smiles)}`
                               + `&t=${encodeURIComponent(x.substance ?? x.cas ?? x.smiles)}`}>
                    분석 원인
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {pages > 1 ? (
        <div className="pager">
          <button className="btn btn-sm" disabled={cur === 1}
                  onClick={() => setPage(cur - 1)}>이전</button>
          <span className="mono" style={{ padding: "0 10px" }}>{cur} / {pages}</span>
          <button className="btn btn-sm" disabled={cur === pages}
                  onClick={() => setPage(cur + 1)}>다음</button>
        </div>
      ) : null}

    </>
  );
}
