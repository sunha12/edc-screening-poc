"use client";

/** 보고서 생성 · Screening Report / QPRF
 *
 * 모델 서비스가 HTML을 렌더하고 이 화면이 미리보기·다운로드·인쇄를 맡는다.
 * PDF는 브라우저 인쇄로 만든다. Streamlit판은 Edge headless를 호출했는데,
 * 서버에 Edge가 깔려 있어야 하고 실패해도 종료코드가 0이라 감지가 어려웠다.
 * 브라우저 인쇄는 그 의존성이 없고 사용자가 결과를 눈으로 확인한다.
 *
 * 보고서 재발급은 크레딧을 차감하지 않는다 (API /report).
 */
import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, type ReportFields, type SavedReport } from "@/lib/api";
import type { AnalysisItem, Assessment } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { GradeBadge, Note, PageTitle, Section } from "@/components/ui";

type Kind = "screening" | "qprf" | "qprf_endpoint";

/** endpoint별 QPRF 에서 고를 수 있는 7종. ER·AR 이 규제 검토의 두 축이라
 *  앞에 둔다 (켐토피아 2026-11-16 미팅). */
const ENDPOINTS = [
  "NR-ER", "NR-AR", "NR-ER-LBD", "NR-AR-LBD",
  "NR-Aromatase", "NR-AhR", "NR-PPAR-gamma",
] as const;

const KIND_INFO: Record<Kind, { title: string; unit: string; desc: string }> = {
  screening: {
    title: "Screening Report",
    unit: "물질 1개",
    desc: "전체 endpoint · 등급 · Risk Flag · 유사물질 · 불확실성. 자체 양식이며 판정한 모든 물질에 대해 생성합니다.",
  },
  qprf: {
    title: "QPRF",
    unit: "예측 1개",
    desc: "(주)켐토피아 한글 양식. OECD 5원칙에 대응하는 4대 섹션. 규제 제출용이므로 High 등급과 외부 제출 건에 한해 작성합니다.",
  },
  qprf_endpoint: {
    title: "endpoint별 QPRF",
    unit: "endpoint 1개",
    desc: "endpoint 하나를 주인공으로 하는 QPRF 입니다. 3장 예측결과가 그 endpoint 의 모델·임계값·성능으로 채워집니다. 적용범위(3.3)는 EDC Overall 기준 판정을 그대로 쓰며 문서에 그 사실을 적습니다.",
  },
};

const DEFAULT_ORG = "(주) 켐토피아";
const DEFAULT_ADDR = "서울 구로구 디지털로 33길 48 대륭포스트타워 7차";

export default function ReportPage() {
  const params = useParams<{ id: string }>();
  const id = Number(params.id);
  const { user, loading } = useAuth();

  const [item, setItem] = useState<AnalysisItem | null>(null);
  const [assess, setAssess] = useState<Assessment | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const [kind, setKind] = useState<Kind>("screening");
  const [endpoint, setEndpoint] = useState<string>("NR-ER");
  // 한 번에 만들 endpoint 들. 규제 검토가 먼저 보는 ER·AR 을 기본으로 둔다.
  const [picked, setPicked] = useState<string[]>(["NR-ER", "NR-AR"]);
  /** 내역에 남는 양식 이름. endpoint별 QPRF 는 endpoint 마다 다른 문서다. */
  const docKey = kind === "qprf_endpoint" ? `qprf:${endpoint}` : kind;
  const [f, setF] = useState<Omit<ReportFields, "kind">>({
    organization: DEFAULT_ORG,
    address: DEFAULT_ADDR,
    person: "",
    client: "",
    date: new Date().toISOString().slice(0, 10),
    regulatoryPurpose: "",
    conclusion: "",
  });

  // 전에 만들어 둔 문서 · **양식별로** 들고 있는다. Screening Report 와
  // QPRF 는 서로 다른 문서라 둘 다 있을 수 있고, 문서 종류를 바꾸면
  // 그 종류의 저장본으로 갈아 끼운다.
  const [savedByKind, setSavedByKind] =
    useState<Record<string, SavedReport>>({});
  // 방금 만든 양식. 그 자리에서 「이미 있습니다」라고 알릴 이유가 없다.
  const [fresh, setFresh] = useState<string | null>(null);
  const saved = fresh === docKey ? null : savedByKind[docKey] ?? null;
  const [html, setHtml] = useState<string | null>(null);
  const [filename, setFilename] = useState("report");
  const [busy, setBusy] = useState(false);
  // PDF 변환은 서버가 브라우저를 띄워 뽑으므로 생성과 따로 표시한다.
  const [pdfBusy, setPdfBusy] = useState(false);
  // 미리보기는 **모달로 띄운다.** 양식이 A4 비례라 본문 폭에 끼워 넣으면
  // 글씨가 작아져 읽히지 않는다.
  const [preview, setPreview] = useState(false);
  const frame = useRef<HTMLIFrameElement | null>(null);

  useEffect(() => {
    if (!user || !Number.isFinite(id)) return;
    api.reopen(id)
      .then((r) => {
        setItem(r.item);
        setAssess(r.assessment);
        // 작성자 이름은 로그인 계정 이름을 기본값으로 채운다
        setF((p) => ({ ...p, person: p.person || user.name }));
      })
      .catch((e: unknown) =>
        setErr(e instanceof ApiError ? e.message : "판정 기록을 불러올 수 없습니다."));

    // 이미 만든 보고서가 있으면 그때 채운 칸까지 그대로 되살린다.
    api.reportDocument(id)
      .then((r) => {
        const docs = r.documents ?? [];
        if (!docs.length) return;
        setSavedByKind(Object.fromEntries(docs.map((d) => [d.kind, d])));
        const d = docs[0];
        // 'qprf:NR-ER' 처럼 endpoint 가 붙은 키면 둘로 나눠 세운다.
        const k = String(d.kind ?? "screening");
        if (k.startsWith("qprf:")) {
          setKind("qprf_endpoint");
          setEndpoint(k.slice(5));
          setPicked((prev) => (prev.includes(k.slice(5)) ? prev : [...prev, k.slice(5)]));
        } else if (k in KIND_INFO) {
          setKind(k as Kind);
        }
        setHtml(d.html);
        setFilename(d.filename);
        if (d.fields) {
          setF((p) => ({
            ...p,
            ...Object.fromEntries(
              Object.entries(d.fields!).filter(([, v]) => v != null && v !== ""),
            ),
          }));
        }
      })
      .catch(() => { /* 저장본이 없어도 새로 만들면 된다 */ });
  }, [user, id]);

  const build = useCallback(async () => {
    if (!item) return;
    setErr(null);
    setBusy(true);
    try {
      const r = await api.report({
        query: item.smiles,
        inputType: "smiles",
        knownCas: item.cas,
        knownName: item.name,
        lookup: false,
        kind,
        ...(kind === "qprf_endpoint" ? { endpoint } : {}),
        // 보고서 요청 내역에 산출을 기록하려면 어느 판정인지 알려야 한다.
        analysisId: item.id,
        ...f,
      });
      setHtml(r.html);
      setFilename(r.filename);
      // 방금 만든 것이 곧 그 양식의 저장본이다 — 다른 양식을 보고
      // 돌아와도 다시 뽑지 않아도 된다.
      setSavedByKind((p) => ({
        ...p,
        [docKey]: {
          html: r.html, filename: r.filename, kind: docKey,
          generatedAt: new Date().toISOString().slice(0, 19),
          generatorName: user?.name ?? null,
          fields: f,
        },
      }));
      setFresh(docKey);
      setPreview(true);
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "보고서를 생성할 수 없습니다.");
      setHtml(null);
    } finally {
      setBusy(false);
    }
  }, [item, kind, endpoint, docKey, f, user]);

  /** 고른 endpoint 를 차례로 만든다. 하나가 실패해도 나머지는 계속한다. */
  const buildMany = useCallback(async () => {
    if (!item || !picked.length) return;
    setErr(null);
    setBusy(true);
    const made: Record<string, SavedReport> = {};
    const failed: string[] = [];
    for (const ep of picked) {
      try {
        const r = await api.report({
          query: item.smiles, inputType: "smiles",
          knownCas: item.cas, knownName: item.name, lookup: false,
          kind: "qprf_endpoint", endpoint: ep,
          analysisId: item.id, ...f,
        });
        made[`qprf:${ep}`] = {
          html: r.html, filename: r.filename, kind: `qprf:${ep}`,
          generatedAt: new Date().toISOString(),
          generatorName: user?.name ?? null, fields: f,
        };
      } catch {
        failed.push(ep);
      }
    }
    setSavedByKind((prev) => ({ ...prev, ...made }));
    const first = picked.find((e) => made[`qprf:${e}`]);
    if (first) {
      setEndpoint(first);
      setFresh(`qprf:${first}`);
      setHtml(made[`qprf:${first}`].html);
      setFilename(made[`qprf:${first}`].filename);
    }
    if (failed.length) setErr(`만들지 못한 endpoint · ${failed.join(", ")}`);
    setBusy(false);
  }, [item, picked, f, user]);

  if (loading) return <div className="center"><span className="spin" /> 확인 중</div>;
  if (!user) {
    return (
      <>
        <PageTitle eyebrow="보고서" title="보고서 생성" sub="로그인이 필요합니다" />
        <Link href="/login" className="btn btn-p">로그인</Link>
      </>
    );
  }
  if (err && !item) {
    return (
      <>
        <PageTitle eyebrow="보고서" title="보고서 생성" sub="기록을 찾을 수 없습니다" />
        <div className="err">{err}</div>
        <Link href="/history" className="btn">분석 내역으로</Link>
      </>
    );
  }
  if (!item || !assess) {
    return <div className="center"><span className="spin" /> 판정 기록을 불러오는 중</div>;
  }

  /** 받은 파일을 그대로 저장한다. */
  function save(blob: Blob, name: string) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  }

  /** 보고서를 **PDF** 로 받는다. 변환은 서버가 한다.
   *
   * HTML 로 내려 주면 고객에게 그대로 보낼 수 없다. 브라우저 인쇄는 한
   * 번에 한 장뿐이라 여러 건을 받는 길도 없었다. 서버에서 헤드리스
   * Chromium 으로 뽑으므로 인쇄 대화상자에서 저장한 것과 같은 결과다.
   */
  async function downloadPdf(kinds: string[]) {
    if (!item || !kinds.length) return;
    setErr(null);
    setPdfBusy(true);
    try {
      const r = await api.reportPdf(item.id, kinds);
      save(r.blob, r.filename);
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "PDF 를 만들 수 없습니다.");
    } finally {
      setPdfBusy(false);
    }
  }

  function print() {
    const w = frame.current?.contentWindow;
    if (!w) return;
    w.focus();
    w.print();
  }

  // 저장본의 kind 는 DB 에서 온다. 모르는 값이어도 화면은 떠야 한다.
  const info = KIND_INFO[kind] ?? KIND_INFO.screening;
  const set = (k: keyof typeof f) => (
    e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>,
  ) => setF((p) => ({ ...p, [k]: e.target.value }));

  return (
    <>
      <PageTitle
        title="보고서 생성"
        sub="판정 결과를 제출 문서 양식으로 출력합니다"
      />

      {err ? <div className="err">{err}</div> : null}

      <div className="panel" style={{ display: "flex", gap: 18, alignItems: "center",
                                      flexWrap: "wrap" }}>
        <div>
          <div className="fl">대상 물질</div>
          <b style={{ fontSize: "var(--fs-body)" }}>{item.name ?? "명칭 미확인"}</b>
          <span className="mono" style={{ marginLeft: 8, fontSize: "var(--fs-sm)",
                                          color: "var(--muted)" }}>
            {item.cas ?? item.inchikey ?? item.smiles.slice(0, 28)}
          </span>
        </div>
        <div>
          <div className="fl">판정</div>
          <GradeBadge grade={item.grade} withheld={item.withheld} />
        </div>
        <div>
          <div className="fl">판정일시</div>
          <span style={{ fontSize: "var(--fs-body)" }}>
            {item.createdAt.slice(0, 16).replace("T", " ")}
          </span>
        </div>
        <div style={{ marginLeft: "auto" }}>
          <Link href={"/result/" + id} className="btn">판정 결과로</Link>
        </div>
      </div>

      {/* 만들어 둔 문서를 **양식마다 한 줄씩** 적는다. 둘 다 만들었으면
          두 줄이다 — 지금 고른 종류만 알리면 나머지 한 건은 만든 적이
          없는 것처럼 보인다. */}
      {Object.keys(savedByKind).sort().map((key) => {
        const d = savedByKind[key]!;
        const ep = key.startsWith("qprf:") ? key.slice(5) : null;
        const when = String(d.generatedAt ?? "").slice(0, 10);
        const title = ep
          ? `${KIND_INFO.qprf_endpoint.title} · ${ep}`
          : KIND_INFO[key as Kind]?.title ?? key;
        return (
          <div key={key} className="info"
               style={{ display: "flex", gap: 12, alignItems: "center",
                        flexWrap: "wrap", marginBottom: 6 }}>
            <span>
              <b>{title}</b>{when ? " · " + when : ""}
              {d.generatorName ? " · " + d.generatorName : ""} 작성
            </span>
            <button className="btn btn-sm btn-p" style={{ marginLeft: "auto" }}
                    onClick={() => {
                      if (ep) { setKind("qprf_endpoint"); setEndpoint(ep); }
                      else setKind(key as Kind);
                      setFresh(null);
                      setHtml(d.html);
                      setFilename(d.filename);
                      setPreview(true);
                    }}>
              보고서 확인
            </button>
          </div>
        );
      })}

      <Section label="문서 종류" />
      <div className="row">
        {(["screening", "qprf", "qprf_endpoint"] as Kind[]).map((k) => {
          const key = k === "qprf_endpoint" ? `qprf:${endpoint}` : k;
          return (
            <button
              key={k}
              className={"btn col" + (kind === k ? " btn-p" : "")}
              onClick={() => {
                setKind(k);
                if (key !== fresh) setFresh(null);
                // 그 양식의 저장본이 있으면 바로 열 수 있게 들고 온다.
                const d = savedByKind[key];
                setHtml(d?.html ?? null);
                setFilename(d?.filename ?? "report");
              }}
            >
              {KIND_INFO[k].title} · {KIND_INFO[k].unit}
              {savedByKind[key] ? <span className="bdg b-low">생성됨</span> : null}
            </button>
          );
        })}
      </div>
      {kind === "qprf_endpoint" ? (
        <>
          {/* 한 번에 한 endpoint 씩 만든다. 만든 문서는 endpoint 마다 따로
              남으므로 필요한 것만 골라 받으면 된다. */}
          <div className="row" style={{ flexWrap: "wrap", gap: 6, marginTop: 8 }}>
            {ENDPOINTS.map((e) => {
              const on = picked.includes(e);
              return (
                <button
                  key={e}
                  className={"btn btn-sm" + (on ? " btn-p" : "")}
                  onClick={() => {
                    setPicked((prev) =>
                      prev.includes(e) ? prev.filter((x) => x !== e) : [...prev, e]);
                    setEndpoint(e);
                    setFresh(null);
                    const d = savedByKind[`qprf:${e}`];
                    setHtml(d?.html ?? null);
                    setFilename(d?.filename ?? "report");
                  }}
                >
                  {on ? "✓ " : ""}{e}
                  {savedByKind[`qprf:${e}`]
                    ? <span className="bdg b-low">생성됨</span> : null}
                </button>
              );
            })}
          </div>
          <div className="row" style={{ gap: 8, marginTop: 8 }}>
            <button className="btn btn-p" disabled={busy || !picked.length}
                    onClick={() => void buildMany()}>
              {busy ? "만드는 중" : `선택한 ${picked.length}개 한 번에 만들기`}
            </button>
            <button className="btn"
                    onClick={() => void downloadPdf(
                      picked.filter((e) => savedByKind[`qprf:${e}`])
                            .map((e) => `qprf:${e}`))}
                    disabled={pdfBusy
                              || !picked.some((e) => savedByKind[`qprf:${e}`])}>
              {pdfBusy ? "PDF 만드는 중" : "만든 문서 PDF 로 받기"}
            </button>
          </div>
          <Note className="note-top">
            규제 검토에서는 <b>NR-ER</b> 과 <b>NR-AR</b> 을 먼저 보기 때문에 이 둘을
            미리 골라 두었습니다. 다른 endpoint 가 필요하면 함께 눌러 선택하시면
            되고, 선택한 만큼 한 번에 만들어집니다. 하나만 보시려면 해당
            endpoint 만 남겨 두고 만드시면 됩니다.
            <br />
            내려받기는 <b>PDF</b> 로 저장됩니다. 두 건 이상 고르셨으면 zip 하나로
            묶여 옵니다.
          </Note>
        </>
      ) : null}
      <Note>{info.desc}</Note>

      {kind === "qprf" && item.withheld ? (
        <div className="warn">
          <b>판정보류 물질입니다.</b> QPRF 3.2 예측값 칸에는 등급 대신 판정보류와
          그 사유가 들어갑니다. 규제 제출용으로는 적합하지 않으며, 적용범위를
          벗어난 사실을 기록해 두는 용도로만 쓰십시오.
        </div>
      ) : null}
      {kind === "qprf" && !item.withheld && item.grade
        && item.grade !== "High" ? (
        <Note>
          {item.grade} 등급입니다. QPRF는 High 등급과 외부 제출 건에 대해
          작성하기로 정했으므로 필요한 경우에만 생성하십시오.
        </Note>
      ) : null}

      <Section label="작성자 정보" hint="QPRF 4장 · Screening Report 머리글에 들어갑니다" />
      <div className="fstack">
      <div className="row">
        <div className="col">
          <label className="fl">작성 기관</label>
          <input className="fi" value={f.organization ?? ""} onChange={set("organization")} />
        </div>
        <div className="col">
          <label className="fl">작성자</label>
          <input className="fi" value={f.person ?? ""} onChange={set("person")} />
        </div>
        <div style={{ flex: "0 0 150px" }}>
          <label className="fl">작성일</label>
          <input className="fi" value={f.date ?? ""} onChange={set("date")} />
        </div>
      </div>
      <div className="row">
        <div className="col">
          <label className="fl">주소</label>
          <input className="fi" value={f.address ?? ""} onChange={set("address")} />
        </div>
        <div className="col">
          <label className="fl">의뢰 기관 · 선택</label>
          <input className="fi" value={f.client ?? ""} placeholder="미입력 시 생략"
                 onChange={set("client")} />
        </div>
      </div>
      <div className="row">
        <div className="col">
          <label className="fl">규제 목적 · 선택</label>
          <input className="fi" value={f.regulatoryPurpose ?? ""}
                 placeholder="화평법 등록 전 사전 스크리닝"
                 onChange={set("regulatoryPurpose")} />
        </div>
      </div>
      <div className="row">
        <div className="col">
          <label className="fl">
            검토자 결론 · 선택 — 모델 판정과 별개로 사람이 적는 칸입니다
          </label>
          <textarea className="fi" rows={3} value={f.conclusion ?? ""}
                    placeholder="비워 두면 모델 판정 근거만 기재됩니다"
                    onChange={set("conclusion")} />
        </div>
      </div>
      </div>

      <div className="row">
        <button className={"btn" + (saved ? "" : " btn-p")}
                onClick={() => void build()} disabled={busy}>
          {busy ? "생성 중" : html ? "다시 생성" : "보고서 생성"}
        </button>
        <button className={"btn" + (saved ? " btn-p" : "")}
                onClick={() => setPreview(true)} disabled={!html}>
          보고서 확인
        </button>
        <button className="btn" disabled={!html || pdfBusy}
                onClick={() => void downloadPdf([docKey])}>
          {pdfBusy ? "PDF 만드는 중" : "PDF 내려받기"}
        </button>
      </div>
      <Note>
        PDF 는 서버에서 만듭니다 — 차트 색과 여백이 양식에 적힌 대로 들어가므로
        따로 설정할 것이 없습니다. 인쇄는 종이로 바로 뽑을 때 쓰십시오.
      </Note>

      {!html ? (
        <div className="info" style={{ marginTop: 12 }}>
          문서 종류와 작성자 정보를 확인한 뒤 보고서를 생성하십시오.
        </div>
      ) : null}

      {/* 인쇄는 **모달 안 iframe** 을 가리킨다. 모달이 닫혀 있으면 그
          iframe 이 없으므로, 인쇄 단추도 모달 안에 둔다. */}
      {html && preview ? (
        <div className="pv-bd" role="dialog" aria-label="보고서 미리보기">
          <div className="pv">
            <div className="pv__top">
              <b>{info.title}</b>
              <span className="mono">{filename}.html</span>
              <span className="pv__sp" />
              <button className="btn btn-sm btn-p" disabled={pdfBusy}
                      onClick={() => void downloadPdf([docKey])}>
                {pdfBusy ? "만드는 중" : "PDF 내려받기"}
              </button>
              <button className="btn btn-sm" onClick={print}>인쇄</button>
              <button className="btn btn-sm" onClick={() => setPreview(false)}>닫기</button>
            </div>
            <iframe
              ref={frame}
              title="보고서 미리보기"
              srcDoc={html}
              className="pv__f"
            />
          </div>
        </div>
      ) : null}

      {assess.isDummy ? (
        <Note>
          현재 수치는 구조에서 파생한 임시값입니다. 학습된 모델을 연결하면 같은
          양식에 실제 예측값이 들어갑니다. 양식·문구·차트 배치는 확정 상태입니다.
        </Note>
      ) : null}
    </>
  );
}
