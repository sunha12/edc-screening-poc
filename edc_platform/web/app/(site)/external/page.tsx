"use client";

/** 외부자료 연계 · EPA CompTox(CTX) · ECHA
 *
 * 무엇을 하는 화면인가
 *   모델 밖에서 들여오는 자료를 **들여오고 상태를 보는** 자리다. 판정을
 *   돌리는 화면이 아니라, 판정이 참고하는 자료를 갈아 넣는 화면이다.
 *
 * 두 자료의 성격이 다르다 · **그래서 탭으로 가른다.**
 *   EPA CompTox  API 로 그때그때 조회한다. 볼거리는 「키가 살아 있나」다.
 *   ECHA         공개 API 가 없어 **사람이 받아 적는다.** 엑셀로 올린다.
 *                볼거리는 「언제 적은 자료냐」와 되돌릴 자리다.
 *   한 화면에 세로로 늘어놓으면 지금 무엇을 하러 왔는지가 흐려진다.
 *   손이 가는 일이 자료마다 다르므로 탭이 맞다.
 *
 * 연계 상태는 **탭 밖, 제목 바로 아래**에 둔다. 탭을 바꿔도 계속 보여야
 * 하는 값이다 — 키를 고치러 들어온 사람도 ECHA 표가 언제 갱신됐는지를
 * 같이 봐야 하고, 자료를 올리러 들어온 사람도 키가 등록돼 있는지를
 * 먼저 알아야 한다(구조 조회가 그 키를 쓴다).
 *
 * 올리면 **통째로 바뀐다.** 일부만 더하는 방식이 아니다. 손으로 모은
 * 자료라 잘못 올리면 되돌릴 길이 없으므로, 올리기 전에 확인을 받고
 * 바꾸기 전에 백업을 남긴다. 백업은 ECHA 탭에서 되돌릴 수 있다.
 *
 * 훅은 전부 early return 위에 둔다. 로그인·권한으로 먼저 빠져나가는
 * 화면이라, 훅이 아래에 섞이면 그 분기에서 훅 수가 달라져 화면 전체가
 * 죽는다.
 */
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { CtxCheck, EchaIngest, ExternalStatus } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import { Figures, Note, PageTitle, Section } from "@/components/ui";

/** 탭 · 자료가 둘이고 손이 가는 일이 서로 다르다.
 *  규제 대조 화면과 같은 방식으로 `.btn` 을 쓴다. */
type Tab = "EPA CompTox" | "ECHA";
const TABS: Tab[] = ["EPA CompTox", "ECHA"];

/** 인체건강 결론의 한글 이름. 모델 서비스가 같은 표를 상태에 실어
 *  보내지만, 자료가 없을 때도 범례는 보여야 하므로 여기에도 둔다. */
const LABEL_KO: Record<string, string> = {
  ED_HH: "내분비계 교란물질로 판정",
  not_ED: "교란물질이 아님",
  inconclusive: "결론 전",
};

/** 올린 파일 한도. 양식은 44행 남짓이라 여유가 크다. */
const MAX_BYTES = 5 * 1024 * 1024;

const kb = (n: number) =>
  n >= 1024 * 1024 ? (n / 1024 / 1024).toFixed(1) + "MB" : Math.round(n / 1024) + "KB";

/** 받은 파일을 그대로 저장한다. 보고서 화면과 같은 방식이다. */
function save(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

export default function ExternalPage() {
  const { user, loading } = useAuth();

  const [st, setSt] = useState<ExternalStatus | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("EPA CompTox");

  // API 키
  const [keyEdit, setKeyEdit] = useState(false);
  const [keyVal, setKeyVal] = useState("");
  const [keyBusy, setKeyBusy] = useState(false);
  const [check, setCheck] = useState<CtxCheck | null>(null);

  // ECHA 등록
  const [file, setFile] = useState<File | null>(null);
  const [confirmUp, setConfirmUp] = useState(false);
  const [upBusy, setUpBusy] = useState(false);
  const [report, setReport] = useState<EchaIngest | null>(null);
  const [upErr, setUpErr] = useState<string | null>(null);

  // 백업 되돌리기
  const [resName, setResName] = useState<string | null>(null);
  const [resBusy, setResBusy] = useState(false);
  const [resMsg, setResMsg] = useState<string | null>(null);

  const load = useCallback(() => {
    api.externalStatus().then(setSt).catch((e: unknown) =>
      setErr(e instanceof ApiError ? e.message : "연계 상태를 불러올 수 없습니다."));
  }, []);

  useEffect(() => { if (user) load(); }, [user, load]);

  /** 키를 저장하고 **바로 점검한** 결과를 보여 준다. 저장만 하고
   *  끝내면 틀린 키를 넣어 두고도 알 수 없다. */
  async function saveKey() {
    const v = keyVal.trim();
    if (!v) return;
    setKeyBusy(true);
    setCheck(null);
    try {
      const r = await api.externalCtxKey(v);
      setSt(r.status);
      setCheck(r.check);
      setKeyEdit(false);
      setKeyVal("");                   // 화면에 원문을 남기지 않는다
    } catch (e) {
      setCheck({ ok: false, message: e instanceof ApiError ? e.message : "저장할 수 없습니다." });
    } finally {
      setKeyBusy(false);
    }
  }

  async function testKey() {
    setKeyBusy(true);
    setCheck(null);
    try {
      setCheck(await api.externalCtxTest());
    } catch (e) {
      setCheck({ ok: false, message: e instanceof ApiError ? e.message : "점검할 수 없습니다." });
    } finally {
      setKeyBusy(false);
    }
  }

  async function downloadTemplate() {
    try {
      const { blob, filename } = await api.externalTemplate();
      // 이름은 백분율 인코딩되어 온다 — HTTP 헤더에 한글을 실을 수 없다.
      let name = filename;
      try { name = decodeURIComponent(filename); } catch { /* 그대로 쓴다 */ }
      save(blob, name);
    } catch (e) {
      setUpErr(e instanceof ApiError ? e.message : "양식을 받을 수 없습니다.");
    }
  }

  async function upload() {
    if (!file) return;
    setUpBusy(true);
    setUpErr(null);
    setReport(null);
    try {
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let bin = "";
      // 큰 배열을 한 번에 넘기면 인자 수 제한에 걸린다. 잘라서 붙인다.
      for (let i = 0; i < bytes.length; i += 0x8000) {
        bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
      }
      const r = await api.externalEcha({
        filename: file.name, dataBase64: btoa(bin),
      });
      setReport(r.report);
      setSt(r.status);
      setFile(null);
      setConfirmUp(false);
    } catch (e) {
      setUpErr(e instanceof ApiError ? e.message : "등록에 실패했습니다.");
    } finally {
      setUpBusy(false);
    }
  }

  async function restore(name: string) {
    setResBusy(true);
    setResMsg(null);
    try {
      const r = await api.externalEchaRestore(name);
      setSt(r.status);
      setReport(null);
      setResMsg(`${name} 으로 되돌렸습니다.`);
    } catch (e) {
      setResMsg(e instanceof ApiError ? e.message : "되돌릴 수 없습니다.");
    } finally {
      setResBusy(false);
      setResName(null);
    }
  }

  if (loading) return <div className="center"><span className="spin" /> 확인 중</div>;

  if (!user) {
    return (
      <>
        <PageTitle title="외부자료 연계" sub="로그인이 필요합니다" />
        <Link href="/login" className="btn btn-p">로그인</Link>
      </>
    );
  }

  const echa = st?.echa;
  const backups = st?.backups ?? [];
  const labels = Object.keys(LABEL_KO);

  return (
    <>
      <PageTitle
        eyebrow="External Data"
        title="외부자료 연계"
        sub="모델 밖에서 들여오는 자료를 등록하고 상태를 봅니다"
      />

      {err ? <div className="err">{err}</div> : null}

      {/* ── 현재 연계 상태 · **탭 밖**에 둔다 ──────────────────
          어느 탭에 있든 「지금 무엇이 연결돼 있고 자료가 언제 것이냐」는
          같이 보여야 한다. 모델 진단 화면 위쪽과 같은 숫자 카드다. */}
      <Section label="현재 연계 상태" />
      {/* 받아오기 전에는 숫자를 띄우지 않는다. 0 을 먼저 보여 주면
          자료가 없다는 뜻으로 읽힌다. */}
      {st ? (
        <Figures items={[
          {
            t: "ECHA 표", v: `${echa?.rows ?? 0}행`,
            n: echa?.updatedAt ? `갱신 ${echa.updatedAt}` : "자료 없음",
          },
          {
            t: "구조가 있는 행", v: String(echa?.withStructure ?? 0),
            n: "모델 대조 가능 건수",
          },
          {
            t: "CTX API 키", v: st.ctx.hasKey ? "등록됨" : "없음",
            n: st.ctx.hasKey ? st.ctx.keyMasked : "EPA 탭에서 등록",
          },
          {
            // **무엇을 받는 자료인지**는 받았든 아니든 늘 적는다. 상태만
            // 적어 두면 이 칸이 무슨 자료인지 알 수 없다.
            t: "EPA ER·AR 어세이",
            v: "EPA API",
            n: st.epa.builtAt
              ? `ER ${st.epa.assays?.er ?? 8} · AR ${st.epa.assays?.ar ?? 6} · 물질 ${(st.epa.rows ?? 0).toLocaleString()}건 · ${st.epa.builtAt} 수신`
              : "ER 8 · AR 6 · 작용제와 길항제 · 월 1회 갱신",
          },
        ]} />
      ) : !err ? (
        <div className="center"><span className="spin" /> 불러오는 중</div>
      ) : null}

      {/* ── 탭 · 자료별로 손이 가는 일이 다르다 ─────────────────
          서류철 꼴이다. 고른 탭이 아래 상자와 한 장으로 이어진다. */}
      <div className="ftabs" role="tablist" aria-label="외부자료">
        {TABS.map((t) => (
          <button key={t} type="button" role="tab" className="ftab"
                  aria-selected={tab === t} onClick={() => setTab(t)}>
            {t}
            {/* 탭에는 **기관 이름**을 적는다. 건수나 키 상태는 상태가지
                자료의 정체가 아니라, 탭만 봐서는 무엇인지 알 수 없다. */}
            <small>{t === "ECHA" ? "유럽 화학물질청" : "미국 환경보호청"}</small>
          </button>
        ))}
      </div>

      <div className="fbody" role="tabpanel">
      {tab === "EPA CompTox" ? (
        <>
          {/* ── EPA · 자료 설명 ───────────────────────────────── */}
          <Section label="자료 개요" />
          <div className="panel">
            <p className="t-label">EPA CompTox Chemicals Dashboard · CTX API</p>
            <p className="t-body">
              미국 환경보호청(EPA)의 화학물질 자료집입니다. 약 90만 건에 대해
              식별자(DTXSID·CAS·InChIKey)와 구조, ToxCast·Tox21 생물활성 요약,
              유전독성 요약, 목록 소속 정보를 제공합니다. 내분비 관련 목록은
              EDSP Universe of Chemicals, ERMODEL(Estrogen Receptor 통합경로 모델),
              Androgen Receptor 참조물질, CERAPP, COMPARA 입니다.
              프로그램 조회에는 EPA 발급 API 키가 필요합니다.
            </p>
            <Note>
              조회 주소 · <span className="mono">{st?.ctx.base ?? "—"}</span>
              <br />
              ER·AR 어세이 결과는 <b>월 1회</b> 자동 수신 · 서버 저장.
              ToxCast 자료는 해마다 한 번 변경됨.
            </Note>
          </div>

          {/* ── EPA · 사용 목적 ───────────────────────────────── */}
          <Section label="연계 지점" />
          <table className="rt">
            <thead>
              <tr>
                <th style={{ width: "26%" }}>자료</th>
                <th style={{ width: "26%" }}>연계 화면</th>
                <th>내용</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>ER·AR 어세이 결과</td>
                <td>판정 결과 · 규제기관 평가</td>
                <td>
                  Tox21 의 ER·AR 어세이 14종에서 그 물질이 활성으로 나왔는지
                  보여 줍니다. 작용제(Agonist)와 길항제(Antagonist)가 나뉘어
                  있습니다. <b>월 1회 자동으로 다시 받아 저장합니다.</b>
                </td>
              </tr>
              <tr>
                <td>EPA CTX API</td>
                <td>ECHA 자료 등록</td>
                <td>
                  ECHA 자료 등록 시 <b>CAS 로 구조(SMILES)를 조회</b>합니다.
                  구조에서 InChIKey 를 만들어 Tox21 참조표와 대조해 실측 라벨을
                  붙입니다. 키가 없으면 구조가 붙지 않습니다.
                </td>
              </tr>
            </tbody>
          </table>

          {/* ── EPA · API 키 ─────────────────────────────────── */}
          <Section label="API 키" hint="EPA CompTox · CTX" />
          <div className="panel">
            {!keyEdit ? (
              <>
                <div className="row" style={{ gap: 10, flexWrap: "wrap", alignItems: "center" }}>
                  <span className={"bdg " + (st?.ctx.hasKey ? "b-low" : "b-na")}>
                    {st?.ctx.hasKey ? "등록됨" : "등록되지 않음"}
                  </span>
                  <span className="mono">{st?.ctx.keyMasked || "—"}</span>
                  <button className="btn btn-sm" type="button"
                          onClick={() => { setKeyEdit(true); setCheck(null); }}>
                    키 수정
                  </button>
                  <button className="btn btn-sm" type="button"
                          disabled={keyBusy || !st?.ctx.hasKey}
                          onClick={() => void testKey()}>
                    {keyBusy ? <span className="spin" /> : "지금 점검"}
                  </button>
                </div>
              </>
            ) : (
              <>
                <div className="field">
                  <label className="fl" htmlFor="ctxkey">새 API 키</label>
                  <input id="ctxkey" className="fi" type="password"
                         autoComplete="off" value={keyVal}
                         placeholder="EPA 가 발급한 키를 붙여 넣으십시오"
                         onChange={(e) => setKeyVal(e.target.value)} />
                </div>
                <div className="row" style={{ gap: 8 }}>
                  <button className="btn btn-p btn-sm" type="button"
                          disabled={keyBusy || keyVal.trim().length < 8}
                          onClick={() => void saveKey()}>
                    {keyBusy ? <span className="spin" /> : "저장하고 점검"}
                  </button>
                  <button className="btn btn-sm" type="button" disabled={keyBusy}
                          onClick={() => { setKeyEdit(false); setKeyVal(""); }}>
                    취소
                  </button>
                </div>
                <Note>저장 직후 한 번 조회해 키가 유효한지 확인합니다.</Note>
              </>
            )}
            {check ? (
              <div className={check.ok ? "ok" : "err"} style={{ marginTop: 14, marginBottom: 0 }}>
                {check.message}
              </div>
            ) : null}
          </div>
        </>
      ) : (
        <>
          {/* ── ECHA · 자료 설명 ─────────────────────────────── */}
          <Section label="자료 개요" />
          <div className="panel">
            <p className="t-label">ECHA · Endocrine disruptor assessment</p>
            <p className="t-body">
              유럽 화학물질청(ECHA)의 내분비계 교란 평가 목록입니다. 물질마다
              인체건강 결론(교란물질로 판정 · 교란물질이 아님 · 결론 전),
              환경 교란 우려 여부, 결론에 이른 평가 건수가 들어 있습니다.
              규제기관이 자료 전체를 검토해 내린 결론으로, 세포 시험값인
              Tox21 라벨과 성격이 다릅니다.
            </p>
          </div>

          {/* ── ECHA · 사용 목적 ─────────────────────────────── */}
          <Section label="연계 지점" />
          <table className="rt">
            <thead>
              <tr>
                <th style={{ width: "26%" }}>자료</th>
                <th style={{ width: "26%" }}>연계 화면</th>
                <th>내용</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>ECHA 평가 결론</td>
                <td>모델 진단 · ECHA 규제 결론</td>
                <td>
                  학습 라벨(Tox21 in vitro)과 <b>축이 다른 외부 검증 자료</b>로
                  모델 판정과 대조합니다. 같은 축으로 재면 학습 자료를 다시
                  재는 셈이 됩니다.
                </td>
              </tr>
              <tr>
                <td>ECHA 평가 결론</td>
                <td>판정 결과 · 규제기관 평가</td>
                <td>
                  조회 물질이 목록에 있으면 ECHA 결론을 함께 표시합니다. 목록에
                  없으면 비워 둡니다. 「없음」을 음성으로 쓰지 않습니다.
                </td>
              </tr>
            </tbody>
          </table>

          {/* ── ECHA · 인체건강 결론 분포 ────────────────────── */}
          <Section label="등록 현황" />
          <table className="rt">
            <thead>
              <tr>
                <th style={{ width: "22%" }}>결론</th>
                <th style={{ width: "44%" }}>내용</th>
                <th className="num">건수</th>
              </tr>
            </thead>
            <tbody>
              {labels.map((k) => (
                <tr key={k}>
                  <td className="mono">{k}</td>
                  <td>{st?.labels?.[k] ?? LABEL_KO[k]}</td>
                  <td className="num">{echa?.byLabel?.[k] ?? 0}</td>
                </tr>
              ))}
              <tr>
                <td className="mono">ENV_ED</td>
                <td>환경 교란 우려가 있다고 본 건</td>
                <td className="num">{echa?.envED ?? 0}</td>
              </tr>
            </tbody>
          </table>

          {/* ── ECHA · 자료 등록 ─────────────────────────────── */}
          <Section label="자료 등록" hint="양식에 옮겨 적어 올립니다" />
          <div className="panel">
            <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
              <button className="btn btn-sm" type="button"
                      onClick={() => void downloadTemplate()}>
                작성 양식 받기 (xlsx)
              </button>
            </div>
            <Note>
              양식에 직접 적는 칸은 {st?.columns.filled.length ?? 8}개입니다 ·{" "}
              <span className="mono">{(st?.columns.filled ?? []).join(" · ")}</span>
              {". "}
              나머지 {st?.columns.derived.length ?? 16}개 칸(구조 · InChIKey ·
              Tox21 실측 라벨)은 등록 시 자동으로 채워집니다.
            </Note>

            <div className="field" style={{ marginTop: 18, marginBottom: 0 }}>
              <label className="fl" htmlFor="echafile">작성 파일 (xlsx · csv)</label>
              <input id="echafile" className="fi" type="file"
                     accept=".xlsx,.xlsm,.csv"
                     onChange={(e) => {
                       const f = e.target.files?.[0] ?? null;
                       setReport(null);
                       setConfirmUp(false);
                       if (f && f.size > MAX_BYTES) {
                         setUpErr(`파일이 ${kb(MAX_BYTES)} 를 넘습니다 (${kb(f.size)}).`);
                         setFile(null);
                         return;
                       }
                       setUpErr(null);
                       setFile(f);
                     }} />
            </div>

            {file ? (
              <>
                <div className="warn" style={{ marginTop: 14 }}>
                  <b>기존 자료를 통째로 교체합니다.</b> 현재 {echa?.rows ?? 0}행이
                  올린 파일의 내용으로 대체됩니다. 추가가 아닙니다. 교체 전
                  자동으로 백업하며 아래 <b>백업 이력</b>에서 되돌릴 수 있습니다.
                </div>
                <div className="field" style={{ marginBottom: 14 }}>
                  <label style={{ fontSize: "var(--fs-sm)", display: "flex", gap: 7, alignItems: "flex-start" }}>
                    <input type="checkbox" checked={confirmUp}
                           onChange={(e) => setConfirmUp(e.target.checked)} />
                    <span>
                      <span className="mono">{file.name}</span> ({kb(file.size)}) 로
                      기존 자료를 교체합니다.
                    </span>
                  </label>
                </div>
                <div className="row" style={{ gap: 8 }}>
                  <button className="btn btn-p btn-sm" type="button"
                          disabled={upBusy || !confirmUp}
                          onClick={() => void upload()}>
                    {upBusy ? <span className="spin" /> : "교체하고 등록"}
                  </button>
                  <button className="btn btn-sm" type="button" disabled={upBusy}
                          onClick={() => { setFile(null); setConfirmUp(false); }}>
                    취소
                  </button>
                </div>
                {upBusy ? (
                  <Note>
                    CAS 를 한 건씩 조회합니다. 행 수에 따라 1분 넘게 걸릴 수
                    있습니다.
                  </Note>
                ) : null}
              </>
            ) : null}

            {upErr ? <div className="err" style={{ marginTop: 14, marginBottom: 0 }}>{upErr}</div> : null}

            {report ? (
              <div style={{ marginTop: 18 }}>
                <div className="ok">
                  {report.rows}행을 등록했습니다.
                  {report.backup ? <> 이전 자료는 <span className="mono">{report.backup}</span> 로 백업했습니다.</> : null}
                </div>
                <Figures items={[
                  { t: "등록 행수", v: String(report.rows) },
                  {
                    t: "구조 찾음", v: String(report.structureFound),
                    n: `못 찾음 ${report.structureMissing}건`,
                  },
                  {
                    t: "Tox21 대조", v: String(report.tox21Matched),
                    n: "실측 라벨을 붙인 건수",
                  },
                  {
                    t: "구조 조회", v: report.usedCtx ? "CTX 사용" : "키 없음",
                    n: report.usedCtx ? "CAS → EPA CompTox" : "올린 구조만 사용",
                  },
                ]} />
                <table className="rt" style={{ marginTop: 12 }}>
                  <thead>
                    <tr>
                      <th style={{ width: "22%" }}>결론</th>
                      <th style={{ width: "44%" }}>내용</th>
                      <th className="num">건수</th>
                    </tr>
                  </thead>
                  <tbody>
                    {labels.map((k) => (
                      <tr key={k}>
                        <td className="mono">{k}</td>
                        <td>{LABEL_KO[k]}</td>
                        <td className="num">{report.byLabel?.[k] ?? 0}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {report.missingNames.length ? (
                  <>
                    <Note>구조를 찾지 못한 물질 · 혼합물·추출물·무기염은 구조가 하나로 정해지지 않습니다.</Note>
                    <div className="chips">
                      {report.missingNames.map((n) => (
                        <span key={n} title={n}>{n.length > 44 ? n.slice(0, 44) + "…" : n}</span>
                      ))}
                    </div>
                  </>
                ) : null}
              </div>
            ) : null}
          </div>

          {/* ── ECHA · 백업과 되돌리기 ───────────────────────── */}
          <Section label="백업 이력" hint="최근 5개" />
          {resMsg ? <div className="info">{resMsg}</div> : null}
          {backups.length ? (
            <table className="rt">
              <thead>
                <tr>
                  <th>백업 파일</th>
                  <th style={{ width: "18%" }} />
                </tr>
              </thead>
              <tbody>
                {backups.map((b) => (
                  <tr key={b}>
                    <td className="mono">{b}</td>
                    <td>
                      <button className="btn btn-sm" type="button"
                              disabled={resBusy}
                              onClick={() => setResName(b)}>
                        되돌리기
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="info">백업이 없습니다. 자료를 등록하면 생깁니다.</div>
          )}
        </>
      )}
      </div>

      {/* 되돌리기 확인 · 자료가 다시 통째로 바뀌므로 한 번 묻는다. */}
      {resName ? (
        <div className="modal-bd" onMouseDown={(e) => {
          if (e.target === e.currentTarget) setResName(null);
        }}>
          <div className="modal" role="dialog" aria-label="백업 되돌리기">
            <p className="modal__t">이 백업으로 되돌립니까</p>
            <p className="modal__p">
              <span className="mono">{resName}</span> 의 내용으로 지금 표
              {echa?.rows ? ` ${echa.rows}행` : ""}을 통째로 바꿉니다. 되돌리기
              직전 상태도 백업으로 남깁니다.
            </p>
            <div className="modal-btns">
              <button className="btn" type="button" disabled={resBusy}
                      onClick={() => setResName(null)}>취소</button>
              <button className="btn btn-p" type="button" disabled={resBusy}
                      onClick={() => void restore(resName)}>
                {resBusy ? <span className="spin" /> : "되돌리기"}
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </>
  );
}
