"use client";

/** 물질 등록 · 물질 입력 → 구조 확인 → 판정 실행
 *
 * 입력 방식을 골라야 해당 입력칸이 나타나는 방식은, 무엇을 넣을 수 있는지
 * 한 번에 보이지 않았다. ProtoPRED처럼 왼쪽에 입력 방법을 모두 펼쳐 두고
 * 오른쪽에 편집기를 항상 띄운다. 그린 구조는 SMILES 칸으로 가져와 눈으로
 * 확인하고 고칠 수 있게 한다.
 *
 * 구조 확인과 판정 실행은 계속 분리한다. 잘못된 SMILES로 판정을 돌리는 것을
 * 막기 위한 것이고, 구조 확인은 크레딧을 쓰지 않는다.
 *
 * 확인 결과는 **모달**로 띄운다. 페이지 아래에 펼쳐 두면 입력칸에서 멀어져
 * 비교가 어렵고, 그 아래에 놓인 Endpoint 선택과 판정 실행까지 밀려 내려가
 * 「무엇을 더 해야 하는지」가 화면 밖으로 나간다. 닫으면 바로 아래가
 * Endpoint 선택 → 판정 실행이다.
 */
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { api, ApiError, assessmentKey, type IdentifyReq } from "@/lib/api";
import type { Identity } from "@/lib/types";
import { useAuth } from "@/components/AuthProvider";
import StructureEditor from "@/components/StructureEditor";
import { Note, PageTitle, Section, Structure } from "@/components/ui";

const NR5 = ["NR-ER", "NR-AR", "NR-Aromatase", "NR-AhR", "NR-PPAR-gamma"];
const LBD = ["NR-ER-LBD", "NR-AR-LBD"];

/** MOL 파일 업로드는 뺐다. 규제 컨설팅 흐름에서 .mol 파일이 손에 들어오는
 *  경우가 드물고, 같은 목적(신규·미등록 물질)은 구조 그리기가 덮는다. */
type Mode = "smiles" | "name" | "draw";

/** 점검·시연용 빠른 입력.
 *
 * 비스페놀A 하나만 둔다. 발표에서 쓰는 물질이고, 네 방법 모두 통과해
 * 등급 High 로 나온다 — 실제로 돌려 확인했다.
 *
 * 적용범위 **밖** 사례(BDE-209)는 뺐다. 시연에서 보여 줄 일이 없는데
 * 버튼으로 남아 있으면 잘못 눌릴 자리만 된다. 되살리려면 아래를 쓴다.
 *   { name: "BDE-209", note: "적용범위 밖 · 판정 보류",
 *     smiles: "Brc1c(Br)c(Br)c(-c2c(Br)c(Br)c(Br)c(Br)c2Br)c(Br)c1Br" }
 */
const SAMPLES = [
  {
    name: "비스페놀A",
    note: "적용범위 내 · High",
    smiles: "CC(C)(c1ccc(O)cc1)c1ccc(O)cc1",
  },
];

export default function AssessPage() {
  const router = useRouter();
  const { user, loading, setUser } = useAuth();

  const [mode, setMode] = useState<Mode>("name");
  const [smiles, setSmiles] = useState("");
  const [nameQuery, setNameQuery] = useState("");
  const [drawn, setDrawn] = useState<string | null>(null);

  const [req, setReq] = useState<IdentifyReq | null>(null);
  const [ident, setIdent] = useState<Identity | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [showId, setShowId] = useState(false);
  const [checking, setChecking] = useState(false);
  const [running, setRunning] = useState(false);
  const [nr, setNr] = useState<string[]>(NR5);
  const [lbd, setLbd] = useState<string[]>(LBD);

  const check = useCallback(async (r: IdentifyReq) => {
    setErr(null);
    setIdent(null);
    setChecking(true);
    setReq(r);
    try {
      setIdent(await api.identify(r));
      setShowId(true);
    } catch (e) {
      const msg = e instanceof ApiError ? e.message : "물질을 인식할 수 없습니다.";
      // 이름 조회가 빈손으로 왔을 때 「등록되지 않은 물질」이라고만 적으면
      // **물질이 없다**는 뜻으로 읽힌다. 대개는 철자이거나 칸을 잘못 고른
      // 것이므로 무엇을 해 볼지 같이 적는다.
      setErr(r.inputType === "name" && msg.includes("PubChem")
        ? `${msg}. 철자를 확인하시거나, 구조식을 알고 계시면 아래 SMILES 칸에 넣어 보십시오.`
        : msg);
    } finally {
      setChecking(false);
    }
  }, []);

  useEffect(() => {
    if (!showId) return;
    function esc(e: KeyboardEvent) {
      if (e.key === "Escape") setShowId(false);
    }
    document.addEventListener("keydown", esc);
    return () => document.removeEventListener("keydown", esc);
  }, [showId]);

  if (loading) return <div className="center"><span className="spin" /> 확인 중</div>;

  if (!user) {
    return (
      <>
        <PageTitle eyebrow="물질 등록" title="물질 등록" sub="물질 판정은 로그인이 필요합니다" />
        <div className="info">
          물질 판정은 로그인 후 이용하십시오.
        </div>
        <div className="row">
          <Link href="/login" className="btn btn-p">로그인 · 회원가입</Link>
          <Link href="/" className="btn">서비스 소개 보기</Link>
        </div>
      </>
    );
  }

  /** 고른 방식에 맞는 요청을 만든다. 채워지지 않았으면 null.
   *
   * **CAS·물질명 칸에 SMILES 를 붙여넣는 일이 잦다.** 맨 위에 있고 기본값
   * 이라 거기부터 누르게 된다. 그대로 PubChem 이름 조회로 보내면
   * 「PubChem에 등록되지 않은 물질입니다」가 떠서, 사용자는 **물질이
   * 없다고** 읽는다. 실제로는 칸을 잘못 고른 것뿐이다.
   * 그래서 SMILES 로 보이면 SMILES 로 보낸다.
   */
  function buildRequest(): IdentifyReq | null {
    if (mode === "name") {
      const q = nameQuery.trim();
      if (!q) return null;
      if (/^\d{2,7}-\d{2}-\d$/.test(q)) {
        return { query: q, inputType: "cas", lookup: true };
      }
      if (looksLikeSmiles(q)) {
        return { query: q, inputType: "smiles", lookup: true };
      }
      return { query: q, inputType: "name", lookup: true };
    }
    const s = smiles.trim();
    if (!s) return null;
    return { query: s, inputType: "smiles", lookup: true };
  }

  const ready = buildRequest() !== null;

  return (
    <div className="w80">
      <PageTitle eyebrow="물질 등록" title="물질 등록" sub="물질 하나를 입력해 EDC 위험 가능성을 판정합니다" />

      <Section label="물질 입력" hint="입력 방법을 고르고 값을 채우십시오" />

      <div className="ipanel">
        <div className="ileft">
          {/* CAS · 물질명 */}
          <label className={"iopt" + (mode === "name" ? " on" : "")}>
            <input type="radio" name="imode" checked={mode === "name"}
                   onChange={() => { setMode("name"); setErr(null); setIdent(null); }} />
            <div>
              <b>CAS 번호 · 물질명</b>
              <input
                className="fi" value={nameQuery}
                placeholder="80-05-7 · Bisphenol A · 비스페놀 A"
                onFocus={() => setMode("name")}
                onChange={(e) => { setMode("name"); setNameQuery(e.target.value); setIdent(null); }}
              />
              <i>PubChem에서 구조를 조회합니다. CAS는 체크디짓을 검증합니다.</i>
            </div>
          </label>

          {/* SMILES */}
          <label className={"iopt" + (mode === "smiles" ? " on" : "")}>
            <input type="radio" name="imode" checked={mode === "smiles"}
                   onChange={() => { setMode("smiles"); setErr(null); setIdent(null); }} />
            <div>
              <b>SMILES</b>
              <input
                className="fi mono" value={smiles}
                placeholder="CC(C)(c1ccc(O)cc1)c1ccc(O)cc1"
                onFocus={() => setMode("smiles")}
                onChange={(e) => {
                  setMode("smiles");
                  setSmiles(e.target.value);
                  setDrawn(null);
                  setIdent(null);
                }}
              />
              <i>
                구조 문자열을 직접 넣습니다. 오른쪽에서 그린 구조도 이 칸으로
                들어옵니다.
              </i>
              <div className="ex">
                {SAMPLES.map((x) => (
                  <button
                    key={x.name}
                    type="button"
                    className="ex__b"
                    title={x.smiles}
                    onClick={(e) => {
                      e.preventDefault();
                      setMode("smiles");
                      setSmiles(x.smiles);
                      setDrawn(null);
                      setIdent(null);
                      setErr(null);
                    }}
                  >
                    {x.name}
                    <small>{x.note}</small>
                  </button>
                ))}
              </div>
            </div>
          </label>

          {/* 구조 그리기 */}
          <label className={"iopt" + (mode === "draw" ? " on" : "")}>
            <input type="radio" name="imode" checked={mode === "draw"}
                   onChange={() => { setMode("draw"); setErr(null); }} />
            <div>
              <b>구조 그리기</b>
              <i>
                CAS가 없는 신규 물질에 씁니다. 오른쪽 편집기에서 그린 뒤 아래
                버튼을 누르면 SMILES 칸이 채워집니다.
              </i>
              {drawn ? (
                <span className="ok">그린 구조를 가져왔습니다 · {drawn.length}자</span>
              ) : null}
            </div>
          </label>
        </div>

        <div className="iright irel">
          <div className={mode === "draw" ? undefined : "sedit-off"}>
            <StructureEditor
              busy={checking}
              applyLabel="그린 구조 SMILES 가져오기"
              onApply={(s) => {
                setSmiles(s);
                setDrawn(s);
                setMode("smiles");
                setErr(null);
                setIdent(null);
              }}
            />
          </div>
          {mode !== "draw" ? (
            <button
              type="button"
              className="sedit-veil"
              onClick={() => { setMode("draw"); setErr(null); }}
            >
              <b>구조 직접 그리기</b>
            </button>
          ) : null}
        </div>
      </div>

      <div className="actions">
        {ident ? (
          <button className="btn" onClick={() => setShowId(true)}>
            확인한 구조 다시 보기
          </button>
        ) : (
          <button
            className="btn btn-p"
            disabled={!ready || checking}
            onClick={() => {
              const r = buildRequest();
              if (r) void check(r);
            }}
          >
            {checking ? <span className="spin" /> : "구조 확인"}
          </button>
        )}
        <span className="note" style={{ margin: 0 }}>
          {ident
            ? <>{ident.chemicalName ?? ident.formula} 로 인식되었습니다.</>
            : "구조를 확인한 뒤 판정을 실행합니다."}
        </span>
      </div>

      {err ? <div className="err">물질을 인식할 수 없습니다 — {err}</div> : null}

      {ident ? (
        <>
          <Section label="Endpoint 선택" hint="판정에 포함할 모델" />
          <div className="row">
            <div className="col">
              <label className="fl">NR 계열 (Overall Label 산정)</label>
              <div className="chips">
                {NR5.map((e) => (
                  <button
                    key={e}
                    className={"btn btn-sm" + (nr.includes(e) ? " btn-p" : "")}
                    onClick={() => setNr((s) =>
                      s.includes(e) ? s.filter((x) => x !== e) : [...s, e])}
                  >
                    {e.replace("NR-", "")}
                  </button>
                ))}
              </div>
            </div>
            <div className="col">
              <label className="fl">LBD (Risk Flag 해석용)</label>
              <div className="chips">
                {LBD.map((e) => (
                  <button
                    key={e}
                    className={"btn btn-sm" + (lbd.includes(e) ? " btn-p" : "")}
                    onClick={() => setLbd((s) =>
                      s.includes(e) ? s.filter((x) => x !== e) : [...s, e])}
                  >
                    {e.replace("NR-", "")}
                  </button>
                ))}
              </div>
            </div>
          </div>
          <Note>
            선택 {nr.length + lbd.length}개 · 판정에는 적용범위 판정과
            유사물질 조회가 포함됩니다.
          </Note>

          <div className="actions">
            <button
              className="btn btn-p btn-wide"
              disabled={running}
              onClick={async () => {
                if (!req) return;
                setErr(null);
                setRunning(true);
                try {
                  // `lookup: false` 라 PubChem 을 다시 치지 않는다. 그래서
                  // **구조 확인에서 받아 둔 이름·CAS 를 같이 보낸다** —
                  // 안 보내면 결과 화면의 물질명·CAS 가 No Information 이
                  // 된다.
                  const r = await api.assess({
                    ...req,
                    lookup: false,
                    knownName: ident?.chemicalName ?? null,
                    knownCas: ident?.cas ?? null,
                  });
                  setUser({ ...user, credits: r.credits });
                  sessionStorage.setItem(
                    assessmentKey(r.analysisId), JSON.stringify(r.assessment));
                  // 판정 실행 버튼은 페이지 맨 아래에 있다. 넘어간 화면이
                  // 중간부터 보이는 일이 없도록 **직접** 맨 위로 올린다 —
                  // App Router 의 자동 복귀는 새 구간의 윗변이 이미 화면
                  // 안이면 그냥 넘어간다.
                  window.scrollTo(0, 0);
                  router.push("/result/" + r.analysisId);
                } catch (e) {
                  setErr(e instanceof ApiError ? e.message : "판정에 실패했습니다.");
                  setRunning(false);
                }
              }}
            >
              {running ? <span className="spin" /> : "판정 실행"}
            </button>
          </div>
        </>
      ) : null}

      {/* 구조 확인 · 입력값이 의도한 물질로 읽혔는지만 본다. */}
      {showId && ident ? (
        <div className="modal-bd" onMouseDown={() => setShowId(false)}>
          <div
            className="modal modal-x"
            role="dialog"
            aria-label="구조 확인"
            onMouseDown={(e) => e.stopPropagation()}
          >
            <p className="modal__t">구조 확인</p>
            <p className="modal__p">입력값이 의도한 물질로 인식되었는지 확인하십시오.</p>

            <div className="row">
              <div style={{ flex: "0 0 300px" }}>
                <Structure svg={ident.structureSvg} caption="입력값이 이 구조로 인식되었습니다" />
              </div>
              <div className="col">
                <table className="rt">
                  <tbody>
                    <tr><th style={{ width: 140 }}>물질명</th>
                        <td>{ident.chemicalName ?? <span className="mono">No Information</span>}</td></tr>
                    <tr><th>CAS 번호</th>
                        <td>{ident.cas ?? <span className="mono">No Information</span>}</td></tr>
                    <tr><th>화학식 · 분자량</th><td>{ident.formula} · {ident.molWeight}</td></tr>
                    <tr><th>중원자 · 고리</th><td>{ident.nHeavyAtoms} · {ident.nRings}</td></tr>
                    <tr><th>SMILES</th><td className="mono">{ident.smiles}</td></tr>
                    <tr><th>InChIKey</th><td className="mono">{ident.inchikey}</td></tr>
                  </tbody>
                </table>
                <Note>입체화학 · {ident.stereoDescription}</Note>
              </div>
            </div>

            {ident.warnings.map((w) => (
              <div className="warn" key={w}>{w}</div>
            ))}

            <div className="modal-btns">
              <button className="btn btn-p" onClick={() => setShowId(false)}>
                닫기
              </button>
            </div>
          </div>
        </div>
      ) : null}

      {running ? (
        <div className="modal-bd" role="status" aria-live="polite">
          <div className="modal busy">
            <span className="busy__ring" />
            <b>분석 중입니다</b>
            <p>
              적용범위 판정 · 확률 계산 · 유사물질 조회를 차례로 돌리고
              있습니다.
            </p>
          </div>
        </div>
      ) : null}
    </div>
  );
}

/** 입력이 물질명이 아니라 SMILES 로 보이는가.
 *
 * 느슨하게 본다 — 틀려도 손해가 작다. SMILES 로 보냈는데 아니면 구조를
 * 못 읽는다고 나오고, 이름을 SMILES 로 오인하는 경우는 아래 조건에서
 * 거의 없다.
 *
 *   공백이 있으면 이름이다            "Bisphenol A"
 *   한글이 있으면 이름이다            "비스페놀 A"
 *   괄호·이중결합·대괄호가 있어야 한다  "CC(C)(c1ccc(O)cc1)…"
 *
 * 괄호를 쓰는 물질명(예 `Bis(2-ethylhexyl) phthalate`)은 공백이 있어
 * 걸러진다. `4-Nonylphenol` 처럼 숫자·하이픈만 있는 이름도 걸러진다.
 */
function looksLikeSmiles(q: string): boolean {
  if (/[\sㄱ-힝]/.test(q)) return false;
  return /[()=[\]#@]/.test(q) && /[A-Za-z]/.test(q);
}
