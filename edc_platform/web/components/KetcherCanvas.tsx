"use client";

/** Ketcher 캔버스 · 브라우저에서만 로드된다
 *
 * ketcher-core는 paper를 쓰고, paper는 Node에서 불러오면 jsdom으로 DOM을
 * 흉내 내려 한다. 서버 렌더링 단계에서 이 모듈이 평가되면 그대로 터진다.
 * 그래서 ketcher 관련 임포트를 전부 이 파일에 모으고, StructureEditor가
 * dynamic(ssr:false)로 이 파일만 불러온다.
 */
import { useRef, useState } from "react";
import { Editor } from "ketcher-react";
import { StandaloneStructServiceProvider } from "ketcher-standalone";
import type { Ketcher } from "ketcher-core";
import "ketcher-react/dist/index.css";

/** 구조 변환까지 브라우저에서 끝낸다. 고객 물질 구조가 밖으로 나가지 않는다. */
const provider = new StandaloneStructServiceProvider();

/** 캔버스에 그린 원자를 원소색(CPK)이 아니라 전부 검정으로 그린다.
 *
 *  화학 쪽에서는 산소 빨강이 당연한 약속이지만, 이 화면은 비전공자도
 *  본다. 같은 화면에서 빨강을 「위험」 뜻으로 쓰고 있어서 두 의미가
 *  겹친다. 보고서·판정 결과의 구조 그림도 같은 이유로 흑백이다
 *  (`core/identify.py` 의 `useBWAtomPalette`).
 *
 *  Ketcher 는 설정을 localStorage 에 두고 **처음 뜰 때 읽는다.** 그래서
 *  Editor 가 올라오기 전에 적어 둬야 한다. 사용자가 바꿔 둔 다른 설정은
 *  건드리지 않고 이 항목만 덮는다.
 */
function paintAtomsBlack() {
  if (typeof window === "undefined") return;
  try {
    const KEY = "ketcher-opts";
    const o = JSON.parse(window.localStorage.getItem(KEY) || "{}");
    if (o.atomColoring !== false) {
      o.atomColoring = false;
      window.localStorage.setItem(KEY, JSON.stringify(o));
    }
  } catch {
    /* localStorage 를 못 쓰면 색만 남는다. 기능에는 영향이 없다 */
  }
}
paintAtomsBlack();

export default function KetcherCanvas({
  onApply, busy, applyLabel = "그린 구조로 확인",
}: {
  onApply: (smiles: string) => void;
  busy?: boolean;
  applyLabel?: string;
}) {
  const ketcher = useRef<Ketcher | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [ready, setReady] = useState(false);

  async function apply() {
    setErr(null);
    const k = ketcher.current;
    if (!k) return;
    try {
      const smiles = (await k.getSmiles()).trim();
      if (!smiles) {
        setErr("그려진 구조가 없습니다.");
        return;
      }
      onApply(smiles);
    } catch {
      setErr("그린 구조를 SMILES로 바꾸지 못했습니다. 구조를 확인하십시오.");
    }
  }

  return (
    <div className="field">
      <label className="fl">구조 그리기</label>
      <div className="ketcher-box">
        <Editor
          staticResourcesUrl=""
          structServiceProvider={provider}
          errorHandler={(m: string) => setErr(String(m))}
          onInit={(k: Ketcher) => { ketcher.current = k; setReady(true); }}
        />
      </div>
      {err ? <div className="err">{err}</div> : null}
      <div className="row" style={{ marginTop: 10, alignItems: "center" }}>
        <button className="btn" type="button" onClick={() => void apply()}
                disabled={!ready || busy}>
          {busy ? <span className="spin" /> : applyLabel}
        </button>
        <span className="note" style={{ margin: 0 }}>
          변환은 브라우저에서 끝나므로 구조가 외부로 전송되지 않습니다.
        </span>
      </div>
    </div>
  );
}
