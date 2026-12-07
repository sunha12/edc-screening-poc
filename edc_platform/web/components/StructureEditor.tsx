"use client";

/** 구조 그리기 입력
 *
 * PubChem에 없는 신규 물질이 실제 대상이다. CAS도 없고 구조 그림만 있는 건은
 * 그려 넣는 것 말고 입력할 방법이 없다.
 *
 * 편집기 본체는 브라우저에서만 로드한다 — KetcherCanvas 주석 참조.
 */
import dynamic from "next/dynamic";

const KetcherCanvas = dynamic(() => import("./KetcherCanvas"), {
  ssr: false,
  loading: () => (
    <div className="ketcher-box center">
      <span className="spin" /> 구조 편집기를 불러오는 중
    </div>
  ),
});

export default function StructureEditor(props: {
  onApply: (smiles: string) => void;
  busy?: boolean;
  applyLabel?: string;
}) {
  return <KetcherCanvas {...props} />;
}
