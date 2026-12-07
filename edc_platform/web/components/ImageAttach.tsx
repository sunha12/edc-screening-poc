"use client";

/** 문의 첨부 이미지 고르기
 *
 * 화면 캡처를 붙이는 용도다. 오류 신고에서 "이 화면이 이렇게 나옵니다"를
 * 글로 옮기는 것보다 이미지 한 장이 빠르다.
 *
 * 파일은 base64로 바꿔 JSON 본문에 실어 보낸다. multipart를 쓰려면 API에
 * 별도 플러그인과 다른 전송 경로가 필요한데, 2MB짜리 캡처 몇 장에 그만한
 * 구조를 둘 이유가 없다.
 */
import { useRef, useState } from "react";

export type PickedImage = {
  name: string; mime: string; dataBase64: string; bytes: number; url: string;
};

const MAX_FILES = 3;
const MAX_BYTES = 2 * 1024 * 1024;
const ALLOWED = ["image/png", "image/jpeg", "image/webp", "image/gif"];

export function imagePayload(files: PickedImage[]) {
  return files.map((f) => ({
    name: f.name, mime: f.mime, dataBase64: f.dataBase64,
  }));
}

const kb = (n: number) =>
  n >= 1024 * 1024 ? (n / 1024 / 1024).toFixed(1) + "MB" : Math.round(n / 1024) + "KB";

export default function ImageAttach({
  files, onChange,
}: {
  files: PickedImage[];
  onChange: (next: PickedImage[]) => void;
}) {
  const [err, setErr] = useState<string | null>(null);
  const input = useRef<HTMLInputElement | null>(null);

  async function pick(list: FileList | null) {
    if (!list || list.length === 0) return;
    setErr(null);
    const next = [...files];
    for (const f of Array.from(list)) {
      if (next.length >= MAX_FILES) {
        setErr(`이미지는 ${MAX_FILES}장까지 첨부할 수 있습니다.`);
        break;
      }
      if (!ALLOWED.includes(f.type)) {
        setErr(`${f.name}은(는) 이미지 파일이 아닙니다. PNG · JPG · WEBP · GIF만 됩니다.`);
        continue;
      }
      if (f.size > MAX_BYTES) {
        setErr(`${f.name}이(가) 2MB를 넘습니다 (${kb(f.size)}). 캡처를 줄여 주십시오.`);
        continue;
      }
      const buf = await f.arrayBuffer();
      let bin = "";
      const bytes = new Uint8Array(buf);
      // 큰 배열을 한 번에 넘기면 인자 수 제한에 걸린다. 잘라서 붙인다.
      for (let i = 0; i < bytes.length; i += 0x8000) {
        bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
      }
      next.push({
        name: f.name, mime: f.type, bytes: f.size,
        dataBase64: btoa(bin), url: URL.createObjectURL(f),
      });
    }
    onChange(next);
    if (input.current) input.current.value = "";
  }

  function remove(i: number) {
    URL.revokeObjectURL(files[i].url);
    onChange(files.filter((_, n) => n !== i));
    setErr(null);
  }

  return (
    <div className="field">
      <label className="fl" htmlFor="att">
        이미지 첨부 · 선택 (최대 {MAX_FILES}장 · 장당 2MB)
      </label>
      <input
        id="att" ref={input} className="fi" type="file" multiple
        accept="image/png,image/jpeg,image/webp,image/gif"
        onChange={(e) => void pick(e.target.files)}
      />
      {err ? <div className="err">{err}</div> : null}
      {files.length > 0 ? (
        <div className="thumbs">
          {files.map((f, i) => (
            <figure key={f.url}>
              {/* 로컬에서 고른 파일의 미리보기다. next/image로 다룰 대상이 아니다 */}
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={f.url} alt={f.name} />
              <figcaption>
                <span title={f.name}>{f.name}</span>
                <b>{kb(f.bytes)}</b>
                <button type="button" onClick={() => remove(i)}>삭제</button>
              </figcaption>
            </figure>
          ))}
        </div>
      ) : null}
    </div>
  );
}
