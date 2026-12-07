"use client";

/** 용어 설명 · 물음표를 누르면 열리는 작은 창.
 *
 * 처음에는 :hover 풍선이었다. 올려서 읽기만 할 때는 그게 가볍지만,
 * 안에 그림을 넣으려니 두 가지가 걸렸다 — 물음표와 풍선 사이 틈을
 * 지나는 순간 hover 가 끊기고, 모바일에는 hover 가 없다.
 *
 * 그래서 **눌러서 여는** 방식으로 바꿨다. 열려 있으므로 폭을 넉넉히
 * 줄 수 있고 그림도 같이 담긴다. 바깥을 누르거나 Esc 로 닫는다.
 */
import { useEffect, useRef, useState } from "react";

export default function Hint({
  title, children, img, imgAlt,
}: {
  title: string;
  children: React.ReactNode;
  /** `public/` 아래 경로. 없으면 글만 보여 준다. */
  img?: string;
  imgAlt?: string;
}) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    if (!open) return;
    function away(e: MouseEvent) {
      if (!box.current?.contains(e.target as Node)) setOpen(false);
    }
    function esc(e: KeyboardEvent) {
      if (e.key === "Escape") setOpen(false);
    }
    document.addEventListener("mousedown", away);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("mousedown", away);
      document.removeEventListener("keydown", esc);
    };
  }, [open]);

  return (
    <span className="hint" ref={box}>
      <button
        type="button"
        className={"hint__q" + (open ? " on" : "")}
        aria-expanded={open}
        aria-label={`${title} 설명`}
        onClick={() => setOpen((v) => !v)}
      >
        ?
      </button>
      {open ? (
        <span className="hint__b" role="dialog" aria-label={title}>
          <span className="hint__h">
            {title}
            <button type="button" aria-label="닫기" onClick={() => setOpen(false)}>
              ✕
            </button>
          </span>
          <span className="hint__t">{children}</span>
          {img ? (
            /* eslint-disable-next-line @next/next/no-img-element */
            <img className="hint__i" src={img} alt={imgAlt ?? ""} />
          ) : null}
        </span>
      ) : null}
    </span>
  );
}
