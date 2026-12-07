"use client";

/** 알림 · 관리자 헤더의 종 아이콘
 *
 * 화면 위에 배너를 붙여 두면 처리할 것이 하나만 있어도 모든 화면이 한 줄씩
 * 밀린다. 종에 숫자만 띄우고, 눌렀을 때 목록을 편다.
 *
 * 알림은 서버가 미처리 문의·신규 가입에서 만들어 낸다. 읽음만 저장하므로
 * 문의를 처리하면 그 알림은 목록에서 사라진다.
 */
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { AdminNotice } from "@/lib/types";

/** 다른 화면이 문의를 처리한 뒤 이 이름으로 알려 주면 다시 센다. */
export const NOTICE_EVENT = "admin:notices";

export default function AdminNotices() {
  const router = useRouter();
  const [items, setItems] = useState<AdminNotice[]>([]);
  const [unread, setUnread] = useState(0);
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement | null>(null);

  const load = useCallback(() => {
    api.adminNotices()
      .then((r) => { setItems(r.items); setUnread(r.unread); })
      .catch(() => { setItems([]); setUnread(0); });
  }, []);

  useEffect(() => {
    load();
    window.addEventListener(NOTICE_EVENT, load);
    // 오래 열어 두는 화면이라 주기적으로도 확인한다
    const t = window.setInterval(load, 60_000);
    return () => {
      window.removeEventListener(NOTICE_EVENT, load);
      window.clearInterval(t);
    };
  }, [load]);

  // 바깥을 누르면 닫는다
  useEffect(() => {
    if (!open) return;
    const away = (e: MouseEvent) => {
      if (box.current && !box.current.contains(e.target as Node)) setOpen(false);
    };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    window.addEventListener("mousedown", away);
    window.addEventListener("keydown", esc);
    return () => {
      window.removeEventListener("mousedown", away);
      window.removeEventListener("keydown", esc);
    };
  }, [open]);

  async function markAll() {
    const unreadItems = items.filter((i) => !i.read)
      .map((i) => ({ kind: i.kind, refId: i.refId }));
    if (unreadItems.length === 0) return;
    await api.adminMarkRead(unreadItems).catch(() => {});
    load();
  }

  async function go(n: AdminNotice) {
    setOpen(false);
    if (!n.read) {
      await api.adminMarkRead([{ kind: n.kind, refId: n.refId }]).catch(() => {});
      load();
    }
    router.push(n.href);
  }

  return (
    <div className="notice" ref={box}>
      <button
        className={"bell" + (unread > 0 ? " on" : "")}
        onClick={() => setOpen(!open)}
        aria-label={`알림 ${unread}건`}
      >
        <span aria-hidden>🔔</span>
        {unread > 0 ? <i>{unread > 99 ? "99+" : unread}</i> : null}
      </button>

      {open ? (
        <div className="notice-box">
          <div className="nb-head">
            <b>알림</b>
            <button onClick={() => void markAll()} disabled={unread === 0}>
              모두 읽음
            </button>
          </div>

          {items.length === 0 ? (
            <div className="nb-empty">처리할 알림이 없습니다.</div>
          ) : (
            <ul>
              {items.map((n) => (
                <li key={n.kind + n.refId} className={n.read ? "" : "new"}>
                  <button onClick={() => void go(n)}>
                    <b>{n.title}</b>
                    <span>{n.detail}</span>
                    <i>{n.at.slice(0, 16).replace("T", " ")}</i>
                  </button>
                </li>
              ))}
            </ul>
          )}

          <div className="nb-foot">
            미처리 문의와 최근 7일 가입을 모읍니다. 문의를 처리하면 목록에서
            사라집니다.
          </div>
        </div>
      ) : null}
    </div>
  );
}
