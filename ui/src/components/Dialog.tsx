import { useEffect, useRef, type ReactNode } from "react";
import { enter } from "../motion";
import { show } from "../studio";
import { Icon } from "./Icon";

/** The browser's own dialog: it keeps the focus inside, closes with Escape, and gives the focus back. */
export function Dialog({ title, className = "", children, bare = false }: { title: string; className?: string; children: ReactNode; bare?: boolean }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = ref.current!;
    d.showModal();
    enter(d);
    return () => d.close();
  }, []);
  return (
    <dialog ref={ref} className={className} aria-label={title} onClose={() => show(null)} onCancel={() => show(null)} onClick={(e) => e.target === ref.current && show(null)}>
      <div className="inside">
        {!bare && <header><h2>{title}</h2><button aria-label="Close" onClick={() => show(null)}><Icon name="close" /></button></header>}
        {children}
      </div>
    </dialog>
  );
}
