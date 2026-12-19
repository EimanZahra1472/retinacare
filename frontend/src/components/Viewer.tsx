import { ReactNode } from "react";
import { LabelInfo, LabelResult } from "../api";
import Icon from "./Icon";

/** matplotlib "jet" (the colour map the backend uses for Grad-CAM), as CSS stops. */
const JET = "linear-gradient(to right, #00007f 0%, #0000ff 12.5%, #00ffff 37.5%, #ffff00 62.5%, #ff0000 87.5%, #7f0000 100%)";

export function ColourScale({ code }: { code: string }) {
  return (
    <div className="min-w-0 space-y-1.5">
      <div className="h-2 rounded-full" style={{ background: JET }} aria-hidden="true" />
      <div className="flex justify-between text-[11px] text-ink-300"><span>Lower</span><span>Higher</span></div>
      <p className="text-[11px] leading-4 text-ink-400">How much each region raised the {code} score, scaled within this image.</p>
    </div>
  );
}

/**
 * Near-black viewer: the original image, with the Grad-CAM colour map revealed to the right of a
 * draggable divider. The divider is a native range input stretched over the image, so it works with
 * mouse, touch and keyboard (arrow keys).
 */
export function CompareViewer({ original, heat, heatAlt, opacity, pos, onPos, busy, children }: {
  original: string; heat: string | null; heatAlt: string; opacity: number; pos: number;
  onPos: (v: number) => void; busy?: boolean; children?: ReactNode;
}) {
  return (
    <div className="relative mx-auto aspect-square w-full max-w-[min(640px,calc(100vh-260px))] min-w-[240px] select-none overflow-hidden rounded-lg bg-viewer">
      <img src={original} alt="The image as given to the model" draggable={false} className="absolute inset-0 h-full w-full object-contain" />
      {heat && (
        <div className="absolute inset-0" style={{ clipPath: `inset(0 0 0 ${pos}%)`, opacity }}>
          <img key={heat} src={heat} alt={heatAlt} draggable={false} className="h-full w-full animate-fade object-contain" />
        </div>
      )}
      <input type="range" min={0} max={100} step={1} value={pos} onChange={(e) => onPos(Number(e.target.value))}
             aria-label="Divider between the original image (left) and the Grad-CAM map (right)"
             aria-valuetext={`${pos}% original`} disabled={!heat}
             className="peer absolute inset-0 z-10 h-full w-full cursor-ew-resize appearance-none bg-transparent opacity-0 disabled:cursor-default" />
      {heat && (
        <div className="pointer-events-none absolute inset-y-0 z-0 w-0.5 -translate-x-1/2 bg-white/85 peer-focus-visible:bg-amber-400" style={{ left: `${pos}%` }}>
          <span className="absolute left-1/2 top-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-white bg-ink-950/80 text-white shadow-lg">
            <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="m9 6-6 6 6 6M15 6l6 6-6 6" /></svg>
          </span>
        </div>
      )}
      {heat && pos > 8 && <Tag className="left-3">Original</Tag>}
      {heat && pos < 92 && <Tag className="right-3">Grad-CAM</Tag>}
      {busy && (
        <div className="absolute inset-x-0 bottom-0 z-20 flex items-center gap-2 bg-gradient-to-t from-black/80 to-transparent px-4 pb-3 pt-8 text-xs text-ink-100" role="status">
          <span className="h-3 w-3 animate-spin rounded-full border-2 border-white/30 border-t-amber-400" aria-hidden="true" />
          Computing Grad-CAM…
        </div>
      )}
      {children}
    </div>
  );
}

function Tag({ children, className }: { children: ReactNode; className: string }) {
  return <span className={`pointer-events-none absolute top-3 z-0 rounded bg-black/55 px-2 py-0.5 text-[11px] font-medium uppercase tracking-wider text-ink-100 ${className}`}>{children}</span>;
}

/** Score bar with a marker at the label's threshold. Accent fill only when the score reaches it. */
export function ScoreMeter({ r, large = false }: { r: LabelResult; large?: boolean }) {
  const h = large ? "h-2.5" : "h-1.5";
  return (
    <div className={`relative ${h} w-full rounded-full bg-ink-100`} title={`Score ${r.score.toFixed(3)}, threshold ${r.threshold.toFixed(2)}`}>
      <div className={`${h} origin-left animate-fill rounded-full ${r.above_threshold ? "bg-amber-500" : "bg-ink-400"}`}
           style={{ width: `${Math.max(r.score * 100, 0.8)}%` }} />
      <div className={`absolute ${large ? "-top-1.5 h-[22px]" : "-top-1 h-[14px]"} w-0.5 -translate-x-1/2 rounded bg-ink-950`} style={{ left: `${r.threshold * 100}%` }}
           aria-hidden="true" />
    </div>
  );
}

/** Mark for labels whose threshold is the shared one (fewer than 5 validation cases). */
export function LowReliability({ info, compact = false }: { info?: LabelInfo; compact?: boolean }) {
  if (!info || info.threshold_kind === "per_label") return null;
  const text = `Low reliability: fewer than 5 validation images (${info.val_support}), so this score is less certain.`;
  return compact
    ? <span title={text} className="inline-flex items-center gap-1 text-[11px] font-medium text-ink-500"><Icon name="alert" className="h-3.5 w-3.5" /><span className="sr-only">{text}</span>rare</span>
    : <p className="flex items-start gap-2 text-xs leading-5 text-ink-600"><Icon name="alert" className="mt-0.5 h-4 w-4 shrink-0 text-ink-500" />{text}</p>;
}
