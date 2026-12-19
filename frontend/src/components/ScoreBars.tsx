import { LabelResult } from "../api";

/**
 * One row per label: a bar for the model score (single blue hue = magnitude) and a dark tick at the
 * label's validation-tuned threshold. Labels at or above the threshold are marked with text
 * ("at/above") as well, so the state never depends on colour alone.
 */
export default function ScoreBars({ results, onExplain, limit }: {
  results: LabelResult[]; onExplain?: (code: string) => void; limit?: number;
}) {
  const rows = [...results].sort((a, b) => b.score - a.score).slice(0, limit ?? results.length);
  return (
    <table className="w-full text-sm">
      <thead>
        <tr className="text-left text-xs uppercase tracking-wide text-slate-500">
          <th className="py-1 pr-2">Label</th>
          <th className="py-1 pr-2 w-[45%]">Model score (tick = threshold)</th>
          <th className="py-1 pr-2 text-right">Score</th>
          <th className="py-1 pr-2 text-right">Thr.</th>
          <th className="py-1"></th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.code} className={`border-t border-slate-100 ${r.above_threshold ? "font-semibold" : ""}`}>
            <td className="py-1 pr-2">
              <span className="font-mono">{r.code}</span>{" "}
              <span className="text-slate-600">{r.name}</span>
              {r.above_threshold && (
                <span className="ml-2 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-bold uppercase text-white">
                  at/above
                </span>
              )}
            </td>
            <td className="py-1 pr-2">
              <div className="relative h-3 rounded bg-slate-100" title={`${r.code}: score ${r.score.toFixed(3)}, threshold ${r.threshold.toFixed(2)}`}>
                <div className="h-3 rounded bg-blue-600" style={{ width: `${Math.max(r.score * 100, 0.5)}%` }} />
                <div className="absolute -top-0.5 h-4 w-0.5 bg-slate-900" style={{ left: `${r.threshold * 100}%` }} />
              </div>
            </td>
            <td className="py-1 pr-2 text-right tabular-nums">{r.score.toFixed(3)}</td>
            <td className="py-1 pr-2 text-right tabular-nums text-slate-500">{r.threshold.toFixed(2)}</td>
            <td className="py-1 text-right">
              {onExplain && (
                <button onClick={() => onExplain(r.code)} className="text-xs text-blue-700 underline hover:text-blue-900">
                  Explain
                </button>
              )}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
