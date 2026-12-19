import { LabelResult } from "../api";

/**
 * One row per label: a bar for the model score (single accent hue = magnitude) and a dark tick at the
 * label's validation-tuned threshold. Labels at or above the threshold are also marked in text
 * ("at/above"), so the state never depends on colour alone.
 */
export default function ScoreBars({ results, onExplain, limit }: {
  results: LabelResult[]; onExplain?: (code: string) => void; limit?: number;
}) {
  const rows = [...results].sort((a, b) => b.score - a.score).slice(0, limit ?? results.length);
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-xs font-medium uppercase tracking-wide text-slate-500">
            <th className="py-2 pr-3">Label</th>
            <th className="w-[40%] py-2 pr-3">Score <span className="normal-case">(tick = threshold)</span></th>
            <th className="py-2 pr-3 text-right">Score</th>
            <th className="hidden py-2 pr-3 text-right sm:table-cell">Threshold</th>
            {onExplain && <th className="py-2"><span className="sr-only">Explain</span></th>}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.code} className="border-t border-slate-100">
              <td className="py-2 pr-3">
                <span className={r.above_threshold ? "font-semibold text-slate-900" : "text-slate-800"}>{r.code}</span>{" "}
                <span className="hidden text-slate-600 md:inline">{r.name}</span>
                {r.above_threshold && (
                  <span className="ml-2 whitespace-nowrap rounded bg-accent-50 px-1.5 py-0.5 text-[11px] font-semibold text-accent-800 ring-1 ring-accent-200">
                    at/above
                  </span>
                )}
              </td>
              <td className="py-2 pr-3">
                <div className="relative h-2.5 min-w-24 rounded-full bg-slate-100" title={`${r.code}: score ${r.score.toFixed(3)}, threshold ${r.threshold.toFixed(2)}`}>
                  <div className="h-2.5 rounded-full bg-accent-600" style={{ width: `${Math.max(r.score * 100, 1)}%` }} />
                  <div className="absolute -top-1 h-[18px] w-0.5 bg-slate-900" style={{ left: `${r.threshold * 100}%` }} />
                </div>
              </td>
              <td className="py-2 pr-3 text-right tabular-nums">{r.score.toFixed(3)}</td>
              <td className="hidden py-2 pr-3 text-right tabular-nums text-slate-500 sm:table-cell">{r.threshold.toFixed(2)}</td>
              {onExplain && (
                <td className="py-2 text-right">
                  <button onClick={() => onExplain(r.code)} className="link text-xs">Explain</button>
                </td>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
