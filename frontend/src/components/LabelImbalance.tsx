/**
 * Class imbalance, from the EDA label table (training split): all 45 labels as thin columns on one
 * linear scale, sorted. Labels with fewer than 5 training images are drawn lighter. Every column has
 * a hover title, and the full list is available as a table.
 */
interface Row { code: string; full_name: string; train_pos: string }

export default function LabelImbalance({ rows }: { rows: Row[] }) {
  const data = rows.map((r) => ({ code: r.code, name: r.full_name, n: Number(r.train_pos) })).sort((a, b) => b.n - a.n);
  if (!data.length) return null;
  const max = data[0].n;
  const under5 = data.filter((d) => d.n < 5).length;
  const zero = data.filter((d) => d.n === 0).length;
  const ticks = [0, 100, 200, 300].filter((t) => t <= max);

  return (
    <figure className="space-y-5">
      <figcaption className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-end">
        <div className="space-y-2">
          <h2>A few labels are common, most are rare</h2>
          <p className="max-w-2xl text-[15px] leading-7 text-ink-600">
            Training images per label. The most common label, {data[0].name} ({data[0].code}), appears in {max};
            {" "}{under5} of {data.length} labels have fewer than 5{zero ? `, and ${zero} have none` : ""}. Rare labels are hard to learn and to evaluate.
          </p>
        </div>
        <p className="flex items-center gap-4 text-xs text-ink-600">
          <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-ink-800" aria-hidden="true" />5 or more</span>
          <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-ink-300" aria-hidden="true" />Fewer than 5</span>
        </p>
      </figcaption>

      <div className="overflow-x-auto pb-1">
        <div className="relative min-w-[640px] pl-9">
          <div className="pointer-events-none absolute left-0 right-0 top-0 h-48" aria-hidden="true">
            {ticks.map((t) => (
              <div key={t} className="absolute left-0 right-0 flex items-center gap-2" style={{ bottom: `${(t / max) * 100}%` }}>
                <span className="num w-7 text-right text-[10px] text-ink-400">{t}</span>
                <span className="h-px flex-1 bg-paper-line" />
              </div>
            ))}
          </div>
          <div className="relative flex h-48 items-end gap-[3px]" role="img"
               aria-label={`Column chart of training images per label, from ${max} (${data[0].code}) down to ${data[data.length - 1].n}. The table below lists every label.`}>
            {data.map((d, i) => (
              <div key={d.code} className="group relative flex h-full flex-1 items-end" title={`${d.code} · ${d.name}: ${d.n} training images`}>
                <div className={`w-full origin-bottom animate-grow rounded-t-[3px] ${d.n < 5 ? "bg-ink-300" : "bg-ink-800"} group-hover:bg-amber-500`}
                     style={{ height: d.n === 0 ? "1px" : `${Math.max((d.n / max) * 100, 1)}%`, animationDelay: `${i * 12}ms` }} />
              </div>
            ))}
          </div>
          <div className="mt-1.5 flex gap-[3px]" aria-hidden="true">
            {data.map((d) => (
              <span key={d.code} className="h-10 flex-1 rotate-180 text-center text-[9px] font-medium leading-none text-ink-500 [writing-mode:vertical-rl]">{d.code}</span>
            ))}
          </div>
        </div>
      </div>

      <details className="text-sm">
        <summary className="w-fit cursor-pointer list-none font-medium text-ink-800 underline decoration-amber-500 decoration-2 underline-offset-4">Show as a table</summary>
        <div className="mt-3 max-h-80 overflow-auto rounded-lg border border-paper-line bg-white">
          <table className="w-full text-sm">
            <thead className="sticky top-0 bg-paper-2 text-left text-xs uppercase tracking-wide text-ink-500">
              <tr><th className="px-3 py-2">Code</th><th className="px-3 py-2">Label (RFMiD)</th><th className="px-3 py-2 text-right">Training images</th></tr>
            </thead>
            <tbody>
              {data.map((d) => (
                <tr key={d.code} className="border-t border-paper-line">
                  <td className="px-3 py-1.5 font-semibold">{d.code}</td><td className="px-3 py-1.5 text-ink-700">{d.name}</td>
                  <td className="num px-3 py-1.5 text-right">{d.n}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}
