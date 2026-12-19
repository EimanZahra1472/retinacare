/**
 * Class imbalance at a glance, from the EDA label table (training split).
 * Top: all 45 labels as thin columns, sorted, on one linear scale (single hue: magnitude).
 * Below: the five most and five least common labels with exact counts as text, so nothing
 * depends on reading bar heights. Each column has a hover title with its label and count.
 */
interface Row { code: string; full_name: string; train_pos: string }

export default function LabelImbalance({ rows }: { rows: Row[] }) {
  const data = rows.map((r) => ({ code: r.code, name: r.full_name, n: Number(r.train_pos) }))
    .sort((a, b) => b.n - a.n);
  if (!data.length) return null;
  const max = data[0].n;
  const under5 = data.filter((d) => d.n < 5).length;
  const zero = data.filter((d) => d.n === 0).length;
  const top = data.slice(0, 5);
  const bottom = data.slice(-5).reverse();

  const List = ({ title, items }: { title: string; items: typeof data }) => (
    <div>
      <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">{title}</p>
      <ul className="space-y-1 text-sm">
        {items.map((d) => (
          <li key={d.code} className="flex justify-between gap-3">
            <span className="min-w-0 truncate"><span className="font-medium text-slate-900">{d.code}</span> <span className="text-slate-600">{d.name}</span></span>
            <span className="shrink-0 tabular-nums text-slate-900">{d.n}</span>
          </li>
        ))}
      </ul>
    </div>
  );

  return (
    <figure className="space-y-4">
      <figcaption>
        <p className="text-sm font-semibold text-slate-900">Training images per label</p>
        <p className="text-sm text-slate-600">
          The most common label appears in {max} training images; {under5} of {data.length} labels have fewer
          than 5{zero ? `, and ${zero} have none` : ""}. Rare labels are hard to learn and to evaluate.
        </p>
      </figcaption>
      <div className="flex h-28 items-end gap-[2px] border-b border-slate-300" role="img"
           aria-label={`Bar chart of training images per label, from ${max} down to ${data[data.length - 1].n}`}>
        {data.map((d) => (
          <div key={d.code} className="group relative flex h-full flex-1 items-end" title={`${d.code} (${d.name}): ${d.n}`}>
            <div className="w-full rounded-t-sm bg-accent-600 group-hover:bg-accent-800"
                 style={{ height: d.n === 0 ? "1px" : `${Math.max((d.n / max) * 100, 1.5)}%` }} />
          </div>
        ))}
      </div>
      <div className="grid gap-4 sm:grid-cols-2">
        <List title="Most common" items={top} />
        <List title="Least common" items={bottom} />
      </div>
    </figure>
  );
}
