import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError, HistoryItem, imageUrl, ModelStatus, reportUrl } from "../api";
import Icon from "../components/Icon";
import { Container, ErrorState, PageHeader, runName, Skeleton } from "../components/ui";
import { useApi } from "../useApi";

type Filter = "all" | "with" | "none";

export default function History({ status }: { status: ModelStatus | null }) {
  const items = useApi(() => api.history());
  const [error, setError] = useState<string | null>(null);
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [label, setLabel] = useState("");
  const [pending, setPending] = useState<HistoryItem | null>(null);
  const names = useMemo(() => new Map((status?.labels ?? []).map((l) => [l.code, l.name])), [status]);
  const name = (c: string) => names.get(c) ?? c;

  const all = items.data ?? [];
  const codes = useMemo(() => [...new Set(all.flatMap((h) => h.above_threshold))].sort(), [all]);
  const shown = all.filter((h) => {
    if (filter === "with" && h.above_threshold.length === 0) return false;
    if (filter === "none" && h.above_threshold.length > 0) return false;
    if (label && !h.above_threshold.includes(label)) return false;
    const s = q.trim().toLowerCase();
    if (!s) return true;
    return [h.filename, h.created, ...h.above_threshold, ...h.above_threshold.map(name)].some((x) => x.toLowerCase().includes(s));
  });

  const remove = async (h: HistoryItem) => {
    setPending(null);
    try { await api.remove(h.id); items.retry(); } catch (e) { setError((e as ApiError).message); }
  };

  return (
    <Container className="space-y-8 py-8">
      <PageHeader eyebrow="Reports & History" title="Past analyses"
        intro="Stored on this computer only. Each analysis has a printable report (Print → Save as PDF)." />
      {error && <ErrorState message={error} />}

      {all.length > 0 && (
        <div className="flex flex-col gap-3 border-y border-paper-line py-4 md:flex-row md:items-center">
          <label className="relative flex-1">
            <span className="sr-only">Search by file name, date or label</span>
            <input type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search file name, date or label"
                   className="w-full rounded-md border border-ink-200 bg-white px-3 py-2 text-sm placeholder:text-ink-400" />
          </label>
          <div role="radiogroup" aria-label="Show" className="flex w-fit rounded-md border border-ink-200 bg-white p-0.5 text-sm">
            {([["all", "All"], ["with", "With a label"], ["none", "No label"]] as [Filter, string][]).map(([k, l]) => (
              <button key={k} role="radio" aria-checked={filter === k} onClick={() => setFilter(k)}
                      className={`rounded px-3 py-1.5 ${filter === k ? "bg-ink-950 font-medium text-white" : "text-ink-700 hover:bg-ink-50"}`}>{l}</button>
            ))}
          </div>
          <label className="flex items-center gap-2 text-sm text-ink-700">
            <span>Label</span>
            <select value={label} onChange={(e) => setLabel(e.target.value)} className="rounded-md border border-ink-200 bg-white px-3 py-2 text-sm">
              <option value="">Any</option>
              {codes.map((c) => <option key={c} value={c}>{c} · {name(c)}</option>)}
            </select>
          </label>
        </div>
      )}

      {items.loading ? (
        <ul className="space-y-6" aria-busy="true" aria-label="Loading">{[0, 1, 2].map((i) => (
          <li key={i} className="flex gap-5"><Skeleton className="h-28 w-28 !rounded-lg" /><div className="flex-1 space-y-2"><Skeleton className="h-5 w-1/3" /><Skeleton className="h-4 w-2/3" /></div></li>))}</ul>
      ) : items.error ? <ErrorState message={items.error} onRetry={items.retry} />
        : all.length === 0 ? (
          <div className="flex flex-col items-start gap-3 border-l-2 border-paper-line py-2 pl-6">
            <h2 className="!text-lg">No analyses yet</h2>
            <p className="muted">Results from the Image Analysis page are saved here, with a printable report.</p>
            <Link to="/analysis" className="btn-primary">Analyse an image</Link>
          </div>
        ) : shown.length === 0 ? (
          <p className="muted">No analysis matches these filters. <button className="link" onClick={() => { setQ(""); setFilter("all"); setLabel(""); }}>Clear filters</button></p>
        ) : (
          <>
            <p className="text-xs text-ink-500" aria-live="polite">{shown.length} of {all.length} analyses</p>
            <ul className="divide-y divide-paper-line">
              {shown.map((h) => (
                <li key={h.id} className="grid gap-4 py-5 sm:grid-cols-[7.5rem_minmax(0,1fr)_auto] sm:items-center sm:gap-6">
                  <Link to={`/analysis?id=${h.id}`} className="block w-28 sm:w-auto" aria-label={`Open ${h.filename}`}>
                    <img src={imageUrl(h.id)} alt="" loading="lazy" className="aspect-square w-full rounded-lg bg-viewer object-contain" />
                  </Link>
                  <div className="min-w-0 space-y-2">
                    <p className="flex flex-wrap items-baseline gap-x-3">
                      <span className="break-all font-display text-lg font-semibold text-ink-950">{h.filename}</span>
                      <span className="num text-xs text-ink-500">{h.created.slice(0, 16)}</span>
                      {h.smoke && <span className="text-xs font-semibold text-red-700">test model, scores meaningless</span>}
                    </p>
                    {h.above_threshold.length ? (
                      <ul className="flex flex-wrap gap-1.5" aria-label="Labels at or above threshold">
                        {h.above_threshold.map((c) => (
                          <li key={c} className="rounded-md bg-amber-50 px-2 py-1 text-xs text-ink-900 ring-1 ring-amber-300"><b>{c}</b> {name(c)}</li>
                        ))}
                      </ul>
                    ) : <p className="text-sm italic text-ink-600">No label at or above threshold. That does not mean the eye is healthy.</p>}
                    <p className="text-xs text-ink-500">{runName(h.run_id)}</p>
                  </div>
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
                    <a href={reportUrl(h.id)} target="_blank" rel="noreferrer" className="btn-secondary !py-2"><Icon name="file" className="h-4 w-4" />Report</a>
                    <Link to={`/explain/${h.id}`} className="link">Explain</Link>
                    <button onClick={() => setPending(h)} className="font-medium text-red-700 underline-offset-4 hover:underline">Delete</button>
                  </div>
                </li>
              ))}
            </ul>
          </>
        )}
      <ConfirmDelete item={pending} onCancel={() => setPending(null)} onConfirm={remove} />
    </Container>
  );
}

/** Modal confirmation (native <dialog>: focus is kept inside, Escape cancels). */
function ConfirmDelete({ item, onCancel, onConfirm }: { item: HistoryItem | null; onCancel: () => void; onConfirm: (h: HistoryItem) => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = ref.current; if (!d) return;
    if (item && !d.open) d.showModal();
    if (!item && d.open) d.close();
  }, [item]);
  return (
    <dialog ref={ref} onClose={onCancel} aria-labelledby="del-h"
            className="w-[min(92vw,28rem)] rounded-xl border border-paper-line bg-white p-0 text-ink-900 shadow-2xl backdrop:bg-ink-950/50">
      {item && (
        <div className="space-y-4 p-6">
          <h2 id="del-h" className="!text-lg">Delete this analysis?</h2>
          <div className="flex items-center gap-4">
            <img src={imageUrl(item.id)} alt="" className="h-16 w-16 rounded-md bg-viewer object-contain" />
            <p className="min-w-0 text-sm text-ink-700"><span className="block break-all font-semibold text-ink-900">{item.filename}</span>{item.created.slice(0, 16)}</p>
          </div>
          <p className="text-sm text-ink-700">The stored image, its scores and its report are removed from this computer. This cannot be undone.</p>
          <div className="flex justify-end gap-3 pt-2">
            <button autoFocus onClick={onCancel} className="btn-secondary">Cancel</button>
            <button onClick={() => onConfirm(item)} className="inline-flex items-center rounded-md bg-red-700 px-4 py-2.5 text-sm font-semibold text-white hover:bg-red-800">Delete</button>
          </div>
        </div>
      )}
    </dialog>
  );
}
