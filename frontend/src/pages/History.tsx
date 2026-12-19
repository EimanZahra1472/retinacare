import { Link } from "react-router-dom";
import { api, ApiError, reportUrl } from "../api";
import { Card, Disclaimer, ErrorState, Loading, PageHeader, runName } from "../components/ui";
import { useApi } from "../useApi";
import { useState } from "react";

export default function History() {
  const items = useApi(() => api.history());
  const [error, setError] = useState<string | null>(null);
  const remove = async (id: string) => {
    if (!confirm("Delete this analysis and its stored image?")) return;
    await api.remove(id).catch((e: ApiError) => setError(e.message));
    items.retry();
  };
  return (
    <>
      <PageHeader title="Reports & History" intro="Past analyses, stored on this computer only. Each one has a printable report." />
      <Disclaimer />
      {error && <ErrorState message={error} />}
      <Card title="Past analyses">
        {items.loading ? <Loading /> : items.error ? <ErrorState message={items.error} onRetry={items.retry} />
          : items.data!.length === 0 ? <p className="muted">No analyses yet. Results of the <Link className="link" to="/analysis">Image Analysis</Link> page appear here.</p> : (
          <ul className="divide-y divide-slate-100">
            {items.data!.map((h) => (
              <li key={h.id} className="flex flex-col gap-2 py-3 sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0 text-sm">
                  <p className="font-medium text-slate-900"><span className="break-all">{h.filename}</span> <span className="font-normal text-slate-500">· {h.created.slice(0, 16)}</span>
                    {h.smoke && <span className="ml-2 text-xs font-semibold text-red-700">test model</span>}</p>
                  <p className="text-slate-600">{h.above_threshold.length ? `At or above threshold: ${h.above_threshold.join(", ")}` : "No label at or above threshold"}</p>
                  <p className="text-xs text-slate-500">{runName(h.run_id)}</p>
                </div>
                <div className="flex shrink-0 gap-4 text-sm">
                  <Link to={`/analysis?id=${h.id}`} className="link">Open</Link>
                  <a href={reportUrl(h.id)} target="_blank" rel="noreferrer" className="link">Report</a>
                  <Link to={`/explain/${h.id}`} className="link">Explain</Link>
                  <button onClick={() => remove(h.id)} className="font-medium text-red-700 hover:underline">Delete</button>
                </div>
              </li>))}
          </ul>)}
      </Card>
    </>
  );
}
