import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError, HistoryItem, reportUrl } from "../api";
import { Card, Disclaimer, ErrorText } from "../components/ui";

export default function History() {
  const [items, setItems] = useState<HistoryItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = () => api.history().then(setItems).catch((e: ApiError) => setError(e.message));
  useEffect(() => { load(); }, []);
  const remove = async (id: string) => {
    if (!confirm("Delete this analysis and its stored image?")) return;
    await api.remove(id).catch((e: ApiError) => setError(e.message));
    load();
  };
  return (
    <div className="space-y-5">
      <h1 className="text-2xl font-bold">Reports & History</h1>
      <Disclaimer />
      <ErrorText error={error} />
      <Card title="Past analyses (stored on this computer only)">
        {!items ? <p className="text-sm">loading…</p> : items.length === 0 ? <p className="text-sm text-slate-600">No analyses yet.</p> : (
          <table className="w-full text-sm">
            <thead><tr className="text-left text-xs text-slate-500">
              <th className="py-1">Date</th><th>File</th><th>Model</th><th>Labels at/above threshold</th><th></th></tr></thead>
            <tbody>{items.map((h) => (
              <tr key={h.id} className="border-t border-slate-100">
                <td className="py-1.5 pr-2 whitespace-nowrap">{h.created}</td>
                <td className="pr-2">{h.filename}</td>
                <td className="pr-2">{h.run_id}{h.smoke && <span className="ml-1 font-bold text-red-700">SMOKE</span>}</td>
                <td className="pr-2 font-mono">{h.above_threshold.join(", ") || "none"}</td>
                <td className="whitespace-nowrap text-right">
                  <Link to={`/analysis?id=${h.id}`} className="mr-3 text-blue-700 underline">Open</Link>
                  <a href={reportUrl(h.id)} target="_blank" rel="noreferrer" className="mr-3 text-blue-700 underline">Report</a>
                  <Link to={`/explain/${h.id}`} className="mr-3 text-blue-700 underline">Explain</Link>
                  <button onClick={() => remove(h.id)} className="text-red-700 underline">Delete</button>
                </td>
              </tr>))}</tbody>
          </table>)}
      </Card>
    </div>
  );
}
