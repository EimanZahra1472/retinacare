import { useEffect, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { api, gradcamUrl, imageUrl, ModelStatus } from "../api";
import { Card, Disclaimer, InterimNote, ErrorState, Loading, NotAvailable, PageHeader, runName, Skeleton } from "../components/ui";
import { useApi } from "../useApi";

export default function Explain({ status }: { status: ModelStatus | null }) {
  const { id } = useParams();
  const [params, setParams] = useSearchParams();
  const analysis = useApi(() => (id ? api.analysis(id) : Promise.resolve(null)), [id]);
  const recent = useApi(() => (id ? Promise.resolve([]) : api.history()), [id]);
  const [camError, setCamError] = useState<string | null>(null);
  const [camSrc, setCamSrc] = useState<string | null>(null);
  const [camLoading, setCamLoading] = useState(false);

  const a = analysis.data;
  const sorted = a ? [...a.results].sort((x, y) => y.score - x.score) : [];
  const label = params.get("label") ?? sorted[0]?.code;
  const current = sorted.find((r) => r.code === label);

  useEffect(() => {
    if (!a || !label || !status?.available) return;
    let url: string | null = null;
    setCamLoading(true); setCamError(null); setCamSrc(null);
    fetch(gradcamUrl(a.id, label))
      .then(async (r) => {
        if (!r.ok) {
          const body = await r.json().catch(() => ({}));
          throw new Error(body.detail?.reason ?? body.detail ?? "Grad-CAM could not be computed.");
        }
        url = URL.createObjectURL(await r.blob());
        setCamSrc(url);
      })
      .catch((e) => setCamError(String(e.message ?? e)))
      .finally(() => setCamLoading(false));
    return () => { if (url) URL.revokeObjectURL(url); };
  }, [a, label, status?.available]);

  return (
    <>
      <PageHeader title="Explainable AI"
        intro="Grad-CAM highlights the image regions that raised the model's score for one chosen label." />
      <Disclaimer />
      {status && !status.available && <NotAvailable detail={status.reason} />}
      <InterimNote status={status} />

      {!id && (
        <Card title="Choose an analysis">
          {recent.loading ? <Loading /> : recent.error ? <ErrorState message={recent.error} onRetry={recent.retry} />
            : (recent.data ?? []).length === 0
              ? <p className="muted">No analyses yet. Start on the <Link className="link" to="/analysis">Image Analysis</Link> page.</p>
              : <ul className="divide-y divide-slate-100 text-sm">
                  {recent.data!.slice(0, 10).map((h) => (
                    <li key={h.id} className="flex items-center justify-between gap-3 py-2">
                      <span className="min-w-0"><span className="block">{h.created.slice(0, 16)}</span>
                        <span className="block truncate text-xs text-slate-500">{runName(h.run_id)}</span></span>
                      <Link to={`/explain/${h.id}`} className="link shrink-0">Explain</Link>
                    </li>))}
                </ul>}
        </Card>
      )}

      {id && analysis.error && <ErrorState message={analysis.error} onRetry={analysis.retry} />}
      {id && analysis.loading && <Card><Loading /></Card>}

      {a && (
        <Card title="Grad-CAM">
          <div className="mb-5 flex flex-col gap-2 sm:flex-row sm:items-center">
            <label htmlFor="label" className="text-sm font-medium text-slate-700">Label</label>
            <select id="label" value={label} onChange={(e) => setParams({ label: e.target.value })}
                    className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm sm:w-auto">
              {sorted.map((r) => (
                <option key={r.code} value={r.code}>
                  {r.code} · {r.name} · {r.score.toFixed(3)}{r.above_threshold ? " · at/above threshold" : ""}
                </option>))}
            </select>
          </div>
          <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-[1fr_1fr_0.9fr]">
            <figure>
              <img src={imageUrl(a.id)} alt="The image as given to the model" className="aspect-square w-full rounded-md bg-slate-900" />
              <figcaption className="mt-1 text-xs text-slate-500">Image as given to the model</figcaption>
            </figure>
            <figure>
              {camLoading && <Skeleton className="aspect-square w-full" />}
              {camSrc && <img src={camSrc} alt={`Grad-CAM map for ${label}`} className="aspect-square w-full rounded-md" />}
              {camError && <ErrorState message={camError} />}
              <figcaption className="mt-1 text-xs text-slate-500">Red: regions that raised the {label} score most. Blue: least.</figcaption>
            </figure>
            {current && (
              <div className="space-y-1 text-sm sm:col-span-2 lg:col-span-1">
                <p className="text-base font-semibold text-slate-900">{current.code} · {current.name}</p>
                <p>Score <strong className="tabular-nums">{current.score.toFixed(3)}</strong>, threshold <span className="tabular-nums">{current.threshold.toFixed(2)}</span></p>
                <p className="text-slate-600">{current.above_threshold ? "At or above the threshold." : "Below the threshold."}</p>
                <p className="pt-2 text-xs text-slate-500">{runName(a.run_id)}</p>
              </div>
            )}
          </div>
        </Card>
      )}

      <Card title="How to read Grad-CAM">
        <ul className="list-disc space-y-1.5 pl-5 text-sm leading-6 text-slate-700">
          <li>Grad-CAM (Selvaraju et al., 2017) weights the network's last feature maps by how much they raise the chosen label's score, and lays the result over the image.</li>
          <li>It shows where the model's evidence for that score came from. It is not a map of lesions and does not prove that a condition is present or absent.</li>
          <li>The map is coarse: it is computed on a 7 × 7 grid for DenseNet121 (28 × 28 for the baseline network) and stretched to the image size.</li>
          <li>A map can look convincing even when the score is wrong, and it can be drawn for labels far below their threshold.</li>
        </ul>
      </Card>
    </>
  );
}
