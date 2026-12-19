import { useEffect, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { Analysis, api, ApiError, gradcamUrl, HistoryItem, imageUrl, ModelStatus } from "../api";
import { Card, Disclaimer, ErrorText, NotAvailable } from "../components/ui";

export default function Explain({ status }: { status: ModelStatus | null }) {
  const { id } = useParams();
  const [params, setParams] = useSearchParams();
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [recent, setRecent] = useState<HistoryItem[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [camError, setCamError] = useState<string | null>(null);
  const [camSrc, setCamSrc] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setAnalysis(null); setError(null);
    if (id) api.analysis(id).then(setAnalysis).catch((e: ApiError) => setError(e.message));
    else api.history().then(setRecent).catch((e: ApiError) => setError(e.message));
  }, [id]);

  const sorted = analysis ? [...analysis.results].sort((a, b) => b.score - a.score) : [];
  const label = params.get("label") ?? sorted[0]?.code;
  const current = sorted.find((r) => r.code === label);

  useEffect(() => {
    if (!analysis || !label || !status?.available) return;
    let url: string | null = null;
    setLoading(true); setCamError(null); setCamSrc(null);
    fetch(gradcamUrl(analysis.id, label))
      .then(async (r) => {
        if (!r.ok) {
          const body = await r.json().catch(() => ({}));
          throw new Error(body.detail?.reason ?? body.detail ?? r.statusText);
        }
        url = URL.createObjectURL(await r.blob());
        setCamSrc(url);
      })
      .catch((e) => setCamError(String(e.message ?? e)))
      .finally(() => setLoading(false));
    return () => { if (url) URL.revokeObjectURL(url); };
  }, [analysis, label, status?.available]);

  return (
    <div className="space-y-5">
      <h1 className="text-2xl font-bold">Explainable AI (Grad-CAM)</h1>
      <Disclaimer />
      {status && !status.available && <NotAvailable reason={status.reason} />}
      <ErrorText error={error} />

      {!id && (
        <Card title="Choose an analysis to explain">
          {recent.length === 0
            ? <p className="text-sm text-slate-600">No analyses yet. Analyse an image on the <Link className="text-blue-700 underline" to="/analysis">Retinal Image Analysis</Link> page first.</p>
            : <ul className="divide-y divide-slate-100 text-sm">
                {recent.slice(0, 15).map((h) => (
                  <li key={h.id} className="flex justify-between py-2">
                    <span>{h.created} · {h.filename} · {h.run_id}</span>
                    <Link to={`/explain/${h.id}`} className="text-blue-700 underline">Explain</Link>
                  </li>))}
              </ul>}
        </Card>
      )}

      {analysis && (
        <Card title={`Analysis ${analysis.id} · ${analysis.filename}`}>
          <div className="mb-4 flex flex-wrap items-center gap-3 text-sm">
            <label htmlFor="label">Label to explain:</label>
            <select id="label" value={label} onChange={(e) => setParams({ label: e.target.value })}
                    className="rounded border border-slate-300 px-2 py-1">
              {sorted.map((r) => (
                <option key={r.code} value={r.code}>
                  {r.code} · {r.name} · score {r.score.toFixed(3)}{r.above_threshold ? " (at/above threshold)" : ""}
                </option>))}
            </select>
          </div>
          <div className="flex flex-wrap gap-6">
            <figure>
              <img src={imageUrl(analysis.id)} alt="image as given to the model" width={300} height={300} className="rounded" />
              <figcaption className="mt-1 text-xs text-slate-500">Image as given to the model (224 × 224)</figcaption>
            </figure>
            <figure>
              {loading && <div className="flex h-[300px] w-[300px] items-center justify-center rounded bg-slate-100 text-sm">Computing Grad-CAM…</div>}
              {camSrc && <img src={camSrc} alt={`Grad-CAM for ${label}`} width={300} height={300} className="rounded" />}
              {camError && <div className="w-[300px]"><ErrorText error={camError} /></div>}
              <figcaption className="mt-1 text-xs text-slate-500">Grad-CAM for {label}: red = regions that raised this label's score most, blue = least</figcaption>
            </figure>
            {current && (
              <div className="min-w-56 flex-1 text-sm">
                <p className="font-semibold">{current.code} · {current.name}</p>
                <p>Model score {current.score.toFixed(3)}, threshold {current.threshold.toFixed(2)}: {current.above_threshold ? "at or above" : "below"} threshold.</p>
                <p className="mt-1 text-slate-500">Model: {analysis.run_id}</p>
              </div>
            )}
          </div>
        </Card>
      )}

      <Card title="How to read Grad-CAM">
        <ul className="list-inside list-disc space-y-1 text-sm text-slate-700">
          <li>Grad-CAM (Selvaraju et al., 2017) weights the last convolutional feature maps by how much they increase the score of the chosen label, and overlays the result on the image.</li>
          <li>It shows where the model's evidence for <em>this label's score</em> came from. It is not a lesion map and not proof that a disease is present or absent.</li>
          <li>The map is coarse: the last feature map is 7 × 7 for DenseNet121 (28 × 28 for the baseline CNN), stretched to the image size.</li>
          <li>A map can look plausible even when the score is wrong, and it is computed even for labels far below their threshold.</li>
        </ul>
      </Card>
    </div>
  );
}
