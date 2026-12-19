import { useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Analysis as AnalysisT, api, ApiError, imageUrl, ModelStatus, reportUrl } from "../api";
import Icon from "../components/Icon";
import ScoreBars from "../components/ScoreBars";
import { Card, Disclaimer, InterimNote, ErrorState, Loading, NotAvailable, PageHeader, runName } from "../components/ui";

const ACCEPT = "image/jpeg,image/png,image/tiff,image/bmp,image/webp";

export default function Analysis({ status }: { status: ModelStatus | null }) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisT | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showAll, setShowAll] = useState(false);
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const openId = params.get("id");   // open a stored analysis, e.g. from Reports & History

  useEffect(() => {
    if (openId) api.analysis(openId).then(setResult).catch((e: ApiError) => setError(e.message));
  }, [openId]);
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  const pick = (f: File | undefined) => {
    if (!f) return;
    setFile(f); setResult(null); setError(null);
    setPreview(URL.createObjectURL(f));
  };
  const run = async () => {
    if (!file) return;
    setBusy(true); setError(null);
    try { setResult(await api.analyze(file)); } catch (e) { setError((e as ApiError).message); } finally { setBusy(false); }
  };

  const available = !!status?.available;
  const above = result?.results.filter((r) => r.above_threshold) ?? [];

  return (
    <>
      <PageHeader title="Retinal Image Analysis"
        intro="Upload a colour fundus photograph. The model gives each of the 45 labels its own score between 0 and 1, and marks the labels whose score reaches that label's threshold." />
      <Disclaimer />
      {!status ? <Loading lines={1} /> : !available ? <NotAvailable detail={status.reason} /> : <InterimNote status={status} />}

      {!openId && (
        <Card title="Upload an image">
          <label
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => { e.preventDefault(); if (available) pick(e.dataTransfer.files[0]); }}
            className={`flex flex-col items-center gap-2 rounded-lg border-2 border-dashed px-4 py-8 text-center text-sm ${available
              ? "cursor-pointer border-accent-200 text-slate-700 hover:bg-accent-50" : "cursor-not-allowed border-slate-200 text-slate-400"}`}>
            <Icon name="upload" className="h-7 w-7" />
            <span><span className="font-semibold">Choose an image</span> or drop it here</span>
            <span className="text-xs">JPEG, PNG or TIFF, up to 20 MB</span>
            <input type="file" accept={ACCEPT} className="sr-only" disabled={!available} onChange={(e) => pick(e.target.files?.[0])} />
          </label>
          {file && (
            <div className="mt-4 flex flex-wrap items-center gap-4">
              {preview && <img src={preview} alt="Selected image" className="h-28 w-28 rounded-md object-cover" />}
              <div className="space-y-2 text-sm">
                <p className="font-medium text-slate-900 break-all">{file.name}</p>
                <p className="text-xs text-slate-500">The model sees the largest centred square, resized to 224 × 224 pixels.</p>
                <button onClick={run} disabled={!available || busy} className="btn-primary">{busy ? "Analysing…" : "Analyse"}</button>
              </div>
            </div>
          )}
          {error && <div className="mt-4"><ErrorState message={error} /></div>}
        </Card>
      )}
      {openId && error && <ErrorState message={error} />}
      {openId && !result && !error && <Card><Loading /></Card>}

      {result && (
        <>
          <Card title="Result">
            <div className="grid gap-6 md:grid-cols-[224px_1fr]">
              <figure>
                <img src={imageUrl(result.id)} alt="The image as given to the model" className="aspect-square w-full max-w-[224px] rounded-md bg-slate-900" />
                <figcaption className="mt-1 text-xs text-slate-500">As given to the model</figcaption>
              </figure>
              <div className="space-y-3 text-sm">
                <p className="text-slate-600">{runName(result.run_id)} · {result.created.slice(0, 16)}</p>
                <div>
                  <p className="font-semibold text-slate-900">Labels at or above their threshold</p>
                  {above.length === 0
                    ? <p className="text-slate-600">None. No label reached its threshold for this image.</p>
                    : <ul className="mt-1 space-y-0.5">{above.map((r) => (
                        <li key={r.code}><span className="font-semibold">{r.code}</span> {r.name} <span className="text-slate-500 tabular-nums">({r.score.toFixed(2)} ≥ {r.threshold.toFixed(2)})</span></li>))}</ul>}
                </div>
                <p className="text-xs leading-5 text-slate-500">
                  A model score is the network's output for one label. It is not the probability of disease. Each threshold
                  was chosen on the validation images.
                </p>
                <div className="flex flex-wrap gap-3 pt-1">
                  <button onClick={() => navigate(`/explain/${result.id}`)} className="btn-primary"><Icon name="eye" className="h-4 w-4" />Explain with Grad-CAM</button>
                  <a href={reportUrl(result.id)} target="_blank" rel="noreferrer" className="btn-secondary"><Icon name="file" className="h-4 w-4" />Open report</a>
                </div>
              </div>
            </div>
          </Card>
          <Card title={showAll ? `All ${result.results.length} labels` : "Ten highest scores"}
                action={<button onClick={() => setShowAll(!showAll)} className="link text-sm">{showAll ? "Show ten" : `Show all ${result.results.length}`}</button>}>
            <ScoreBars results={result.results} limit={showAll ? undefined : 10}
                       onExplain={(code) => navigate(`/explain/${result.id}?label=${code}`)} />
          </Card>
        </>
      )}
    </>
  );
}
