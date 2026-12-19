import { useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Analysis as AnalysisT, api, ApiError, imageUrl, ModelStatus, reportUrl } from "../api";
import ScoreBars from "../components/ScoreBars";
import { Card, Disclaimer, ErrorText, NotAvailable } from "../components/ui";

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
    setPreview(URL.createObjectURL(f));   // TIFF previews may not show in every browser; the model input is shown after analysis
  };

  const run = async () => {
    if (!file) return;
    setBusy(true); setError(null);
    try { setResult(await api.analyze(file)); }
    catch (e) { setError((e as ApiError).message); }
    finally { setBusy(false); }
  };

  const available = status?.available;
  const above = result?.results.filter((r) => r.above_threshold) ?? [];

  return (
    <div className="space-y-5">
      <h1 className="text-2xl font-bold">Retinal Image Analysis</h1>
      <Disclaimer />
      {status && !available && <NotAvailable reason={status.reason} />}

      <Card title="1. Upload a retinal fundus image">
        <label
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => { e.preventDefault(); pick(e.dataTransfer.files[0]); }}
          className={`flex cursor-pointer flex-col items-center rounded-lg border-2 border-dashed p-6 text-sm ${available ? "border-blue-300 hover:bg-blue-50" : "cursor-not-allowed border-slate-300 opacity-60"}`}>
          <span>Drop an image here or click to choose (JPEG, PNG, TIFF; max 20 MB)</span>
          <input type="file" accept={ACCEPT} className="hidden" disabled={!available}
                 onChange={(e) => pick(e.target.files?.[0])} />
        </label>
        {file && (
          <div className="mt-4 flex items-start gap-4">
            {preview && <img src={preview} alt="selected upload" className="h-40 w-40 rounded object-cover" />}
            <div className="text-sm">
              <p className="font-medium">{file.name}</p>
              <p className="text-slate-500">{(file.size / 1024).toFixed(0)} KB</p>
              <p className="mt-2 text-xs text-slate-500">The model sees the largest centred square, resized to 224 × 224, as in the dataset.</p>
              <button onClick={run} disabled={!available || busy}
                      className="mt-3 rounded bg-blue-700 px-4 py-2 font-semibold text-white disabled:opacity-50">
                {busy ? "Analysing…" : "Analyse"}
              </button>
            </div>
          </div>
        )}
        <ErrorText error={error} />
      </Card>

      {result && (
        <>
          <Card title="2. Result">
            <div className="flex flex-wrap gap-6">
              <div>
                <img src={imageUrl(result.id)} alt="image as given to the model" width={224} height={224} className="rounded" />
                <p className="mt-1 text-xs text-slate-500">Image as given to the model</p>
              </div>
              <div className="min-w-64 flex-1 text-sm">
                <p><span className="text-slate-500">Model:</span> {result.run_id}</p>
                <p><span className="text-slate-500">Analysis id:</span> {result.id} ({result.created})</p>
                <p className="mt-3 font-semibold">Labels with a model score at or above their threshold:</p>
                {above.length === 0
                  ? <p className="text-slate-600">None. No label reached its threshold for this image.</p>
                  : <ul className="list-inside list-disc">{above.map((r) => <li key={r.code}><span className="font-mono">{r.code}</span> {r.name} (score {r.score.toFixed(3)}, threshold {r.threshold.toFixed(2)})</li>)}</ul>}
                <p className="mt-3 text-xs text-slate-500">
                  A model score is the network's sigmoid output for one label. It is not a probability of disease.
                  Thresholds were tuned on the validation split ({status?.threshold_rule}).
                </p>
                <div className="mt-4 flex gap-3">
                  <button onClick={() => navigate(`/explain/${result.id}`)}
                          className="rounded bg-blue-700 px-3 py-1.5 text-sm font-semibold text-white">Explain with Grad-CAM</button>
                  <a href={reportUrl(result.id)} target="_blank" rel="noreferrer"
                     className="rounded border border-slate-300 px-3 py-1.5 text-sm">Open report</a>
                </div>
              </div>
            </div>
          </Card>
          <Card title={`3. Model scores for ${showAll ? "all" : "the top 10 of"} ${result.results.length} labels`}>
            <ScoreBars results={result.results} limit={showAll ? undefined : 10}
                       onExplain={(code) => navigate(`/explain/${result.id}?label=${code}`)} />
            <button onClick={() => setShowAll(!showAll)} className="mt-3 text-sm text-blue-700 underline">
              {showAll ? "Show top 10" : `Show all ${result.results.length} labels`}
            </button>
          </Card>
        </>
      )}
    </div>
  );
}
