import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { Analysis as AnalysisT, api, ApiError, imageUrl, LabelInfo, LabelResult, ModelStatus, reportUrl, Sample, sampleImageOf } from "../api";
import Icon from "../components/Icon";
import { LowReliability, ScoreMeter, ZoomViewer } from "../components/Viewer";
import { Container, ErrorState, Loading, ModelSummary, NotAvailable, PageHeader, Skeleton } from "../components/ui";
import { useApi } from "../useApi";

const ACCEPT = "image/jpeg,image/png,image/tiff,image/bmp,image/webp";

export default function Analysis({ status, backendError }: { status: ModelStatus | null; backendError?: string | null }) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [previewBroken, setPreviewBroken] = useState(false);
  const [sample, setSample] = useState<Sample | null>(null);
  const [result, setResult] = useState<AnalysisT | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const openId = params.get("id");   // a stored analysis, e.g. opened from Reports & History
  const samples = useApi(() => api.samples(), []);
  const info = useMemo(() => new Map((status?.labels ?? []).map((l) => [l.code, l])), [status]);

  useEffect(() => {
    if (!openId) return;
    setError(null);
    api.analysis(openId).then(setResult).catch((e: ApiError) => setError(e.message));
  }, [openId]);
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  const available = !!status?.available;
  const analyse = async (f: File) => {
    setBusy(true); setError(null); setResult(null);
    try {
      const a = await api.analyze(f);
      setResult(a);
      if (openId) setParams({}, { replace: true });
    } catch (e) { setError((e as ApiError).message); } finally { setBusy(false); }
  };
  const pick = (f: File | undefined) => {
    if (!f) return;
    setFile(f); setSample(null); setResult(null); setError(null); setPreviewBroken(false);
    setPreview(URL.createObjectURL(f));
    if (openId) setParams({}, { replace: true });
  };
  const trySample = async (s: Sample) => {
    if (!available || busy) return;
    setSample(s); setFile(null); setPreview(null); setPreviewBroken(false); setResult(null); setError(null);
    setBusy(true);
    try { await analyse(await api.sampleFile(s.filename)); }
    catch (e) { setError((e as ApiError).message); setBusy(false); }
  };

  // what the viewer shows: the stored image after analysis, otherwise the local preview / sample
  const viewSrc = result ? imageUrl(result.id) : sample ? sampleImageOf(sample.filename) : preview && !previewBroken ? preview : null;
  const name = result?.filename ?? sample?.filename ?? file?.name ?? null;
  const shownSample = sample ?? (result && samples.data?.find((s) => s.filename === result.filename)) ?? null;

  return (
    <Container className="space-y-8 py-8">
      <PageHeader eyebrow="Image Analysis" title="Read a fundus photograph"
        intro="The model gives each of the 45 labels its own score from 0 to 1, and marks the labels whose score reaches that label's threshold.">
        <ModelSummary status={status} />
      </PageHeader>

      {backendError ? <ErrorState message={backendError} /> : !status ? <Loading lines={1} /> : !available && <NotAvailable detail={status.reason} />}

      <SampleRow samples={samples} active={shownSample?.filename ?? null} disabled={!available || busy} onPick={trySample} />

      <div className="grid gap-8 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)]">
        {/* left: the image */}
        <section aria-label="Image" className="self-start rounded-2xl bg-viewer p-3 text-ink-100 sm:p-5">
          <div className="mb-3 flex items-baseline justify-between gap-4 px-1">
            <p className="min-w-0 truncate text-sm text-ink-300" title={name ?? undefined}>{name ?? "No image yet"}</p>
            {(file || sample || result) && (
              <label className="shrink-0 cursor-pointer text-sm font-medium text-ink-100 underline decoration-amber-400 underline-offset-4">
                Choose another
                <input type="file" accept={ACCEPT} className="sr-only" disabled={!available} onChange={(e) => pick(e.target.files?.[0])} />
              </label>
            )}
          </div>
          {viewSrc ? (
            <ZoomViewer key={viewSrc} src={viewSrc} alt={result ? "The image as given to the model" : "Selected image"}
                        onError={viewSrc === preview ? () => setPreviewBroken(true) : undefined}>
              {busy && <Progress />}
            </ZoomViewer>
          ) : file ? (
            <div className="relative mx-auto flex aspect-square w-full max-w-[min(640px,calc(100vh-240px))] min-w-[240px] flex-col items-center justify-center gap-2 rounded-lg bg-viewer px-6 text-center text-sm text-ink-300">
              <Icon name="file" className="h-8 w-8 text-ink-500" />
              <p className="break-all text-ink-100">{file.name}</p>
              <p className="text-xs">This browser cannot preview this file type. The image appears here after analysis.</p>
              {busy && <Progress />}
            </div>
          ) : (
            <DropZone available={available} onPick={pick} />
          )}
          {file && !result && (
            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-white/10 px-1 pt-4">
              <p className="text-xs text-ink-400">The model sees the largest centred square, resized to 224 × 224 pixels.</p>
              <button onClick={() => analyse(file)} disabled={!available || busy} className="btn-primary">
                {busy ? "Analysing…" : "Analyse image"}
              </button>
            </div>
          )}
        </section>

        {/* right: the results */}
        <section aria-label="Results" aria-live="polite" className="min-w-0">
          {error && <ErrorState message={error} onRetry={file ? () => analyse(file) : sample ? () => trySample(sample) : undefined} />}
          {openId && !result && !error && <ResultsSkeleton />}
          {busy && <ResultsSkeleton />}
          {!busy && result && <Results r={result} info={info} sample={shownSample}
                                       onExplain={(c) => navigate(`/explain/${result.id}${c ? `?label=${c}` : ""}`)} />}
          {!busy && !result && !error && !openId && <BeforeResults />}
        </section>
      </div>
    </Container>
  );
}

function SampleRow({ samples, active, disabled, onPick }: {
  samples: { data: Sample[] | null; loading: boolean; error: string | null }; active: string | null; disabled: boolean; onPick: (s: Sample) => void;
}) {
  if (samples.error || (!samples.loading && (samples.data ?? []).length === 0)) return null;
  return (
    <section aria-labelledby="samples-h" className="space-y-3">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 id="samples-h" className="!text-base">Try a sample</h2>
        <p className="text-xs text-ink-500">Validation images (never test images), chosen by a fixed rule from the final model's saved validation results, including a wrong prediction.</p>
      </div>
      <ul className="flex gap-3 overflow-x-auto pb-2">
        {samples.loading && Array.from({ length: 6 }, (_, i) => <li key={i}><Skeleton className="h-32 w-28 !rounded-lg" /></li>)}
        {(samples.data ?? []).map((s) => (
          <li key={s.filename} className="shrink-0">
            <button onClick={() => onPick(s)} disabled={disabled} aria-pressed={active === s.filename}
                    className={`group w-24 text-left sm:w-28 disabled:cursor-not-allowed ${disabled ? "opacity-70" : ""}`}>
              <span className={`block overflow-hidden rounded-lg bg-viewer ring-2 transition ${active === s.filename ? "ring-amber-400" : "ring-transparent group-hover:ring-ink-300"}`}>
                <img src={sampleImageOf(s.filename)} alt="" loading="lazy" className="aspect-square w-full object-contain transition-transform duration-300 group-hover:scale-105" />
              </span>
              <span className="mt-1.5 block text-xs font-medium leading-4 text-ink-900">{s.caption}</span>
              <span className="block text-[11px] text-ink-500">{s.filename}</span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

function DropZone({ available, onPick }: { available: boolean; onPick: (f: File | undefined) => void }) {
  const [over, setOver] = useState(false);
  return (
    <label onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
           onDrop={(e) => { e.preventDefault(); setOver(false); if (available) onPick(e.dataTransfer.files[0]); }}
           className={`mx-auto flex aspect-square w-full max-w-[min(640px,calc(100vh-240px))] min-w-[240px] flex-col items-center justify-center gap-4 rounded-lg border border-dashed px-6 text-center transition-colors ${
             !available ? "cursor-not-allowed border-white/10 text-ink-500" : over ? "cursor-copy border-amber-400 bg-white/5" : "cursor-pointer border-white/20 hover:border-white/40"}`}>
      <span className="flex h-24 w-24 items-center justify-center rounded-full border border-white/15">
        <Icon name="upload" className="h-8 w-8 text-ink-200" />
      </span>
      <span className="font-display text-xl font-semibold text-white">Drop a fundus photograph</span>
      <span className="text-sm text-ink-300">or <span className="font-medium text-white underline decoration-amber-400 underline-offset-4">choose a file</span> · JPEG, PNG or TIFF, up to 20 MB</span>
      <input type="file" accept={ACCEPT} className="sr-only" disabled={!available} onChange={(e) => onPick(e.target.files?.[0])} />
    </label>
  );
}

function Progress() {
  return (
    <div className="absolute inset-x-0 bottom-0 z-20 space-y-2 bg-gradient-to-t from-black/85 to-transparent px-5 pb-5 pt-12" role="status">
      <p className="text-sm font-medium text-white">Analysing… scoring 45 labels</p>
      <div className="h-1 overflow-hidden rounded-full bg-white/15">
        <div className="h-full w-1/3 animate-[slide_1.2s_ease-in-out_infinite] rounded-full bg-amber-400" />
      </div>
      <p className="text-xs text-ink-300">Usually a few seconds on a laptop CPU.</p>
    </div>
  );
}

function BeforeResults() {
  return (
    <div className="space-y-5 border-l-2 border-paper-line pl-6 text-sm leading-6 text-ink-700">
      <h2 className="!text-lg">What you will see</h2>
      <p>First, the labels whose score reached their threshold, with the full name, the score, and a bar with a marker at the threshold. Below them, the other labels, folded away and searchable.</p>
      <p>A <strong>model score</strong> is the network's output for one label. It is not the probability of disease. Each threshold was chosen on the validation images.</p>
      <p>If no label reaches its threshold, that does not mean the eye is healthy.</p>
    </div>
  );
}

function Results({ r, info, sample, onExplain }: { r: AnalysisT; info: Map<string, LabelInfo>; sample: Sample | null; onExplain: (c?: string) => void }) {
  const sorted = [...r.results].sort((a, b) => b.score - a.score);
  const above = sorted.filter((x) => x.above_threshold);
  const rest = sorted.filter((x) => !x.above_threshold);
  return (
    <div className="animate-rise space-y-7">
      <div className="space-y-1">
        <p className="eyebrow">Result · {r.created.slice(0, 16)}</p>
        <h2 className="!text-2xl">
          {above.length === 0 ? "No label reached its threshold" : `${above.length} label${above.length === 1 ? "" : "s"} at or above threshold`}
        </h2>
        {above.length === 0 && <p className="text-sm text-ink-700">That does not mean the eye is healthy.</p>}
      </div>

      {above.length > 0 && (
        <ol className="space-y-5">
          {above.map((x, i) => <AboveRow key={x.code} x={x} info={info.get(x.code)} delay={i * 80} onExplain={() => onExplain(x.code)} />)}
        </ol>
      )}

      {sample && (
        <p className="text-sm text-ink-700">
          <span className="font-semibold text-ink-900">Dataset labels</span> for this validation image: {sample.true_labels.length ? sample.true_labels.join(", ") : "none"}.
        </p>
      )}

      <div className="flex flex-wrap gap-3">
        <button onClick={() => onExplain(above[0]?.code)} className="btn-primary"><Icon name="eye" className="h-4 w-4" />Explain with Grad-CAM</button>
        <a href={reportUrl(r.id)} target="_blank" rel="noreferrer" className="btn-secondary"><Icon name="file" className="h-4 w-4" />Open report</a>
      </div>

      <OtherLabels rows={rest} info={info} onExplain={onExplain} />

      <p className="text-xs leading-5 text-ink-500">
        A model score is the network's output for one label, not the probability of disease. Thresholds were chosen on the validation images.
      </p>
    </div>
  );
}

function AboveRow({ x, info, delay, onExplain }: { x: LabelResult; info?: LabelInfo; delay: number; onExplain: () => void }) {
  return (
    <li className="animate-rise space-y-2" style={{ animationDelay: `${delay}ms` }}>
      <div className="flex items-baseline justify-between gap-4">
        <p className="min-w-0">
          <span className="font-display text-lg font-semibold text-ink-950">{x.name}</span>{" "}
          <span className="ml-1 rounded bg-amber-100 px-1.5 py-0.5 text-xs font-semibold text-ink-900">{x.code}</span>
        </p>
        <p className="num shrink-0 font-display text-2xl font-semibold text-ink-950">{x.score.toFixed(2)}</p>
      </div>
      <ScoreMeter r={x} large />
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-xs text-ink-600">
        <span>Threshold <span className="num font-semibold text-ink-900">{x.threshold.toFixed(2)}</span> <LowReliability info={info} compact /></span>
        <button onClick={onExplain} className="link">Explain {x.code}</button>
      </div>
    </li>
  );
}

function OtherLabels({ rows, info, onExplain }: { rows: LabelResult[]; info: Map<string, LabelInfo>; onExplain: (c: string) => void }) {
  const [q, setQ] = useState("");
  const shown = rows.filter((x) => `${x.code} ${x.name}`.toLowerCase().includes(q.trim().toLowerCase()));
  return (
    <details className="group border-t border-paper-line pt-4">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-3 text-sm font-semibold text-ink-900">
        <span>Other {rows.length} labels <span className="font-normal text-ink-500">(below threshold)</span></span>
        <span className="text-ink-400 transition-transform group-open:rotate-45" aria-hidden="true">+</span>
      </summary>
      <div className="mt-4 space-y-3">
        <label className="block">
          <span className="sr-only">Search labels</span>
          <input type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search by code or name"
                 className="w-full rounded-md border border-ink-200 bg-white px-3 py-2 text-sm placeholder:text-ink-400" />
        </label>
        {shown.length === 0 ? <p className="muted">No label matches “{q}”.</p> : (
          <ul className="divide-y divide-paper-line">
            {shown.map((x) => (
              <li key={x.code} className="grid grid-cols-[3.5rem_minmax(0,1fr)_3rem] items-center gap-x-3 gap-y-1 py-2 text-sm sm:grid-cols-[3.5rem_minmax(0,1fr)_8rem_3rem]">
                <button onClick={() => onExplain(x.code)} title={`Explain ${x.code}`} className="text-left font-semibold text-ink-900 hover:underline">{x.code}</button>
                <span className="min-w-0 truncate text-ink-700" title={x.name}>{x.name} <LowReliability info={info.get(x.code)} compact /></span>
                <span className="col-span-3 row-start-2 sm:col-span-1 sm:row-start-auto"><ScoreMeter r={x} /></span>
                <span className="num text-right text-ink-700">{x.score.toFixed(2)}</span>
              </li>
            ))}
          </ul>
        )}
        <p className="text-xs text-ink-500">Bars show the score; the dark marker is the label's threshold. <Link to="/learn" className="link">What do these labels mean?</Link></p>
      </div>
    </details>
  );
}

function ResultsSkeleton() {
  return (
    <div className="space-y-5" aria-busy="true" aria-label="Loading results">
      <Skeleton className="h-3 w-40" /><Skeleton className="h-7 w-2/3" />
      {[0, 1, 2].map((i) => <div key={i} className="space-y-2"><Skeleton className="h-5 w-1/2" /><Skeleton className="h-2.5 w-full" /></div>)}
    </div>
  );
}
