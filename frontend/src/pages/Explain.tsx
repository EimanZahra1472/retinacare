import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { api, gradcamUrl, HistoryItem, imageUrl, LabelInfo, LabelResult, ModelStatus } from "../api";
import { ColourScale, CompareViewer, LowReliability, ScoreMeter } from "../components/Viewer";
import { Container, ErrorState, Loading, ModelSummary, NotAvailable, PageHeader, Skeleton } from "../components/ui";
import { useApi } from "../useApi";

const when = (iso: string) => iso.slice(0, 16).replace("T", " ");

export default function Explain({ status }: { status: ModelStatus | null }) {
  const { id } = useParams();
  const [params, setParams] = useSearchParams();
  const analysis = useApi(() => (id ? api.analysis(id) : Promise.resolve(null)), [id]);
  const history = useApi(() => api.history(), []);
  const info = useMemo(() => new Map((status?.labels ?? []).map((l) => [l.code, l])), [status]);

  const a = analysis.data;
  const sorted = a ? [...a.results].sort((x, y) => y.score - x.score) : [];
  const above = sorted.filter((r) => r.above_threshold);
  const label = params.get("label") ?? sorted[0]?.code;
  const current = sorted.find((r) => r.code === label);

  return (
    <Container className="space-y-8 py-8">
      <PageHeader eyebrow="Explainable AI" title="Where did the score come from?"
        intro="Grad-CAM colours the regions that raised the model's score for one label. Drag the divider to compare it with the original image." />

      {status && !status.available && <NotAvailable detail={status.reason} />}
      {id && analysis.error && <ErrorState message={analysis.error} onRetry={analysis.retry} />}
      {id && analysis.loading && <ViewerSkeleton />}

      {a && current && (
        <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_340px] xl:grid-cols-[minmax(0,1fr)_380px]">
          <GradcamPanel key={a.id} analysisId={a.id} filename={a.filename} code={current.code}
                        enabled={!!status?.available} />
          <aside className="space-y-6">
            <SelectedLabel r={current} info={info.get(current.code)} />
            <LabelSwitcher sorted={sorted} above={above} current={current.code}
                           onPick={(c) => setParams({ label: c }, { replace: true })} />
            {above.length === 0 && (
              <p className="border-l-2 border-ink-300 pl-3 text-sm leading-6 text-ink-700">
                No label reached its threshold for this image. That does not mean the eye is healthy.
              </p>
            )}
            <HowToRead />
            <ModelSummary status={status} />
          </aside>
        </div>
      )}

      <section aria-labelledby="list-h" className="space-y-4">
        <div className="flex items-baseline justify-between gap-4 border-b border-paper-line pb-3">
          <h2 id="list-h">{id ? "Other analyses" : "Choose an analysis to explain"}</h2>
          <Link to="/analysis" className="link shrink-0 text-sm">New analysis</Link>
        </div>
        {history.loading ? <Loading /> : history.error ? <ErrorState message={history.error} onRetry={history.retry} />
          : (history.data ?? []).length === 0
            ? <p className="muted">No analyses yet. Upload an image on the <Link className="link" to="/analysis">Image Analysis</Link> page first.</p>
            : <AnalysisList items={history.data!} current={id} info={info} />}
      </section>
    </Container>
  );
}

const loadImg = (src: string) => new Promise<HTMLImageElement>((ok, fail) => {
  const im = new Image(); im.onload = () => ok(im); im.onerror = fail; im.src = src;
});

/**
 * Display only: make the colour map transparent where the original image is black background
 * (outside the fundus), so the viewer's black border stays black. Map values are not changed.
 */
type Heat = { full: string; clean: string };

async function clearBackground(originalSrc: string, heat: Blob): Promise<Heat> {
  const heatUrl = URL.createObjectURL(heat);
  const same = { full: heatUrl, clean: heatUrl };
  try {
    const [o, h] = await Promise.all([loadImg(originalSrc), loadImg(heatUrl)]);
    const w = h.naturalWidth, ht = h.naturalHeight;
    const c = document.createElement("canvas"); c.width = w; c.height = ht;
    const g = c.getContext("2d");
    if (!g) return same;
    g.drawImage(o, 0, 0, w, ht);
    const orig = g.getImageData(0, 0, w, ht).data;
    g.clearRect(0, 0, w, ht);
    g.drawImage(h, 0, 0, w, ht);
    const img = g.getImageData(0, 0, w, ht);
    for (let i = 0; i < orig.length; i += 4) {
      if (Math.max(orig[i], orig[i + 1], orig[i + 2]) < 14) img.data[i + 3] = 0;
    }
    g.putImageData(img, 0, 0);
    const out = await new Promise<Blob | null>((ok) => c.toBlob(ok, "image/png"));
    if (!out) return same;
    return { full: heatUrl, clean: URL.createObjectURL(out) };
  } catch {
    return same;
  }
}

/** Dark viewer with the compare slider, opacity, presets and colour scale. Heat maps are cached per label. */
function GradcamPanel({ analysisId, filename, code, enabled }: { analysisId: string; filename: string; code: string; enabled: boolean }) {
  const cache = useRef(new Map<string, Heat>());
  const [maps, setMaps] = useState<Heat | null>(null);
  const [fullMap, setFullMap] = useState(false);
  const heat = maps ? (fullMap ? maps.full : maps.clean) : null;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pos, setPos] = useState(50);
  const [opacity, setOpacity] = useState(0.6);

  useEffect(() => () => { cache.current.forEach((m) => { URL.revokeObjectURL(m.full); URL.revokeObjectURL(m.clean); }); }, []);
  useEffect(() => {
    if (!enabled) return;
    const hit = cache.current.get(code);
    setError(null);
    if (hit) { setMaps(hit); return; }
    let live = true;
    setBusy(true);
    fetch(`${gradcamUrl(analysisId, code)}?layer=heat`)
      .then(async (r) => {
        if (!r.ok) {
          const body = await r.json().catch(() => ({}));
          throw new Error(body.detail?.reason ?? body.detail ?? "Grad-CAM could not be computed.");
        }
        const u = await clearBackground(imageUrl(analysisId), await r.blob());
        cache.current.set(code, u);
        if (live) setMaps(u);
      })
      .catch((e) => { if (live) { setMaps(null); setError(String(e.message ?? e)); } })
      .finally(() => { if (live) setBusy(false); });
    return () => { live = false; };
  }, [analysisId, code, enabled]);

  const presets: [string, number][] = [["Original", 100], ["Split", 50], ["Grad-CAM", 0]];
  return (
    <section aria-label="Image viewer" className="rounded-2xl bg-viewer p-3 text-ink-100 sm:p-5">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 px-1">
        <p className="min-w-0 truncate text-sm text-ink-300" title={filename}>{filename}</p>
        <p className="text-sm"><span className="text-ink-400">Explaining</span> <span className="font-semibold text-white">{code}</span></p>
      </div>
      <CompareViewer original={imageUrl(analysisId)} heat={heat} heatAlt={`Grad-CAM map for ${code}`}
                     opacity={opacity} pos={pos} onPos={setPos} busy={busy} />
      {error && <div className="mt-3"><ErrorState message={error} /></div>}
      {maps && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-x-4 gap-y-2 px-1 text-xs">
          <p className="text-ink-400">{fullMap ? "Full map, including the black border around the retina." : "Map hidden outside the retina for display."}</p>
          <label className="inline-flex cursor-pointer items-center gap-2 text-ink-200">
            <input type="checkbox" checked={fullMap} onChange={(e) => setFullMap(e.target.checked)} className="peer sr-only" />
            <span className="relative h-5 w-9 rounded-full bg-white/20 transition-colors after:absolute after:left-0.5 after:top-0.5 after:h-4 after:w-4 after:rounded-full after:bg-white after:transition-transform peer-checked:bg-amber-500 peer-checked:after:translate-x-4 peer-focus-visible:outline peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-amber-400" aria-hidden="true" />
            Show full map
          </label>
        </div>
      )}

      <div className="mt-4 grid gap-5 border-t border-white/10 px-1 pt-4 sm:grid-cols-[auto_minmax(0,1fr)_minmax(0,1.1fr)] sm:items-start">
        <div role="group" aria-label="View" className="flex w-fit rounded-md border border-white/15 p-0.5">
          {presets.map(([name, v]) => (
            <button key={name} onClick={() => setPos(v)} aria-pressed={pos === v} disabled={!heat}
                    className={`rounded px-2.5 py-1.5 text-xs font-medium transition-colors disabled:opacity-40 ${pos === v ? "bg-white text-ink-950" : "text-ink-200 hover:bg-white/10"}`}>
              {name}
            </button>
          ))}
        </div>
        <div className="space-y-2">
          <label htmlFor="opacity" className="flex justify-between text-xs text-ink-300">
            <span>Heatmap opacity</span><span className="num text-ink-100">{Math.round(opacity * 100)}%</span>
          </label>
          <input id="opacity" type="range" min={0.1} max={1} step={0.05} value={opacity} disabled={!heat}
                 onChange={(e) => setOpacity(Number(e.target.value))} className="range-dark" />
        </div>
        <ColourScale code={code} />
      </div>
    </section>
  );
}

function SelectedLabel({ r, info }: { r: LabelResult; info?: LabelInfo }) {
  return (
    <div key={r.code} className="animate-rise space-y-4">
      <div className="space-y-1">
        <p className="eyebrow">Selected label · {r.code}</p>
        <h2 className="!text-2xl leading-tight">{r.name}</h2>
      </div>
      <div className="flex items-end gap-3">
        <p className="num font-display text-5xl font-semibold leading-none tracking-tight text-ink-950">{r.score.toFixed(3)}</p>
        <p className="pb-1 text-xs leading-4 text-ink-600">model score<br />threshold <span className="num font-semibold text-ink-900">{r.threshold.toFixed(2)}</span></p>
      </div>
      <ScoreMeter r={r} large />
      <p className="text-sm text-ink-700">
        {r.above_threshold
          ? <><span className="mr-1.5 inline-block h-2 w-2 rounded-full bg-amber-500 align-middle" aria-hidden="true" />At or above its threshold.</>
          : "Below its threshold."}
      </p>
      <LowReliability info={info} />
    </div>
  );
}

function LabelSwitcher({ sorted, above, current, onPick }: {
  sorted: LabelResult[]; above: LabelResult[]; current: string; onPick: (c: string) => void;
}) {
  const next = sorted.filter((r) => !r.above_threshold).slice(0, 6);
  const chip = (r: LabelResult) => (
    <button key={r.code} onClick={() => onPick(r.code)} aria-pressed={r.code === current} title={r.name}
            className={`inline-flex items-baseline gap-1.5 rounded-md border px-2.5 py-1.5 text-sm transition-colors ${
              r.code === current ? "border-ink-950 bg-ink-950 text-white"
              : r.above_threshold ? "border-amber-300 bg-amber-50 text-ink-950 hover:border-amber-500"
              : "border-ink-200 bg-white text-ink-800 hover:border-ink-400"}`}>
      <span className="font-semibold">{r.code}</span>
      <span className={`num text-xs ${r.code === current ? "text-ink-300" : "text-ink-500"}`}>{r.score.toFixed(2)}</span>
    </button>
  );
  return (
    <div className="space-y-4 border-t border-paper-line pt-5">
      {above.length > 0 && (
        <div className="space-y-2">
          <h3>At or above threshold</h3>
          <div className="flex flex-wrap gap-2">{above.map(chip)}</div>
        </div>
      )}
      <div className="space-y-2">
        <h3>Next highest scores</h3>
        <div className="flex flex-wrap gap-2">{next.map(chip)}</div>
      </div>
      <div className="space-y-1.5">
        <label htmlFor="any-label" className="text-xs font-medium text-ink-600">Any of the {sorted.length} labels</label>
        <select id="any-label" value={current} onChange={(e) => onPick(e.target.value)}
                className="w-full rounded-md border border-ink-200 bg-white px-3 py-2 text-sm">
          {sorted.map((r) => (
            <option key={r.code} value={r.code}>{r.code} · {r.name} · {r.score.toFixed(3)}{r.above_threshold ? " · at/above threshold" : ""}</option>
          ))}
        </select>
      </div>
    </div>
  );
}

function HowToRead() {
  return (
    <details className="group border-t border-paper-line pt-5">
      <summary className="flex cursor-pointer list-none items-center justify-between text-sm font-semibold text-ink-900">
        How to read Grad-CAM
        <span className="text-ink-400 transition-transform group-open:rotate-45" aria-hidden="true">+</span>
      </summary>
      <ul className="mt-3 list-disc space-y-2 pl-5 text-sm leading-6 text-ink-700">
        <li>Grad-CAM (Selvaraju et al., 2017) weights the network's last feature maps by how much they raise the chosen label's score.</li>
        <li>It shows where the evidence for a score came from. It is not a map of lesions and does not prove that a condition is present or absent.</li>
        <li>The map is coarse: a 7 × 7 grid for DenseNet121, stretched to the image size.</li>
        <li>A map can look convincing even when the score is wrong, and can be drawn for labels far below their threshold.</li>
        <li>When the trained weights are replaced by random ones, the maps no longer resemble the trained ones (see Model Performance), so they depend on what the model learned.</li>
      </ul>
    </details>
  );
}

function AnalysisList({ items, current, info }: { items: HistoryItem[]; current?: string; info: Map<string, LabelInfo> }) {
  const shown = items.filter((h) => h.id !== current).slice(0, 12);
  if (shown.length === 0) return <p className="muted">No other analyses yet.</p>;
  return (
    <ul className="grid gap-x-8 sm:grid-cols-2 xl:grid-cols-3">
      {shown.map((h) => (
        <li key={h.id} className="border-b border-paper-line">
          <Link to={`/explain/${h.id}`} className="group flex items-center gap-4 rounded-md py-3 pr-2 hover:bg-white">
            <img src={imageUrl(h.id)} alt="" loading="lazy" className="h-16 w-16 shrink-0 rounded-md bg-viewer object-contain" />
            <span className="min-w-0 flex-1 space-y-1">
              <span className="block truncate text-sm font-semibold text-ink-900 group-hover:underline" title={h.filename}>{h.filename}</span>
              <span className="block text-xs text-ink-500">{when(h.created)}</span>
              {h.above_threshold.length > 0
                ? <span className="flex flex-wrap gap-1">{h.above_threshold.map((c) => (
                    <span key={c} title={info.get(c)?.name ?? c} className="rounded bg-amber-50 px-1.5 py-0.5 text-[11px] font-semibold text-ink-900 ring-1 ring-amber-300">{c}</span>))}
                  </span>
                : <span className="block text-xs italic text-ink-500">No label at threshold</span>}
            </span>
          </Link>
        </li>
      ))}
    </ul>
  );
}

function ViewerSkeleton() {
  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_340px] xl:grid-cols-[minmax(0,1fr)_380px]" aria-busy="true" aria-label="Loading">
      <div className="aspect-[1/1.05] w-full animate-pulse rounded-2xl bg-ink-900" />
      <div className="space-y-3"><Skeleton className="h-4 w-1/3" /><Skeleton className="h-8 w-2/3" /><Skeleton className="h-12 w-1/2" /><Skeleton className="h-3 w-full" /></div>
    </div>
  );
}
