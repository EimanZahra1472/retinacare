import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, imageUrl, ModelStatus, sampleGradcamOf, sampleImageOf } from "../api";
import { clearBackground } from "../heat";
import Icon from "../components/Icon";
import LabelImbalance from "../components/LabelImbalance";
import { Container, ErrorState, Loading, NotAvailable } from "../components/ui";
import { CI, f3, sgn, testMetric, TestView } from "../perf";
import { useApi } from "../useApi";

// The hero shows real output of the served model on one VALIDATION image (listed in configs/demo_samples.json).
const HERO = { file: "002088.tiff", code: "DR", name: "diabetic retinopathy" };

export default function Dashboard({ status, backendError }: { status: ModelStatus | null; backendError: string | null }) {
  const ds = useApi(() => api.dataset());
  const perf = useApi(() => api.performance());
  const hist = useApi(() => api.history());
  const test: TestView | null = perf.data?.test ?? null;

  return (
    <>
      <Hero status={status} />
      <Container className="space-y-16 pt-12">
        {backendError && <ErrorState message={backendError} />}

        <section aria-labelledby="results-h" className="space-y-6">
          <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
            <div className="space-y-2">
              <p className="eyebrow">Test split{test ? ` · ${test.n_images} images, measured once` : !perf.loading && !perf.error ? " · not run yet" : ""}</p>
              <h2 id="results-h">Final model against the course baseline</h2>
            </div>
            <Link to="/performance" className="link shrink-0 text-sm">All five models and intervals</Link>
          </div>
          {perf.loading ? <Loading /> : perf.error ? <ErrorState message={perf.error} onRetry={perf.retry} />
            : !test ? <p className="muted">Test evaluation: not run yet.</p> : <KeyResults t={test} />}
        </section>

        <section aria-label="Label imbalance">
          {ds.loading ? <Loading /> : ds.error ? <ErrorState message={ds.error} onRetry={ds.retry} />
            : ds.data?.labels ? <LabelImbalance rows={ds.data.labels} /> : <p className="muted">Dataset summary not available.</p>}
          {ds.data?.overview && <DataFacts o={ds.data.overview} />}
        </section>

        {(hist.data ?? []).length > 0 && (
          <section aria-labelledby="recent-h" className="space-y-4">
            <div className="flex items-baseline justify-between gap-4">
              <h2 id="recent-h">Recent analyses</h2>
              <Link to="/history" className="link text-sm">Reports & History</Link>
            </div>
            <ul className="flex gap-4 overflow-x-auto pb-2">
              {hist.data!.slice(0, 6).map((h) => (
                <li key={h.id} className="w-36 shrink-0">
                  <Link to={`/analysis?id=${h.id}`} className="group block">
                    <img src={imageUrl(h.id)} alt="" loading="lazy" className="aspect-square w-full rounded-lg bg-viewer object-contain ring-2 ring-transparent transition group-hover:ring-ink-300" />
                    <span className="mt-1.5 block truncate text-sm font-medium text-ink-900 group-hover:underline">{h.filename}</span>
                    <span className="block truncate text-xs text-ink-500">{h.above_threshold.length ? h.above_threshold.join(" · ") : "No label at threshold"}</span>
                  </Link>
                </li>
              ))}
            </ul>
          </section>
        )}
      </Container>
    </>
  );
}

function Hero({ status }: { status: ModelStatus | null }) {
  const [heat, setHeat] = useState<string | null>(null);
  const [score, setScore] = useState<number | null>(null);
  const [imgOk, setImgOk] = useState(true);
  useEffect(() => {
    if (!status?.available) return;
    let live = true;
    const urls: string[] = [];
    fetch(sampleGradcamOf(HERO.file, HERO.code)).then(async (r) => {
      if (!r.ok) return;
      const s = Number(r.headers.get("X-Model-Score"));
      const m = await clearBackground(sampleImageOf(HERO.file), await r.blob());
      urls.push(m.clean, m.full);
      if (live) { setHeat(m.clean); setScore(Number.isFinite(s) ? s : null); }
    }).catch(() => undefined);
    return () => { live = false; urls.forEach((u) => URL.revokeObjectURL(u)); };
  }, [status?.available]);

  return (
    <section className="relative overflow-hidden bg-viewer text-white">
      <div className="pointer-events-none absolute -right-40 top-1/2 h-[720px] w-[720px] -translate-y-1/2 rounded-full bg-amber-600/10 blur-3xl" aria-hidden="true" />
      <div className="relative mx-auto grid max-w-7xl items-center gap-10 px-4 py-12 sm:px-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)] lg:px-10 lg:py-14">
        <div className="max-w-xl space-y-6">
          <p className="eyebrow !text-amber-300">Multi-label retinal image analysis</p>
          <h1 className="!text-4xl !leading-[1.05] !text-white sm:!text-5xl xl:!text-6xl">One photograph.<br />Forty-five model scores.</h1>
          <p className="text-lg leading-8 text-ink-200">
            RetinaCare scores each of 45 retinal labels separately in a fundus photograph, and shows which parts of the image raised each score.
          </p>
          <div className="flex flex-wrap items-center gap-4">
            <Link to="/analysis" className="btn-primary !px-5 !py-3 !text-base">Analyse an image <Icon name="arrow" className="h-4 w-4" /></Link>
            <Link to="/explain" className="text-sm font-medium text-ink-100 underline decoration-amber-400 underline-offset-4 hover:text-white">How the explanations work</Link>
          </div>
          {status && !status.available && <div className="max-w-md text-ink-900"><NotAvailable compact detail={status.reason} /></div>}
        </div>

        {imgOk && (
          <figure className="mx-auto w-full max-w-[min(540px,calc(100vh-200px))]">
            <div className="relative aspect-square">
              <img src={sampleImageOf(HERO.file)} alt={`Validation image ${HERO.file}`} onError={() => setImgOk(false)}
                   className="absolute inset-0 h-full w-full animate-fade object-contain mix-blend-lighten" />
              {heat && <img src={heat} alt={`Grad-CAM map for ${HERO.code}, fading in and out`}
                            className="absolute inset-0 h-full w-full object-contain opacity-50 motion-safe:animate-breathe" />}
            </div>
            <figcaption className="mt-3 text-xs leading-5 text-ink-400">
              Validation image {HERO.file}, dataset labels DR, TSLN, LS. Grad-CAM for {HERO.name} ({HERO.code})
              {score !== null && <>, model score <span className="num text-ink-100">{score.toFixed(2)}</span></>} from the {status?.is_frozen_final ? "final" : "served"} model.
              {!heat && status?.available && " Loading the map…"}
            </figcaption>
          </figure>
        )}
      </div>
    </section>
  );
}

const KEYS: [string, string, string][] = [
  ["macro_pr_auc_supported", "Macro PR-AUC", "labels with 5+ test cases; our selection metric"],
  ["sample_f1", "Sample F1", "how well each image's set of labels was recovered"],
  ["exact_match", "Exact match", "images with every label right"],
];

const sgnRange = (c: CI) => `${sgn(c.low)} to ${sgn(c.high)}`;

function KeyResults({ t }: { t: TestView }) {
  const base = t.frozen.baseline_run_id, fin = t.frozen.final_run_id;
  const diff = t.bootstrap.differences[`${fin} - ${base}`];
  return (
    <div className="grid gap-y-10 md:grid-cols-3">
      {KEYS.map(([key, title, sub], i) => {
        const e = testMetric(t, fin, key), b = testMetric(t, base, key);
        const n = key === "macro_pr_auc_supported" ? t.models[fin].label_wise.macro_pr_auc_supported_n : null;
        return (
          <div key={key} className={`space-y-4 ${i > 0 ? "md:border-l md:border-paper-line md:pl-8" : ""} ${i < 2 ? "md:pr-8" : ""}`}>
            <div>
              <h3 className="font-display text-base">{title}</h3>
              <p className="text-xs text-ink-500">{n ? `${n} ` : ""}{sub}</p>
            </div>
            <p className="num font-display text-6xl font-semibold leading-none tracking-tight text-ink-950">{f3(e.v)}</p>
            <Bars final={e.v} base={b.v} />
            <p className="text-xs leading-5 text-ink-600">
              {e.ci && <>95% interval <span className="num">{f3(e.ci.low)}–{f3(e.ci.high)}</span>. </>}
              {diff?.[key] && <>Difference from the baseline: <span className="num font-semibold text-ink-900">{sgnRange(diff[key])}</span>.</>}
            </p>
          </div>
        );
      })}
      <p className="text-xs leading-5 text-ink-500 md:col-span-3">
        Final model {fin.split("_")[0]}, baseline {base.split("_")[0]}. Measured once on unseen images, after every choice was fixed on validation.
        The final model is not the best of the five on every measure; see Model Performance.
      </p>
    </div>
  );
}

function Bars({ final, base }: { final: number | null; base: number | null }) {
  const row = (label: string, v: number | null, cls: string) => (
    <div className="grid grid-cols-[4.5rem_minmax(0,1fr)_2.75rem] items-center gap-2 text-xs">
      <span className="text-ink-600">{label}</span>
      <span className="h-2 rounded-full bg-ink-100"><span className={`block h-2 origin-left animate-fill rounded-full ${cls}`} style={{ width: `${(v ?? 0) * 100}%` }} /></span>
      <span className="num text-right text-ink-700">{f3(v)}</span>
    </div>
  );
  return <div className="space-y-1.5">{row("Final", final, "bg-ink-900")}{row("Baseline", base, "bg-ink-500")}</div>;
}

function DataFacts({ o }: { o: any }) {
  const pct = (a: number, b: number) => `${Math.round((100 * a) / b)}%`;
  const facts: [string, string][] = [
    [(o.n_images.train + o.n_images.val + o.n_images.test).toLocaleString(), `images, split ${o.n_images.train.toLocaleString()} / ${o.n_images.val} / ${o.n_images.test} as published`],
    [String(o.num_labels), "labels, each with its own score and threshold"],
    [pct(o.multi_label_images.train, o.n_images.train), "of training images have two or more labels"],
    [pct(o.zero_label_images.train, o.n_images.train), "of training images have no label"],
  ];
  return (
    <dl className="mt-10 grid grid-cols-2 gap-x-8 gap-y-6 border-t border-paper-line pt-8 lg:grid-cols-4">
      {facts.map(([v, l]) => (
        <div key={l}>
          <dt className="sr-only">{l}</dt>
          <dd className="num font-display text-3xl font-semibold text-ink-950">{v}</dd>
          <dd className="mt-1 text-sm leading-5 text-ink-600">{l}</dd>
        </div>
      ))}
    </dl>
  );
}
