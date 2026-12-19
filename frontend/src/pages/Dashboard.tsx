import { useState } from "react";
import { Link } from "react-router-dom";
import { api, ModelStatus, sampleImageUrl } from "../api";
import Icon from "../components/Icon";
import LabelImbalance from "../components/LabelImbalance";
import { Card, ErrorState, fmt, Loading, NotAvailable, runName, Skeleton, Stat } from "../components/ui";
import { useApi } from "../useApi";

const STEPS = [
  ["/analysis", "upload", "Upload", "Add a colour photograph of the retina (fundus image)."],
  ["/analysis", "bars", "Model scores", "One independent score for each of the 45 labels."],
  ["/explain", "eye", "Grad-CAM", "See which image regions raised a label's score."],
  ["/history", "file", "Report", "Print or save a report; past analyses are kept here."],
] as const;

const pct = (a: number, b: number) => `${Math.round((100 * a) / b)}%`;

function ModelBox({ status, offline }: { status: ModelStatus | null; offline: boolean }) {
  if (!status) return offline ? <p className="muted">Model status unavailable while the server is not reachable.</p> : <Loading lines={2} />;
  if (!status.available) return <NotAvailable compact detail={status.reason} />;
  const v = status.val_scores, t = status.test_scores;
  return (
    <div className="space-y-3 text-sm">
      <div>
        {(status.interim || status.is_frozen_final) && <p className="text-xs font-semibold uppercase tracking-wide text-accent-700">{status.is_frozen_final ? "Final model" : "Interim model"}</p>}
        <p className="text-base font-semibold text-slate-900">{runName(status.run_id)}</p>
      </div>
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5">
        {t && <>
          <dt className="text-slate-500">Test split</dt>
          <dd>macro PR-AUC <strong className="tabular-nums">{fmt(t.macro_pr_auc)}</strong> ({t.n_labels_all} labels), sample F1 {fmt(t.sample_f1)}</dd>
        </>}
        <dt className="text-slate-500">Validation split</dt>
        <dd>{v ? <>macro PR-AUC <strong className="tabular-nums">{fmt(v.macro_pr_auc)}</strong> ({v.n_labels} labels), sample F1 {fmt(v.sample_f1)}</>
          : <>macro PR-AUC <strong className="tabular-nums">{fmt(status.val_macro_pr_auc)}</strong></>}</dd>
        {status.trained_at && <><dt className="text-slate-500">Trained</dt><dd>{status.trained_at.slice(0, 10)}</dd></>}
      </dl>
      <p className="text-xs text-slate-500">{t ? "Test scores come from one evaluation on unseen images, after every choice was fixed. Validation scores were used to choose the model, so they are optimistic."
        : "Validation scores were used to choose the model, so they are optimistic. Test scores appear after the final evaluation."} Macro PR-AUC averages the labels that have at least one case in that split.</p>
      {status.interim && <p className="text-xs text-slate-500">Used for the demo while the last experiments run; not yet the final choice.</p>}
    </div>
  );
}

export default function Dashboard({ status, backendError }: { status: ModelStatus | null; backendError: string | null }) {
  const ds = useApi(() => api.dataset());
  const hist = useApi(() => api.history());
  const [imgOk, setImgOk] = useState(true);
  const o = ds.data?.overview;
  const recent = (hist.data ?? []).slice(0, 3);

  return (
    <>
      {backendError && <ErrorState message={backendError} />}

      <section className="overflow-hidden rounded-lg border border-slate-200 bg-white shadow-sm">
        <div className="grid items-center gap-6 p-6 md:grid-cols-[1fr_auto] md:px-8 md:py-6">
          <div className="space-y-4">
            <p className="text-xs font-semibold uppercase tracking-wider text-accent-700">Multi-label retinal image analysis</p>
            <h1 className="text-3xl">RetinaCare</h1>
            <p className="max-w-xl text-base leading-7 text-slate-700">
              RetinaCare gives a separate model score for each of 45 retinal labels in one fundus photograph,
              and shows which parts of the image drove each score.
            </p>
            <Link to="/analysis" className="btn-primary">Analyse an image <Icon name="arrow" className="h-4 w-4" /></Link>
          </div>
          {imgOk && (
            <figure className="mx-auto w-52 md:w-56">
              <img src={sampleImageUrl} alt="Retinal fundus photograph from the training data" onError={() => setImgOk(false)}
                   className="aspect-square w-full rounded-lg bg-slate-900 object-cover" />
              <figcaption className="mt-2 text-xs leading-5 text-slate-500">
                Training image from the RFMiD dataset (Pachade et al., 2021), as provided by MedIMeta
                (Woerner et al., 2025). Labelled diabetic retinopathy in the dataset.
              </figcaption>
            </figure>
          )}
        </div>
      </section>

      <section aria-labelledby="how">
        <h2 id="how" className="mb-3">How it works</h2>
        <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {STEPS.map(([to, icon, title, text], i) => (
            <li key={title}>
              <Link to={to} className="flex h-full gap-3 rounded-lg border border-slate-200 bg-white p-4 shadow-sm hover:border-accent-200 hover:bg-accent-50">
                <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md bg-accent-50 text-accent-700">
                  <Icon name={icon} />
                </span>
                <span>
                  <span className="block text-sm font-semibold text-slate-900">{i + 1}. {title}</span>
                  <span className="mt-0.5 block text-sm text-slate-600">{text}</span>
                </span>
              </Link>
            </li>
          ))}
        </ol>
      </section>

      <div className="grid gap-6 lg:grid-cols-[1.4fr_1fr] [&>*]:min-w-0">
        <Card title="The data" className="min-w-0">
          {ds.loading ? <Loading /> : ds.error ? <ErrorState message={ds.error} onRetry={ds.retry} /> : !o ? (
            <p className="muted">Dataset summary not available.</p>
          ) : (
            <div className="space-y-5">
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                <Stat value={(o.n_images.train + o.n_images.val + o.n_images.test).toLocaleString()} label="images" />
                <Stat value={o.num_labels} label="labels" />
                <Stat value={pct(o.multi_label_images.train, o.n_images.train)} label="train images with 2+ labels" />
                <Stat value={pct(o.zero_label_images.train, o.n_images.train)} label="train images with no label" />
              </div>
              <p className="text-sm text-slate-600">
                Split into {o.n_images.train.toLocaleString()} training, {o.n_images.val} validation and {o.n_images.test} test
                images, as published. Counts come from the dataset's own label files.
              </p>
              {ds.data?.labels && <LabelImbalance rows={ds.data.labels} />}
            </div>
          )}
        </Card>

        <div className="space-y-6">
          <Card title="Model">
            <ModelBox status={status} offline={!!backendError} />
          </Card>
          {hist.loading ? <Card title="Recent analyses"><Skeleton className="h-10 w-full" /></Card>
            : recent.length > 0 && (
              <Card title="Recent analyses" action={<Link to="/history" className="link text-sm">All</Link>}>
                <ul className="divide-y divide-slate-100 text-sm">
                  {recent.map((h) => (
                    <li key={h.id} className="flex items-center justify-between gap-3 py-2">
                      <span className="min-w-0">
                        <span className="block text-slate-800">{h.created.slice(0, 16)}</span>
                        <span className="block truncate text-xs text-slate-500">
                          {h.above_threshold.length ? `At or above threshold: ${h.above_threshold.join(", ")}` : "No label at or above threshold"}
                        </span>
                      </span>
                      <Link to={`/analysis?id=${h.id}`} className="link shrink-0">Open</Link>
                    </li>
                  ))}
                </ul>
              </Card>
            )}
        </div>
      </div>
    </>
  );
}
