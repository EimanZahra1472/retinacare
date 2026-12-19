import { ReactNode } from "react";
import { DISCLAIMER, ModelStatus } from "../api";
import Icon from "./Icon";

export function Card({ title, action, children, className = "" }: {
  title?: ReactNode; action?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={`rounded-lg border border-slate-200 bg-white p-5 shadow-sm ${className}`}>
      {(title || action) && (
        <div className="mb-4 flex items-center justify-between gap-3">
          {title && <h2>{title}</h2>}
          {action}
        </div>
      )}
      {children}
    </section>
  );
}

export function PageHeader({ title, intro }: { title: string; intro?: ReactNode }) {
  return (
    <header className="space-y-2">
      <h1>{title}</h1>
      {intro && <p className="max-w-3xl text-sm leading-6 text-slate-600">{intro}</p>}
    </header>
  );
}

/** Compact academic-use note for the analysis and explanation pages. */
export function Disclaimer() {
  return (
    <p role="note" className="flex items-start gap-2 rounded-md border border-slate-200 bg-slate-100 px-3 py-2 text-sm text-slate-700">
      <Icon name="info" className="mt-0.5 h-4 w-4 shrink-0 text-slate-500" />
      <span><strong className="font-semibold">{DISCLAIMER}</strong> The numbers are model scores, not findings. No treatment advice is given.</span>
    </p>
  );
}

/** Shown in place of model output while no trained model is served. Plain wording; details on hover. */
export function NotAvailable({ detail, compact = false }: { detail?: string; compact?: boolean }) {
  return (
    <div title={detail} className={`flex items-start gap-3 rounded-md border border-dashed border-slate-300 bg-slate-50 ${compact ? "p-3" : "p-4"}`}>
      <Icon name="clock" className="mt-0.5 h-5 w-5 shrink-0 text-slate-500" />
      <div>
        <p className="text-sm font-semibold text-slate-800">Not available yet</p>
        <p className="text-sm text-slate-600">The model is still being trained. Scores appear here once a trained model is ready.</p>
      </div>
    </div>
  );
}

export function NotRunYet({ what }: { what: string }) {
  return <p className="text-sm text-slate-500">{what}: not run yet.</p>;
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div role="alert" className="flex items-start gap-3 rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-900">
      <Icon name="alert" className="mt-0.5 h-5 w-5 shrink-0" />
      <div className="flex-1">{message}</div>
      {onRetry && <button onClick={onRetry} className="font-semibold underline">Try again</button>}
    </div>
  );
}

export function Skeleton({ className = "h-4 w-full" }: { className?: string }) {
  return <div className={`animate-pulse rounded bg-slate-200 ${className}`} aria-hidden="true" />;
}

export function Loading({ lines = 3 }: { lines?: number }) {
  return (
    <div className="space-y-2" aria-busy="true" aria-label="Loading">
      {Array.from({ length: lines }, (_, i) => <Skeleton key={i} className={`h-4 ${i === lines - 1 ? "w-2/3" : "w-full"}`} />)}
    </div>
  );
}

export function SmokeBanner({ status }: { status: ModelStatus | null }) {
  if (!status?.smoke) return null;
  return (
    <div className="bg-red-700 px-4 py-2 text-center text-sm font-semibold text-white">
      Test model in use: pipeline check only. Every score shown is meaningless.
    </div>
  );
}

/** Which trained model is serving, with its saved scores and the split they come from. */
export function ModelNote({ status }: { status: ModelStatus | null }) {
  if (!status?.available || status.smoke) return null;
  const v = status.val_scores, t = status.test_scores;
  const tag = status.is_frozen_final ? "Final model" : "Interim model";
  return (
    <div className="flex flex-col gap-2 rounded-lg border border-accent-200 bg-accent-50 px-4 py-3 text-sm text-slate-700 sm:flex-row sm:items-start sm:gap-3">
      <span className="w-fit shrink-0 rounded bg-accent-700 px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-white">{tag}</span>
      <div className="space-y-0.5">
        <p className="font-medium text-slate-900">{runName(status.run_id)}</p>
        {status.interim && <p>Chosen on validation results before the final model was fixed; the final model may differ.</p>}
        {v && <p><span className="font-medium">Validation split:</span> macro PR-AUC {fmt(v.macro_pr_auc)} ({v.n_labels} labels), sample F1 {fmt(v.sample_f1)}. Optimistic, because these images also chose the model and its thresholds.</p>}
        <p><span className="font-medium">Test split:</span> {t ? <>macro PR-AUC {fmt(t.macro_pr_auc)} ({t.n_labels_all} labels), sample F1 {fmt(t.sample_f1)}. Measured once, after every choice was fixed.</> : "not run yet."}</p>
      </div>
    </div>
  );
}

export function Stat({ value, label }: { value: ReactNode; label: string }) {
  return (
    <div>
      <p className="text-2xl font-semibold tabular-nums text-slate-900">{value}</p>
      <p className="text-xs uppercase tracking-wide text-slate-500">{label}</p>
    </div>
  );
}

export const fmt = (v: unknown, d = 3) =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(d) : "n/a";

const RUN_NAMES: Record<string, string> = {
  E0_baseline_cnn: "Baseline CNN (E0)",
  E1_densenet_bce: "DenseNet121 (E1)",
  E2_densenet_aug_bce: "DenseNet121 + augmentation (E2)",
  E3_densenet_weighted_bce: "DenseNet121 + weighted loss (E3)",
  E4_densenet_focal: "DenseNet121 + focal loss (E4)",
};
export const runName = (id: string | null | undefined) => (id ? RUN_NAMES[id] ?? id : "");

/** Readable titles for result figures instead of file names. */
export function figureTitle(path: string): string {
  const f = path.split("/").pop()!.replace(".png", "");
  const fixed: Record<string, string> = {
    fig_label_counts: "Training images per label",
    fig_labels_per_image: "Number of labels per image, by split",
    fig_cooccurrence: "Labels that occur together (training split)",
    fig_sample_grid: "Example images with their labels",
    fig_training_curves: "Training curves",
    fig_by_true_count_sample_f1: "Sample F1 by number of true labels per image",
    fig_by_true_count_exact_match: "Exact-match ratio by number of true labels per image",
    fig_per_label_f1_E0_vs_final: "Per-label F1: baseline vs final model",
  };
  if (fixed[f]) return fixed[f];
  const cc = f.match(/^fig_(.+)_count_confusion$/);
  if (cc) return `True vs predicted number of labels: ${runName(cc[1])}`;
  if (f.startsWith("gradcam_val_")) return "Grad-CAM examples on validation images";
  if (f.startsWith("fig_sanity_")) return "Grad-CAM check: maps after the trained weights are replaced by random ones (validation images)";
  return f.replace(/[_-]+/g, " ");
}
