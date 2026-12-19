import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, HistoryItem, ModelStatus } from "../api";
import { Card, ErrorText, fmt, NotAvailable } from "../components/ui";

const MODULES = [
  ["/analysis", "Retinal Image Analysis", "Upload a fundus image and see a model score for each of the 45 labels."],
  ["/explain", "Explainable AI", "Grad-CAM maps: which image regions raised a label's score."],
  ["/performance", "Model Performance Lab", "Baseline vs. proposed models, metrics and training curves."],
  ["/learn", "Eye Health Learning Center", "Short sourced articles on retinal conditions in the dataset."],
  ["/history", "Reports & History", "Past analyses and printable reports."],
] as const;

export default function Dashboard({ status, backendError }: { status: ModelStatus | null; backendError: string | null }) {
  const [ds, setDs] = useState<any>(null);
  const [hist, setHist] = useState<HistoryItem[] | null>(null);
  useEffect(() => {
    api.dataset().then(setDs).catch(() => setDs(null));
    api.history().then(setHist).catch(() => setHist(null));
  }, []);
  const o = ds?.overview;
  return (
    <div className="space-y-5">
      <h1 className="text-2xl font-bold">Dashboard</h1>
      <p className="max-w-3xl text-sm text-slate-700">
        RetinaCare is the demonstration app of a CS320 (Artificial Neural Networks & Deep Learning) project on
        multi-label retinal disease recognition: one fundus image can carry several of 45 labels, and the
        model gives an independent score for each. It is an academic exercise, not a medical device.
      </p>
      <ErrorText error={backendError} />
      <div className="grid gap-5 md:grid-cols-2">
        <Card title="Model in use">
          {!status ? <p className="text-sm">loading…</p> : !status.available ? <NotAvailable reason={status.reason} /> : (
            <dl className="grid grid-cols-2 gap-1 text-sm">
              <dt className="text-slate-500">Run</dt><dd>{status.run_id}</dd>
              <dt className="text-slate-500">Architecture</dt><dd>{status.architecture}</dd>
              <dt className="text-slate-500">Frozen final model</dt><dd>{status.is_frozen_final ? "yes" : "no"}</dd>
              <dt className="text-slate-500">Selected epoch</dt><dd>{status.best_epoch}</dd>
              <dt className="text-slate-500">Val macro PR-AUC</dt><dd>{fmt(status.val_macro_pr_auc)} (validation; used for selection)</dd>
            </dl>)}
        </Card>
        <Card title="Dataset (MedIMeta fundus, from RFMiD)">
          {!o ? <p className="text-sm text-slate-500">Dataset summary not available.</p> : (
            <dl className="grid grid-cols-2 gap-1 text-sm">
              <dt className="text-slate-500">Images (train / val / test)</dt>
              <dd>{o.n_images.train} / {o.n_images.val} / {o.n_images.test}</dd>
              <dt className="text-slate-500">Labels</dt><dd>{o.num_labels}</dd>
              <dt className="text-slate-500">Train images with no label</dt><dd>{o.zero_label_images.train}</dd>
              <dt className="text-slate-500">Train images with 2+ labels</dt><dd>{o.multi_label_images.train}</dd>
              <dt className="text-slate-500">Mean labels per train image</dt><dd>{o.mean_labels_per_image.train}</dd>
            </dl>)}
          {o && <p className="mt-2 text-xs text-slate-500">Source: {o.source}.</p>}
        </Card>
      </div>
      <div className="grid gap-4 md:grid-cols-3">
        {MODULES.map(([to, title, text]) => (
          <Link key={to} to={to} className="rounded-lg border border-slate-200 bg-white p-4 hover:border-blue-400">
            <p className="font-semibold text-blue-800">{title}</p>
            <p className="mt-1 text-sm text-slate-600">{text}</p>
          </Link>))}
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <p className="font-semibold">Analyses so far</p>
          <p className="mt-1 text-3xl font-bold tabular-nums">{hist ? hist.length : "n/a"}</p>
        </div>
      </div>
    </div>
  );
}
