import { useEffect, useState } from "react";
import { api, ApiError, figureUrl } from "../api";
import { Card, ErrorText, fmt, NotRunYet } from "../components/ui";

const VAL_COLS: [string, string][] = [
  ["run_id", "Run"], ["best_epoch", "Best epoch"], ["val_macro_pr_auc_all", "Macro PR-AUC"],
  ["val_macro_pr_auc_supported", "Macro PR-AUC (≥5 pos.)"], ["val_macro_roc_auc_supported", "Macro ROC-AUC (≥5)"],
  ["val_macro_f1_supported", "Macro F1 (≥5)"], ["val_micro_f1", "Micro F1"], ["val_sample_f1", "Sample F1"],
  ["val_hamming_loss", "Hamming loss"], ["val_hamming_all_negative_reference", "Hamming, predict-nothing"],
  ["val_exact_match", "Exact match"],
];
const TEST_METRICS: [string, string, "lw" | "ex"][] = [
  ["macro_pr_auc_supported", "Macro PR-AUC (≥5 pos.)", "lw"], ["macro_roc_auc_supported", "Macro ROC-AUC (≥5)", "lw"],
  ["macro_f1_supported", "Macro F1 (≥5)", "lw"], ["micro_f1", "Micro F1", "lw"],
  ["sample_f1", "Sample F1", "ex"], ["sample_f1_labelled", "Sample F1 (labelled images)", "ex"],
  ["hamming_loss", "Hamming loss", "ex"], ["hamming_loss_all_negative", "Hamming, predict-nothing", "ex"],
  ["exact_match", "Exact match", "ex"],
];

function Figures({ paths }: { paths: string[] }) {
  if (!paths.length) return null;
  return (
    <div className="mt-4 grid gap-4 lg:grid-cols-2">
      {paths.map((p) => (
        <figure key={p}><img src={figureUrl(p)} alt={p} className="w-full rounded border border-slate-200" />
          <figcaption className="text-xs text-slate-500">{p}</figcaption></figure>))}
    </div>
  );
}

export default function Performance() {
  const [perf, setPerf] = useState<any>(null);
  const [ds, setDs] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.performance().then(setPerf).catch((e: ApiError) => setError(e.message));
    api.dataset().then(setDs).catch(() => undefined);
  }, []);
  const val = perf?.validation;
  const test = perf?.test;
  return (
    <div className="space-y-5">
      <h1 className="text-2xl font-bold">Model Performance Laboratory</h1>
      <p className="max-w-3xl text-sm text-slate-700">
        Every number here is read from files written by the evaluation scripts. Validation numbers guided
        development choices and are optimistic (best epoch and thresholds chosen on the same images). Test
        numbers come from one final evaluation with choices frozen beforehand.
      </p>
      <ErrorText error={error} />

      <Card title="Experiments">
        <ul className="list-inside list-disc text-sm text-slate-700">
          <li>E0: baseline CNN from the course document (3 conv blocks, random init, Adam 1e-3, 20 epochs, BCE)</li>
          <li>E1: DenseNet121 pretrained on ImageNet, BCE</li>
          <li>E2: E1 + mild augmentation</li>
          <li>E3: best of E1/E2 + weighted BCE</li>
          <li>E4: best of E1/E2 + focal loss</li>
        </ul>
      </Card>

      <Card title="Validation comparison">
        {!val ? <NotRunYet what="Validation evaluation" /> : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead><tr className="text-left text-xs text-slate-500">{VAL_COLS.map(([, h]) => <th key={h} className="py-1 pr-3">{h}</th>)}</tr></thead>
              <tbody>{val.runs.map((r: any) => (
                <tr key={r.run_id} className="border-t border-slate-100">
                  {VAL_COLS.map(([k]) => <td key={k} className="py-1 pr-3 tabular-nums">{typeof r[k] === "number" && k !== "best_epoch" ? fmt(r[k]) : r[k]}</td>)}
                </tr>))}</tbody>
            </table>
            <p className="mt-2 text-xs text-slate-500">{val.note}</p>
          </div>)}
        <Figures paths={perf?.figures?.val ?? []} />
      </Card>

      <Card title="Test: baseline vs. final model (one evaluation)">
        {!test ? <NotRunYet what="Test evaluation" /> : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead><tr className="text-left text-xs text-slate-500"><th className="py-1 pr-3">Metric</th>
                {Object.keys(test.models).map((rid) => <th key={rid} className="py-1 pr-3">{rid} (95% CI)</th>)}</tr></thead>
              <tbody>{TEST_METRICS.map(([k, label, kind]) => (
                <tr key={k} className="border-t border-slate-100">
                  <td className="py-1 pr-3">{label}</td>
                  {Object.entries(test.models).map(([rid, m]: [string, any]) => {
                    const v = kind === "lw" ? m.label_wise[k] : m.multilabel.example_based[k];
                    const ci = test.bootstrap?.models?.[rid]?.[k];
                    return <td key={rid} className="py-1 pr-3 tabular-nums">{fmt(v)}{ci?.low != null ? ` (${fmt(ci.low)}–${fmt(ci.high)})` : ""}</td>;
                  })}
                </tr>))}</tbody>
            </table>
            <p className="mt-2 text-xs text-slate-500">{test.n_images} test images; evaluated {test.evaluated}. Paired differences are in results/test/test_metrics.json.</p>
          </div>)}
        <Figures paths={perf?.figures?.test ?? []} />
      </Card>

      <Card title="Grad-CAM figures (validation images)">
        {perf?.figures?.gradcam?.length ? <Figures paths={perf.figures.gradcam} /> : <NotRunYet what="Grad-CAM figures" />}
      </Card>

      <Card title="Dataset exploration">
        {ds?.overview ? <Figures paths={ds.overview.figures} /> : <NotRunYet what="EDA" />}
      </Card>
    </div>
  );
}
