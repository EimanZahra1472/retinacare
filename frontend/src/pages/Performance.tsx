import { api, figureUrl } from "../api";
import { Card, ErrorState, figureTitle, fmt, Loading, NotRunYet, PageHeader, runName } from "../components/ui";
import { useApi } from "../useApi";

const VAL_COLS: [string, string][] = [
  ["val_macro_pr_auc_all", "Macro PR-AUC, labels with 1+"], ["val_macro_pr_auc_supported", "Macro PR-AUC, labels with 5+"],
  ["val_macro_roc_auc_supported", "Macro ROC-AUC, 5+"], ["val_macro_f1_supported", "Macro F1, 5+"],
  ["val_micro_f1", "Micro F1"], ["val_sample_f1", "Sample F1"], ["val_hamming_loss", "Hamming loss"],
  ["val_hamming_all_negative_reference", "Hamming loss if nothing predicted"], ["val_exact_match", "Exact match"],
];
const TEST_METRICS: [string, string, "lw" | "ex" | "lw05"][] = [
  ["macro_pr_auc_all", "Macro PR-AUC, labels with 1+ cases", "lw"],
  ["macro_pr_auc_supported", "Macro PR-AUC, labels with 5+ cases", "lw"], ["macro_roc_auc_supported", "Macro ROC-AUC, 5+", "lw"],
  ["macro_f1_supported", "Macro F1, 5+", "lw"], ["macro_f1_supported", "Macro F1, 5+, threshold 0.5", "lw05"],
  ["micro_f1", "Micro F1", "lw"], ["micro_f1", "Micro F1, threshold 0.5", "lw05"],
  ["sample_f1", "Sample F1", "ex"], ["sample_f1_labelled", "Sample F1, images with a label", "ex"],
  ["hamming_loss", "Hamming loss", "ex"], ["hamming_loss_all_negative", "Hamming loss if nothing predicted", "ex"],
  ["exact_match", "Exact match", "ex"],
];
const DIFF_METRICS: [string, string][] = [
  ["macro_pr_auc_supported", "Macro PR-AUC, 5+"], ["macro_f1_supported", "Macro F1, 5+"],
  ["micro_f1", "Micro F1"], ["sample_f1", "Sample F1"], ["exact_match", "Exact match"],
];
const signed = (v: number) => (v >= 0 ? "+" : "") + v.toFixed(3);
const EXPERIMENTS = [
  ["E0", "Baseline CNN from the course brief: three convolution blocks, trained from scratch"],
  ["E1", "DenseNet121 pretrained on ImageNet"],
  ["E2", "E1 with mild image augmentation"],
  ["E3", "E2 with a class-weighted loss (augmentation chosen on validation results)"],
  ["E4", "E2 with focal loss"],
];

function Figures({ paths }: { paths: string[] }) {
  if (!paths.length) return null;
  return (
    <div className="mt-5 grid gap-5 lg:grid-cols-2">
      {paths.map((p) => (
        <figure key={p} className="space-y-1">
          <img src={figureUrl(p)} alt={figureTitle(p)} className="w-full rounded-md border border-slate-200 bg-white" />
          <figcaption className="text-xs text-slate-600">{figureTitle(p)}</figcaption>
        </figure>))}
    </div>
  );
}

export default function Performance() {
  const perf = useApi(() => api.performance());
  const ds = useApi(() => api.dataset());
  const val = perf.data?.validation;
  const test = perf.data?.test;
  return (
    <>
      <PageHeader title="Model Performance"
        intro="Every number here comes from the saved evaluation results. Validation scores guided the design choices and are optimistic. Test scores come from one final evaluation, made after all choices were fixed." />
      {perf.error && <ErrorState message={perf.error} onRetry={perf.retry} />}

      <Card title="Experiments">
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-sm">
          {EXPERIMENTS.map(([k, v]) => (<div key={k} className="contents"><dt className="font-semibold text-slate-900">{k}</dt><dd className="text-slate-700">{v}</dd></div>))}
        </dl>
      </Card>

      {!perf.error && (<>
      <Card title="Validation results">
        {perf.loading ? <Loading /> : !val ? <NotRunYet what="Validation evaluation" /> : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead><tr className="text-left text-xs font-medium text-slate-500">
                  <th className="py-2 pr-4">Model</th>{VAL_COLS.map(([, h]) => <th key={h} className="py-2 pr-4">{h}</th>)}</tr></thead>
                <tbody>{val.runs.map((r: any) => (
                  <tr key={r.run_id} className="border-t border-slate-100">
                    <td className="whitespace-nowrap py-2 pr-4 font-medium">{runName(r.run_id)}</td>
                    {VAL_COLS.map(([k]) => <td key={k} className="py-2 pr-4 tabular-nums">{fmt(r[k])}</td>)}
                  </tr>))}</tbody>
              </table>
            </div>
            <p className="mt-3 text-xs text-slate-500">Validation split. The best epoch and the thresholds were chosen on these same images.</p>
          </>)}
        <Figures paths={perf.data?.figures?.val ?? []} />
      </Card>

      <Card title="Test results: all five models (final model: E3)">
        {perf.loading ? <Loading /> : !test ? <NotRunYet what="Test evaluation" /> : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead><tr className="text-left text-xs font-medium text-slate-500"><th className="py-2 pr-4">Metric</th>
                  {Object.keys(test.models).sort().map((rid) => <th key={rid} className="py-2 pr-4">{runName(rid)} <span className="font-normal">(95% CI)</span></th>)}</tr></thead>
                <tbody>{TEST_METRICS.map(([k, label, kind]) => (
                  <tr key={kind + k} className="border-t border-slate-100">
                    <td className="py-2 pr-4">{label}</td>
                    {Object.entries(test.models).sort(([a], [b]) => a.localeCompare(b)).map(([rid, m]: [string, any]) => {
                      const v = kind === "lw" ? m.label_wise[k] : kind === "lw05" ? m["at_threshold_0.5"]?.label_wise?.[k]
                        : m.multilabel.example_based[k];
                      const ci = kind === "lw05" ? undefined : test.bootstrap?.models?.[rid]?.[k];
                      return <td key={rid} className="py-2 pr-4 tabular-nums">{fmt(v)}{ci?.low != null ? <span className="text-slate-500"> ({fmt(ci.low)} to {fmt(ci.high)})</span> : ""}</td>;
                    })}
                  </tr>))}</tbody>
              </table>
            </div>
            <p className="mt-3 text-xs text-slate-500">Test split, {test.n_images} images, evaluated once on {String(test.evaluated).slice(0, 10)}, with the thresholds chosen on validation (except the rows marked "threshold 0.5"). Brackets: 95% bootstrap interval.</p>
            <h3 className="mt-6 text-sm font-semibold text-slate-900">Paired differences on the test split (95% intervals)</h3>
            <p className="mt-1 text-xs text-slate-500">Each comparison was fixed before the test run. If an interval includes 0, the test set cannot tell the two models apart on that metric.</p>
            <div className="mt-2 overflow-x-auto">
              <table className="w-full text-sm">
                <thead><tr className="text-left text-xs font-medium text-slate-500"><th className="py-2 pr-4">Comparison</th>
                  {DIFF_METRICS.map(([, h]) => <th key={h} className="py-2 pr-4">{h}</th>)}</tr></thead>
                <tbody>{Object.entries(test.bootstrap?.differences ?? {}).map(([pair, d]: [string, any]) => {
                  const [b, a] = pair.split(" - ");
                  return (
                    <tr key={pair} className="border-t border-slate-100">
                      <td className="whitespace-nowrap py-2 pr-4">{runName(b)} <span className="text-slate-500">minus</span> {runName(a)}</td>
                      {DIFF_METRICS.map(([k]) => {
                        const c = d[k];
                        const zero = c?.low != null && c.low <= 0 && c.high >= 0;
                        return <td key={k} className="whitespace-nowrap py-2 pr-4 tabular-nums">{c?.low != null ? `${signed(c.low)} to ${signed(c.high)}` : "n/a"}
                          {zero && <span className="ml-1 text-xs text-slate-500">(includes 0)</span>}</td>;
                      })}
                    </tr>);
                })}</tbody>
              </table>
            </div>
          </>)}
        <Figures paths={perf.data?.figures?.test ?? []} />
      </Card>

      <Card title="Grad-CAM examples">
        {perf.loading ? <Loading lines={1} /> : perf.data?.figures?.gradcam?.length ? <Figures paths={perf.data.figures.gradcam} /> : <NotRunYet what="Grad-CAM figures" />}
      </Card>

      <Card title="About the data">
        {ds.loading ? <Loading lines={1} /> : ds.data?.overview ? <Figures paths={ds.data.overview.figures} /> : <NotRunYet what="Data exploration" />}
      </Card>
      </>)}
    </>
  );
}
