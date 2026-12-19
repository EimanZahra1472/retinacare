import { KeyboardEvent, ReactNode, useRef, useState } from "react";
import { api, figureUrl } from "../api";
import { Container, ErrorState, figureTitle, fmt, Loading, NotRunYet, PageHeader, runName } from "../components/ui";
import { CI, f3, RUN_ORDER, sgn, SHORT, testMetric, TestView, WHAT } from "../perf";
import { useApi } from "../useApi";

const METRICS: [string, string][] = [
  ["macro_pr_auc_supported", "Macro PR-AUC (5+ cases)"], ["sample_f1", "Sample F1"], ["exact_match", "Exact match"],
  ["macro_f1_supported", "Macro F1 (5+ cases)"], ["micro_f1", "Micro F1"],
];
const PAIR_TEXT: Record<string, string> = {
  "E1_densenet_bce - E0_baseline_cnn": "Pretrained DenseNet121 vs baseline",
  "E2_densenet_aug_bce - E1_densenet_bce": "Augmentation",
  "E3_densenet_weighted_bce - E2_densenet_aug_bce": "Weighted BCE loss",
  "E4_densenet_focal - E2_densenet_aug_bce": "Focal loss",
  "E3_densenet_weighted_bce - E0_baseline_cnn": "Final model vs baseline",
};
const verdict = (c: CI) => (c.low > 0 ? "Clear gain" : c.high < 0 ? "Clearly worse" : "No detectable difference");

export default function Performance() {
  const perf = useApi(() => api.performance());
  const [metric, setMetric] = useState(METRICS[0][0]);
  const test: TestView | null = perf.data?.test ?? null;
  const mLabel = METRICS.find(([k]) => k === metric)![1];

  return (
    <Container className="space-y-14 py-8">
      <PageHeader eyebrow="Model Performance" title="What the test set says"
        intro={test ? <>Five models, each evaluated once on {test.n_images} unseen test images after every choice had been fixed on validation. Every number here is read from the saved results.</>
          : "Every number here is read from the saved evaluation results."} />
      {perf.loading && <Loading />}
      {perf.error && <ErrorState message={perf.error} onRetry={perf.retry} />}
      {!perf.loading && !perf.error && !test && <NotRunYet what="Test evaluation" />}

      {test && (<>
        <section aria-labelledby="finding-h" className="grid gap-10 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
          <div className="space-y-5">
            <p className="eyebrow">Main finding</p>
            <h2 id="finding-h" className="!text-3xl !leading-tight">The pretrained DenseNet121 made the difference. The loss changes did not.</h2>
            <Finding t={test} />
          </div>
          <div className="space-y-4">
            <MetricPicker value={metric} onChange={setMetric} />
            <DiffChart t={test} metric={metric} label={mLabel} />
          </div>
        </section>

        <Section eyebrow={`Test · ${mLabel}`} title="All five models, with 95% intervals">
          <ModelChart t={test} metric={metric} />
          <p className="text-xs leading-5 text-ink-500">Intervals: {test.bootstrap.n_boot} bootstrap resamples of the test images (seed {test.bootstrap.seed}). They show uncertainty from the choice of test images only; each model was trained once.</p>
        </Section>

        <Section eyebrow="Test · per label" title="F1 per label, baseline vs final model"
                 aside={<Legend items={[["Baseline E0", "border-2 border-ink-500 bg-white"], ["Final E3", "bg-ink-950"]]} />}>
          <PerLabel t={test} />
        </Section>

        <Section eyebrow="Test · multi-label" title="Images with no, one, or several labels">
          <ByCount t={test} />
        </Section>

        <section aria-label="Full results" className="space-y-4">
          <Tabs tabs={[
            ["Test table", <TestTable t={test} />],
            ["Paired differences", <DiffTable t={test} />],
            ["Validation", <Validation val={perf.data?.validation} figures={perf.data?.figures?.val ?? []} />],
            ["Saved figures", <Figures paths={[...(perf.data?.figures?.test ?? []), ...(perf.data?.figures?.gradcam ?? [])]} />],
            ["Experiments", <Experiments />],
          ]} />
        </section>
      </>)}
    </Container>
  );
}

function Section({ eyebrow, title, aside, children }: { eyebrow: string; title: string; aside?: ReactNode; children: ReactNode }) {
  return (
    <section className="space-y-6 border-t border-paper-line pt-10">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div className="space-y-1.5"><p className="eyebrow">{eyebrow}</p><h2>{title}</h2></div>
        {aside}
      </div>
      {children}
    </section>
  );
}

function Legend({ items }: { items: [string, string][] }) {
  return (
    <p className="flex flex-wrap gap-4 text-xs text-ink-600">
      {items.map(([l, c]) => <span key={l} className="flex items-center gap-1.5"><span className={`h-3 w-3 rounded-full ${c}`} aria-hidden="true" />{l}</span>)}
    </p>
  );
}

function MetricPicker({ value, onChange }: { value: string; onChange: (k: string) => void }) {
  return (
    <div role="radiogroup" aria-label="Metric" className="flex flex-wrap gap-1.5">
      {METRICS.map(([k, l]) => (
        <button key={k} role="radio" aria-checked={value === k} onClick={() => onChange(k)}
                className={`rounded-full border px-3 py-1 text-xs font-medium transition-colors ${value === k ? "border-ink-950 bg-ink-950 text-white" : "border-ink-200 bg-white text-ink-700 hover:border-ink-400"}`}>
          {l}
        </button>
      ))}
    </div>
  );
}

function Finding({ t }: { t: TestView }) {
  const d = t.bootstrap.differences;
  const r = (pair: string) => d[pair]?.macro_pr_auc_supported;
  const pre = r("E1_densenet_bce - E0_baseline_cnn"), aug = r("E2_densenet_aug_bce - E1_densenet_bce");
  const w = r("E3_densenet_weighted_bce - E2_densenet_aug_bce"), fo = r("E4_densenet_focal - E2_densenet_aug_bce");
  const ex = d["E4_densenet_focal - E2_densenet_aug_bce"]?.exact_match;
  const n = t.models[t.frozen.final_run_id].label_wise.macro_pr_auc_supported_n;
  const rng = (c?: CI) => (c ? `${sgn(c.low)} to ${sgn(c.high)}` : "n/a");
  return (
    <div className="space-y-4 text-[15px] leading-7 text-ink-700">
      <p>Moving from the course baseline to an ImageNet-pretrained DenseNet121 (a new architecture and pretraining together) raised macro PR-AUC over the {n} labels with 5+ test cases by <strong className="num text-ink-950">{rng(pre)}</strong>. Mild augmentation added a smaller gain ({rng(aug)}).</p>
      <p>The two attempts to handle class imbalance gave no detectable change: weighted BCE {rng(w)}, focal loss {rng(fo)}. Focal loss lowered exact match ({rng(ex)}).</p>
      <p className="border-l-2 border-amber-400 pl-4 text-ink-800">The final model, E3, was chosen on validation by a rule fixed in advance. On test it is not better than E2, and we did not switch: choosing after seeing the test results would leak the test set.</p>
    </div>
  );
}

/** Paired differences as intervals around a zero line. */
function DiffChart({ t, metric, label }: { t: TestView; metric: string; label: string }) {
  const rows = (t.frozen.paired_differences ?? []).map(([a, b]) => {
    const key = `${b} - ${a}`;
    return { key, b, a, c: t.bootstrap.differences[key]?.[metric] as CI | undefined };
  }).filter((r) => r.c);
  if (!rows.length) return <p className="muted">No paired differences saved for {label}.</p>;
  const lo = Math.min(0, ...rows.map((r) => r.c!.low)), hi = Math.max(0, ...rows.map((r) => r.c!.high));
  const pad = (hi - lo) * 0.08, min = lo - pad, max = hi + pad;
  const x = (v: number) => `${((v - min) / (max - min)) * 100}%`;
  return (
    <figure className="space-y-2">
      <figcaption className="text-xs text-ink-600">Paired 95% intervals for the difference in {label} (second model minus first). The dashed line is no difference.</figcaption>
      <ul className="divide-y divide-paper-line">
        {rows.map(({ key, a, b, c }) => {
          const v = verdict(c!);
          return (
            <li key={key} className="grid grid-cols-1 gap-x-4 gap-y-1.5 py-3 sm:grid-cols-[11rem_minmax(0,1fr)_7.5rem] sm:items-center">
              <div className="text-sm"><p className="font-semibold text-ink-900">{PAIR_TEXT[key] ?? key}</p><p className="text-xs text-ink-500">{SHORT[b]} − {SHORT[a]}</p></div>
              <div className="relative h-6" role="img" aria-label={`${PAIR_TEXT[key] ?? key}: ${sgn(c!.low)} to ${sgn(c!.high)}, ${v.toLowerCase()}`}>
                <div className="absolute inset-y-0 w-px border-l border-dashed border-ink-400" style={{ left: x(0) }} />
                <div className={`absolute top-1/2 h-1.5 -translate-y-1/2 origin-left animate-fill rounded-full ${v === "Clear gain" ? "bg-ink-950" : v === "Clearly worse" ? "bg-red-700" : "bg-ink-400"}`}
                     style={{ left: x(c!.low), width: `calc(${x(c!.high)} - ${x(c!.low)})` }} />
              </div>
              <div className="text-xs sm:text-right"><p className="num text-ink-800">{sgn(c!.low)} to {sgn(c!.high)}</p>
                <p className={`font-semibold ${v === "Clear gain" ? "text-ink-950" : v === "Clearly worse" ? "text-red-800" : "text-ink-500"}`}>{v}</p></div>
            </li>
          );
        })}
      </ul>
      <div className="relative ml-0 h-4 text-[10px] text-ink-400 sm:ml-[12rem] sm:mr-[8.5rem]" aria-hidden="true">
        {-min / (max - min) > 0.18 && <span className="absolute" style={{ left: x(min) }}>{sgn(min)}</span>}
        <span className="absolute -translate-x-1/2" style={{ left: x(0) }}>0</span>
        <span className="absolute -translate-x-full" style={{ left: x(max) }}>{sgn(max)}</span>
      </div>
    </figure>
  );
}

function ModelChart({ t, metric }: { t: TestView; metric: string }) {
  const runs = RUN_ORDER.filter((r) => t.models[r]);
  const fin = t.frozen.final_run_id;
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  return (
    <figure>
      <ul className="space-y-1">
        {runs.map((r) => {
          const { v, ci } = testMetric(t, r, metric);
          const isFinal = r === fin;
          return (
            <li key={r} className="grid grid-cols-[minmax(0,9rem)_minmax(0,1fr)_3.5rem] items-center gap-4 py-2 sm:grid-cols-[13rem_minmax(0,1fr)_4rem]">
              <p className="text-sm"><span className={`font-semibold ${isFinal ? "text-ink-950" : "text-ink-700"}`}>{SHORT[r]}</span>{" "}
                <span className="text-ink-600">{WHAT[r]}</span>
                {isFinal && <span className="ml-1.5 rounded bg-ink-950 px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-white">final</span>}</p>
              <div className="relative h-6" role="img" aria-label={`${SHORT[r]}: ${f3(v)}${ci ? `, 95% interval ${f3(ci.low)} to ${f3(ci.high)}` : ""}`}>
                {ticks.map((tk) => <div key={tk} className="absolute inset-y-0 w-px bg-paper-line" style={{ left: `${tk * 100}%` }} />)}
                {ci && <div className="absolute top-1/2 h-1 -translate-y-1/2 rounded-full bg-ink-400" style={{ left: `${ci.low * 100}%`, width: `${(ci.high - ci.low) * 100}%` }} />}
                {v !== null && <div className={`absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 animate-fade rounded-full border-2 border-white ${isFinal ? "bg-ink-950" : "bg-ink-500"}`} style={{ left: `${v * 100}%` }} />}
              </div>
              <p className="num text-right text-sm font-semibold text-ink-900">{f3(v)}</p>
            </li>
          );
        })}
      </ul>
      <div className="relative ml-[calc(9rem+1rem)] mr-[calc(3.5rem+1rem)] h-4 text-[10px] text-ink-400 sm:ml-[calc(13rem+1rem)] sm:mr-[calc(4rem+1rem)]" aria-hidden="true">
        {ticks.map((tk) => <span key={tk} className="num absolute -translate-x-1/2" style={{ left: `${tk * 100}%` }}>{tk}</span>)}
      </div>
    </figure>
  );
}

function PerLabel({ t }: { t: TestView }) {
  const base = t.frozen.baseline_run_id, fin = t.frozen.final_run_id;
  const num = (r: Record<string, string>, k: string) => Number(r[k]);
  const b = new Map((t.per_label[base] ?? []).map((r) => [r.label, r]));
  const rows = (t.per_label[fin] ?? []).filter((r) => num(r, "support") >= t.min_support).sort((x, y) => num(y, "support") - num(x, "support"));
  if (!rows.length) return <p className="muted">Per-label results not saved.</p>;
  return (
    <figure className="space-y-3">
      <ul className="grid gap-x-12 lg:grid-cols-2">
        {rows.map((r) => {
          const f = num(r, "f1"), f0 = b.has(r.label) ? num(b.get(r.label)!, "f1") : null;
          return (
            <li key={r.label} className="grid grid-cols-[minmax(0,10rem)_minmax(0,1fr)_2.5rem] items-center gap-3 border-b border-paper-line py-2">
              <p className="min-w-0 truncate text-sm" title={`${r.label}: ${num(r, "support")} test cases`}>
                <span className="font-semibold text-ink-900">{r.label}</span> <span className="num text-xs text-ink-500">({num(r, "support")})</span>
              </p>
              <div className="relative h-5" role="img" aria-label={`${r.label}: baseline F1 ${f3(f0)}, final F1 ${f3(f)}`}>
                <div className="absolute inset-x-0 top-1/2 h-px bg-paper-line" />
                {f0 !== null && <div className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-ink-300" style={{ left: `${Math.min(f0, f) * 100}%`, width: `${Math.abs(f - f0) * 100}%` }} />}
                {f0 !== null && <div className="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-ink-500 bg-white" style={{ left: `${f0 * 100}%` }} />}
                <div className="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 animate-fade rounded-full bg-ink-950" style={{ left: `${f * 100}%` }} />
              </div>
              <p className="num text-right text-sm text-ink-900">{f.toFixed(2)}</p>
            </li>
          );
        })}
      </ul>
      <figcaption className="text-xs leading-5 text-ink-500">
        The {rows.length} labels with at least {t.min_support} test cases (number of cases in brackets), at the thresholds chosen on validation. Scale 0 to 1.
        The other labels have too few test cases to report one by one.
      </figcaption>
    </figure>
  );
}

function ByCount({ t }: { t: TestView }) {
  const base = t.frozen.baseline_run_id, fin = t.frozen.final_run_id;
  const groups = (t.models[fin].multilabel.by_true_count as any[]).map((g) => g.true_labels as string);
  const get = (run: string, g: string) => (t.models[run].multilabel.by_true_count as any[]).find((x) => x.true_labels === g);
  const rec = (run: string) => t.models[run].multilabel.multi_label_recovery;
  const ex = t.models[fin].multilabel.example_based, ex0 = t.models[base].multilabel.example_based;
  const panel = (key: string, title: string) => (
    <div className="space-y-3">
      <h3>{title}</h3>
      {groups.map((g) => {
        const a = get(base, g), b = get(fin, g);
        return (
          <div key={g} className="space-y-1">
            <p className="text-xs text-ink-600"><span className="font-semibold text-ink-900">{g === "0" ? "No label" : g === "1" ? "One label" : `${g} labels`}</span> · {b.n_images} images</p>
            {[["E0", a?.[key], "bg-ink-500"], ["E3", b?.[key], "bg-ink-950"]].map(([n, v, c]) => (
              <div key={n as string} className="grid grid-cols-[1.75rem_minmax(0,1fr)_2.75rem] items-center gap-2 text-xs">
                <span className="text-ink-500">{n}</span>
                <span className="h-2 rounded-full bg-ink-100"><span className={`block h-2 origin-left animate-fill rounded-full ${c}`} style={{ width: `${(Number(v) || 0) * 100}%` }} /></span>
                <span className="num text-right text-ink-800">{f3(v as number)}</span>
              </div>
            ))}
          </div>
        );
      })}
    </div>
  );
  const recBar = (run: string) => {
    const r = rec(run);
    const seg = (n: number, cls: string, label: string) => n > 0 && (
      <span className={`flex items-center justify-center text-[11px] font-semibold ${cls}`} style={{ width: `${(n / r.n_images) * 100}%` }} title={`${label}: ${n}`}>{n}</span>
    );
    return (
      <div className="space-y-1">
        <p className="text-xs text-ink-600"><span className="font-semibold text-ink-900">{SHORT[run]}</span> {WHAT[run]}</p>
        <div className="flex h-7 gap-0.5 overflow-hidden rounded-md" role="img" aria-label={`${SHORT[run]}: all found ${r.all}, some ${r.some}, none ${r.none} of ${r.n_images}`}>
          {seg(r.all, "bg-ink-950 text-white", "All found")}{seg(r.some, "bg-ink-500 text-white", "Some found")}{seg(r.none, "bg-ink-100 text-ink-800", "None found")}
        </div>
      </div>
    );
  };
  return (
    <div className="grid gap-10 lg:grid-cols-3">
      {panel("sample_f1", "Sample F1")}
      {panel("exact_match", "Exact match")}
      <div className="space-y-4">
        <h3>Images with 2+ labels: how many labels were found</h3>
        {recBar(base)}{recBar(fin)}
        <Legend items={[["All", "!rounded-sm bg-ink-950"], ["Some", "!rounded-sm bg-ink-500"], ["None", "!rounded-sm bg-ink-100 ring-1 ring-ink-200"]]} />
        <p className="text-xs leading-5 text-ink-600">
          Labels per image: true {f3(ex.mean_true_labels)}, final model {f3(ex.mean_pred_labels)}, baseline {f3(ex0.mean_pred_labels)}.
          Hamming loss {f3(ex.hamming_loss)} (predicting nothing: {f3(ex.hamming_loss_all_negative)}).
        </p>
      </div>
    </div>
  );
}

function Tabs({ tabs }: { tabs: [string, ReactNode][] }) {
  const [i, setI] = useState(0);
  const refs = useRef<(HTMLButtonElement | null)[]>([]);
  const key = (e: KeyboardEvent) => {
    const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!d) return;
    const n = (i + d + tabs.length) % tabs.length;
    setI(n); refs.current[n]?.focus();
  };
  return (
    <div className="space-y-6">
      <div role="tablist" aria-label="Full results" className="flex gap-1 overflow-x-auto border-b border-paper-line" onKeyDown={key}>
        {tabs.map(([name], k) => (
          <button key={name} ref={(el) => (refs.current[k] = el)} role="tab" id={`tab-${k}`} aria-selected={i === k} aria-controls={`panel-${k}`}
                  tabIndex={i === k ? 0 : -1} onClick={() => setI(k)}
                  className={`-mb-px whitespace-nowrap border-b-2 px-3 py-2.5 text-sm font-medium transition-colors ${i === k ? "border-amber-500 text-ink-950" : "border-transparent text-ink-500 hover:text-ink-900"}`}>
            {name}
          </button>
        ))}
      </div>
      <div role="tabpanel" id={`panel-${i}`} aria-labelledby={`tab-${i}`} tabIndex={0} className="animate-rise">{tabs[i][1]}</div>
    </div>
  );
}

const TEST_ROWS: [string, string, "lw" | "ex" | "lw05"][] = [
  ["macro_pr_auc_supported", "Macro PR-AUC, labels with 5+ cases", "lw"], ["macro_pr_auc_all", "Macro PR-AUC, labels with 1+ cases", "lw"],
  ["macro_roc_auc_supported", "Macro ROC-AUC, 5+", "lw"], ["macro_precision_supported", "Macro precision, 5+", "lw"],
  ["macro_recall_supported", "Macro recall, 5+", "lw"], ["macro_f1_supported", "Macro F1, 5+", "lw"],
  ["macro_f1_supported", "Macro F1, 5+, threshold 0.5", "lw05"], ["micro_f1", "Micro F1", "lw"], ["micro_f1", "Micro F1, threshold 0.5", "lw05"],
  ["sample_f1", "Sample F1", "ex"], ["exact_match", "Exact match", "ex"], ["hamming_loss", "Hamming loss", "ex"],
  ["hamming_loss_all_negative", "Hamming loss if nothing is predicted", "ex"],
];

function Table({ head, children }: { head: ReactNode; children: ReactNode }) {
  return (
    <div className="overflow-x-auto rounded-xl border border-paper-line bg-white">
      <table className="w-full text-sm"><thead className="bg-paper-2 text-left text-xs text-ink-600">{head}</thead><tbody>{children}</tbody></table>
    </div>
  );
}

function TestTable({ t }: { t: TestView }) {
  const runs = RUN_ORDER.filter((r) => t.models[r]);
  return (
    <div className="space-y-3">
      <Table head={<tr><th className="px-4 py-2.5 font-medium">Metric</th>{runs.map((r) => <th key={r} className="px-4 py-2.5 font-medium">{SHORT[r]}{r === t.frozen.final_run_id ? " (final)" : ""}</th>)}</tr>}>
        {TEST_ROWS.map(([k, label, kind]) => (
          <tr key={kind + k} className="border-t border-paper-line">
            <td className="px-4 py-2 text-ink-800">{label}</td>
            {runs.map((r) => {
              const m = t.models[r];
              const v = kind === "lw" ? m.label_wise[k] : kind === "lw05" ? m["at_threshold_0.5"]?.label_wise?.[k] : m.multilabel.example_based[k];
              // no interval for averages over all labels with 1+ cases: rare labels drop out of resamples and bias it upwards
              const ci = kind === "lw05" || k.endsWith("_all") ? undefined : t.bootstrap.models[r]?.[k];
              return <td key={r} className="num whitespace-nowrap px-4 py-2">{fmt(v)}{ci && <span className="block text-[11px] text-ink-500">{fmt(ci.low)}–{fmt(ci.high)}</span>}</td>;
            })}
          </tr>
        ))}
      </Table>
      <p className="text-xs leading-5 text-ink-500">Test split, {t.n_images} images, evaluated once on {String(t.evaluated).slice(0, 10)}. Thresholds chosen on validation, except the rows marked "threshold 0.5". Small numbers: 95% bootstrap interval. None is given for the average over labels with 1+ cases: labels with 1–4 test cases often vanish from a resample, which pushes that interval upwards.</p>
    </div>
  );
}

function DiffTable({ t }: { t: TestView }) {
  return (
    <div className="space-y-3">
      <Table head={<tr><th className="px-4 py-2.5 font-medium">Comparison</th>{METRICS.map(([, l]) => <th key={l} className="px-4 py-2.5 font-medium">{l}</th>)}</tr>}>
        {Object.entries(t.bootstrap.differences).map(([pair, d]) => (
          <tr key={pair} className="border-t border-paper-line">
            <td className="whitespace-nowrap px-4 py-2 text-ink-800">{PAIR_TEXT[pair] ?? pair}<span className="block text-[11px] text-ink-500">{pair.split(" - ").map((x) => SHORT[x] ?? x).join(" − ")}</span></td>
            {METRICS.map(([k]) => {
              const c = d[k];
              return <td key={k} className="num whitespace-nowrap px-4 py-2">{c ? `${sgn(c.low)} to ${sgn(c.high)}` : "n/a"}
                {c && c.low <= 0 && c.high >= 0 && <span className="block text-[11px] text-ink-500">includes 0</span>}</td>;
            })}
          </tr>
        ))}
      </Table>
      <p className="text-xs leading-5 text-ink-500">Each comparison was fixed before the test run. If an interval includes 0, the test set cannot tell the two models apart on that metric.</p>
    </div>
  );
}

const VAL_COLS: [string, string][] = [
  ["val_macro_pr_auc_all", "Macro PR-AUC, 1+"], ["val_macro_pr_auc_supported", "Macro PR-AUC, 5+"], ["val_macro_f1_supported", "Macro F1, 5+"],
  ["val_micro_f1", "Micro F1"], ["val_sample_f1", "Sample F1"], ["val_exact_match", "Exact match"], ["val_hamming_loss", "Hamming loss"],
];

function Validation({ val, figures }: { val: any; figures: string[] }) {
  if (!val) return <NotRunYet what="Validation evaluation" />;
  return (
    <div className="space-y-4">
      <p className="text-sm leading-6 text-ink-700">Validation results chose the epochs, the thresholds and the final model (highest macro PR-AUC over labels with 1+ cases), so they are optimistic.</p>
      <Table head={<tr><th className="px-4 py-2.5 font-medium">Model</th><th className="px-4 py-2.5 font-medium">Best epoch</th>{VAL_COLS.map(([, h]) => <th key={h} className="px-4 py-2.5 font-medium">{h}</th>)}</tr>}>
        {val.runs.map((r: any) => (
          <tr key={r.run_id} className="border-t border-paper-line">
            <td className="whitespace-nowrap px-4 py-2 text-ink-800">{runName(r.run_id)}</td>
            <td className="num px-4 py-2">{r.best_epoch + 1} of {r.epochs_run}</td>
            {VAL_COLS.map(([k]) => <td key={k} className="num px-4 py-2">{fmt(r[k])}</td>)}
          </tr>
        ))}
      </Table>
      <Figures paths={figures} />
    </div>
  );
}

function Figures({ paths }: { paths: string[] }) {
  if (!paths.length) return <NotRunYet what="Saved figures" />;
  return (
    <div className="grid gap-8 lg:grid-cols-2">
      {paths.map((p) => (
        <figure key={p} className="space-y-2">
          <img src={figureUrl(p)} alt={figureTitle(p)} loading="lazy" className="w-full rounded-lg border border-paper-line bg-white" />
          <figcaption className="text-xs text-ink-600">{figureTitle(p)}</figcaption>
        </figure>
      ))}
    </div>
  );
}

function Experiments() {
  const rows = [
    ["E0", "Baseline CNN from the course brief: three convolution blocks, trained from scratch, BCE loss"],
    ["E1", "DenseNet121 pretrained on ImageNet, BCE loss"],
    ["E2", "E1 with mild image augmentation"],
    ["E3", "E2 with a class-weighted BCE loss (final model)"],
    ["E4", "E2 with focal loss"],
  ];
  return (
    <dl className="grid max-w-3xl grid-cols-[3rem_minmax(0,1fr)] gap-x-4 gap-y-3 text-sm">
      {rows.map(([k, v]) => <div key={k} className="contents"><dt className="font-display font-semibold text-ink-950">{k}</dt><dd className="text-ink-700">{v}</dd></div>)}
      <dd className="col-span-2 pt-2 text-xs text-ink-500">Each experiment changes one thing compared with the one it is measured against. E3 and E4 differ from E2 only in the loss.</dd>
    </dl>
  );
}
