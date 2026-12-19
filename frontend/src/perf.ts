// Readers for the saved results served by /api/performance (results/test/test_metrics.json,
// results/val/val_comparison.json). Nothing here computes a metric; it only picks saved values.

export const RUN_ORDER = ["E0_baseline_cnn", "E1_densenet_bce", "E2_densenet_aug_bce", "E3_densenet_weighted_bce", "E4_densenet_focal"];
export const SHORT: Record<string, string> = {
  E0_baseline_cnn: "E0", E1_densenet_bce: "E1", E2_densenet_aug_bce: "E2", E3_densenet_weighted_bce: "E3", E4_densenet_focal: "E4",
};
export const WHAT: Record<string, string> = {
  E0_baseline_cnn: "Baseline CNN", E1_densenet_bce: "DenseNet121", E2_densenet_aug_bce: "+ augmentation",
  E3_densenet_weighted_bce: "+ weighted BCE", E4_densenet_focal: "+ focal loss",
};

export interface CI { low: number; high: number; n_valid: number }
export interface TestView {
  evaluated: string; n_images: number; min_support: number;
  frozen: { baseline_run_id: string; final_run_id: string; other_run_ids: string[]; paired_differences: [string, string][] };
  models: Record<string, { label_wise: Record<string, number>; multilabel: any; "at_threshold_0.5": any }>;
  prevalence_reference: Record<string, number>;
  bootstrap: { n_boot: number; seed: number; models: Record<string, Record<string, CI>>; differences: Record<string, Record<string, CI>> };
  per_label: Record<string, Record<string, string>[]>;
}

/** value + interval of one metric for one run, from the saved test results */
export function testMetric(t: TestView, run: string, key: string): { v: number | null; ci: CI | null } {
  const m = t.models[run];
  if (!m) return { v: null, ci: null };
  const v = key in m.label_wise ? m.label_wise[key] : m.multilabel?.example_based?.[key];
  return { v: typeof v === "number" ? v : null, ci: t.bootstrap.models[run]?.[key] ?? null };
}

export const f3 = (v: number | null | undefined) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(3) : "n/a");
export const sgn = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(3)}`;
