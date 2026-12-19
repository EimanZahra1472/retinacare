// Thin client for the FastAPI backend. Types mirror backend/app/*.py responses.

export const DISCLAIMER = "Academic and educational use only. Not a diagnosis.";

export interface LabelInfo { code: string; name: string; threshold: number; val_support: number; threshold_kind: string }
export interface ModelStatus {
  available: boolean; reason: string; run_id: string | null; source: string | null;
  is_frozen_final: boolean; smoke: boolean; architecture: string | null; best_epoch: number | null;
  val_macro_pr_auc: number | null; threshold_rule: string | null; labels: LabelInfo[];
  trained_at: string | null; interim: boolean;
  val_scores: { macro_pr_auc: number; n_labels: number; macro_f1_supported: number; sample_f1: number } | null;
  test_scores: { macro_pr_auc: number | null; n_labels_all: number | null; macro_pr_auc_supported: number; n_labels: number; macro_f1_supported: number; sample_f1: number } | null;
}
export interface LabelResult { code: string; name: string; score: number; threshold: number; above_threshold: boolean }
export interface Analysis { id: string; created: string; filename: string; run_id: string; smoke: boolean; results: LabelResult[] }
export interface HistoryItem { id: string; created: string; filename: string; run_id: string; smoke: boolean; above_threshold: string[] }
export interface Sample { filename: string; kind: string; caption: string; true_labels: string[] }
export interface Article { id: string; title: string; summary: string; key_points: string[]; dataset_labels: string[];
  image: { filename: string; split: string; labels: string[] } | null; sections: { heading: string; text: string }[];
  sources: { title: string; url: string; publisher: string; accessed: string }[] }

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError(0, "The RetinaCare backend is not running (start it on port 8000).");
  }
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const body = await res.json();
      msg = typeof body.detail === "string" ? body.detail : body.detail?.reason ?? msg;
    } catch {
      // not JSON: with the dev server this means its proxy could not reach the backend
      if (res.status >= 500) msg = "The RetinaCare backend is not reachable (start it on port 8000, then reload).";
    }
    throw new ApiError(res.status, msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  model: () => call<ModelStatus>("/api/model"),
  analyze: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return call<Analysis>("/api/analyze", { method: "POST", body: fd });
  },
  analysis: (id: string) => call<Analysis>(`/api/analyses/${id}`),
  history: () => call<HistoryItem[]>("/api/analyses"),
  remove: (id: string) => call<{ deleted: string }>(`/api/analyses/${id}`, { method: "DELETE" }),
  dataset: () => call<any>("/api/dataset"),
  performance: () => call<any>("/api/performance"),
  learn: () => call<Article[]>("/api/learn"),
  samples: () => call<Sample[]>("/api/samples"),
  sampleFile: async (name: string) => {
    let res: Response;
    try { res = await fetch(`/api/samples/${encodeURIComponent(name)}/file`); }
    catch { throw new ApiError(0, "The RetinaCare backend is not running (start it on port 8000)."); }
    if (!res.ok) throw new ApiError(res.status, "This sample image is not available on this computer.");
    return new File([await res.blob()], name, { type: res.headers.get("content-type") ?? "image/tiff" });
  },
};

export const imageUrl = (id: string) => `/api/analyses/${id}/image`;
export const gradcamUrl = (id: string, code: string) => `/api/analyses/${id}/gradcam/${encodeURIComponent(code)}`;
export const reportUrl = (id: string) => `/api/analyses/${id}/report`;
export const sampleImageOf = (name: string) => `/api/samples/${encodeURIComponent(name)}/image`;
export const sampleGradcamOf = (name: string, code: string) => `/api/samples/${encodeURIComponent(name)}/gradcam/${encodeURIComponent(code)}?layer=heat`;
export const learnImageUrl = (id: string) => `/api/learn/${encodeURIComponent(id)}/image`;
export const figureUrl = (path: string) => `/api/figures/${path}`;
