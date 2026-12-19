import { ReactNode } from "react";
import { DISCLAIMER, ModelStatus } from "../api";

export function Card({ title, children, className = "" }: { title?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`rounded-lg border border-slate-200 bg-white p-5 ${className}`}>
      {title && <h2 className="mb-3 text-base font-semibold text-slate-800">{title}</h2>}
      {children}
    </section>
  );
}

export function Disclaimer() {
  return (
    <p role="note" className="rounded-md border-2 border-red-700 px-3 py-2 text-sm font-semibold text-red-800">
      {DISCLAIMER} Outputs are model scores, not findings, and no treatment advice is given.
    </p>
  );
}

/** Shown instead of any model output while no trained model is served. */
export function NotAvailable({ reason }: { reason?: string }) {
  return (
    <div className="rounded-lg border border-dashed border-slate-400 bg-slate-100 p-6 text-center">
      <p className="text-lg font-semibold text-slate-700">Not available yet</p>
      <p className="mt-1 text-sm text-slate-600">{reason || "No trained model is available yet."}</p>
    </div>
  );
}

export function NotRunYet({ what }: { what: string }) {
  return <p className="text-sm italic text-slate-500">{what}: not run yet.</p>;
}

export function SmokeBanner({ status }: { status: ModelStatus | null }) {
  if (!status?.smoke) return null;
  return (
    <div className="bg-red-700 px-4 py-2 text-center text-sm font-bold text-white">
      SMOKE-TEST MODEL ({status.run_id}): pipeline check only. Every score shown is meaningless.
    </div>
  );
}

export function ErrorText({ error }: { error: string | null }) {
  return error ? <p className="text-sm text-red-700">{error}</p> : null;
}

export const fmt = (v: unknown, d = 3) =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(d) : "n/a";
