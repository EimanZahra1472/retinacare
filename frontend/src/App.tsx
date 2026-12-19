import { NavLink, Route, Routes } from "react-router-dom";
import { DISCLAIMER } from "./api";
import { SmokeBanner } from "./components/ui";
import { useModel } from "./useModel";
import Dashboard from "./pages/Dashboard";
import Analysis from "./pages/Analysis";
import Explain from "./pages/Explain";
import Performance from "./pages/Performance";
import Learn from "./pages/Learn";
import History from "./pages/History";

const NAV = [
  ["/", "Dashboard"],
  ["/analysis", "Retinal Image Analysis"],
  ["/explain", "Explainable AI"],
  ["/performance", "Model Performance Lab"],
  ["/learn", "Eye Health Learning Center"],
  ["/history", "Reports & History"],
] as const;

export default function App() {
  const { status, error } = useModel();
  return (
    <div className="flex min-h-screen flex-col">
      <SmokeBanner status={status} />
      <div className="flex flex-1">
        <nav className="w-60 shrink-0 border-r border-slate-200 bg-white p-4">
          <p className="mb-1 text-xl font-bold text-blue-800">RetinaCare</p>
          <p className="mb-6 text-xs text-slate-500">Multi-label retinal disease recognition (CS320 project)</p>
          <ul className="space-y-1">
            {NAV.map(([to, label]) => (
              <li key={to}>
                <NavLink to={to} end={to === "/"}
                  className={({ isActive }) =>
                    `block rounded px-3 py-2 text-sm ${isActive ? "bg-blue-50 font-semibold text-blue-800" : "text-slate-700 hover:bg-slate-100"}`}>
                  {label}
                </NavLink>
              </li>
            ))}
          </ul>
          <div className="mt-8 rounded border border-slate-200 p-3 text-xs text-slate-600">
            <p className="font-semibold text-slate-700">Model</p>
            {error ? <p className="text-red-700">{error}</p>
              : !status ? <p>loading…</p>
              : status.available ? <p>{status.run_id}{status.is_frozen_final ? " (final)" : " (not the frozen final model)"}</p>
              : <p>Not available yet</p>}
          </div>
        </nav>
        <main className="flex-1 p-6">
          <Routes>
            <Route path="/" element={<Dashboard status={status} backendError={error} />} />
            <Route path="/analysis" element={<Analysis status={status} />} />
            <Route path="/explain" element={<Explain status={status} />} />
            <Route path="/explain/:id" element={<Explain status={status} />} />
            <Route path="/performance" element={<Performance />} />
            <Route path="/learn" element={<Learn />} />
            <Route path="/history" element={<History />} />
          </Routes>
        </main>
      </div>
      <footer className="border-t border-slate-200 bg-white px-6 py-2 text-center text-xs font-semibold text-red-800">
        {DISCLAIMER}
      </footer>
    </div>
  );
}
