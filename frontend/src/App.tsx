import { useEffect, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import { DISCLAIMER, ModelStatus } from "./api";
import Icon from "./components/Icon";
import { runName, SmokeBanner } from "./components/ui";
import { useModel } from "./useModel";
import Dashboard from "./pages/Dashboard";
import Analysis from "./pages/Analysis";
import Explain from "./pages/Explain";
import Performance from "./pages/Performance";
import Learn from "./pages/Learn";
import History from "./pages/History";

const NAV = [
  ["/", "Dashboard", "home"],
  ["/analysis", "Image Analysis", "upload"],
  ["/explain", "Explainable AI", "eye"],
  ["/performance", "Model Performance", "chart"],
  ["/learn", "Learning Center", "book"],
  ["/history", "Reports & History", "file"],
] as const;

function NavList({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <ul className="space-y-1">
      {NAV.map(([to, label, icon]) => (
        <li key={to}>
          <NavLink to={to} end={to === "/"} onClick={onNavigate}
            className={({ isActive }) =>
              `flex items-center gap-3 rounded-md px-3 py-2 text-sm ${isActive
                ? "bg-accent-50 font-semibold text-accent-800"
                : "text-slate-700 hover:bg-slate-100 hover:text-slate-900"}`}>
            <Icon name={icon} className="h-5 w-5 shrink-0" />
            {label}
          </NavLink>
        </li>
      ))}
    </ul>
  );
}

function ModelPill({ status, error }: { status: ModelStatus | null; error: string | null }) {
  const text = error ? "Server not reachable" : !status ? "Checking model…"
    : status.available ? `${status.is_frozen_final ? "Final model: " : status.interim ? "Interim model: " : ""}${runName(status.run_id)}` : "Model not available yet";
  const dot = error ? "bg-red-600" : status?.available ? "bg-emerald-600" : "bg-slate-400";
  return (
    <div className="flex items-center gap-2 rounded-md border border-slate-200 px-3 py-2 text-xs text-slate-600">
      <span className={`h-2 w-2 shrink-0 self-start mt-1 rounded-full ${dot}`} aria-hidden="true" />
      <span className="leading-4">{text}</span>
    </div>
  );
}

function Brand() {
  return (
    <div className="flex items-center gap-2">
      <span className="flex h-8 w-8 items-center justify-center rounded-md bg-accent-700 text-white">
        <Icon name="eye" className="h-5 w-5" />
      </span>
      <span className="text-lg font-semibold tracking-tight text-slate-900">RetinaCare</span>
    </div>
  );
}

export default function App() {
  const { status, error } = useModel();
  const [menuOpen, setMenuOpen] = useState(false);
  const location = useLocation();
  useEffect(() => setMenuOpen(false), [location.pathname]);

  return (
    <div className="flex min-h-screen flex-col">
      <SmokeBanner status={status} />

      {/* phone / small tablet top bar */}
      <header className="sticky top-0 z-20 flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3 lg:hidden">
        <Brand />
        <button onClick={() => setMenuOpen(!menuOpen)} aria-expanded={menuOpen} aria-controls="mobile-nav"
                className="rounded-md p-2 text-slate-700 hover:bg-slate-100" aria-label={menuOpen ? "Close menu" : "Open menu"}>
          <Icon name={menuOpen ? "close" : "menu"} className="h-6 w-6" />
        </button>
      </header>
      {menuOpen && (
        <nav id="mobile-nav" className="sticky top-[57px] z-20 border-b border-slate-200 bg-white p-3 shadow-sm lg:hidden">
          <NavList onNavigate={() => setMenuOpen(false)} />
          <div className="mt-3"><ModelPill status={status} error={error} /></div>
        </nav>
      )}

      <div className="flex flex-1">
        <nav className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col gap-6 overflow-y-auto border-r border-slate-200 bg-white p-4 lg:flex">
          <Brand />
          <NavList />
          <div className="mt-auto"><ModelPill status={status} error={error} /></div>
        </nav>
        <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex items-center justify-center gap-2 border-b border-slate-200 bg-white px-4 py-1.5 text-xs text-slate-600">
          <Icon name="info" className="h-3.5 w-3.5 shrink-0" />
          <span>{DISCLAIMER}</span>
        </div>
        <main className="min-w-0 flex-1 px-4 py-6 sm:px-6 lg:px-10 lg:py-8">
          <div className="mx-auto max-w-6xl space-y-6">
            <Routes>
              <Route path="/" element={<Dashboard status={status} backendError={error} />} />
              <Route path="/analysis" element={<Analysis status={status} />} />
              <Route path="/explain" element={<Explain status={status} />} />
              <Route path="/explain/:id" element={<Explain status={status} />} />
              <Route path="/performance" element={<Performance />} />
              <Route path="/learn" element={<Learn />} />
              <Route path="/history" element={<History />} />
            </Routes>
          </div>
        </main>
        </div>
      </div>
    </div>
  );
}
