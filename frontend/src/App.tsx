import { ReactNode, useEffect, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import { ModelStatus } from "./api";
import Icon from "./components/Icon";
import { Container, Notice, runName, SmokeBanner } from "./components/ui";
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
    <ul className="space-y-0.5">
      {NAV.map(([to, label, icon]) => (
        <li key={to}>
          <NavLink to={to} end={to === "/"} onClick={onNavigate}
            className={({ isActive }) =>
              `relative flex items-center gap-3 rounded-md px-3 py-2 text-sm transition-colors ${isActive
                ? "bg-white/[0.07] font-semibold text-white before:absolute before:inset-y-2 before:left-0 before:w-0.5 before:rounded-full before:bg-amber-400"
                : "text-ink-300 hover:bg-white/5 hover:text-white"}`}>
            <Icon name={icon} className="h-[18px] w-[18px] shrink-0" />
            {label}
          </NavLink>
        </li>
      ))}
    </ul>
  );
}

function ModelLine({ status, error }: { status: ModelStatus | null; error: string | null }) {
  const text = error ? "Server not reachable" : !status ? "Checking model…"
    : status.available ? runName(status.run_id) : "Model not available yet";
  const tag = status?.available ? (status.is_frozen_final ? "Final model" : status.interim ? "Interim model" : "Model") : "Model";
  const dot = error ? "bg-red-400" : status?.available ? "bg-emerald-400" : "bg-ink-400";
  return (
    <div className="space-y-1 border-t border-white/10 pt-4 text-xs">
      <p className="eyebrow !text-ink-400">{tag}</p>
      <p className="flex items-start gap-2 leading-5 text-ink-100">
        <span className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${dot}`} aria-hidden="true" />{text}
      </p>
    </div>
  );
}

/** The mark: a fundus with the optic disc in the accent colour. */
function Mark({ className = "h-7 w-7" }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <circle cx="16" cy="16" r="15" fill="#1d2636" stroke="#e07a1f" strokeWidth="1.5" />
      <path d="M9 21c3-2 4-6 5-10M12 24c3-1 6-3 9-7M8 15c3 0 6 1 9-2" stroke="#ec943a" strokeOpacity=".55" strokeWidth="1.2" fill="none" strokeLinecap="round" />
      <circle cx="20" cy="13" r="3.2" fill="#f6cd97" />
    </svg>
  );
}

function Brand() {
  return (
    <div className="flex items-center gap-2.5">
      <Mark />
      <span className="font-display text-lg font-semibold tracking-tight text-white">RetinaCare</span>
    </div>
  );
}

function Legacy({ children }: { children: ReactNode }) {
  return <Container className="space-y-6 py-8">{children}</Container>;
}

export default function App() {
  const { status, error } = useModel();
  const [menuOpen, setMenuOpen] = useState(false);
  const location = useLocation();
  useEffect(() => { setMenuOpen(false); }, [location.pathname]);

  return (
    <div className="flex min-h-screen flex-col">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:rounded focus:bg-white focus:px-3 focus:py-2 focus:text-sm">Skip to content</a>
      <SmokeBanner status={status} />

      {/* phone / small tablet top bar */}
      <header className="sticky top-0 z-30 flex items-center justify-between bg-ink-950 px-4 py-3 lg:hidden">
        <Brand />
        <button onClick={() => setMenuOpen(!menuOpen)} aria-expanded={menuOpen} aria-controls="mobile-nav"
                className="rounded-md p-2 text-ink-100 hover:bg-white/10" aria-label={menuOpen ? "Close menu" : "Open menu"}>
          <Icon name={menuOpen ? "close" : "menu"} className="h-6 w-6" />
        </button>
      </header>
      {menuOpen && (
        <nav id="mobile-nav" aria-label="Main" className="sticky top-[56px] z-30 space-y-4 bg-ink-950 px-3 pb-4 shadow-lg lg:hidden">
          <NavList onNavigate={() => setMenuOpen(false)} />
          <div className="px-3"><ModelLine status={status} error={error} /></div>
        </nav>
      )}

      <div className="flex flex-1">
        <nav aria-label="Main" className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col gap-8 overflow-y-auto bg-ink-950 px-3 py-5 lg:flex">
          <div className="px-3"><Brand /></div>
          <NavList />
          <div className="mt-auto px-3"><ModelLine status={status} error={error} /></div>
        </nav>
        <div className="flex min-w-0 flex-1 flex-col">
          <Notice />
          <main id="main" className="min-w-0 flex-1 pb-16">
            <Routes>
              <Route path="/" element={<Legacy><Dashboard status={status} backendError={error} /></Legacy>} />
              <Route path="/analysis" element={<Legacy><Analysis status={status} /></Legacy>} />
              <Route path="/explain" element={<Explain status={status} />} />
              <Route path="/explain/:id" element={<Explain status={status} />} />
              <Route path="/performance" element={<Legacy><Performance /></Legacy>} />
              <Route path="/learn" element={<Legacy><Learn /></Legacy>} />
              <Route path="/history" element={<Legacy><History /></Legacy>} />
            </Routes>
          </main>
        </div>
      </div>
    </div>
  );
}
