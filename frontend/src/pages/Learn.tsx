import { useState } from "react";
import { api } from "../api";
import { Card, ErrorState, Loading, PageHeader } from "../components/ui";
import { useApi } from "../useApi";

export default function Learn() {
  const articles = useApi(() => api.learn());
  const [open, setOpen] = useState<string | null>(null);
  return (
    <>
      <PageHeader title="Eye Health Learning Center"
        intro="Short, general articles on some retinal conditions that appear as labels in the dataset, each based on a public health information page. Not medical advice: anyone worried about their eyes should see an eye care professional." />
      {articles.loading ? <Card><Loading /></Card> : articles.error ? <ErrorState message={articles.error} onRetry={articles.retry} /> : (
        <div className="grid gap-4 md:grid-cols-2">
          {articles.data!.map((a) => (
            <Card key={a.id} title={a.title} className={open === a.id ? "md:col-span-2" : ""}>
              <p className="text-sm leading-6 text-slate-700">{a.summary}</p>
              {open === a.id ? (
                <div className="mt-4 space-y-4 text-sm leading-6">
                  {a.sections.map((s) => (<div key={s.heading}><h3 className="font-semibold text-slate-900">{s.heading}</h3><p className="text-slate-700">{s.text}</p></div>))}
                  <div className="border-t border-slate-100 pt-3 text-xs text-slate-500">
                    Based on {a.sources.map((s) => (
                      <span key={s.url}><a className="link" href={s.url} target="_blank" rel="noreferrer">{s.title}</a>, {s.publisher}, read {s.accessed}</span>))}.
                  </div>
                  <button onClick={() => setOpen(null)} className="link">Close</button>
                </div>
              ) : <button onClick={() => setOpen(a.id)} className="link mt-3 text-sm">Read more</button>}
            </Card>))}
        </div>)}
    </>
  );
}
