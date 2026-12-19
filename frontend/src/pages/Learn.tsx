import { useEffect, useState } from "react";
import { api, ApiError, Article } from "../api";
import { Card, ErrorText } from "../components/ui";

export default function Learn() {
  const [articles, setArticles] = useState<Article[] | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.learn().then(setArticles).catch((e: ApiError) => setError(e.message)); }, []);
  return (
    <div className="space-y-5">
      <h1 className="text-2xl font-bold">Eye Health Learning Center</h1>
      <p className="max-w-3xl text-sm text-slate-700">
        General educational information about some retinal conditions that appear as labels in the dataset.
        Each article lists its sources. This is not medical advice: anyone with concerns about their eyes
        should see an eye care professional.
      </p>
      <ErrorText error={error} />
      {articles && articles.length === 0 && <p className="text-sm italic text-slate-500">Articles not added yet.</p>}
      {articles?.map((a) => (
        <Card key={a.id} title={a.title}>
          <p className="text-sm text-slate-700">{a.summary}</p>
          {open === a.id ? (
            <div className="mt-3 space-y-3 text-sm">
              {a.sections.map((s) => (<div key={s.heading}><p className="font-semibold">{s.heading}</p><p className="text-slate-700">{s.text}</p></div>))}
              <div><p className="font-semibold">Sources</p>
                <ul className="list-inside list-disc text-xs">{a.sources.map((s) => (
                  <li key={s.url}><a className="text-blue-700 underline" href={s.url} target="_blank" rel="noreferrer">{s.title}</a>, {s.publisher} (accessed {s.accessed})</li>))}</ul></div>
              <button onClick={() => setOpen(null)} className="text-blue-700 underline">Close</button>
            </div>
          ) : <button onClick={() => setOpen(a.id)} className="mt-2 text-sm text-blue-700 underline">Read</button>}
        </Card>))}
    </div>
  );
}
