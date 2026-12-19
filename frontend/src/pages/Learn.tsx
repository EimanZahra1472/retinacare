import { useSearchParams } from "react-router-dom";
import { api, Article, learnImageUrl, ModelStatus } from "../api";
import { Container, ErrorState, Loading, PageHeader } from "../components/ui";
import { useApi } from "../useApi";

export default function Learn({ status }: { status: ModelStatus | null }) {
  const articles = useApi(() => api.learn());
  const [params, setParams] = useSearchParams();
  const list = articles.data ?? [];
  const current = list.find((a) => a.id === params.get("a")) ?? list[0];
  const names = new Map((status?.labels ?? []).map((l) => [l.code, l.name]));

  return (
    <Container className="space-y-8 py-8">
      <PageHeader eyebrow="Learning Center" title="Eye health, in short"
        intro="Six short articles on conditions related to labels in the dataset, each written from one public health information page. General information only, not medical advice: anyone worried about their eyes should see an eye care professional." />

      {articles.loading ? <Loading /> : articles.error ? <ErrorState message={articles.error} onRetry={articles.retry} />
        : !current ? <p className="muted">No articles available.</p> : (
        <div className="grid gap-10 lg:grid-cols-[15rem_minmax(0,1fr)]">
          <nav aria-label="Articles" className="lg:sticky lg:top-6 lg:self-start">
            <ol className="flex gap-2 overflow-x-auto pb-2 lg:flex-col lg:gap-0 lg:overflow-visible lg:border-l lg:border-paper-line lg:pb-0">
              {list.map((a, i) => (
                <li key={a.id} className="shrink-0">
                  <button onClick={() => setParams({ a: a.id }, { replace: true })} aria-current={a.id === current.id ? "page" : undefined}
                          className={`flex w-full items-baseline gap-3 whitespace-nowrap rounded-md border px-3 py-2 text-left text-sm transition-colors lg:-ml-px lg:whitespace-normal lg:rounded-none lg:border-0 lg:border-l-2 lg:py-2.5 lg:pl-4 ${
                            a.id === current.id ? "border-ink-950 bg-white font-semibold text-ink-950 lg:border-amber-500 lg:bg-transparent"
                            : "border-ink-200 text-ink-600 hover:text-ink-950 lg:border-transparent"}`}>
                    <span className="num hidden text-xs text-ink-400 lg:inline">0{i + 1}</span>{a.title}
                  </button>
                </li>
              ))}
            </ol>
          </nav>
          <ArticleView key={current.id} a={current} names={names} />
        </div>
      )}
    </Container>
  );
}

function ArticleView({ a, names }: { a: Article; names: Map<string, string> }) {
  const body = a.sections.filter((s) => s.heading !== "In this dataset");
  const dataset = a.sections.find((s) => s.heading === "In this dataset");
  const src = a.sources[0];
  return (
    <article className="animate-rise space-y-10" aria-labelledby="art-h">
      <div className="grid gap-8 xl:grid-cols-[minmax(0,1fr)_minmax(0,22rem)] xl:items-start">
        <header className="space-y-5">
          <h2 id="art-h" className="!text-4xl !leading-tight">{a.title}</h2>
          <p className="max-w-2xl font-display text-xl leading-8 text-ink-800">{a.summary}</p>
          <div className="space-y-2 border-l-2 border-amber-400 pl-5">
            <h3 className="eyebrow">Key points</h3>
            <ul className="space-y-1.5 text-[15px] leading-6 text-ink-800">
              {a.key_points.map((k) => <li key={k} className="flex gap-2"><span className="mt-2.5 h-1 w-1 shrink-0 rounded-full bg-ink-500" aria-hidden="true" />{k}</li>)}
            </ul>
          </div>
        </header>
        {a.image ? (
          <figure className="rounded-2xl bg-viewer p-3">
            <img src={learnImageUrl(a.id)} alt={`Training image ${a.image.filename} from the dataset`} loading="lazy" className="aspect-square w-full animate-fade rounded-lg object-contain" />
            <figcaption className="px-1 pb-1 pt-3 text-xs leading-5 text-ink-300">
              Training image {a.image.filename}. Dataset label{a.image.labels.length === 1 ? "" : "s"}:{" "}
              {a.image.labels.map((c) => `${c} (${names.get(c) ?? c})`).join(", ")}. Shown only as an example of an image with this dataset label; it does not illustrate the details in the text.
            </figcaption>
          </figure>
        ) : (
          <p className="border-l-2 border-paper-line pl-4 text-xs leading-5 text-ink-500">No suitable training image is available on this computer for {a.dataset_labels.join(" / ")}.</p>
        )}
      </div>

      <div className="max-w-[68ch] space-y-7">
        {body.map((s) => (
          <section key={s.heading} className="space-y-2">
            <h3 className="font-display text-lg">{s.heading}</h3>
            <p className="text-[15px] leading-7 text-ink-700">{s.text}</p>
          </section>
        ))}
        {dataset && (
          <section className="space-y-2 rounded-lg bg-paper-2 px-5 py-4">
            <h3 className="font-display text-lg">In this dataset</h3>
            <p className="text-[15px] leading-7 text-ink-700">{dataset.text}</p>
          </section>
        )}
        {src && (
          <p className="border-t border-paper-line pt-5 text-sm text-ink-600">
            Source: <a href={src.url} target="_blank" rel="noreferrer" className="link">{src.title}</a>, {src.publisher}. Read on {src.accessed}.
          </p>
        )}
      </div>
    </article>
  );
}
