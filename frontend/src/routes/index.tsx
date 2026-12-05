import { useEffect, useState } from "react";
import { createFileRoute, useNavigate } from "@tanstack/react-router";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { searchDocs } from "@/lib/api";
import { recordOp } from "@/lib/ops";
import { NEWSGROUPS } from "@/lib/categories";
import { SearchConsole, THRESHOLD_MAX, THRESHOLD_MIN } from "@/components/search/SearchConsole";
import {
  EmptyState,
  ErrorState,
  QueryClusters,
  ResultCard,
  ResultsSkeleton,
  SummaryBar,
} from "@/components/search/Results";

type Search = { q?: string; t?: number; k?: number; c?: string };

const PAGE = 5;
const MAX_RESULTS = 20;
const TOPICS = NEWSGROUPS.flatMap((g) => g.items.map((i) => i.name));

export const Route = createFileRoute("/")({
  validateSearch: (s: Record<string, unknown>): Search => {
    const t = Number(s.t);
    const k = Math.floor(Number(s.k));
    return {
      q: typeof s.q === "string" && s.q.trim() ? s.q : undefined,
      t: Number.isFinite(t) ? Math.min(THRESHOLD_MAX, Math.max(THRESHOLD_MIN, t)) : undefined,
      k: Number.isFinite(k) && k > PAGE ? Math.min(MAX_RESULTS, k) : undefined,
      c: typeof s.c === "string" && TOPICS.includes(s.c) ? s.c : undefined,
    };
  },
  head: () => ({
    meta: [
      { title: "SemanticCache - Intelligent Document Search" },
      {
        name: "description",
        content:
          "Fast, cluster-aware document retrieval with intelligent caching across 20,000 documents.",
      },
    ],
  }),
  component: Explorer,
});

function Explorer() {
  const { q = "", t = 0.85, k = PAGE, c } = Route.useSearch();
  const navigate = useNavigate({ from: "/" });

  const { data, error, isFetching, refetch } = useQuery({
    queryKey: ["search", q, t, k, c],
    enabled: q.length > 0,
    // A given (query, threshold) result is reused when returning from a document.
    staleTime: Infinity,
    retry: false,
    queryFn: async ({ signal }) => {
      const res = await searchDocs(q, t, k, c, signal);
      recordOp({
        query: q.length > 40 ? `${q.slice(0, 40)}…` : q,
        action: res.cache_hit ? "HIT" : "MISS",
        durationMs: res.elapsedMs,
      });
      return res;
    },
  });

  // After a few seconds without a response, explain that the free-tier server may be waking up.
  const [waking, setWaking] = useState(false);
  useEffect(() => {
    if (!isFetching) return setWaking(false);
    const id = setTimeout(() => setWaking(true), 6000);
    return () => clearTimeout(id);
  }, [isFetching]);

  const queryClient = useQueryClient();

  // The cached answer was for a different question: search again without the cache.
  async function rejectMatch(matchedQuery: string) {
    try {
      const res = await searchDocs(q, t, k, c, undefined, matchedQuery);
      queryClient.setQueryData(["search", q, t, k, c], res);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "Could not search again");
    }
  }

  function onSubmit(query: string, threshold: number) {
    if (query === q && threshold === t && k === PAGE) refetch();
    else navigate({ search: { q: query, t: threshold, c } });
  }

  return (
    <div className="space-y-8">
      <header className="mx-auto max-w-[680px] text-center">
        <h1 className="text-[32px] font-semibold leading-tight tracking-tight sm:text-[40px]">
          Semantic Cache Search
        </h1>
        <p className="mt-3 text-base text-muted-foreground">
          Cluster-aware retrieval over 20,000 newsgroup posts. Rephrased questions are answered from
          cache.
        </p>
      </header>

      <SearchConsole query={q} threshold={t} loading={isFetching} onSubmit={onSubmit} />

      <label className="flex items-center justify-end gap-2 text-sm text-muted-foreground">
        Topic
        <select
          value={c ?? ""}
          onChange={(e) =>
            navigate({ search: { q: q || undefined, t, c: e.target.value || undefined } })
          }
          className="h-9 rounded-md border border-border bg-background px-2 text-sm text-foreground outline-none focus:border-brand"
        >
          <option value="">All topics</option>
          {TOPICS.map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
      </label>

      <section aria-label="Results" aria-live="polite" className="min-h-[240px]">
        {isFetching ? (
          <ResultsSkeleton waking={waking} />
        ) : error ? (
          <ErrorState message={(error as Error).message} onRetry={() => refetch()} />
        ) : data ? (
          <div className="animate-fade-in space-y-3">
            <SummaryBar data={data} onReject={rejectMatch} />
            <QueryClusters clusters={data.query_clusters} />
            {data.results.length === 0 && (
              <p className="py-8 text-center text-sm text-muted-foreground">
                No posts found in this topic.
              </p>
            )}
            {data.results.map((r, i) => (
              <ResultCard key={`${r.doc_id}-${i}`} item={r} rank={i + 1} query={q} />
            ))}
            {k < MAX_RESULTS && data.results.length === k && (
              <button
                type="button"
                onClick={() => navigate({ search: { q, t, c, k: k + PAGE }, resetScroll: false })}
                className="mx-auto block rounded-md border border-border px-4 py-2 text-sm font-medium transition-colors hover:border-brand/50 hover:text-brand"
              >
                Show more
              </button>
            )}
          </div>
        ) : (
          <EmptyState />
        )}
      </section>
    </div>
  );
}
