export const API = (import.meta.env.VITE_API_URL as string) || "http://localhost:8000";
export const API_DOCS = `${API}/docs`;
export const REPO_URL = "https://github.com/SaiNihar18/semantic-cache-search";

export type ResultItem = {
  doc_id: number;
  category: string;
  categories: string[];
  subject: string;
  text: string;
  similarity_score: number;
  dominant_cluster: number;
  cluster_label: string;
};

export type ClusterShare = { cluster: number; probability: number; label: string };

export type QueryResponse = {
  query: string;
  cache_hit: boolean;
  /** True when the same text was asked before, so the model did not run. */
  exact_match: boolean;
  matched_query: string | null;
  similarity_score: number | null;
  result: string;
  results: ResultItem[];
  dominant_cluster: number;
  query_clusters: ClusterShare[];
  timings_ms: { total: number; embed?: number; search?: number };
};

export type SearchResult = QueryResponse & { elapsedMs: number };

export type CacheStats = {
  total_entries: number;
  hit_count: number;
  miss_count: number;
  hit_rate: number;
  exact_hit_count: number;
  reported_wrong_hits: number;
  server_ms: {
    hit: { p50: number; p95: number } | null;
    miss: { p50: number; p95: number } | null;
  };
};

export type FullDoc = {
  doc_id: number;
  category: string;
  categories: string[];
  subject: string;
  /** The full article with its original punctuation and line breaks. */
  text: string;
  dominant_cluster: number;
  cluster_label: string;
  cluster_probabilities: ClusterShare[];
};

export class ApiError extends Error {
  status?: number;
  constructor(message: string, status?: number) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API}${path}`, init);
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError(`Could not reach the API at ${API}. It may be offline or waking up.`);
  }
  if (!res.ok) {
    let detail = "";
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : "";
    } catch {
      /* ignore */
    }
    throw new ApiError(detail || `The API returned an error (${res.status}).`, res.status);
  }
  return res.json() as Promise<T>;
}

export async function searchDocs(
  query: string,
  threshold: number,
  topK: number,
  category: string | undefined,
  signal?: AbortSignal,
  /** Set when the user says a cached answer did not match: search afresh. */
  rejectedMatch?: string,
): Promise<SearchResult> {
  const start = performance.now();
  const data = await request<QueryResponse>("/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      similarity_threshold: threshold,
      top_k: topK,
      category,
      use_cache: rejectedMatch === undefined,
      rejected_match: rejectedMatch,
    }),
    signal,
  });
  return { ...data, elapsedMs: Math.round(performance.now() - start) };
}

export const getStats = (signal?: AbortSignal) => request<CacheStats>("/cache/stats", { signal });
export const getDocument = (id: number, signal?: AbortSignal) =>
  request<FullDoc>(`/document/${id}`, { signal });
export const clearCacheApi = (adminToken: string) =>
  request<{ message: string }>("/cache", {
    method: "DELETE",
    headers: { "X-Admin-Token": adminToken },
  });

/** First sentence-ish line of a post, used as a card title. */
export function deriveTitle(text: string, max = 80): string {
  const clean = text.replace(/\s+/g, " ").trim();
  if (!clean) return "Untitled post";
  const sentence = clean.split(/(?<=[.!?])\s/)[0];
  return sentence.length > max ? `${sentence.slice(0, max).trimEnd()}…` : sentence;
}

const STOP_WORDS = new Set(
  "a an and are as at be best by can do does for from how i in is it my of on or should the to was what when which who why will with".split(
    " ",
  ),
);

/** The words of a query worth highlighting. */
export function queryTerms(query: string): string[] {
  const words = query.toLowerCase().match(/[a-z0-9]+/g) ?? [];
  return [...new Set(words.filter((w) => w.length > 1 && !STOP_WORDS.has(w)))];
}

/** The part of a passage with the most query words, so the match is visible on the card. */
export function snippetAround(text: string, terms: string[], size = 280): string {
  if (text.length <= size) return text;
  const lower = text.toLowerCase();
  const positions = terms.flatMap((t) => {
    const found: number[] = [];
    for (let i = lower.indexOf(t); i !== -1; i = lower.indexOf(t, i + 1)) found.push(i);
    return found;
  });
  let start = 0;
  let most = 0;
  for (const p of positions) {
    const from = Math.max(0, p - 60);
    const count = positions.filter((q) => q >= from && q < from + size).length;
    if (count > most) [start, most] = [from, count];
  }
  const piece = text.slice(start, start + size).trim();
  return `${start > 0 ? "…" : ""}${piece}${start + size < text.length ? "…" : ""}`;
}
