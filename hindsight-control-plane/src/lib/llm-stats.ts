import type { LLMRequestSeriesSums, LLMRequestStatsBucket } from "@/lib/api";

/** What the LLM Requests chart plots. */
export type ChartMetric = "calls" | "tokens" | "time" | "failures";

// Time is the summed duration of the calls (they overlap, so it can exceed
// elapsed time); failures are calls that ended in an error. A server that
// predates the time and failure fields leaves them out, which reads as 0.
export function bucketValue(b: LLMRequestStatsBucket, metric: ChartMetric): number {
  if (metric === "calls") return b.total;
  if (metric === "time") return b.duration_ms ?? 0;
  if (metric === "failures") return b.statuses?.error ?? 0;
  return (b.tokens?.total ?? 0) + (b.tokens?.thoughts ?? 0);
}

export function seriesValue(sums: LLMRequestSeriesSums, metric: ChartMetric): number {
  if (metric === "calls") return sums.calls;
  if (metric === "time") return sums.duration_ms ?? 0;
  if (metric === "failures") return sums.errors ?? 0;
  return sums.tokens;
}
