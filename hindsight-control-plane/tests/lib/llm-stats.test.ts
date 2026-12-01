import { describe, expect, it } from "vitest";

import type { LLMRequestStatsBucket } from "@/lib/api";
import { bucketValue, seriesValue } from "@/lib/llm-stats";

const bucket: LLMRequestStatsBucket = {
  time: "2026-12-01T10:00:00+00:00",
  statuses: { success: 5, error: 2 },
  total: 7,
  tokens: { input: 100, output: 20, cached: 0, thoughts: 30, total: 120 },
  duration_ms: 4200,
};

describe("bucketValue", () => {
  it("reads each chart metric off a bucket", () => {
    expect(bucketValue(bucket, "calls")).toBe(7);
    // Reasoning tokens are added to the API's input + visible output total.
    expect(bucketValue(bucket, "tokens")).toBe(150);
    expect(bucketValue(bucket, "time")).toBe(4200);
    expect(bucketValue(bucket, "failures")).toBe(2);
  });

  it("reads a server without the time field, and a bucket with no failures, as 0", () => {
    const older: LLMRequestStatsBucket = { ...bucket, statuses: { success: 7 }, duration_ms: undefined };
    expect(bucketValue(older, "time")).toBe(0);
    expect(bucketValue(older, "failures")).toBe(0);
  });
});

describe("seriesValue", () => {
  it("reads each chart metric off one model's or operation's sums", () => {
    const sums = { calls: 4, tokens: 90, errors: 1, duration_ms: 1500 };
    expect(seriesValue(sums, "calls")).toBe(4);
    expect(seriesValue(sums, "tokens")).toBe(90);
    expect(seriesValue(sums, "time")).toBe(1500);
    expect(seriesValue(sums, "failures")).toBe(1);
  });

  it("reads sums from a server without the time and failure fields as 0", () => {
    expect(seriesValue({ calls: 4, tokens: 90 }, "time")).toBe(0);
    expect(seriesValue({ calls: 4, tokens: 90 }, "failures")).toBe(0);
  });
});
