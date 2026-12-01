import { describe, expect, it } from "vitest";
import { runningTotals } from "@/components/bank-stats-view";

describe("runningTotals", () => {
  it("sums each memory type over the buckets so far and keeps the other fields", () => {
    const out = runningTotals([
      { time: "a", world: 2, experience: 0, observation: 1 },
      { time: "b", world: 0, experience: 3, observation: 0 },
      { time: "c", world: 5, experience: 1, observation: 4 },
    ]);
    expect(out).toEqual([
      { time: "a", world: 2, experience: 0, observation: 1 },
      { time: "b", world: 2, experience: 3, observation: 1 },
      { time: "c", world: 7, experience: 4, observation: 5 },
    ]);
  });
});
