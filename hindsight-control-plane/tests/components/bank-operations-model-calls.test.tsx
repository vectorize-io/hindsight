// @vitest-environment jsdom
/**
 * #6547: an operation's details list the model calls it made. `?operation=<id>` opens the
 * operation, and the list asks for that operation's calls. An older API ignores the filter
 * and returns every request, so rows from other operations are dropped; a sub-batch's rows
 * belong to its parent.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, waitFor } from "@testing-library/react";

vi.mock("next-intl", () => ({
  useTranslations: () => (key: string, values?: Record<string, unknown>) =>
    values ? `${key} ${JSON.stringify(values)}` : key,
}));

vi.mock("next/navigation", () => ({
  useSearchParams: () => new URLSearchParams("operation=op-parent"),
  useRouter: () => ({ push: vi.fn() }),
}));

vi.mock("@/lib/bank-context", () => ({
  useBank: () => ({ currentBank: "bank-a" }),
}));

vi.mock("sonner", () => ({ toast: { success: vi.fn(), error: vi.fn() } }));

const getOperationStatus = vi.fn(async () => ({
  operation_id: "op-parent",
  status: "completed",
  operation_type: "batch_retain",
  created_at: "2026-12-01T10:00:00Z",
  updated_at: "2026-12-01T10:00:09Z",
  completed_at: "2026-12-01T10:00:09Z",
  error_message: null,
  result_metadata: { is_parent: true },
  child_operations: [
    { operation_id: "op-child", status: "completed", sub_batch_index: 0, items_count: 1, error_message: null },
  ],
}));

function row(id: string, traceId: string, operation: string, operationId: string) {
  return {
    id,
    trace_id: traceId,
    operation,
    scope: `${operation}_call`,
    status: "success",
    started_at: "2026-12-01T10:00:01Z",
    ended_at: "2026-12-01T10:00:03Z",
    total_tokens: 100,
    metadata: { operation_id: operationId },
  };
}

// What an older API sends back: it ignored the filter and returned the bank's whole history.
const listLLMRequests = vi.fn(async () => ({
  items: [
    row("r1", "t-retain", "retain", "op-child"),
    row("r2", "t-retain", "retain", "op-child"),
    row("r3", "t-other", "consolidation", "op-unrelated"),
  ],
  total: 3,
}));

vi.mock("@/lib/api", () => ({
  client: {
    listOperations: vi.fn(async () => ({ operations: [], total: 0 })),
    getOperationStatus: (...args: unknown[]) => getOperationStatus(...(args as [])),
    listLLMRequests: (...args: unknown[]) => listLLMRequests(...(args as [])),
    cancelOperation: vi.fn(),
    deleteOperation: vi.fn(),
    retryOperation: vi.fn(),
  },
}));

vi.mock("@/components/document-chunk-modal", () => ({ DocumentChunkModal: () => null }));

const { BankOperationsView } = await import("@/components/bank-operations-view");

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("BankOperationsView model calls", () => {
  it("opens the linked operation and lists only the calls it and its sub-batches made", async () => {
    render(<BankOperationsView />);

    await waitFor(() => expect(getOperationStatus).toHaveBeenCalledWith("bank-a", "op-parent"));
    await waitFor(() =>
      expect(listLLMRequests).toHaveBeenCalledWith(
        "bank-a",
        expect.objectContaining({ operation_id: "op-parent", group: true })
      )
    );

    expect(await screen.findByText("modelCalls")).toBeTruthy();
    // The sub-batch's two calls form one run; the unrelated consolidation is dropped.
    expect(screen.getByText(/runSummary \{"calls":2,"tokens":"200"/)).toBeTruthy();
    expect(screen.getAllByText("retain")).toHaveLength(1);
    expect(screen.queryByText("consolidation")).toBeNull();
  });
});
