// @vitest-environment jsdom
/**
 * The overview's Refresh button must show it is working (#7048): the icon spins and the
 * button is disabled until the reload finishes, and the list stays on screen meanwhile.
 */
import { afterEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";

vi.mock("next-intl", () => ({
  useTranslations: () => Object.assign((key: string) => key, { rich: (key: string) => key }),
}));
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));
vi.mock("sonner", () => ({ toast: { warning: vi.fn(), error: vi.fn(), success: vi.fn() } }));
vi.mock("@/components/bank-kind-switch", () => ({ BankKindSwitch: () => null }));

const api = vi.hoisted(() => ({ listAllKnowledgeBanks: vi.fn() }));
vi.mock("@/lib/api", () => ({ client: api }));

const { KnowledgeBanksList } = await import("@/components/knowledge-banks-list");

afterEach(cleanup);

const bank = {
  bank_id: "kb-one",
  document_count: 1,
  passage_count: 2,
  documents_by_media_type: {},
  pending_count: 0,
  failed_count: 0,
  created_at: null,
};

it("spins and disables Refresh while reloading, keeping the list visible", async () => {
  api.listAllKnowledgeBanks.mockResolvedValueOnce([bank]);
  render(<KnowledgeBanksList />);
  await screen.findByText("kb-one");

  let finish: (banks: unknown) => void = () => {};
  api.listAllKnowledgeBanks.mockReturnValueOnce(new Promise((resolve) => (finish = resolve)));
  const button = screen.getByRole("button", { name: "refresh" }) as HTMLButtonElement;
  fireEvent.click(button);

  await waitFor(() => expect(button.disabled).toBe(true));
  expect(button.querySelector("svg")?.getAttribute("class")).toContain("animate-spin");
  expect(screen.getByText("kb-one")).toBeTruthy();

  finish([bank]);
  await waitFor(() => expect(button.disabled).toBe(false));
  expect(button.querySelector("svg")?.getAttribute("class")).not.toContain("animate-spin");
});
