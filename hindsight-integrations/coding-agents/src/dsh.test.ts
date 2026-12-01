import { afterEach, describe, expect, it, vi } from "vitest";
import { RuntimeCore } from "./core/runtime";
import {
  apply,
  createDshHooks,
  hasMemory,
  readStoredSession,
  dshSessionEvents,
  ownEvents,
  readPastSession,
  toDshParameters,
  type Workspace,
} from "./dsh";
import { readDshEvents } from "./core/transcript-dsh";
import type { ToolSpec } from "./core/page-tools";
import { z } from "zod";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const session = (id: string, extra: Record<string, unknown> = {}) => ({
  header: { id, cwd: "/repo", ...extra },
  events: [] as unknown[],
});

const agentWith = (id: string, extra: Record<string, unknown> = {}) =>
  ({ session: session(id, extra) }) as never;

const userMessage = (text: string) => ({
  id: `m-${text}`,
  role: "user" as const,
  content: [{ type: "text", text }],
  source: { kind: "user" },
});

const pluginMessage = (text: string) => ({
  id: `p-${text}`,
  role: "user" as const,
  content: [{ type: "text", text }],
  source: { kind: "plugin", plugin: "@deepseek-ai/dsh-system-prompt" },
});

function fakeWorkspace(core: Partial<Workspace["core"]>): Workspace {
  return { core: core as Workspace["core"], root: "/repo", seeded: Promise.resolve() };
}

const enter = (messages: unknown[]) => async () => ({ kind: "enter" as const, messages }) as never;

describe("dsh pre-step injection", () => {
  it("recalls on the human prompt and appends the memory as a sourced message", async () => {
    const core = {
      onPrompt: vi.fn(async () => {}),
      getInjection: vi.fn(() => "<hindsight_memory>past decision</hindsight_memory>"),
      seedIfCold: vi.fn(async () => {}),
    };
    const hooks = createDshHooks(() => fakeWorkspace(core));

    const decision = await hooks.preStep(
      { agent: agentWith("s-1"), signal: new AbortController().signal },
      enter([userMessage("why did we roll back?"), pluginMessage("Current runtime context…")])
    );

    expect(core.onPrompt).toHaveBeenCalledWith("s-1", "why did we roll back?");
    expect(decision.kind).toBe("enter");
    const appended = (decision as { messages: Record<string, any>[] }).messages.at(-1)!;
    expect(appended).toMatchObject({
      role: "user",
      content: [{ type: "text", text: "<hindsight_memory>past decision</hindsight_memory>" }],
    });
    // Exact, not a partial match: dsh 0.1.7 (session format V4) aborts the turn on the retired
    // `kind: "plugin"` wrapper, so no `plugin` field may ride along either.
    expect(appended.source).toEqual({ kind: "plugin:hindsight", form: "recall" });
    expect(appended.id).toEqual(expect.any(String));
  });

  it("does not re-append a block identical to the last one the history carries", async () => {
    // dsh keeps every injected message in the history it sends, so the same roster appended on
    // every turn stacked up as N identical copies (#5026).
    let block = "<hindsight_page_refresh>roster</hindsight_page_refresh>";
    const core = {
      onPrompt: vi.fn(async () => {}),
      getInjection: vi.fn(() => block),
      seedIfCold: vi.fn(async () => {}),
    };
    let hooks = createDshHooks(() => fakeWorkspace(core));
    // The host logs every message a step enters, so later steps see the injected block.
    const agents = new Map<string, { session: ReturnType<typeof session> }>();
    const step = async (id: string, text: string, events?: unknown[]) => {
      const agent = agents.get(id) ?? { session: session(id) };
      if (events) agent.session.events = events;
      agents.set(id, agent);
      const decision = (await hooks.preStep(
        { agent: agent as never, signal: new AbortController().signal },
        enter([userMessage(text)])
      )) as { messages: unknown[] };
      for (const data of decision.messages)
        agent.session.events.push({ type: "user/message", data });
      return decision.messages;
    };

    expect(await step("s-1", "first")).toHaveLength(2);
    expect(await step("s-1", "second")).toHaveLength(1);
    // Another session gets its own copy.
    expect(await step("s-2", "first")).toHaveLength(2);
    // A fork inherits the parent's history, block included, under a NEW session id (#5940).
    expect(await step("s-fork", "first", [...agents.get("s-1")!.session.events])).toHaveLength(1);
    // A restart rebuilds the plugin with nothing in memory, but the history still has the block.
    hooks = createDshHooks(() => fakeWorkspace(core));
    expect(await step("s-1", "after restart")).toHaveLength(1);
    // A changed block is injected again.
    block = "<hindsight_page_refresh>new page</hindsight_page_refresh>";
    expect(await step("s-1", "third")).toHaveLength(2);
  });

  it("does not recall again on a tool continuation that claimed no new input", async () => {
    const core = {
      onPrompt: vi.fn(async () => {}),
      getInjection: vi.fn(() => "memory"),
      seedIfCold: vi.fn(async () => {}),
    };
    const hooks = createDshHooks(() => fakeWorkspace(core));

    const decision = await hooks.preStep(
      { agent: agentWith("s-1"), signal: new AbortController().signal },
      enter([pluginMessage("Current runtime context…")])
    );

    expect(core.onPrompt).not.toHaveBeenCalled();
    expect((decision as { messages: unknown[] }).messages).toHaveLength(1);
  });

  it("leaves a rejected step and an aborted step untouched", async () => {
    const core = { onPrompt: vi.fn(async () => {}), getInjection: vi.fn(() => "memory") };
    const hooks = createDshHooks(() => fakeWorkspace(core));

    const rejected = await hooks.preStep(
      { agent: agentWith("s-1"), signal: new AbortController().signal },
      async () => ({ kind: "reject" }) as never
    );
    const aborted = AbortSignal.abort();
    const cancelled = await hooks.preStep(
      { agent: agentWith("s-1"), signal: aborted },
      enter([userMessage("hello")])
    );

    expect(rejected).toEqual({ kind: "reject" });
    expect((cancelled as { messages: unknown[] }).messages).toHaveLength(1);
    expect(core.onPrompt).not.toHaveBeenCalled();
  });

  it("passes the step through untouched when memory is off for the workspace", async () => {
    const hooks = createDshHooks(() => undefined);
    const decision = await hooks.preStep(
      { agent: agentWith("s-1"), signal: new AbortController().signal },
      enter([userMessage("hello")])
    );
    expect((decision as { messages: unknown[] }).messages).toHaveLength(1);
  });
});

describe("dsh write-back", () => {
  it("hands the completed exchange to the shared idle path at the stop boundary", async () => {
    const core = { onSessionIdle: vi.fn(async () => {}), seedIfCold: vi.fn(async () => {}) };
    const hooks = createDshHooks(() => fakeWorkspace(core));

    await hooks.turnStopping({ agent: agentWith("s-2") });

    expect(core.onSessionIdle).toHaveBeenCalledWith("s-2");
  });

  it("skips subagent sessions the parent conversation already covers", async () => {
    const core = {
      onSessionIdle: vi.fn(async () => {}),
      onPrompt: vi.fn(async () => {}),
      getInjection: vi.fn(() => "memory"),
      seedIfCold: vi.fn(async () => {}),
    };
    // The real resolver applies this rule; assert it rather than the fake, so the test still means
    // something if the hooks stop consulting the resolver for subagents.
    const hooks = createDshHooks((agent) =>
      (agent as unknown as { session: { header: { origin?: string } } }).session.header.origin ===
      "subagent"
        ? undefined
        : fakeWorkspace(core)
    );

    await hooks.turnStopping({ agent: agentWith("child", { origin: "subagent" }) });

    expect(core.onSessionIdle).not.toHaveBeenCalled();
  });
});

describe("dsh session start", () => {
  it("starts the repo seed exactly once, however many sessions open", () => {
    const core = { seedIfCold: vi.fn(async () => {}) };
    const workspace = { core: core as never, root: "/repo" } as Workspace;
    const hooks = createDshHooks(() => workspace);

    hooks.sessionStart({ agent: agentWith("s-1") });
    hooks.sessionStart({ agent: agentWith("s-2") });

    expect(core.seedIfCold).toHaveBeenCalledOnce();
    expect(core.seedIfCold).toHaveBeenCalledWith("/repo");
  });
});

describe("dshSessionEvents (alpha.4+ transcript source)", () => {
  const sampleEvents = [
    {
      type: "user/message",
      time: Date.parse("2026-09-05T08:00:00Z"),
      data: {
        id: "m-1",
        role: "user",
        content: [{ type: "text", text: "why is chatDocs zero?" }],
        source: { kind: "user" },
      },
    },
    {
      type: "assistant/message",
      time: Date.parse("2026-09-05T08:00:01Z"),
      data: {
        message: {
          role: "assistant",
          content: [{ type: "text", text: "session.events was removed." }],
          source: { kind: "model" },
        },
      },
    },
  ];

  it("reads snapshotEvents when the legacy events property is absent", () => {
    const session = { snapshotEvents: () => sampleEvents };
    expect(dshSessionEvents(session)).toEqual(sampleEvents);
    expect(readDshEvents(dshSessionEvents(session))).toEqual([
      {
        role: "user",
        content: "why is chatDocs zero?",
        timestamp: "2026-09-05T08:00:00.000Z",
      },
      {
        role: "assistant",
        content: "session.events was removed.",
        timestamp: "2026-09-05T08:00:01.000Z",
      },
    ]);
  });

  it("falls back to the legacy events property when snapshotEvents is missing", () => {
    const session = { events: sampleEvents };
    expect(dshSessionEvents(session)).toBe(sampleEvents);
    expect(readDshEvents(dshSessionEvents(session))).toHaveLength(2);
  });

  it("returns an empty log when neither accessor exists (pre-fix alpha.4 breakage)", () => {
    const session = {};
    expect(dshSessionEvents(session)).toEqual([]);
    expect(readDshEvents(dshSessionEvents(session))).toEqual([]);
  });

  it("prefers snapshotEvents over a stale events property", () => {
    const session = { events: [], snapshotEvents: () => sampleEvents };
    expect(dshSessionEvents(session)).toBe(sampleEvents);
  });

  it("saves only a fork's own turns, not the prefix it inherited (#5940)", () => {
    const childTurn = {
      type: "user/message",
      data: {
        role: "user",
        content: [{ type: "text", text: "now on the fork" }],
        source: { kind: "user" },
      },
    };
    const fork = { snapshotEvents: () => [...sampleEvents, childTurn], inheritedEventCount: 2 };
    expect(readDshEvents(ownEvents(fork))).toEqual([{ role: "user", content: "now on the fork" }]);
    // The model still sees the whole history; an unforked session saves all of it.
    expect(dshSessionEvents(fork)).toHaveLength(3);
    expect(ownEvents({ snapshotEvents: () => sampleEvents })).toEqual(sampleEvents);
  });

  it("reads a past session's own turns from the host store, and releases the handle (#6559)", async () => {
    const childTurn = {
      type: "user/message",
      data: {
        role: "user",
        content: [{ type: "text", text: "after restart" }],
        source: { kind: "user" },
      },
    };
    const close = vi.fn(async () => {});
    const open = vi.fn(async () => ({
      inheritedEventCount: 2,
      read: async () => ({ events: [...sampleEvents, childTurn] }),
      close,
    }));
    expect(await readPastSession({ open }, "s-old")).toEqual([
      { role: "user", content: "after restart" },
    ]);
    expect(open).toHaveBeenCalledWith("s-old", "read");
    expect(close).toHaveBeenCalledOnce();
  });
});

describe("toDshParameters", () => {
  const spec = (inputSchema: ToolSpec["inputSchema"]): ToolSpec => ({
    name: "hindsight_capture_initiative",
    description: "…",
    inputSchema,
    annotations: {
      readOnlyHint: false,
      destructiveHint: false,
      idempotentHint: false,
      openWorldHint: false,
    },
    handler: async () => ({ content: [] }),
  });

  it("projects the Zod raw shape onto dsh's parameter JSON Schema", () => {
    expect(
      toDshParameters(
        spec({
          title: z.string(),
          summary: z.string().describe("what and why"),
          page_id: z.string().optional(),
        })
      )
    ).toEqual({
      type: "object",
      properties: {
        title: { type: "string" },
        summary: { type: "string", description: "what and why" },
        page_id: { type: "string" },
      },
      required: ["title", "summary"],
    });
  });

  it("omits `required` for a tool that takes no arguments", () => {
    expect(toDshParameters(spec({}))).toEqual({ type: "object", properties: {} });
  });

  it("refuses a parameter shape the projection cannot express", () => {
    expect(() => toDshParameters(spec({ limit: z.number() as never }))).toThrow(
      /string parameters only/
    );
    // The guard must see THROUGH `.optional()`, not treat every optional as a string.
    expect(() => toDshParameters(spec({ limit: z.number().optional() as never }))).toThrow(
      /string parameters only/
    );
  });
});

// A session whose write-back failed before the app quit has no live agent after a restart: a
// workspace core reads it back through the host's session store, while the host provides one.
describe("apply: the host's session store (#6559)", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
  });

  it("gives every workspace core the injected store, and drops it on dispose", async () => {
    vi.stubEnv("HINDSIGHT_API_TOKEN", "test-key"); // Cloud without a token counts as disabled
    const setPast = vi.spyOn(RuntimeCore.prototype, "setPastSessionSource");
    const turn = {
      type: "user/message",
      data: { role: "user", content: [{ type: "text", text: "lost" }], source: { kind: "user" } },
    };
    const store = {
      open: vi.fn(async () => ({ read: async () => ({ events: [turn] }), close: async () => {} })),
    };
    let dispose = () => {};
    apply({
      on: () => {},
      inject: (names: string[], callback: (ctx: unknown) => void) =>
        names[0] === "tools"
          ? callback({ tools: { register: () => {} } }) // builds the launch directory's core
          : callback({
              sessionPersistence: store,
              on: (_: string, l: () => void) => (dispose = l),
            }),
    } as never);

    expect(setPast).toHaveBeenCalledWith(readStoredSession);
    expect(await readStoredSession("s-old")).toEqual([{ role: "user", content: "lost" }]);
    expect(store.open).toHaveBeenCalledWith("s-old", "read");
    dispose();
    expect(await readStoredSession("s-old")).toEqual([]);
  });
});

// The suite is registered once, on the host plane, so every session would see it. Under optInOnly a
// session whose workspace is not opted in must see none of it: 8 schemas it pays for and can only
// get "memory is disabled" from (#7032).
describe("apply: tools only for sessions whose workspace has memory (#7032)", () => {
  let root: string;
  afterEach(() => {
    vi.unstubAllEnvs();
    rmSync(root, { recursive: true, force: true });
  });

  const agentIn = (cwd: string, origin?: string) =>
    ({ session: { header: { id: `s-${cwd}`, cwd, ...(origin ? { origin } : {}) } } }) as never;

  it("registers every tool with a condition that admits only an opted-in workspace", () => {
    root = mkdtempSync(join(tmpdir(), "hs-dsh-tools-"));
    const optedIn = join(root, "app");
    const other = join(root, "scratch");
    execFileSync("git", ["init", "-q", optedIn]);
    execFileSync("git", ["init", "-q", other]);
    vi.stubEnv("HINDSIGHT_API_TOKEN", "test-key"); // Cloud without a token counts as disabled
    vi.stubEnv("HINDSIGHT_OPT_IN_ONLY", "true");
    vi.stubEnv("HINDSIGHT_OPT_IN_PATHS", optedIn);

    const registered: {
      definition: { name: string };
      options?: { when?: (c: object) => boolean };
    }[] = [];
    apply({
      on: () => {},
      inject: (names: string[], callback: (ctx: unknown) => void) => {
        if (names[0] !== "tools") return;
        callback({
          tools: {
            register: (definition: { name: string }, options?: { when?: () => boolean }) =>
              registered.push({ definition, options }),
          },
        });
      },
    } as never);

    // The host process starts outside the opted-in repo (#5817): the suite is still registered.
    expect(registered.length).toBeGreaterThan(0);
    for (const { definition, options } of registered) {
      expect(definition.name).toMatch(/^hindsight_/);
      const when = options?.when;
      expect(when, definition.name).toBeTypeOf("function");
      expect(when!({ agent: agentIn(optedIn) })).toBe(true);
      expect(when!({ agent: agentIn(join(optedIn, "src")) })).toBe(true);
      expect(when!({ agent: agentIn(other) })).toBe(false);
      // A subagent's calls already answered "disabled"; now it does not see the tools either.
      expect(when!({ agent: agentIn(optedIn, "subagent") })).toBe(false);
    }
  });

  // A condition that throws fails the whole model step in dsh (TOOL_ACTIVATION_FAILED).
  it("hides the tools instead of throwing when the agent cannot be resolved", () => {
    root = mkdtempSync(join(tmpdir(), "hs-dsh-tools-"));
    const broken = {
      get session(): never {
        throw new Error("no session");
      },
    };
    expect(hasMemory(broken as never)).toBe(false);
    expect(hasMemory(undefined)).toBe(false);
  });
});
