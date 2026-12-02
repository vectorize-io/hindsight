import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  resolveClaudeBin,
  startCodebaseSurvey as startSurvey,
  SURVEY_AGENT,
  SURVEY_AGENT_CONFIG,
  SURVEY_MAX_ATTEMPTS,
  SURVEY_PROMPT,
} from "./survey";
import { releaseLease, SURVEY_SPEC_ENV, type SurveySupervisorSpec } from "./survey-lease";

import { EventEmitter } from "node:events";
import { mkdtempSync, rmSync, readdirSync, writeFileSync } from "node:fs";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { pathToFileURL, fileURLToPath } from "node:url";
import { buildSync } from "esbuild";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parse as parseToml } from "smol-toml";
import { resolveHostConfig } from "./host-client";
import { resolveConfig } from "./config";
import { nodeBinary } from "./util";

vi.mock("./host-client", () => ({ resolveHostConfig: vi.fn() }));
let lockDir: string;
beforeEach(() => {
  lockDir = mkdtempSync(join(tmpdir(), "hindsight-survey-test-"));
  vi.mocked(resolveHostConfig).mockReturnValue({
    cfg: resolveConfig({ apiUrl: "https://api.example.test", apiToken: "test-token" }),
    bankId: "bank-1",
  });
});
afterEach(() => {
  vi.restoreAllMocks();
  rmSync(lockDir, { recursive: true, force: true });
});
function startCodebaseSurvey(repoDir: string, opts: Parameters<typeof startSurvey>[1] = {}) {
  return startSurvey(repoDir, {
    lease: { dir: lockDir },
    supervisorPath: "/x/survey-supervisor.js",
    ...opts,
  });
}

describe("resolveClaudeBin", () => {
  const ORIGINAL_ENV = process.env.HINDSIGHT_CLAUDE_BIN;

  afterEach(() => {
    if (ORIGINAL_ENV === undefined) delete process.env.HINDSIGHT_CLAUDE_BIN;
    else process.env.HINDSIGHT_CLAUDE_BIN = ORIGINAL_ENV;
  });

  it("an explicit argument wins over everything", async () => {
    process.env.HINDSIGHT_CLAUDE_BIN = "/env/claude";
    expect(resolveClaudeBin("/explicit/claude")).toBe("/explicit/claude");
  });

  it("HINDSIGHT_CLAUDE_BIN env var wins when no explicit arg is given", async () => {
    process.env.HINDSIGHT_CLAUDE_BIN = "/env/claude";
    expect(resolveClaudeBin()).toBe("/env/claude");
  });

  it("falls back to the bare 'claude' PATH lookup when nothing else resolves", async () => {
    delete process.env.HINDSIGHT_CLAUDE_BIN;
    const bin = resolveClaudeBin();
    expect(typeof bin).toBe("string");
    expect(bin.length).toBeGreaterThan(0);
  });
});

describe("startCodebaseSurvey", () => {
  function fakeSpawn() {
    return vi.fn().mockImplementation(() => {
      const child = Object.assign(new EventEmitter(), {
        pid: process.pid,
        unref: vi.fn(),
        kill: vi.fn(),
      });
      vi.spyOn(child, "on");
      queueMicrotask(() => child.emit("spawn"));
      return child;
    });
  }
  const yes = (b: string) => b;
  /** The survey agent is launched through the lease supervisor: decode the agent's bin + argv
   *  from the supervisor's spec; the options are the real spawn's (the agent inherits them). */
  function launched(spawn: ReturnType<typeof fakeSpawn>, i = 0) {
    const [node, argv, options] = spawn.mock.calls[i];
    expect(node).toBe(nodeBinary());
    // Only the script path on the command line: the payload rides in the environment (#4255).
    expect(argv).toEqual(["/x/survey-supervisor.js"]);
    const spec = JSON.parse(options.env[SURVEY_SPEC_ENV]) as SurveySupervisorSpec;
    return [spec.bin, spec.args, options, spec] as const;
  }

  // ── claude recipe (the default / self-contained inline-MCP one) ────────────────────────────────
  it("claude: spawns the resolved binary with the expected argv, sandbox, and options", async () => {
    const spawn = fakeSpawn();
    await startCodebaseSurvey("/repo", {
      model: "sonnet",
      mcpServerPath: "/x/mcp-server.js",
      claudeBin: "/bin/claude",
      spawn,
      resolveBin: yes,
    });

    expect(spawn).toHaveBeenCalledTimes(1);
    const [bin, argv, options] = launched(spawn);
    expect(bin).toBe("/bin/claude");

    expect(argv).toContain("-p");
    expect(argv).toContain(SURVEY_PROMPT);
    expect(argv).toContain("--model");
    expect(argv).toContain("sonnet");
    expect(argv).toContain("--mcp-config");
    expect(argv).toContain("--strict-mcp-config");
    expect(argv).toContain("mcp__hindsight__hindsight_ingest_document");

    // Sandbox: no bypassPermissions (defeats --allowedTools), a --disallowedTools deny-list.
    expect(argv).not.toContain("--permission-mode");
    expect(argv).not.toContain("bypassPermissions");
    expect(argv).toContain("--disallowedTools");
    for (const t of ["Bash", "Write", "Edit", "NotebookEdit", "WebFetch", "WebSearch", "Task"]) {
      expect(argv).toContain(t);
    }
    expect(argv).toContain("--max-budget-usd");
    expect(argv).toContain("2");

    const mcpConfigJson = argv[argv.indexOf("--mcp-config") + 1];
    const parsed = JSON.parse(mcpConfigJson);
    expect(parsed.mcpServers.hindsight.args).toEqual(["/x/mcp-server.js"]);
    expect(parsed.mcpServers.hindsight.env.HINDSIGHT_MCP_PROJECT_CWD).toBe("/repo");
    // #3603: mcp-server.js requires the harness — an inline recipe that omits it used to be served
    // as claude-code by default, and now refuses to start at all.
    expect(parsed.mcpServers.hindsight.env.HINDSIGHT_MCP_HARNESS).toBe("claude-code");

    expect(options.cwd).toBe("/repo");
    expect(options.detached).toBe(true);
    expect(options.stdio).toBe("ignore");
    expect(options.windowsHide).toBe(true);
    expect(options.env.HINDSIGHT_DISABLE_HOOKS).toBe("1");

    const child = spawn.mock.results[0].value;
    expect(child.on).toHaveBeenCalledWith("error", expect.any(Function));
    expect(child.unref).toHaveBeenCalled();
  });

  it("claude: defaults model to 'haiku' and --max-budget-usd to 2", async () => {
    const spawn = fakeSpawn();
    await startCodebaseSurvey("/repo", { claudeBin: "/bin/claude", spawn, resolveBin: yes });
    const argv = launched(spawn)[1];
    expect(argv[argv.indexOf("--model") + 1]).toBe("haiku");
    expect(argv[argv.indexOf("--max-budget-usd") + 1]).toBe("2");
    const mcp = JSON.parse(argv[argv.indexOf("--mcp-config") + 1]);
    expect(mcp.mcpServers.hindsight.env.HINDSIGHT_DISABLE_HOOKS).toBe("1"); // keeps write tools
  });

  // ── codex recipe (read-only sandbox + inline -c MCP) ───────────────────────────────────────────
  it("codex: spawns `codex exec --sandbox read-only` with inline MCP overrides + the prompt", async () => {
    const spawn = fakeSpawn();
    await startCodebaseSurvey("/repo", {
      harness: "codex",
      mcpServerPath: "/x/mcp-server.js",
      spawn,
      resolveBin: (b) => (b === "codex" ? b : undefined),
    });
    const [bin, argv, options] = launched(spawn);
    expect(bin).toBe("codex");
    expect(argv.slice(0, 3)).toEqual(["exec", "--sandbox", "read-only"]);
    expect(argv).toContain(SURVEY_PROMPT);
    expect(argv).toContain(`mcp_servers.hindsight.command=${JSON.stringify(nodeBinary())}`);
    expect(argv).toContain(`mcp_servers.hindsight.args=[ "/x/mcp-server.js" ]`);
    // Without this the survey's findings were stamped harness:claude-code and landed in Claude
    // Code's bank even though Codex ran the survey (#3603).
    expect(argv).toContain(`mcp_servers.hindsight.env.HINDSIGHT_MCP_HARNESS="codex"`);
    expect(argv).toContain(`mcp_servers.hindsight.env.HINDSIGHT_MCP_PROJECT_CWD="/repo"`);
    // Codex starts MCP servers without its own environment; this keeps the write tools (#6487).
    expect(argv).toContain(`mcp_servers.hindsight.env.HINDSIGHT_DISABLE_HOOKS="1"`);
    // No Claude-only flags leak into the codex recipe.
    expect(argv).not.toContain("--model");
    expect(argv).not.toContain("--disallowedTools");
    expect(options.env.HINDSIGHT_DISABLE_HOOKS).toBe("1");
  });

  // ── Antigravity recipe (plan read-only mode + global MCP config) ───────────────────────────────
  it("antigravity: spawns `agy -p` in plan mode", async () => {
    const spawn = fakeSpawn();
    await startCodebaseSurvey("/repo", {
      harness: "antigravity-cli",
      spawn,
      resolveBin: (b) => (b === "agy" ? b : undefined),
    });
    const [bin, argv, options] = launched(spawn);
    expect(bin).toBe("agy");
    expect(argv).toEqual(["-p", SURVEY_PROMPT, "--mode=plan"]);
    expect(options.env.HINDSIGHT_DISABLE_HOOKS).toBe("1");
  });

  // ── opencode recipe (our own read-only agent; tools from the loaded plugin) ────────────────────
  it("opencode: spawns `opencode run` under OUR survey agent, never the built-in plan agent", async () => {
    const spawn = fakeSpawn();
    await startCodebaseSurvey("/repo", {
      harness: "opencode",
      spawn,
      resolveBin: (b) => (b === "opencode" ? b : undefined),
      opencodeDefinesAgent: () => true,
    });
    const [bin, argv, options] = launched(spawn);
    expect(bin).toBe("opencode");
    expect(argv).toEqual(["run", "--agent", SURVEY_AGENT, SURVEY_PROMPT]);
    // `plan` appends a read-only system-reminder that talks models out of the ingest call the
    // survey exists to make (#3450) — the whole point is not to run under it.
    expect(argv).not.toContain("plan");
    expect(options.env.HINDSIGHT_DISABLE_HOOKS).toBe("1");
  });

  // #5084: npm @opencode/cli (v2) also installs an `opencode` bin, and v2 cannot define our agent —
  // `opencode run --agent hindsight-survey` there fails with "agent not found". Skip that runner.
  it("skips an `opencode` bin that cannot define the survey agent (opencode v2)", async () => {
    const spawn = fakeSpawn();
    const ok = await startCodebaseSurvey("/repo", {
      harness: "opencode2" as never,
      spawn,
      resolveBin: (b) => (b === "opencode" ? b : undefined),
      opencodeDefinesAgent: () => false,
    });
    expect(ok).toBe(false);
    expect(spawn).not.toHaveBeenCalled();
  });

  // A host with no survey recipe of its own (pi, opencode2, kilo, …) gets no survey: it must never
  // run on another installed agent's account. Every installed agent is offered here.
  it.each(["pi", "opencode2", "kilo"])("%s: no survey, never another agent's CLI", async (h) => {
    const spawn = fakeSpawn();
    const ok = await startCodebaseSurvey("/repo", {
      harness: h as never,
      spawn,
      // binOnPath's contract: it throws on no name at all (#6251).
      resolveBin: (b) => {
        if (typeof b !== "string") throw new TypeError("no bin name");
        return `/bin/${b}`;
      },
    });
    expect(ok).toBe(false);
    expect(spawn).not.toHaveBeenCalled();
  });

  // #6075: terminal managers name the user's pane in env vars and hook the agent's Stop, so a
  // survey inheriting them closed (Orca) or rebound (Herdr) the user's own pane.
  it("does not hand the survey the user's terminal-manager pane identity", async () => {
    const vars = { ORCA_PANE_KEY: "p1", HERDR_PANE_ID: "p2", ORCAS: "kept", MY_HERDR_X: "kept" };
    Object.assign(process.env, vars);
    try {
      const spawn = fakeSpawn();
      await startCodebaseSurvey("/repo", { harness: "codex", spawn, resolveBin: yes });
      const env = launched(spawn)[2].env;
      expect(env.ORCA_PANE_KEY).toBeUndefined();
      expect(env.HERDR_PANE_ID).toBeUndefined();
      expect(env.ORCAS).toBe("kept");
      expect(env.MY_HERDR_X).toBe("kept");
      expect(env.PATH).toBe(process.env.PATH);
      expect(env.HINDSIGHT_DISABLE_HOOKS).toBe("1");
    } finally {
      for (const k of Object.keys(vars)) delete process.env[k];
    }
  });

  it.skipIf(process.platform === "win32").each([
    ["0.0.0-beta-18743", false],
    ["2.1.2", false], // stable v2 (#5923)
    ["1.18.9", true],
  ])("reads `opencode --version` %s as able to define the agent: %s", async (version, ok) => {
    const bin = join(lockDir, "opencode");
    writeFileSync(bin, `#!/bin/sh\necho ${version}\n`, { mode: 0o755 });
    const spawn = fakeSpawn();
    process.env.HINDSIGHT_OPENCODE_BIN = bin;
    try {
      await startCodebaseSurvey("/repo", {
        harness: "opencode",
        spawn,
        resolveBin: (b) => (b === bin ? b : undefined),
      });
    } finally {
      delete process.env.HINDSIGHT_OPENCODE_BIN;
    }
    expect(spawn).toHaveBeenCalledTimes(ok ? 1 : 0);
  });

  // The recipe above is only safe because the agent it names is read-only. opencode drops denied
  // tools from the model's tool list entirely, so this ruleset IS the sandbox.
  it("the survey agent denies everything except reading and the one ingest tool", async () => {
    expect(SURVEY_AGENT_CONFIG.permission["*"]).toBe("deny");
    expect(SURVEY_AGENT_CONFIG.permission.hindsight_ingest_document).toBe("allow");
    const allowed = Object.entries(SURVEY_AGENT_CONFIG.permission)
      .filter(([, v]) => v === "allow")
      .map(([k]) => k)
      .sort();
    expect(allowed).toEqual(["glob", "grep", "hindsight_ingest_document", "read"]);
    // No write, no bash, and no `task` — which would reach a subagent that CAN write.
    for (const escape of ["write", "edit", "bash", "task", "patch"])
      expect(SURVEY_AGENT_CONFIG.permission).not.toHaveProperty(escape, "allow");
  });

  it("codex: escapes Windows paths in the -c overrides as TOML strings (#5710)", async () => {
    const spawn = fakeSpawn();
    await startCodebaseSurvey('C:\\Users\\me\\re"po', {
      harness: "codex",
      mcpServerPath: "C:\\Users\\me\\dist\\mcp-server.js",
      spawn,
      resolveBin: (b) => (b === "codex" ? b : undefined),
    });
    const argv = launched(spawn)[1];
    const value = (key: string) => argv.find((a) => a.startsWith(`${key}=`))!.slice(key.length + 1);
    // codex parses each override value as TOML: what it reads back must be the original path.
    expect(parseToml(`v = ${value("mcp_servers.hindsight.args")}`).v).toEqual([
      "C:\\Users\\me\\dist\\mcp-server.js",
    ]);
    expect(parseToml(`v = ${value("mcp_servers.hindsight.env.HINDSIGHT_MCP_PROJECT_CWD")}`).v).toBe(
      'C:\\Users\\me\\re"po'
    );
  });

  // ── agent selection + fallback ─────────────────────────────────────────────────────────────────
  it("honors the HINDSIGHT_CODEX_BIN override for the codex binary", async () => {
    const spawn = fakeSpawn();
    process.env.HINDSIGHT_CODEX_BIN = "/opt/codex";
    try {
      await startCodebaseSurvey("/repo", {
        harness: "codex",
        spawn,
        resolveBin: (b) => (b === "/opt/codex" ? b : undefined),
      });
    } finally {
      delete process.env.HINDSIGHT_CODEX_BIN;
    }
    expect(launched(spawn)[0]).toBe("/opt/codex");
  });

  it("runs nothing when the harness's own CLI is missing, even with another agent installed", async () => {
    const spawn = fakeSpawn();
    // Antigravity is the host, only codex is installed → no survey.
    const ok = await startCodebaseSurvey("/repo", {
      harness: "antigravity-cli",
      mcpServerPath: "/x/mcp-server.js",
      spawn,
      resolveBin: (b) => (b === "codex" ? b : undefined),
    });
    expect(ok).toBe(false);
    expect(spawn).not.toHaveBeenCalled();
  });

  it("no capable agent found → no spawn (fail open; the git-log seed still ran)", async () => {
    const spawn = fakeSpawn();
    await startCodebaseSurvey("/repo", {
      harness: "antigravity-cli",
      spawn,
      resolveBin: () => undefined,
    });
    expect(spawn).not.toHaveBeenCalled();
  });

  // ── fail-safe ──────────────────────────────────────────────────────────────────────────────────
  it("fail-safe: a spawn that throws synchronously does not throw out of startCodebaseSurvey", async () => {
    const spawn = vi.fn().mockImplementation(() => {
      throw new Error("spawn EMFILE");
    });
    await expect(
      startCodebaseSurvey("/repo", { claudeBin: "/bin/claude", spawn, resolveBin: yes })
    ).resolves.toBe(false);
  });

  it("fail-safe: an async 'error' event on the child does not crash the caller", async () => {
    const { EventEmitter } = await import("node:events");
    const child = new EventEmitter() as InstanceType<typeof EventEmitter> & { unref: () => void };
    child.unref = vi.fn();
    const spawn = vi.fn().mockReturnValue(child);
    const launched = startCodebaseSurvey("/repo", {
      claudeBin: "/bin/claude",
      spawn,
      resolveBin: yes,
    });
    expect(() => child.emit("error", new Error("ENOENT"))).not.toThrow();
    await expect(launched).resolves.toBe(false);
    await expect(
      startCodebaseSurvey("/repo", { spawn: fakeSpawn(), resolveBin: yes })
    ).resolves.toBe(true);
  });

  it("launches the agent under the detached lease supervisor, which owns the lease", async () => {
    const spawn = fakeSpawn();
    await expect(
      startCodebaseSurvey("/repo", { claudeBin: "/bin/claude", spawn, resolveBin: yes })
    ).resolves.toBe(true);
    const [bin, , options, spec] = launched(spawn);
    expect(bin).toBe("/bin/claude");
    expect(options).toMatchObject({ cwd: "/repo", detached: true, stdio: "ignore" });
    expect(readdirSync(spec.lease.directory)).toEqual([spec.lease.owner]);
    expect(spawn.mock.results[0].value.unref).toHaveBeenCalled();
  });

  it("admits one concurrent survey and permits retry once the lease is released", async () => {
    const spawn = fakeSpawn();
    const results = await Promise.all(
      Array.from({ length: 6 }, () => startCodebaseSurvey("/repo", { spawn, resolveBin: yes }))
    );
    expect(spawn).toHaveBeenCalledTimes(1);
    expect(results.filter(Boolean)).toHaveLength(1);
    releaseLease(launched(spawn)[3].lease); // what the supervisor does when the agent exits
    await expect(startCodebaseSurvey("/repo", { spawn, resolveBin: yes })).resolves.toBe(true);
    expect(spawn).toHaveBeenCalledTimes(2);
  });

  // #5623: a survey that keeps failing re-ran in full on every session.
  it("launches at most SURVEY_MAX_ATTEMPTS surveys per commit; a new commit starts over", async () => {
    const spawn = fakeSpawn();
    const run = async (repo: string, sha: string) => {
      const before = spawn.mock.calls.length;
      const started = await startCodebaseSurvey(repo, { spawn, resolveBin: yes, sha });
      if (spawn.mock.calls.length > before) releaseLease(launched(spawn, before)[3].lease);
      return started;
    };
    for (let i = 0; i < SURVEY_MAX_ATTEMPTS; i++) expect(await run("/repo", "aaa")).toBe(true);
    expect(await run("/repo", "aaa")).toBe(false);
    expect(await run("/other-repo", "aaa")).toBe(true); // counted per repository
    expect(await run("/repo", "bbb")).toBe(true);
    // Only the latest commit is kept, so going back to an old one counts afresh.
    expect(await run("/repo", "aaa")).toBe(true);
    expect(readdirSync(lockDir).filter((f) => f.startsWith("attempts-"))).toHaveLength(2);
  });

  it("releases the lease when the supervisor cannot be spawned", async () => {
    const child = Object.assign(new EventEmitter(), { unref: vi.fn() });
    const failing = vi.fn().mockReturnValue(child);
    const launch = startCodebaseSurvey("/repo", { spawn: failing, resolveBin: yes });
    child.emit("error", Object.assign(new Error("spawn node ENOENT"), { code: "ENOENT" }));
    await expect(launch).resolves.toBe(false);
    await expect(
      startCodebaseSurvey("/repo", { spawn: fakeSpawn(), resolveBin: yes })
    ).resolves.toBe(true);
  });

  it("keys admission by the resolved API, credential and bank, not repository or asking harness", async () => {
    const spawn = fakeSpawn();
    await expect(startCodebaseSurvey("/repo-a", { spawn, resolveBin: yes })).resolves.toBe(true);
    // A second directory / fallback harness can write the same destination.
    await expect(
      startCodebaseSurvey("/repo-b", { harness: "codex", spawn, resolveBin: yes })
    ).resolves.toBe(false);
    for (const [apiUrl, apiToken, bankId] of [
      ["https://other.example.test", "test-token", "bank-1"],
      ["https://api.example.test", "other-token", "bank-1"],
      ["https://api.example.test", "test-token", "bank-2"],
    ]) {
      vi.mocked(resolveHostConfig).mockReturnValue({
        cfg: resolveConfig({ apiUrl, apiToken }),
        bankId,
      });
      await expect(startCodebaseSurvey("/repo-a", { spawn, resolveBin: yes })).resolves.toBe(true);
    }
    expect(spawn).toHaveBeenCalledTimes(4);
  });

  it("a disabled plugin launches nothing", async () => {
    vi.mocked(resolveHostConfig).mockReturnValue({
      cfg: { ...resolveConfig({}), disabled: true },
      bankId: "",
    });
    const spawn = fakeSpawn();
    await expect(startCodebaseSurvey("/repo", { spawn, resolveBin: yes })).resolves.toBe(false);
    expect(spawn).not.toHaveBeenCalled();
  });

  // Real processes end to end: bundled hook + bundled supervisor + a stand-in agent.
  it("single-flights independent hooks, survives their exit, and recovers a dead supervisor", async () => {
    const build = (entry: string, outfile: string) =>
      buildSync({
        entryPoints: [fileURLToPath(new URL(entry, import.meta.url))],
        bundle: true,
        platform: "node",
        format: "esm",
        outfile,
        banner: {
          js: 'import { createRequire } from "node:module"; const require = createRequire(import.meta.url);',
        },
      });
    const bundle = join(lockDir, "survey.mjs");
    const supervisor = join(lockDir, "survey-supervisor.mjs");
    build("./survey.ts", bundle);
    build("../survey-supervisor.ts", supervisor);
    const config = join(lockDir, "config.json");
    writeFileSync(
      config,
      JSON.stringify({ bankId: "bank-1", apiUrl: "https://api.example.test", apiToken: "t" })
    );
    // The stand-in agent records its pid and its supervisor's, then idles like a long survey.
    const agent = `const fs = require('node:fs'); if (process.env.${SURVEY_SPEC_ENV}) fs.writeFileSync(${JSON.stringify(lockDir)} + '/leaked-spec', ''); fs.writeFileSync(${JSON.stringify(lockDir)} + '/pid-' + process.pid + '-' + process.ppid, ''); setInterval(() => {}, 1000);`;
    const staleMs = 2_000;
    const hook = `
      import { startCodebaseSurvey } from ${JSON.stringify(pathToFileURL(bundle).href)};
      import { spawn } from 'node:child_process';
      import { writeFileSync } from 'node:fs';
      const started = await startCodebaseSurvey(${JSON.stringify(lockDir)}, {
        resolveBin: (b) => b,
        mcpServerPath: '/unused-mcp-server.js',
        supervisorPath: ${JSON.stringify(supervisor)},
        lease: { dir: ${JSON.stringify(join(lockDir, "locks"))}, staleMs: ${staleMs}, heartbeatMs: 200 },
        // Swap the real agent for the stand-in; the supervisor itself runs for real.
        spawn: (_node, argv, options) => {
          const spec = { ...JSON.parse(options.env.${SURVEY_SPEC_ENV}), bin: process.execPath, args: ['-e', ${JSON.stringify(agent)}] };
          const child = spawn(process.execPath, argv, { ...options, env: { ...options.env, ${SURVEY_SPEC_ENV}: JSON.stringify(spec) } });
          // Record every supervisor, so cleanup can reach one whose agent has not started yet.
          writeFileSync(${JSON.stringify(lockDir)} + '/sup-' + child.pid, '');
          return child;
        },
      });
      console.log(JSON.stringify(started));
    `;
    const runHook = async () => {
      const { stdout } = await promisify(execFile)(
        process.execPath,
        ["--input-type=module", "-e", hook],
        {
          env: {
            PATH: process.env.PATH,
            HOME: lockDir,
            HINDSIGHT_CONFIG: config,
            SystemRoot: process.env.SystemRoot,
          },
        }
      );
      return JSON.parse(stdout.trim()) as boolean;
    };
    const race = async () =>
      (await Promise.all(Array.from({ length: 6 }, runHook))).filter(Boolean).length;
    const agents = () =>
      readdirSync(lockDir)
        .filter((name) => name.startsWith("pid-"))
        .map((name) => {
          const [, pid, ppid] = name.split("-").map(Number);
          return { pid, ppid };
        });
    const alive = (pid: number) => {
      try {
        process.kill(pid, 0);
        return true;
      } catch {
        return false;
      }
    };
    const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
    try {
      expect(await race()).toBe(1);
      await vi.waitFor(() => expect(agents()).toHaveLength(1));
      // The supervisor strips the spec before starting the agent.
      expect(readdirSync(lockDir)).not.toContain("leaked-spec");
      // Every hook has exited; past the stale window the heartbeat still holds the lease.
      await sleep(staleMs * 2);
      expect(await runHook()).toBe(false);

      // The agent finishes: the supervisor releases, and exactly one new survey is admitted.
      const first = agents()[0];
      process.kill(first.pid, "SIGTERM");
      await vi.waitFor(() => expect(alive(first.ppid)).toBe(false));
      expect(await race()).toBe(1);
      await vi.waitFor(() => expect(agents().filter((a) => alive(a.pid))).toHaveLength(1));

      // The supervisor dies without releasing: its lease goes stale, and one reclaimer wins.
      const second = agents().find((a) => alive(a.pid))!;
      process.kill(second.ppid, "SIGKILL");
      expect(await runHook()).toBe(false); // not stale yet
      await sleep(staleMs * 2);
      expect(await race()).toBe(1);
    } finally {
      // Each supervisor is spawned detached, so it leads a process group that holds its agent too.
      // Kill every group and wait for it to empty: a survivor would write into lockDir while
      // afterEach removes it (#6977).
      const groups = readdirSync(lockDir)
        .filter((name) => name.startsWith("sup-"))
        .map((name) => -Number(name.slice("sup-".length)));
      for (const group of groups) {
        try {
          process.kill(group, "SIGKILL");
        } catch {
          /* already exited */
        }
      }
      await vi.waitFor(() => expect(groups.filter(alive)).toEqual([]), { timeout: 5_000 });
    }
  }, 30_000);
});
