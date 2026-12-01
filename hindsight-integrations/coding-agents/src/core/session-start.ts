/**
 * Shared `SessionStart` lifecycle: deterministically auto-seeds a cold repo's bank from its git
 * history (in the background, non-blocking), keeps warm banks deepening on every start, and
 * injects a short visible note plus the live
 * page roster + guidance preamble that tells the agent to consult the repo's pages.
 *
 * Earlier design injected an instruction asking the AGENT to pose a y/n question to the user and
 * then run a seed command itself. Live testing showed that doesn't work: the model surfaces the
 * question, then plows ahead with the user's actual task and never runs the command — so nothing
 * ever seeds. Fix: the hook does the seeding itself. There is nothing left for the agent to decide
 * or execute for seeding, so no shell command (and no shell-escaping) is needed anymore.
 *
 * Tri-state cold check: a boolean "is it cold?" would collapse "cold" and "server unreachable"
 * into the same outcome, which is wrong here — a transient outage must not get treated the same
 * as "already seeded" and silently suppress seeding forever. So `buildSessionStartContext` calls
 * `client.listDocumentIds` directly so it can tell the three cases apart:
 *   - throws (server unreachable)      -> no seed, no state written  (try again next session)
 *   - non-empty set (warm/pre-seeded)  -> no seed, seededAt written  (remember, skip enumerating)
 *   - empty set (cold)                 -> start the background seed, seededAt written, note added
 * "Empty" means no git documents AND no survey-baseline marker: under `gitIngest: "none"` no git
 * document is ever written, and the markers are what show the repo was already surveyed (#5124).
 */
import { gitHeadSha, gitLogIsCurrent, hasGitHistory, commitsSince } from "./git";
import { DEEPEN_DIFF_TARGET } from "./status";
import { startBackgroundSeed } from "./seed";
import { maybeAutoUpdate } from "./auto-update";
import { syncCompanionSkill } from "./skill-sync";
import { SURVEY_DOC_IDS, startCodebaseSurvey, type SurveyHarness } from "./survey";
import { applyBankConfig, loadConfig } from "./config";
import { DAEMON_WAIT_SESSION_START_MS, ensureDaemon } from "./daemon";
import type { Config } from "./config";
import { bankProjectName, deriveBankIdOrSkip } from "./bank";
import { brandWord } from "./brand";
import { diag, readHookEvent } from "./diag";
import { setLogLevel } from "./log";
import { parsePageList, buildPagesPreamble, toolGuideOpts, type PageRef } from "./page-injection";
import { loadSessionContext, type SessionContextClient } from "./session-context";
import type { ClientOpts, RetainOpts } from "./hindsight";
import { buildPageTrigger, type PageTrigger, type RetainExtractionMode } from "./missions";
import { buildRetainStamp } from "./retain-stamp";
import { detectLegacyClaudePlugin, legacyClaudePluginWarning } from "./legacy";
import { HindsightClient, isNoAnswerError } from "./hindsight";
import {
  resetSessionCache,
  sessionCacheFile,
  sessionRootDir,
  stashPendingContext,
  writeSessionCache,
} from "./session-cache";

/** Minimal client shape `buildSessionStartContext` needs. */
interface SeedContextClient {
  listDocumentIds(
    tag: string,
    tagsMatch?: "all" | "all_strict",
    timeoutMs?: number
  ): Promise<Set<string>>;
  // Optional: lets the git note see a git-log document written at a commit HEAD is behind
  // (gitLogIsCurrent). The minimal test clients omit it and keep the exact-HEAD check.
  documentTags?(documentId: string): Promise<string[] | undefined>;
  listPages(opts?: { timeoutMs?: number }): Promise<unknown>;
  // Optional: reads the `sessionContext` entries. The minimal test clients omit them.
  getPage?: SessionContextClient["getPage"];
  getMentalModel?: SessionContextClient["getMentalModel"];
  // Optional: whether the bank holds any document at all. Without it the first-prompt reflect is
  // never deferred — only a confirmed-empty bank is.
  hasDocuments?(): Promise<boolean>;
  pagesSupported?: boolean;
  // Optional: applies the bank's missions and retain strategies when the deepen engine (which
  // otherwise does it) is not started. HindsightClient has it; the minimal test clients omit it.
  configureBankSettings?(opts: {
    manage?: boolean;
    extractionMode?: RetainExtractionMode;
    defaults?: Record<string, unknown>;
  }): Promise<void>;
  // Optional: seeds the pages when the deepen engine (which otherwise does it) is not started.
  seedPages?(
    pageTrigger?: PageTrigger,
    pages?: Config["pages"],
    customPages?: Config["customPages"]
  ): Promise<void>;
  // Optional: used to write the survey-baseline marker (Option A). HindsightClient has it; the
  // minimal test clients omit it, and the baseline write guards on its presence.
  retain?(
    content: string,
    context: string,
    documentId: string,
    tags: string[],
    strategy: string,
    opts?: RetainOpts
  ): Promise<void>;
}

/**
 * The session banner: one line — the gradient "Hindsight" wordmark (same colors as the API
 * server's banner) plus the repo's bank. Shown on EVERY session start; "learning" on a cold
 * repo (first ingest running), "remembering" once the bank is warm.
 */
export function buildSeedBanner(
  bankId: string,
  cold = true,
  gitNote?: string,
  color = false
): string {
  // Two lines: what Hindsight DOES for this repo (value, not mechanism), then where the memory
  // lives + sync state. The brand word leads line 1 so the host TUI's message prefix lands there.
  const headline = cold
    ? `${brandWord(color)} is learning this repo — ingesting its decisions, conventions and history`
    : `${brandWord(color)} is tracking the decisions, conventions and history of this repo`;
  const details = `  ↳ memory bank “${bankId}”` + (gitNote ? ` · ${gitNote}` : "");
  return `${headline}\n${details}`;
}

/** The banner when the server did not answer: say so, instead of the usual "tracking this repo"
 *  that would claim memory is working (#6553). */
export function buildUnreachableBanner(bankId: string, apiUrl: string, color = false): string {
  let host = apiUrl;
  try {
    host = new URL(apiUrl).host; // never echo credentials or a path from the URL
  } catch {
    /* not a URL: show it as configured */
  }
  return (
    `${brandWord(color)} can't reach ${host} — running without memory until it answers\n` +
    `  ↳ memory bank “${bankId}”`
  );
}

/**
 * One-phrase git-sync state for the banner (the syncStatus contract, condensed): whether the bank
 * is current with the repo's commits. Cheap — reuses the cold-check's doc-id set plus ONE tag query
 * (gitlog-head:<sha>, the freshness marker the deepen engine maintains), and one read of that tag
 * when HEAD is not the commit it names. Same check as the deepen engine's (gitLogIsCurrent), so the
 * banner never promises a catch-up the engine will skip. Returns undefined when there's nothing
 * meaningful to say (gitIngest off, no git, cold bank — "learning" already covers it).
 */
async function gitSyncNote(args: {
  client: SeedContextClient;
  cwd: string;
  gitIds: Set<string>;
  mode: "message" | "full" | "none";
  cold: boolean;
}): Promise<string | undefined> {
  const { client, cwd, gitIds, mode, cold } = args;
  if (mode === "none" || cold) return undefined;
  const head = gitHeadSha(cwd);
  if (!head) return undefined;
  const gitlogCurrent = await gitLogIsCurrent(client, cwd, head).catch(() => undefined);
  if (gitlogCurrent === undefined) return undefined; // server hiccup: say nothing rather than guess
  if (mode === "message") return gitlogCurrent ? "git in sync" : "catching up on new commits";
  // full: deepening progress = per-commit docs vs the recent-history target
  const deepened = [...gitIds].filter((id) => id.startsWith("git:")).length;
  let target = DEEPEN_DIFF_TARGET;
  try {
    const { execFileSync } = await import("node:child_process");
    const n = Number(
      execFileSync("git", ["-C", cwd, "rev-list", "--count", "HEAD"], {
        encoding: "utf8",
        windowsHide: true,
        stdio: ["ignore", "pipe", "pipe"], // do not corrupt the host banner on a late git failure
      }).trim()
    );
    if (n > 0) target = Math.min(DEEPEN_DIFF_TARGET, n);
  } catch {
    /* keep the default target */
  }
  return gitlogCurrent && deepened >= target
    ? "git in sync"
    : `syncing git history (${Math.min(deepened, target)}/${target})`;
}

/** Split SessionStart output: `systemMessage` renders in the terminal (user-visible);
 *  `additionalContext` is injected into the model's context only. */
export interface SessionStartOutput {
  systemMessage?: string;
  additionalContext?: string;
  /** Internal lifecycle signal: defer one auto-reflect while a new bank gains useful content. */
  deferInitialReflect?: boolean;
}

/** Host-specific adapter for the shared SessionStart core. Claude and Codex use the
 * Claude-compatible envelope; Cursor's native hooks require snake-case `additional_context`. */
export interface SessionStartHookSpec {
  harness: string;
  parse(event: Record<string, unknown>): { cwd?: string; sessionId?: string };
  /** Optional event gate, evaluated before config loading: false makes the hook a silent no-op. */
  accept?(event: Record<string, unknown>): boolean;
  emit(output: SessionStartOutput): unknown;
  /** The host drops SessionStart context (Grok Build, #5467): stash it for the session's first tool
   *  hook instead — see HookSpec.toolHook. */
  deferContextToToolHook?: boolean;
  /** Optional per-repo host registration, run once memory is confirmed LIVE for the repo (after
   *  bank derivation and the opt-in/`disabled` gates). Returns an optional user-facing banner
   *  hint (registration maintenance is host business, its absence a host problem) and must never
   *  throw. TraeCode uses this to keep `<repo>/.trae/mcp.json` registering its MCP server and to
   *  nudge when the workspace-MCP gate hides it (core/traecode-mcp.ts). */
  ensureMcpRegistration?: (cwd: string) => string | undefined;
  /** The host paints terminal color codes in `systemMessage` — see HookSpec.color (#6502). */
  color?: boolean;
}

/**
 * Build this session's additionalContext: (maybe) kick off a background auto-seed of a cold repo
 * and (always, unless the hook is disabled) append the page bank mission. See module doc
 * for the tri-state cold check. Never throws.
 */
export async function buildSessionStartContext(args: {
  cwd: string;
  /** Where the session started — see `sessionRootDir`. Same as `cwd` on a fresh session; they
   *  differ on a resume, where the bank was resolved from the ORIGINAL root. */
  sessionRoot?: string;
  bankId: string;
  cfg: Config;
  client: SeedContextClient;
  harness?: string;
  stateDir?: string;
  hasGit?: (dir: string) => boolean;
  startSeed?: (repoDir: string, opts?: { limit?: number; harness?: string }) => void;
  startSurvey?: typeof startCodebaseSurvey;
  headSha?: (dir: string) => string | null;
  commitsSince?: (dir: string, sinceSha: string) => number | null;
  /** Registry key of the old Claude Code plugin still active for `cwd`; defaults to reading
   *  Claude's plugin files, and only for the claude-code harness. */
  detectLegacyPlugin?: (cwd: string) => string | undefined;
  /** Paint the banner's brand word — SessionStartHookSpec.color. */
  color?: boolean;
}): Promise<SessionStartOutput> {
  const { cwd, bankId, cfg, client, stateDir } = args;
  const t0 = Date.now();
  let cold: boolean | undefined; // undefined = not checked (autoSeed off / non-git / unreachable)
  let gitDocIds: Set<string> | undefined; // the cold-check's doc set, reused by the banner's git note
  let bankEmpty = false; // true only when the server confirmed the bank holds no documents
  let deepening = false; // the background deepen engine was started, and configures the bank
  // The server did not answer one call (down, unreachable, too slow): every later call would wait
  // the same way, so they are skipped. Each one waited ~10s on a dead host, 21s in all (#6553).
  let noAnswer = false;
  const harness = args.harness ?? "claude-code";
  const hasGit = args.hasGit ?? hasGitHistory;
  const startSeed = args.startSeed ?? startBackgroundSeed;
  const startSurvey = args.startSurvey ?? startCodebaseSurvey;
  const resolveHeadSha = args.headSha ?? gitHeadSha;
  const countCommitsSince = args.commitsSince ?? commitsSince;
  // sessionRoot as well as cwd, so a stamped {gitProject} names the project the bank id does.
  const retainStamp = () =>
    buildRetainStamp(cfg, { directory: cwd, sessionRoot: args.sessionRoot, harness, bankId });

  // Codebase-survey baseline (Option A): the bank is the only state, so the HEAD at the last survey
  // is recorded IN the bank as a tiny `survey-baseline:<sha>` marker doc (tag source:survey-baseline;
  // content = the bare sha so extraction yields no facts), mirroring the deepen engine's gitlog-head
  // marker. The commit-count re-survey reads these back by tag.
  const SURVEY_BASELINE_TAG = "source:survey-baseline";
  const SURVEY_BASELINE_PREFIX = "survey-baseline:";
  const recordSurveyBaseline = (sha: string): void => {
    if (!client.retain) return; // minimal client (some tests) — nothing to record
    try {
      const stamp = retainStamp();
      const content =
        `🛰️ Hindsight is researching this codebase — survey started at commit ${sha.slice(0, 12)}. ` +
        `(Internal marker: no memories are extracted from this document.)`;
      const tags = [...new Set([...stamp.tags, SURVEY_BASELINE_TAG])];
      // Fire-and-forget; Promise.resolve tolerates a non-Promise return (e.g. a test spy).
      const retained = client.retain(
        content,
        "hindsight codebase-survey baseline",
        `${SURVEY_BASELINE_PREFIX}${sha}`,
        tags,
        "survey",
        // `retain` only sets metadata when it is truthy, so an empty stamp sends none.
        { metadata: Object.keys(stamp.metadata).length ? stamp.metadata : undefined }
      );
      void Promise.resolve(retained).catch(() => {});
    } catch {
      /* best-effort — a failed baseline write never breaks SessionStart */
    }
  };

  // The banner is USER-FACING and must ride `systemMessage` (the only hook field Claude Code
  // renders in the terminal); `additionalContext` is model-only and would show the human nothing.
  // The pages preamble is model context and stays in `additionalContext`.
  let systemMessage: string | undefined;

  if (cfg.autoSeed !== false) {
    if (hasGit(cwd)) {
      // The LIVE bank is the ONLY state (cold-check-wins): delete the bank and the next session is
      // a true first-open — no client-side flags can contradict it. Opting out of memory is the
      // `disabled` config field (global or per-harness), not a hidden state file.
      {
        let docIds: Set<string> | undefined;
        try {
          docIds = await client.listDocumentIds("source:git", "all_strict", cfg.injectTimeoutMs);
        } catch (e) {
          docIds = undefined; // server unreachable: transient — do nothing, try again next session
          noAnswer = isNoAnswerError(e);
        }

        // No git documents is not the whole story: under `gitIngest: "none"` none are ever
        // written, so a bank an earlier session already surveyed still reads as cold and every
        // session would launch another survey (#5124). Its survey-baseline markers say otherwise
        // — the same evidence the warm branch below reads. An unreadable marker list keeps the
        // git-only answer.
        let baselines: Set<string> | undefined;
        if (docIds?.size === 0) {
          baselines = await client
            .listDocumentIds(SURVEY_BASELINE_TAG, "all_strict")
            .catch(() => undefined);
        }
        cold = docIds !== undefined ? docIds.size === 0 && !baselines?.size : undefined;
        gitDocIds = docIds;
        // Only a CONFIRMED-empty bank defers the first-prompt reflect. A cold repo can sit in a
        // bank that already holds memories (a shared bank, imported conversations), and a failed
        // or missing probe proves nothing (#5209). Probed before the seed and the survey baseline
        // below write their first documents.
        if (cold === true && client.hasDocuments) {
          bankEmpty = await client.hasDocuments().then(
            (has) => !has,
            () => false
          );
        }
        if (docIds !== undefined) {
          // ALWAYS fire the background deepen engine when the server is reachable — it is
          // idempotent (per-bank lock, dedup by document id) and each run does only the missing
          // work: cold seed, newly appeared conversations, the next per-commit diff batch. The
          // one-time extras stay cold-gated below.
          // Pass the ASKING harness through: without it deepen.js falls back to the config
          // loader's harness default and misfiles this session's survey + git history into the
          // wrong bank (e.g. `opencode::<project>` for a claude-code session). See #3247.
          startSeed(cwd, { limit: cfg.seedLimit, harness });
          deepening = true;
          // Cold iff the bank has zero source:git docs and no survey baseline (an undefined result
          // — server error — is NOT treated as cold; we never surveyed/noted on an unconfirmed-empty
          // bank).
          if (cold) {
            if (cfg.codebaseSurvey !== false) {
              // Run the survey under the current harness's own CLI only (none without a recipe).
              const sha = resolveHeadSha(cwd);
              const started = await startSurvey(cwd, {
                harness: harness as SurveyHarness,
                model: cfg.surveyModel,
                budgetUsd: cfg.surveyBudgetUsd,
                sha: sha ?? undefined,
              });
              if (started && sha) recordSurveyBaseline(sha);
            }
            diag(harness, "seed_started", { bank: bankId });
          } else if (cfg.codebaseSurvey !== false && cfg.surveyRefreshCommits > 0) {
            // WARM bank: re-run the survey once enough commits have accrued since the last one, so
            // structural pages track an evolving architecture. Branch-robust: read the
            // survey-baseline:<sha> markers and take the MIN reachable `sha..HEAD` count (= the most
            // recent survey that's an ancestor of HEAD; dead-branch/rebased markers are unreachable →
            // ignored). No reachable baseline yet (pre-feature bank, or all markers gone) => record
            // HEAD as the baseline WITHOUT surveying (no surprise spend).
            const sha = resolveHeadSha(cwd);
            if (sha) {
              const markers =
                baselines ??
                (await client
                  .listDocumentIds(SURVEY_BASELINE_TAG, "all_strict")
                  .catch(() => new Set<string>()));
              const counts: number[] = [];
              for (const id of markers) {
                if (!id.startsWith(SURVEY_BASELINE_PREFIX)) continue;
                const n = countCommitsSince(cwd, id.slice(SURVEY_BASELINE_PREFIX.length));
                if (n !== null) counts.push(n);
              }
              const sinceLast = counts.length ? Math.min(...counts) : null;
              // A baseline without FINDINGS means the surveyed agent died before ingesting (no
              // CLI on PATH, budget kill) — the marker alone must not suppress retries forever.
              const uploads = await client
                .listDocumentIds("source:upload", "all_strict")
                .catch(() => new Set<string>());
              const findingsAbsent =
                counts.length > 0 && !SURVEY_DOC_IDS.some((id) => uploads.has(id));
              if ((sinceLast !== null && sinceLast >= cfg.surveyRefreshCommits) || findingsAbsent) {
                const started = await startSurvey(cwd, {
                  harness: harness as SurveyHarness,
                  model: cfg.surveyModel,
                  budgetUsd: cfg.surveyBudgetUsd,
                  sha,
                });
                if (started) {
                  recordSurveyBaseline(sha);
                  diag(harness, "survey_refresh", {
                    bank: bankId,
                    commits: sinceLast,
                    retry: findingsAbsent,
                  });
                }
              } else if (sinceLast === null) {
                recordSurveyBaseline(sha); // first baseline, or reset after a rebase — no survey
              }
            }
          }
        }
      }
    }
  }

  if (!deepening && !noAnswer) {
    // The deepen engine is what configures the bank; without it a session write-back would name a
    // `conversation` strategy the bank does not have, and the server would extract it with its
    // generic rules (CL-Bench: "The user is working on Question 11", "The agent ran a query").
    // Best-effort: an unreachable server is retried next session.
    const configured = await client
      .configureBankSettings?.({
        manage: cfg.manageBankConfig,
        extractionMode: cfg.retainExtractionMode,
        defaults: cfg.defaultBankConfig,
      })
      .then(
        () => true,
        (e: unknown) => {
          noAnswer = isNoAnswerError(e);
          return false;
        }
      );
    // A directory with no git history gets its pages here too (#5982): they are written from the
    // bank's memories, not from git, so only `autoSeed: false` (which also stops deepen) skips them.
    // Only once the settings went through: a server that just timed out on them would otherwise
    // make the session start wait out a second timeout for nothing.
    if (configured && cfg.autoSeed !== false) {
      // Best-effort, like the settings above.
      await client.seedPages?.(buildPageTrigger(cfg), cfg.pages, cfg.customPages).catch(() => {});
    }
  }

  let pages: PageRef[] = [];
  if (!noAnswer) {
    try {
      pages = parsePageList(await client.listPages({ timeoutMs: cfg.injectTimeoutMs }));
    } catch (e) {
      noAnswer = isNoAnswerError(e);
      if (client.pagesSupported === false) {
        diag(harness, "pages_unavailable", { bank: bankId });
      }
      /* fail-open preamble */
    }
  }
  let additionalContext = buildPagesPreamble(pages, toolGuideOpts(cfg));
  if (!noAnswer && client.getPage && client.getMentalModel) {
    const pinned = await loadSessionContext(
      { getPage: client.getPage.bind(client), getMentalModel: client.getMentalModel.bind(client) },
      cfg.sessionContext,
      harness
    );
    if (pinned) additionalContext += `\n\n${pinned}`;
  }
  // An empty page roster is NOT an empty bank: a bank with memories and no pages still answers a
  // reflect (#5209), so only the confirmed-empty probe above defers it.
  const deferInitialReflect = bankEmpty;

  // The banner shows on EVERY session — Hindsight's presence is part of the product, not a
  // one-time setup note. Wording tracks the bank state: cold = "learning", else "remembering";
  // warm banners also condense the syncStatus contract into a git-sync phrase.
  let gitNote: string | undefined;
  if (gitDocIds) {
    gitNote = await gitSyncNote({
      client,
      cwd,
      gitIds: gitDocIds,
      mode: cfg.gitIngest,
      cold: cold === true,
    }).catch(() => undefined);
  }
  systemMessage = noAnswer
    ? buildUnreachableBanner(bankId, cfg.apiUrl, args.color === true)
    : buildSeedBanner(bankId, cold === true, gitNote, args.color === true);

  // The old per-agent plugin keeps running next to this one until the user removes it — say so
  // where they will see it. Only Claude Code had that plugin.
  const detectLegacy =
    args.detectLegacyPlugin ?? (harness === "claude-code" ? detectLegacyClaudePlugin : undefined);
  const legacyPlugin = detectLegacy?.(cwd);
  if (legacyPlugin) {
    systemMessage += `\n${legacyClaudePluginWarning(legacyPlugin)}`;
    diag(harness, "legacy_plugin_active", { plugin: legacyPlugin });
  }

  // ALWAYS record the session start (warm sessions used to log nothing — undebuggable).
  diag(harness, "session_start", {
    bank: bankId,
    cold,
    pages: pages.length,
    noAnswer,
    ms: Date.now() - t0,
  });

  return { systemMessage, additionalContext, deferInitialReflect };
}

/** Hosts that report a compaction with an event of its own rather than a SessionStart: Kimi's
 *  `PostCompact` and Cursor's `preCompact`. They are wired to the SessionStart entry. */
const COMPACTION_EVENTS = new Set(["PostCompact", "preCompact"]);

/** Run one SessionStart hook invocation: stdin event in, (maybe) an additionalContext object on stdout. */
export async function runSessionStartHook(
  spec: SessionStartHookSpec,
  makeClient: (opts: ClientOpts) => SeedContextClient = (o) => new HindsightClient(o)
): Promise<void> {
  // Anti-recursion: the codebase survey's own headless claude session (core/survey.ts) sets this
  // so its hooks are a no-op — it must not re-seed/re-survey its own survey session.
  if (process.env.HINDSIGHT_DISABLE_HOOKS) return;

  // Whole-body try/catch (unlike runHook/runRetainHook, which only guard individual steps): a
  // throw here happens during session bootstrap, before the agent has done anything — more
  // disruptive than a failure mid-prompt — so nothing in this function may ever escape it.
  try {
    const ev = readHookEvent(spec.harness);
    if (!ev) return;
    if (spec.accept && !spec.accept(ev)) return;
    const { harness } = spec;
    const { cwd: rawCwd, sessionId } = spec.parse(ev);
    const cwd = rawCwd || process.cwd();

    // A compaction is a new session start (#6527): the model kept a summary and lost the memory
    // and page roster it was shown, so the next prompt delivers both again. Hosts that restart the
    // session say so with SessionStart `source: "compact"` (Claude Code, Codex, Qwen Code, Factory
    // Droid) and get the rest of this hook too; a bare compaction event only resets.
    const compactionEvent = COMPACTION_EVENTS.has(ev.hook_event_name as string);
    if ((compactionEvent || ev.source === "compact") && sessionId) {
      resetSessionCache(sessionCacheFile(harness, sessionId));
      diag(harness, "session_compacted", { session: sessionId });
    }
    if (compactionEvent) return;

    let cfg = loadConfig({ harness });
    setLogLevel(cfg.logLevel);
    syncCompanionSkill(harness); // keep the installed skill current with the package version
    if (cfg.disabled) return;
    // …and keep the package itself current. AFTER the disabled check, unlike the skill sync above:
    // `disabled` means an inert plugin, and a network call plus a background npm install is not
    // inert. It also keeps the two harness families symmetric — the plugin hosts never construct a
    // RuntimeCore when disabled (harness/plugin-entry.ts), so they already skip this.
    // Detached and rate-limited to once a day; the update lands for the NEXT session.
    void maybeAutoUpdate(cfg);

    // Recorded HERE, on the session's first hook, so every later hook of this session resolves the
    // same bank however far the agent navigates (#3563).
    const sessionRoot = sessionRootDir(harness, sessionId, cwd);
    const derived = deriveBankIdOrSkip(cfg, cwd, harness, sessionRoot);
    if (derived === null) return; // repository unidentifiable: no bank, no seed, no injection
    const resolved = applyBankConfig(cfg, derived, cwd);
    cfg = resolved.cfg;
    const bankId = resolved.bankId;
    if (cfg.disabled) return; // per-bank opt-out (banks.<id> override)
    // Memory is live HERE — the one point where registering the host's per-repo MCP access is
    // correct: the caller of an opt-out repo must not gain a config file it never asked for.
    const mcpHint = spec.ensureMcpRegistration?.(cwd);
    // Daemon mode: warm it up now, before the user has typed anything. The start itself is
    // detached; we wait only briefly, so an already-running daemon is adopted immediately while a
    // cold one keeps coming up in the background and is picked up by a later turn.
    await ensureDaemon(cfg, harness, { waitMs: DAEMON_WAIT_SESSION_START_MS });
    const client = makeClient({
      apiUrl: cfg.apiUrl,
      apiToken: cfg.apiToken,
      headers: cfg.apiHeaders,
      bank: bankId,
      // The repository the pages are scoped to, by the rule deepen.ts and the long-lived hosts use:
      // only a bank that is this repo's own, not one mapPathToBank or a `banks.<id>.bank` rename
      // points at (#4490). Named from the session root, as the bank id is. This client seeds the
      // pages whenever deepen does not run (#6932); without a project it wrote the shared-bank
      // scope sentence, deepen wrote this repo's back, and every flip re-queued a refresh of every
      // page (#7051).
      project: resolved.bankId === derived ? bankProjectName(cfg, cwd, sessionRoot) : undefined,
      maxParallelRetains: cfg.maxParallelRetains,
      observationScopes: cfg.observationScopes,
      // Seeds the pages itself when deepen does not run (no git history, gitIngest "none"), so
      // without it a bank's own `pageScope` never reached those pages (#6526).
      pageScope: cfg.pageScope,
    });

    const out = await buildSessionStartContext({
      cwd,
      sessionRoot,
      bankId,
      cfg,
      client,
      harness,
      color: spec.color,
    });
    // The registration's banner hint (e.g. TraeCode's workspace-MCP gate) rides the same
    // user-facing message as the legacy-plugin warning — the banner is the only visible channel.
    if (mcpHint)
      out.systemMessage = out.systemMessage ? `${out.systemMessage}\n${mcpHint}` : mcpHint;
    if (out.deferInitialReflect && sessionId) {
      writeSessionCache(sessionCacheFile(harness, sessionId), { deferInitialReflect: true });
    }
    if (spec.deferContextToToolHook && out.additionalContext && sessionId) {
      stashPendingContext(harness, sessionId, out.additionalContext);
      out.additionalContext = undefined;
    }
    // The lifecycle computes one host-neutral output; the registry owns each host's wire schema.
    const payload = spec.emit(out);
    if (out.systemMessage || out.additionalContext) {
      process.stdout.write(JSON.stringify(payload));
    }
  } catch {
    /* SessionStart must never throw and break the session */
  }
}
