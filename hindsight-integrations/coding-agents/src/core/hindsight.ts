/**
 * Harness-agnostic Hindsight HTTP client (raw fetch, no SDK dep).
 *
 * Every harness adapter and the backfill CLI go through this one client: it configures the bank
 * (missions + git/chat retain strategies), retains memories, reflects, drains async operations, and
 * creates pages. Nothing here knows about opencode/claude-code/etc.
 */
import {
  type BankOverrides,
  buildPageTrigger,
  codingBankManifest,
  type CustomPagesConfig,
  type CurrentPageTrigger,
  PAGE_MAX_TOKENS,
  pagesFor,
  type PagesConfig,
  pageScopeRule,
  type PageTrigger,
  pageTriggerDrifted,
  pageTriggerFor,
  pageTriggerPatch,
  type RetainExtractionMode,
} from "./missions";
import { version as PKG_VERSION } from "../../package.json";
import { pool, semverGte, sleep } from "./util";
import type { RetainStamp } from "./retain-stamp";

/** Sent on every request so the server can tell which integration is calling. */
export const USER_AGENT = `hindsight-coding-agents/${PKG_VERSION}`;

/**
 * The tree query every read here sends. Nothing in this client reads `is_stale`, and filling it
 * costs the server a scan of each page's memories — 0.7 s at 100k observations, 7.5 s at 1M
 * (#6258) — so `detail=basic` skips it. A server older than that parameter ignores it (an unknown
 * query param is only reported in a response header) and returns the full tree, as before.
 */
const TREE = "/tree?detail=basic";

/** What a capture did: made a new initiative page, or recorded an update on an existing one. */
export interface CaptureInitiativeResult {
  page_id: string;
  action: "created" | "updated";
  /** Set when an update was matched by title rather than by a page id the agent passed. */
  note?: string;
}

/** A root folder by name, case-insensitive. */
function findRootFolder(roots: PageNode[], name: string): PageNode | undefined {
  const want = name.toLowerCase();
  return roots.find((n) => n.kind === "folder" && (n.name ?? "").toLowerCase() === want);
}

/** The id of the first page named `name` (trimmed, case-insensitive) anywhere under `nodes`. */
function findPageByName(nodes: PageNode[], name: string): string | undefined {
  const want = name.trim().toLowerCase();
  for (const n of nodes) {
    if (n.kind === "page" && n.id && (n.name ?? "").trim().toLowerCase() === want) return n.id;
    const hit = n.children?.length ? findPageByName(n.children, name) : undefined;
    if (hit) return hit;
  }
  return undefined;
}

/** One node of GET /pages/tree. Only the fields this client reads. */
export interface PageNode {
  id: string;
  kind: "folder" | "page";
  name: string;
  /** The page's source query (OKF `description`) — what a re-sync compares against. */
  description?: string;
  /** The page's EFFECTIVE refresh policy, on servers new enough to report it (#3572). Absent
   *  everywhere else, which `seedPages()` reads as "unknown, leave it alone". */
  trigger?: CurrentPageTrigger;
  children?: PageNode[];
}

/**
 * How consolidation scopes the observations a retained memory feeds (`observation_scopes` on the
 * retain API). The scalar modes are the server's; a `string[][]` declares the scopes explicitly.
 */
export type ObservationScopes =
  | "shared"
  | "combined"
  | "per_tag"
  | "all_combinations"
  | "per_source"
  | string[][];

/**
 * `per_source` is resolved HERE, per document, and never reaches the server: it expands to the
 * global scope plus one named for that document's own `source:` tag.
 *
 * It cannot be expressed as configuration. The server treats an explicit scope list as
 * unconditional — consolidation returns it verbatim without filtering it against the memory's own
 * tags — so a configured `[[], ["source:git"], ["source:chat"]]` writes EVERY document into all
 * three, and the `source:git` scope fills up with beliefs built from chat transcripts. Only a
 * per-document decision separates "what the commits say" from "what was discussed".
 *
 * `per_tag` would split on the right axis but also on every other one: it reinstates the per-agent
 * `harness:` fork that `shared` exists to prevent, and any volatile tag (a session id in
 * `retainTags`) becomes its own scope, which is the fragmentation bug itself. Reading only
 * `source:` is what keeps this safe.
 *
 * A document may carry more than one source tag — the commit-message seed is both `source:git` and
 * `source:git-log`, because the cold-repo check filters on `source:git` — so every distinct one
 * gets a scope. Taking all of them, sorted, is the only rule that needs no arbitrary tie-break and
 * does not silently depend on the order the caller assembled its tags in.
 *
 * The empty scope is always first and always present, so the untagged observations that page
 * pages read (they match with `tags_match: "all"`) keep being written exactly as under `shared`.
 */
export function resolveRetainScopes(
  tags: string[] | undefined,
  configured: ObservationScopes
): ObservationScopes {
  if (configured !== "per_source") return configured;
  const sources = [...new Set((tags ?? []).filter((t) => t.startsWith("source:")))].sort();
  return [[], ...sources.map((s) => [s])];
}

/**
 * One global scope for everything this plugin writes.
 *
 * The server default (`combined`) scopes an observation to the memory's WHOLE tag set, and every
 * document we write carries provenance tags — `source:chat`, `harness:<id>`, `knowledge:<kind>`,
 * anything from `retainTags`. That splits one repository's knowledge into a separate observation
 * set per tag combination: work the same repo with two agents and the harness tag alone gives two
 * parallel sets of beliefs that never merge, each blind to the other, at double the consolidation
 * cost (#3564). Those tags are provenance — they say who wrote a memory, not which project the
 * belief is about — so they belong on the facts (where they still filter recall) and not on the
 * consolidation boundary. `shared` keeps them on the facts and consolidates into ONE untagged
 * scope per bank, which is what a bank already is: one project's memory.
 */
export const DEFAULT_OBSERVATION_SCOPES: ObservationScopes = "shared";

export interface ClientOpts {
  apiUrl: string;
  apiToken?: string;
  bank: string;
  /** Repository this bank is about, named in every page query this client writes
   *  (`pageScopeRule`). Undefined when no single repository is (a shared static bank, a path map, a
   *  bank several repos are renamed onto) — the query then gets the shared-bank clause, which
   *  names no project (#4490). Must be a property of the bank and never of the calling session's
   *  cwd: see `bankProjectName` (#4146). */
  project?: string;
  /** cfg.pageScope: the user's own scope sentence for every page query, "" for none, or undefined
   *  for the built-in clause `project` picks (#6526). */
  pageScope?: string;
  log?: (msg: string) => void;
  /** Cap on concurrent retain-related requests (drain op polls, deepen pools). Default 10. */
  maxParallelRetains?: number;
  /** Observation scoping for every retain this client sends. Default `DEFAULT_OBSERVATION_SCOPES`. */
  observationScopes?: ObservationScopes;
  /** Pages one page search returns. Default `DEFAULT_PAGE_SEARCH_LIMIT`. Lives on the
   *  client so every caller — the hook's injection and the MCP tool — shares one value. */
  pageSearchLimit?: number;
  /** Recall-body overrides, merged key-by-key over `DEFAULT_RECALL_OPTIONS`. Passed through to
   *  the API as given (`types`, `max_tokens`, `budget`, …); `query` is never overridable. */
  recallOptions?: Record<string, unknown>;
  /** Tags recall and reflect are narrowed to (config `recallTags`, placeholders already resolved).
   *  Empty or absent reads the whole bank. */
  recallTags?: string[];
  recallTagsMatch?: TagsMatch;
  /** Re-read the bearer token from the LIVE config, for hosts that outlive their credential.
   *  `apiToken` alone is a construction-time snapshot: a long-lived host (dsh, Cline, Kilo, the
   *  MCP server, any persistent plugin) kept signing with it forever, so enabling auth or rotating
   *  the key mid-session 401'd every call until the host restarted (#3600). Consulted only on a
   *  401, so the happy path never touches the filesystem. See `core/host-client.ts`. */
  tokenProvider?: () => string | undefined;
  /** Extra headers sent with every request (config `apiHeaders`, e.g. a Cloudflare Access service
   *  token, #6651). The plugin's own `Authorization` wins over one set here when a token is set. */
  headers?: Record<string, string>;
  /** How long one request may spend waiting out rate limits (HTTP 429) before it throws
   *  `RateLimitedError`. Default 0: a hook answers to its host's deadline and must fail fast.
   *  Background work that has nobody waiting on it (deepen) sets this, because a 429 it does not
   *  wait out is an item missing from the bank — deepen used to log "failed to enqueue" and carry
   *  on, dropping about a third of a repo's chats against a rate-limited Hindsight Cloud. */
  rateLimitPatienceMs?: number;
}

/** How a tag filter matches, as the recall/reflect API takes it. The `_strict` forms leave out
 *  memories that carry no tags at all. */
export const TAGS_MATCH_MODES = ["any", "all", "any_strict", "all_strict"] as const;
export type TagsMatch = (typeof TAGS_MATCH_MODES)[number];

export interface RetainOpts {
  timestamp?: string; // when the content occurred (temporal ranking)
  metadata?: Record<string, string>; // source provenance (returned with recalls)
  /** "append" concatenates `content` onto the stored document instead of replacing it — the whole
   *  point of the live write-back cursor (core/retain-cursor.ts). Requires a document_id. */
  updateMode?: "append";
  /** Deterministic operation id: re-submitting the same payload returns the original operation
   *  instead of admitting a second one. Ignored by servers older than 0.8.6. */
  operationId?: string;
}

/** First release whose retain endpoint honours a caller-supplied `operation_id` (#2937, v0.8.6).
 *  Below it the field is silently ignored — unknown request fields are not rejected — so an append
 *  could be applied twice without us ever knowing. Hence: no idempotency, no append. */
export const MIN_IDEMPOTENT_RETAIN_VERSION = "0.8.6";

/**
 * Raised when the API rate-limits a request (HTTP 429), carrying how long it asked us to wait.
 *
 * A plain Error would be indistinguishable from a 500 or a network fault, and those want opposite
 * treatment: a rate limit is a "not now, ask again" that the caller can honour, while a server
 * error is not worth hammering. Callers that have somewhere safe to wait retry; the rest fail as
 * before.
 */
export class RateLimitedError extends Error {
  readonly code = "rate_limited";
  constructor(readonly retryAfterMs: number) {
    super(`rate limited; retry after ${Math.round(retryAfterMs / 1000)}s`);
    this.name = "RateLimitedError";
  }
}

/** Parse a `Retry-After` header (delta-seconds or HTTP-date) into ms; 0 when absent or unusable. */
export function retryAfterMs(header: string | null | undefined): number {
  if (!header) return 0;
  const secs = Number(header.trim());
  if (Number.isFinite(secs) && secs >= 0) return secs * 1000;
  const at = Date.parse(header);
  return Number.isNaN(at) ? 0 : Math.max(0, at - Date.now());
}

/** Raised when the target server predates the pages API surface. */
export class PagesUnavailableError extends Error {
  readonly code = "pages_unavailable";
  constructor() {
    super("Hindsight server does not support pages");
    this.name = "PagesUnavailableError";
  }
}

/**
 * Does this 404 mean the server has no pages API, rather than "that bank does not exist yet"?
 *
 * The two are indistinguishable by status, and conflating them latched the page capability
 * off for the whole process on the FIRST session in a new bank — the bank is minted by the first
 * retain, so a session-start page read always precedes it (#4607).
 *
 * It matches the ENDPOINT-missing shape (FastAPI answers an unrouted path with exactly
 * `{"detail":"Not Found"}`), deliberately NOT the bank-missing wording. Matching the bank error
 * instead would hang the fix on a message the API is free to rephrase, and the day it did, #4607
 * would come back with no test failing. This way a reworded bank error simply fails to match: the
 * capability stays unknown and the next call retries, which is the safe direction to be wrong in.
 */
async function isEndpointMissing(r: Response): Promise<boolean> {
  try {
    // Consumes the body, which is safe: every 404 caller below returns without reading it.
    const j = (await r.json()) as { detail?: unknown };
    return (
      String(j?.detail ?? "")
        .trim()
        .toLowerCase() === "not found"
    );
  } catch {
    // No JSON body at all (a proxy's HTML/plain-text 404, a bare gateway response). This used to
    // latch, but a reverse proxy answers exactly this while the backend restarts, and the latch
    // never expires — pages stayed off for the life of the process (#5071). Only our
    // API's own JSON 404 is a verdict; anything else leaves the capability unknown, so the next
    // call asks again.
    return false;
  }
}

/**
 * A `/pages` sub-path as the URL to request. `legacy` gives its pre-rename `/knowledge-base` twin,
 * which a server from before the rename serves instead: there the page routes themselves sat
 * under `/knowledge-base/pages`, while tree/folders/search/export/nodes sat directly below
 * `/knowledge-base`. Remove in 2.x.
 */
function pagesPath(sub: string, legacy = false): string {
  if (!legacy) return `/pages${sub}`;
  return /^\/(tree|folders|search|export|nodes)\b/.test(sub)
    ? `/knowledge-base${sub}`
    : `/knowledge-base/pages${sub}`;
}

/** An initiative page's question before its scope clause: what `captureInitiative` writes, and what
 *  `resyncInitiativeTriggers` recognises as ours to rewrite.
 *
 *  It asks for the plan as it stands NOW. It used to ask for "what is being built ... and its
 *  current state", and a page re-planned mid-work then listed the dropped plan next to the new
 *  one under its current state, because the creation marker states the opening plan for good
 *  (#7007). */
function initiativeQuery(title: string): string {
  return (
    `Summarize the "${title}" initiative as it stands now: what is being built or changed and ` +
    `why, and its current state — drawn from the project's memory. Where the plan changed, ` +
    `describe only the latest plan; mention an earlier plan only as history, saying what ` +
    `replaced it.`
  );
}

/** The question `initiativeQuery` wrote before #7007, still on pages captured then. Recognised so the
 *  re-sync rewrites it to the current one instead of treating it as the user's own wording. */
function legacyInitiativeQuery(title: string): string {
  return (
    `Summarize the "${title}" initiative: what is being built or changed and why, ` +
    `and its current state — drawn from the project's memory.`
  );
}

/** Every page under `nodes`, at any depth. */
function pagesUnder(nodes: PageNode[]): PageNode[] {
  return nodes.flatMap((n) => [...(n.kind === "page" ? [n] : []), ...pagesUnder(n.children ?? [])]);
}

const TERMINAL = new Set(["completed", "failed", "cancelled", "error"]);

/** Default cap on concurrent retain-related requests; configurable via `maxParallelRetains`. */
/**
 * A reflect that failed on the SERVER's side of the wire: our deadline expired or the server
 * answered non-2xx. `status` is undefined for a timeout. Transport errors (connection refused,
 * DNS) are NOT wrapped — they mean the server is unreachable, so no other endpoint would answer
 * either.
 */
export class ReflectError extends Error {
  constructor(
    message: string,
    readonly status: number | undefined,
    readonly timedOut: boolean,
    options?: ErrorOptions
  ) {
    super(message, options);
    this.name = "ReflectError";
  }

  /** A timeout or a 5xx means reflect's synthesis (the slow LLM path) broke, while the cheap
   *  retrieval endpoints may still answer — worth falling back. A 4xx will fail the same way on
   *  every endpoint (auth, missing bank), so it is not. */
  get fallbackEligible(): boolean {
    return this.timedOut || (this.status !== undefined && this.status >= 500);
  }

  /** A 4xx the next attempt would get again (bad key, missing bank, rejected body) — retrying it
   *  only spends another doomed call (#5207). 408/429 are "not now", so they stay retryable. */
  get permanent(): boolean {
    const s = this.status;
    return s !== undefined && s >= 400 && s < 500 && s !== 408 && s !== 429;
  }
}

export const DEFAULT_MAX_PARALLEL_RETAINS = 10;
/** Pages returned by one search — the hook's injection and the agent-facing
 *  `hindsight_search_pages` tool both get this, so tuning it moves both.
 *
 *  Ten, not three. Three was set when the page roster was injected wholesale and search was a
 *  rarely-used fallback; search is now the way in, and a repo's pages are narrow by design, so the
 *  decision one turn needs is routinely split across two of them ("Pricing decisions" AND
 *  "Conventions") and a three-hit cut drops one. Ten snippets is a few hundred tokens on a call the
 *  agent made deliberately. */
export const DEFAULT_PAGE_SEARCH_LIMIT = 10;
/**
 * The recall body this client sends when `recallOptions` overrides nothing — one object rather
 * than a field per parameter, so a new recall parameter needs no plumbing here.
 *
 * Observations are the consolidated layer, so they are the best answer per token; a bank whose
 * consolidation is off never grows any, and recalling only observations there returns nothing.
 * Such a bank sets `{"types": ["world", "experience"]}`, or `{"types": null}` for every type.
 * The budget stays low and entities are excluded because this runs inside a hook window.
 */
export const DEFAULT_RECALL_OPTIONS: Record<string, unknown> = {
  types: ["observation"],
  budget: "low",
  max_tokens: 2000,
  include: { entities: null },
};

/** How long drain() pauses between poll cycles when the API did not rate-limit (429). */
const POLL_CYCLE_MS = 5000;

/** Consecutive 5xx polls after which drain() gives an operation up as failed. A blip recovers in
 *  one or two cycles; a server answering 5xx for this long (~1 min at the 5s cycle) is not going to
 *  report that op's status, and polling it for the rest of the hour only hides it (#5080). */
const POLL_MAX_SERVER_ERRORS = 12;

/** Minimum backoff after a 429 that carried no (or a shorter) Retry-After. */
const RETRY_AFTER_FLOOR_MS = 10 * 1000;

/**
 * Ceiling on a single backoff, however long `Retry-After` asks for.
 *
 * The header is a server's hint, not a budget we owe it: a large value (an incident, a
 * misconfigured limiter, a proxy inventing one) would otherwise park a drain for as long as it
 * says — up to the whole `maxMs`, with the background seed frozen behind it. Capping keeps the
 * signal without handing over the schedule; if the limit still applies, the next poll simply gets
 * another 429 and backs off again.
 */
const RETRY_AFTER_CEILING_MS = 60 * 1000;

/** First wait when a request is rate-limited and `Retry-After` asks for less (Cloud sends "0"),
 *  doubled per attempt up to RETRY_AFTER_CEILING_MS. Jittered, so a pool of workers that all got
 *  the 429 together does not come back together. */
const RATE_LIMIT_BACKOFF_MS = 1000;

/**
 * What the agent gets back from reading one page.
 *
 * The API returns `body` AND `markdown`, where `markdown` is that same body with YAML frontmatter
 * on top — so passing the response straight through handed the model the entire page twice, on
 * every read. `timestamp` goes out as `last_updated_at`: the value is the page's last refresh, and
 * a bare "timestamp" beside a page tells the model nothing about whether it is looking at something
 * current.
 *
 * Applied inside `getPage`, not by the read tool: it used to live in page-tools, which left
 * `getPage` itself returning both copies to any other caller (#4836).
 */
function shapePage(page: unknown): unknown {
  const p = (page ?? {}) as Record<string, unknown>;
  const body = typeof p.body === "string" && p.body.trim() ? p.body : p.markdown;
  return {
    id: p.id,
    name: p.name,
    ...(p.description ? { description: p.description } : {}),
    ...(Array.isArray(p.tags) && p.tags.length ? { tags: p.tags } : {}),
    ...(p.timestamp ? { last_updated_at: p.timestamp } : {}),
    body,
  };
}

/** Undici's cross-version handle on the dispatcher Node's global `fetch` uses. */
const GLOBAL_DISPATCHER = Symbol.for("undici.globalDispatcher.1");

/** The longest a connection may take to open. A live server, even over a relayed VPN, accepts well
 *  inside this; past it nothing is listening. undici's own default is 10s. */
const CONNECT_TIMEOUT_MS = 5_000;
/** Connect-capped siblings of the global Agent, one per whole second up to CONNECT_TIMEOUT_MS
 *  (so at most five), rebuilt if the global dispatcher changes. */
let connectCapped: { base: unknown; bySecond: Map<number, unknown> } | undefined;

/** The server never answered: refused, unreachable, unresolvable, or past our deadline — as
 *  opposed to an answer that was an error. fetch() reports the transport failure as `TypeError:
 *  fetch failed`, the reason in `cause.code`. */
export function isNoAnswerError(e: unknown): boolean {
  if (!(e instanceof Error)) return false;
  if (e.name === "TimeoutError" || e.name === "AbortError") return true;
  const code = (e.cause as { code?: string } | undefined)?.code ?? "";
  return /^(ECONNREFUSED|ECONNRESET|ETIMEDOUT|EHOSTUNREACH|ENETUNREACH|ENOTFOUND|EAI_AGAIN|UND_ERR_)/.test(
    code
  );
}

/**
 * The global dispatcher with undici's own header/body timeouts switched off, for a request that
 * already carries an AbortSignal deadline — or undefined where there is nothing to wrap.
 *
 * Node's fetch applies a 300s `headersTimeout` below our signal, so a reflect configured above
 * 300s (`reflectToolTimeoutMs` defaults to 330s, past the server's own reflect wall) died with
 * UND_ERR_HEADERS_TIMEOUT before the server could answer (#5504). A plain global `Agent` gets a
 * sibling from its own class (no `undici` dependency: the bundled one is not importable) that also
 * caps the connect wait; anything else, such as a proxy dispatcher the host installed, is composed
 * over and kept. Hosts whose
 * fetch is not undici's have no such dispatcher and ignore the option — which is why this alone left
 * Bun hosts (opencode) cut off at 300s: Bun has its own idle timeout, switched off in
 * `fetchWithAuth` (#6431).
 */
function signalOnlyDispatcher(timeoutMs = CONNECT_TIMEOUT_MS): unknown {
  // Node loads undici — which installs the global dispatcher — lazily. Touching the `Headers`
  // global loads it; touching `fetch` does not (it is a wrapper until first called).
  void globalThis.Headers;
  const d = (globalThis as Record<symbol, unknown>)[GLOBAL_DISPATCHER] as
    | { compose?: (interceptor: unknown) => unknown; constructor?: unknown }
    | undefined;
  // A plain Agent (no proxy installed): a sibling built from the same class, which also caps the
  // CONNECT wait at the request's own deadline. Aborting a fetch does not end the connect attempt
  // under it, so on a host that drops packets undici's 10s connect timeout kept every hook process
  // alive long after its own deadline, and its answer, had passed (#6553).
  // ponytail: a host's own custom Agent loses its options (e.g. a private CA) for our requests;
  // read them off the instance if one ever needs them.
  if (typeof d?.constructor === "function" && d.constructor.name === "Agent") {
    if (connectCapped?.base !== d) connectCapped = { base: d, bySecond: new Map() };
    const seconds = Math.min(CONNECT_TIMEOUT_MS / 1000, Math.max(1, Math.ceil(timeoutMs / 1000)));
    let agent = connectCapped.bySecond.get(seconds);
    if (!agent) {
      const AgentClass = d.constructor as new (opts: Record<string, unknown>) => unknown;
      agent = new AgentClass({
        connect: { timeout: seconds * 1000 },
        headersTimeout: 0,
        bodyTimeout: 0,
      });
      connectCapped.bySecond.set(seconds, agent);
    }
    return agent;
  }
  if (typeof d?.compose !== "function") return undefined; // Node 18's undici predates compose()
  type Dispatch = (opts: Record<string, unknown>, handler: unknown) => boolean;
  return d.compose(
    (dispatch: Dispatch) => (opts: Record<string, unknown>, handler: unknown) =>
      dispatch({ ...opts, headersTimeout: 0, bodyTimeout: 0 }, handler)
  );
}

export class HindsightClient {
  readonly apiUrl: string;
  /** The credential the NEXT request will sign with — NOT the one the config file holds. The two
   *  diverge exactly when #3600 bites, which is why `hindsight_diagnose` reports both. */
  private token: string | undefined;
  private readonly tokenProvider?: () => string | undefined;
  private readonly extraHeaders: Record<string, string>;
  readonly bank: string;
  readonly project?: string;
  private readonly pageScope?: string;
  readonly opIds: string[] = []; // async operation ids collected by retain(), for drain()
  /** Tri-state capability probe: unknown until the first page request, then cached. */
  pagesSupported: boolean | undefined;
  /** Tri-state capability probe: unknown until the first append-mode retain, then cached. */
  private idempotentRetain: boolean | undefined;
  private readonly log: (msg: string) => void;
  readonly maxParallelRetains: number;
  readonly observationScopes: ObservationScopes;
  readonly pageSearchLimit: number;
  readonly recallOptions: Record<string, unknown>;
  /** The tag filter recall and reflect send: `{}` when no recallTags are configured. */
  private readonly tagFilter: { tags?: string[]; tags_match?: TagsMatch };
  private readonly rateLimitPatienceMs: number;

  constructor(o: ClientOpts) {
    this.apiUrl = o.apiUrl.replace(/\/$/, "");
    this.token = o.apiToken;
    this.tokenProvider = o.tokenProvider;
    this.extraHeaders = o.headers ?? {};
    this.bank = o.bank;
    this.project = o.project;
    this.pageScope = o.pageScope;
    this.log = o.log ?? (() => {});
    this.maxParallelRetains = o.maxParallelRetains || DEFAULT_MAX_PARALLEL_RETAINS;
    this.observationScopes = o.observationScopes ?? DEFAULT_OBSERVATION_SCOPES;
    this.pageSearchLimit = o.pageSearchLimit || DEFAULT_PAGE_SEARCH_LIMIT;
    // Merged once here, not per call, and copied rather than aliased: the default is a
    // module-level object, and handing every client the same reference makes one caller's
    // mutation everyone's.
    this.recallOptions = { ...DEFAULT_RECALL_OPTIONS, ...o.recallOptions };
    this.tagFilter = o.recallTags?.length
      ? { tags: o.recallTags, tags_match: o.recallTagsMatch ?? "any" }
      : {};
    this.rateLimitPatienceMs = o.rateLimitPatienceMs ?? 0;
  }

  /** The credential in use, for diagnostics. Never log or report the VALUE — booleans only. */
  get apiToken(): string | undefined {
    return this.token;
  }

  private headers(): Record<string, string> {
    // `identity`: the server gzips bodies >= 1 KB, and some hosts (DSH runs plugins on its own
    // fetch) hand back the compressed bytes undecoded, so `.json()` dies on the gzip magic (#4868).
    const h: Record<string, string> = {
      "Content-Type": "application/json",
      "Accept-Encoding": "identity",
      "User-Agent": USER_AGENT,
      ...this.extraHeaders,
    };
    if (this.token) {
      // Header names are case-insensitive: a configured `authorization` would otherwise travel
      // alongside ours and reach the server as one comma-joined value.
      for (const k of Object.keys(h)) if (k.toLowerCase() === "authorization") delete h[k];
      h["Authorization"] = `Bearer ${this.token}`;
    }
    return h;
  }

  /** Re-read the credential from the live config. Returns whether it actually CHANGED — a retry is
   *  only worth sending if it did, so a genuinely wrong key still surfaces as one 401 rather than
   *  doubling every failing request. */
  private refreshToken(): boolean {
    if (!this.tokenProvider) return false;
    let next: string | undefined;
    try {
      next = this.tokenProvider();
    } catch {
      return false; // a half-written config file must never drop the last credential that worked
    }
    if (next === this.token) return false;
    this.token = next;
    return true;
  }

  /**
   * The ONE place a request is signed. Every fetch goes through it — the generic `req`, the drain
   * poll and `reflect` — because a 401 recovery wired into only one of them leaves the others
   * failing forever, which is how #3600 read from the outside: hooks worked, in-session tools did
   * not.
   *
   * On a 401 the credential is re-resolved and the request replayed ONCE (its body is already a
   * string, so replay is exact). A 401 means the server did nothing, so replaying is side-effect
   * free even for retain. The retry shares the caller's `signal`, deliberately: one deadline still
   * bounds the whole call.
   */
  private async fetchWithAuth(
    url: string,
    init: RequestInit,
    timeoutMs?: number
  ): Promise<Response> {
    // Only a request with its own deadline drops undici's timeouts; the drain poll has none.
    const dispatcher = init.signal ? signalOnlyDispatcher(timeoutMs) : undefined;
    // Bun has its own 300s socket-idle timeout below fetch, and ignores the undici dispatcher, so
    // a reflect configured above 300s still died there under opencode (#6431). A request with an
    // AbortSignal already has the caller's deadline, so disable that lower timeout just as the
    // dispatcher does for undici; the signal still aborts on time. `timeout` is a Bun RequestInit
    // extension; other runtimes ignore the extra field.
    const bunTimeout = init.signal && "Bun" in globalThis ? { timeout: false as const } : {};
    const send = () =>
      fetch(url, {
        ...init,
        headers: this.headers(),
        ...bunTimeout,
        ...(dispatcher ? { dispatcher } : {}),
      } as RequestInit);
    const r = await send();
    if (r.status !== 401 || !this.refreshToken()) return r;
    return send();
  }

  /** A 401 with no `Authorization` header is a different failure from a rejected key, and the
   *  server answers identically for both — only the client knows which it sent. */
  private authHint(status: number): string {
    if (status !== 401) return "";
    return this.token
      ? " (the configured apiToken was rejected — check ~/.hindsight/coding-agent.json)"
      : " (no apiToken is configured, so no Authorization header was sent)";
  }

  bankUrl(suffix = ""): string {
    return `${this.apiUrl}/v1/default/banks/${encodeURIComponent(this.bank)}${suffix}`;
  }

  /** `tolerate` adds statuses that are returned to the caller instead of thrown (404 always is). */
  async req(
    method: string,
    url: string,
    body?: unknown,
    tolerate: number[] = [],
    timeoutMs = 15_000
  ): Promise<Response> {
    // Hard cap on EVERY request: a stalled server (pool deadlock, network) must degrade to a
    // memoryless turn — never hang a host that awaits us (opencode blocks its BOOT on plugin init).
    const payload = body ? JSON.stringify(body) : undefined;
    let r: Response;
    for (let attempt = 0, waited = 0; ; attempt++) {
      r = await this.fetchWithAuth(
        url,
        {
          method,
          body: payload,
          signal: AbortSignal.timeout(timeoutMs),
        },
        timeoutMs
      );
      if (r.status !== 429 || tolerate.includes(429)) break;
      const asked = retryAfterMs(r.headers.get("retry-after"));
      const backoff = Math.min(RETRY_AFTER_CEILING_MS, RATE_LIMIT_BACKOFF_MS * 2 ** attempt);
      const wait =
        Math.min(RETRY_AFTER_CEILING_MS, Math.max(asked, backoff)) * (1 + Math.random() / 2);
      if (waited + wait > this.rateLimitPatienceMs) throw new RateLimitedError(asked);
      await sleep(wait);
      waited += wait;
    }
    if (!r.ok && r.status !== 404 && !tolerate.includes(r.status))
      throw new Error(
        // Query dropped: an encoded search query filled the 200-char error cap and pushed the
        // status and the server's reason out of the tool error (#6341).
        `${method} ${url.split("?")[0]} -> ${r.status} ${await r.text()}${this.authHint(r.status)}`
      );
    return r;
  }

  /** Retain one memory. ALWAYS async: enqueue extraction server-side and collect its op-id for
   *  drain(). Nothing in this plugin can afford to block a coding agent's hook on extraction. */
  async retain(
    content: string,
    context: string,
    documentId: string,
    tags: string[],
    strategy: string,
    opts: RetainOpts = {}
  ): Promise<void> {
    const item: Record<string, unknown> = {
      content,
      context,
      document_id: documentId,
      tags,
      strategy,
      // Sent on EVERY retain, including the server default `combined`, so the scoping a bank's
      // observations were built under is a property of the write rather than of whichever server
      // version happened to process it. Servers older than 0.4.15 ignore the field.
      observation_scopes: resolveRetainScopes(tags, this.observationScopes),
    };
    if (opts.timestamp) item.timestamp = opts.timestamp;
    if (opts.metadata) item.metadata = opts.metadata;
    if (opts.updateMode) item.update_mode = opts.updateMode;
    const body: Record<string, unknown> = { items: [item], async: true };
    if (opts.operationId) body.operation_id = opts.operationId;
    const r = await this.req("POST", this.bankUrl("/memories"), body);
    try {
      const j = (await r.json()) as { operation_id?: string };
      if (j.operation_id) this.opIds.push(j.operation_id);
    } catch {
      /* ignore */
    }
  }

  /**
   * Whether this server honours `operation_id` on an async retain, and can therefore be appended to
   * safely (see MIN_IDEMPOTENT_RETAIN_VERSION). Probed via the version endpoint; anything
   * unreachable, unparseable or older answers "no", which costs efficiency, never correctness.
   * Only a "yes" is cached: a long-lived plugin client would otherwise keep replacing for the rest
   * of the process after one probe that hit a restarting server (#5735).
   */
  async supportsIdempotentRetain(): Promise<boolean> {
    if (this.idempotentRetain) return true;
    const supported = await this.probeIdempotentRetain();
    if (supported || this.idempotentRetain === undefined) {
      this.log(`server retain idempotency: ${supported ? "supported" : "unavailable"}`);
    }
    this.idempotentRetain = supported;
    return supported;
  }

  /** `/v1/version` first: an ingress that routes only `/v1` to the API (the Helm chart's default)
   *  hands a bare `/version` to the control plane, whose HTML 404 or login redirect read as "no",
   *  so append silently never turned on (#5286). Servers that predate the alias still answer
   *  `/version`, so that stays as the fallback. */
  private async probeIdempotentRetain(): Promise<boolean> {
    for (const path of ["/v1/version", "/version"]) {
      try {
        const r = await this.req("GET", `${this.apiUrl}${path}`);
        if (!r.ok) continue;
        const j = (await r.json()) as { api_version?: string };
        return semverGte(j.api_version, MIN_IDEMPOTENT_RETAIN_VERSION);
      } catch {
        /* unreachable or not our API's JSON — try the next path */
      }
    }
    return false;
  }

  /**
   * Whether a session write-back may use `update_mode="append"`: the server must dedupe by
   * `operation_id` AND the bank must keep document text, or the server rejects the append in the
   * background (#4613). Only an explicit `store_document_text: false` answers "no" — an unreachable
   * or unparseable config assumes the default (stored), so a flaky probe never downgrades appends.
   */
  async supportsAppendRetain(): Promise<boolean> {
    if (!(await this.supportsIdempotentRetain())) return false;
    try {
      const r = await this.req("GET", this.bankUrl("/config"));
      if (!r.ok) return true;
      const j = (await r.json()) as { config?: { store_document_text?: boolean } };
      return j.config?.store_document_text !== false;
    } catch {
      return true;
    }
  }

  /**
   * Every document_id currently in the bank under a strategy tag (e.g. `source:git`), paginated into a
   * Set. Powers the incremental git-sync's "what's already ingested?" check — since git commits are stored
   * with document_id `git:<sha>`, the returned Set lets a caller diff a ref's commits against memory.
   */
  async listDocumentIds(
    tag: string,
    tagsMatch: "all" | "all_strict" = "all",
    timeoutMs?: number
  ): Promise<Set<string>> {
    const ids = new Set<string>();
    const limit = 500;
    // Follow `next_cursor` when the server hands one out: stepping `offset` made it re-sort every
    // document before each page and re-count the bank on every request (#7184). A server older
    // than the cursor ignores the param and sends none, so the walk falls back to `offset`.
    let cursor: string | undefined;
    for (let offset = 0; ; offset += limit) {
      const page = cursor ? `cursor=${encodeURIComponent(cursor)}` : `offset=${offset}`;
      const q = `?tags=${encodeURIComponent(tag)}&tags_match=${tagsMatch}&limit=${limit}&${page}`;
      const r = await this.req("GET", this.bankUrl(`/documents${q}`), undefined, [], timeoutMs);
      let items: { id?: string }[] = [];
      let total = 0;
      try {
        const j = (await r.json()) as {
          items?: { id?: string }[];
          total?: number;
          next_cursor?: string | null;
        };
        items = j.items || [];
        total = j.total ?? 0;
        cursor = j.next_cursor ?? undefined;
      } catch {
        break;
      }
      for (const it of items) if (it.id) ids.add(it.id);
      if (cursor) continue;
      if (items.length < limit || ids.size >= total) break; // last page reached
    }
    return ids;
  }

  /**
   * The tags on one document, or undefined when the bank holds none with that id. Read from the
   * document LISTING narrowed by `q` (a substring match on the id, so the exact id is picked out of
   * the page) rather than GET /documents/{id}, which also sends the document's full text: the
   * caller, the git-log freshness check on SessionStart, reads a ~100k-character document for one tag.
   */
  async documentTags(documentId: string): Promise<string[] | undefined> {
    const limit = 100;
    for (let offset = 0; ; offset += limit) {
      const q = `?q=${encodeURIComponent(documentId)}&limit=${limit}&offset=${offset}`;
      const r = await this.req("GET", this.bankUrl(`/documents${q}`));
      const j = (await r.json()) as { items?: { id?: string; tags?: string[] }[]; total?: number };
      const items = j.items ?? [];
      const hit = items.find((it) => it.id === documentId);
      if (hit) return hit.tags ?? [];
      if (items.length < limit || offset + limit >= (j.total ?? 0)) return undefined;
    }
  }

  /** Whether the bank holds any document at all — a one-row listing. A bank that does not exist
   *  yet (404) holds none; any other failure throws, so a caller can tell "empty" from "unknown". */
  async hasDocuments(): Promise<boolean> {
    const r = await this.req("GET", this.bankUrl("/documents?limit=1"));
    if (r.status === 404) return false;
    const j = (await r.json()) as { items?: unknown[]; total?: number };
    return (j.total ?? j.items?.length ?? 0) > 0;
  }

  /** Configure the bank: POST the coding bank manifest to /import (missions, retain strategies,
   *  entity labels), then seed pages when the server supports them. Both halves are
   *  idempotent and ADDITIVE — nothing the bank already says is overwritten (#3927), bar the
   *  extraction mode of the plugin's own strategies, which follows its config (#4560) — so
   *  the deepen engine can re-run this every pass. Creates the bank if missing; legacy servers
   *  continue with the template-only path.
   *
   *  `manage: false` skips the config half entirely, for a bank whose owner shapes it themselves.
   *  That bank should then define the strategies this plugin writes under (`git`, `gitlog`,
   *  `conversation`, `document`, `survey`): an unknown strategy name is not an error server-side,
   *  it just falls back to the bank's own config, so the miss is silent. */
  async configureBank(
    opts: {
      reset?: boolean;
      pageTrigger?: PageTrigger;
      /** Which pages to seed and with what query — see RawConfig.pages. */
      pages?: PagesConfig;
      /** Pages of the user's own to seed alongside them — see RawConfig.customPages. */
      customPages?: CustomPagesConfig;
      manage?: boolean;
      /** Extraction mode for the plugin's own strategies — see RawConfig.retainExtractionMode. */
      extractionMode?: RetainExtractionMode;
      /** Bank-config fields to add where the bank is silent — see RawConfig.defaultBankConfig. */
      defaults?: Record<string, unknown>;
    } = {}
  ): Promise<void> {
    if (opts.reset) {
      await this.req("DELETE", this.bankUrl());
      this.log(`[bank] reset ${this.bank}`);
    }
    await this.configureBankSettings(opts);
    await this.seedPages(opts.pageTrigger, opts.pages, opts.customPages);
  }

  /** The config half of `configureBank` (missions, retain strategies, entity labels), without
   *  seeding pages. Session start calls it directly when the deepen engine — the usual caller of
   *  `configureBank` — will not run (`autoSeed: false`, or a directory with no git history):
   *  without it such a bank never got the `conversation` strategy, and every session write-back
   *  was extracted with the server's generic rules instead of the plugin's mission. */
  async configureBankSettings(
    opts: {
      reset?: boolean;
      manage?: boolean;
      extractionMode?: RetainExtractionMode;
      defaults?: Record<string, unknown>;
    } = {}
  ): Promise<void> {
    if (opts.manage === false) {
      this.log(`[bank] manageBankConfig: false — leaving ${this.bank}'s configuration alone`);
    } else {
      // What the bank ALREADY overrides decides what is left to write: the missions are seeded once
      // and then belong to whoever set them (#2492), and every other field is added only where the
      // bank is silent (#3927) — bar the extraction mode of the plugin's own strategies, which is
      // re-synced to `extractionMode` (#4560). A reset just deleted the bank, so there is nothing to read.
      const manifest = codingBankManifest(
        opts.reset ? undefined : await this.readBankOverrides(),
        opts.extractionMode,
        opts.defaults
      );
      if (!manifest) {
        this.log(`[bank] ${this.bank} already carries the coding structure — nothing to apply`);
      } else {
        await this.req("POST", this.bankUrl("/import"), manifest);
        this.log(`[bank] applied to ${this.bank}: ${Object.keys(manifest.bank).sort().join(", ")}`);
      }
    }
  }

  /**
   * This bank's own config OVERRIDES, or undefined when there are none to read.
   *
   * Deliberately the overrides and not the resolved config: an inherited global default is not
   * something this bank's owner chose, so it must not read as "already set". `undefined` means the
   * bank does not exist yet, or the deployment has the bank-config API switched off — in neither
   * case can anything have been customised, so the caller seeds the full template.
   */
  private async readBankOverrides(): Promise<BankOverrides | undefined> {
    try {
      const r = await this.req("GET", this.bankUrl("/config"));
      if (!r.ok) return undefined;
      const j = (await r.json()) as { overrides?: BankOverrides };
      return j.overrides ?? {};
    } catch {
      return undefined;
    }
  }

  /** Explicitly delete one document (and its cascaded memory units/links). Background sync must
   *  never use this as a cleanup primitive: a document id alone does not prove repository ownership. */
  async deleteDocument(documentId: string): Promise<void> {
    await this.req("DELETE", this.bankUrl(`/documents/${encodeURIComponent(documentId)}`));
  }

  /** Count of operations still ACTIVE on this bank — the list includes terminal ops (completed/
   *  failed/cancelled), so filter by status. Powers syncStatus's "extractions drained" check. */
  async activeOperations(): Promise<number> {
    const r = await this.req("GET", this.bankUrl("/operations"));
    try {
      const j = (await r.json()) as {
        operations?: { status?: string }[];
        items?: { status?: string }[];
      };
      const ops = j.operations ?? j.items ?? [];
      return ops.filter((o) => !TERMINAL.has((o?.status || "").toLowerCase())).length;
    } catch {
      return 0;
    }
  }

  /**
   * Poll each enqueued operation by id until terminal. LIST only shows active ops, so per-id GET is reliable.
   *
   * Concurrency is capped at `maxParallelRetains` (the API rate-limits bursts, not single
   * requests — a 200 to a lone GET with 429s under `Promise.all` over every pending op). A 429
   * leaves the op pending and backs the next cycle off by its `Retry-After` (10s floor) instead
   * of hammering the next cycle 5s later.
   */
  async drain(ids: string[], label: string, maxMs = 60 * 60 * 1000): Promise<void> {
    if (!ids.length) return;
    this.log(`[wait] draining ${ids.length} ${label} operations …`);
    const start = Date.now();
    const pending = new Set(ids);
    const serverErrors = new Map<string, number>();
    let failed = 0;
    const giveUp = (id: string, status: number): void => {
      pending.delete(id);
      failed++;
      this.log(`  … ${label} op ${id} -> HTTP ${status}, counted as failed`);
    };
    while (pending.size && Date.now() - start < maxMs) {
      // Cycle backoff: default 5s; any 429 in the cycle raises it to the longest Retry-After seen
      // (floor 10s) so a rate-limited API gets room to recover before the next poll round.
      let backoffMs = POLL_CYCLE_MS;
      await pool([...pending], this.maxParallelRetains, async (id) => {
        try {
          const r = await this.fetchWithAuth(this.bankUrl(`/operations/${id}`), { method: "GET" });
          if (r.status === 429) {
            backoffMs = Math.min(
              RETRY_AFTER_CEILING_MS,
              Math.max(backoffMs, RETRY_AFTER_FLOOR_MS, retryAfterMs(r.headers.get("retry-after")))
            );
            return; // op stays pending — retried after the backoff
          }
          // Any other non-OK used to just `return`, leaving the op pending for the whole maxMs:
          // a 403/404 (auth drift, vanished op or bank) was polled for an hour (#5080). A 4xx
          // will answer the same next cycle, so it is terminal now; a 5xx gets a bounded run.
          if (r.status >= 500) {
            const n = (serverErrors.get(id) ?? 0) + 1;
            serverErrors.set(id, n);
            if (n >= POLL_MAX_SERVER_ERRORS) giveUp(id, r.status);
            return;
          }
          if (!r.ok) return giveUp(id, r.status);
          serverErrors.delete(id);
          const st = (((await r.json()) as { status?: string }).status || "").toLowerCase();
          if (TERMINAL.has(st)) {
            pending.delete(id);
            if (st !== "completed") failed++;
          }
        } catch {
          /* transient — retry next cycle */
        }
      });
      if (pending.size) {
        this.log(`  … ${pending.size}/${ids.length} ${label} ops pending`);
        await sleep(backoffMs);
      }
    }
    this.log(
      `[wait] ${label} drained — ${ids.length - pending.size} done, ${failed} failed` +
        (pending.size ? `, ${pending.size} still pending at timeout` : "")
    );
  }

  /**
   * Reflect: synthesized, root-cause answer over the bank. Bounded so a slow server never hangs a
   * caller — but `timeoutMs` is REQUIRED, deliberately: the right deadline differs by an order of
   * magnitude between the automatic hook (15s, to fit the host's window) and the agent-invoked
   * tool (minutes, on a populated bank). This used to default to 120s, which silently overrode the
   * tool's configured window and aborted every high-budget synthesis mid-flight (#3590).
   */
  async reflect(query: string, opts: { budget?: string; timeoutMs: number }): Promise<string> {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), opts.timeoutMs);
    try {
      const resp = await this.fetchWithAuth(
        this.bankUrl("/reflect"),
        {
          method: "POST",
          body: JSON.stringify({ query, budget: opts.budget ?? "high", ...this.tagFilter }),
          signal: ctrl.signal,
        },
        opts.timeoutMs
      );
      // Keep the server's body: a bare "reflect 500" in the diag trail is undebuggable after the fact.
      if (!resp.ok)
        throw new ReflectError(
          `reflect ${resp.status} ${(await resp.text()).slice(0, 1000)}${this.authHint(resp.status)}`,
          resp.status,
          false
        );
      const data = (await resp.json()) as { text?: string };
      return (data.text || "").trim();
    } catch (e) {
      // Our own deadline surfaces as a generic "This operation was aborted"; name it.
      if (ctrl.signal.aborted)
        throw new ReflectError(`reflect timed out after ${opts.timeoutMs}ms`, undefined, true, {
          cause: e,
        });
      throw e;
    } finally {
      clearTimeout(timer);
    }
  }

  /**
   * Raw recall with no LLM in the loop, so it still answers when reflect's synthesis times out or
   * 5xxs. The body is `recallOptions` (consolidated observations by default) — a bank that grows
   * no observations widens it rather than getting nothing back. Returns the texts in rank order,
   * each observation followed by `(sources: N)` when the server sends its count.
   *
   * The name predates `recallOptions` (the observation type used to be hardcoded here) and is
   * kept deliberately: this is the client's published surface, so renaming it would break
   * importers for a cosmetic gain. The doc above is the contract, not the name.
   */
  async recallObservations(query: string, opts: { timeoutMs: number }): Promise<string[]> {
    const r = await this.req(
      "POST",
      this.bankUrl("/memories/recall"),
      // `query` is applied AFTER the spread: everything else is the caller's to override, but a
      // config that could replace the goal with a fixed string would silently recall for the
      // wrong question on every turn.
      // The tag filter wins over a `tags` in recallOptions: recallTags is the setting that also
      // narrows reflect, and two settings answering differently would be a silent split.
      { ...this.recallOptions, ...this.tagFilter, query },
      [],
      opts.timeoutMs
    );
    if (r.status === 404) return [];
    const j = (await r.json()) as { results?: { text?: string; proof_count?: number | null }[] };
    // How many facts back an observation, so the agent can tell one restated fact from knowledge
    // merged from many (#5078). Servers before #6966 send no count, and the line stays as it was.
    return (j.results ?? [])
      .map((x) => {
        const text = (x.text ?? "").trim();
        return text && x.proof_count ? `${text} (sources: ${x.proof_count})` : text;
      })
      .filter(Boolean);
  }

  /** Set once a server answered on the deprecated `/knowledge-base/...` paths: one from before the
   *  page routes moved to `/pages/...`. Remove in 2.x. */
  private legacyPagesPaths = false;

  /**
   * Request a page endpoint by its `/pages` sub-path (`""`, `/tree`, `/<id>`, `/nodes/<id>`, …).
   *
   * Returns `null` — and latches `pagesSupported = false` — iff the endpoint is really absent: an
   * unrouted 404 on the `/pages` path AND on its pre-rename `/knowledge-base` twin, which a server
   * older than the rename still serves (tried once, then remembered). A bank-not-found 404 is NOT
   * a capability verdict — it is the expected answer before the bank's first retain — so it is
   * returned as-is and never caches a negative (#4607). A 404's body may already be consumed.
   *
   * Only 404 is tested: `req` throws on every other non-ok status it was not told to tolerate, so
   * the 405/501 this used to check for never reach a caller in the first place.
   */
  private async pagesReq(
    method: string,
    sub: string,
    body?: unknown,
    tolerate: number[] = [],
    timeoutMs?: number
  ): Promise<Response | null> {
    const send = (legacy: boolean) =>
      this.req(method, this.bankUrl(pagesPath(sub, legacy)), body, tolerate, timeoutMs);
    let r = await send(this.legacyPagesPaths);
    if (r.status !== 404 || !(await isEndpointMissing(r))) return r;
    if (!this.legacyPagesPaths) {
      r = await send(true);
      if (r.status !== 404 || !(await isEndpointMissing(r))) {
        this.legacyPagesPaths = true;
        return r;
      }
    }
    this.pagesSupported = false;
    return null;
  }

  /**
   * The bank's page tree (folders + pages, nested). The tree carries names and source
   * queries but NOT synthesized content or staleness (see `TREE`), so it is cheap enough to poll.
   */
  async tree(timeoutMs?: number): Promise<PageNode[]> {
    if (this.pagesSupported === false) throw new PagesUnavailableError();
    const r = await this.pagesReq("GET", TREE, undefined, [], timeoutMs);
    if (!r) throw new PagesUnavailableError();
    // Bank not created yet: it genuinely has no pages, and the capability stays UNKNOWN so the
    // next call (after the first retain mints the bank) asks again instead of short-circuiting.
    if (r.status === 404) return [];
    this.pagesSupported = true;
    try {
      return ((await r.json()) as { roots?: PageNode[] }).roots ?? [];
    } catch {
      return [];
    }
  }

  /**
   * List pages (ids + names only — no synthesized content), flattened out of the tree
   * and shaped as `{items:[…]}` for `parsePageList`. Folders are dropped: they carry no content
   * to read, and a caller enumerating pages wants leaves, not structure.
   *
   * NOTE the ids are page node ids (`kp-…`), NOT the backing mental-model ids. Every
   * page read/update in this client goes through the same page ids, so a page id from
   * here, from `searchPages`, or from a `[[page:<id>]]` link all resolve identically.
   */
  async listPages(opts: { timeoutMs?: number } = {}): Promise<unknown> {
    const items: { id: string; name: string; description?: string; folder?: string }[] = [];
    const walk = (nodes: PageNode[], folder?: string): void => {
      for (const n of nodes) {
        if (!n?.id || !n?.name) continue;
        if (n.kind === "page") {
          items.push({
            id: n.id,
            name: n.name,
            ...(n.description ? { description: n.description } : {}),
            ...(folder ? { folder } : {}),
          });
        }
        if (n.children?.length) walk(n.children, n.kind === "folder" ? n.name : folder);
      }
    };
    walk(await this.tree(opts.timeoutMs));
    return { items };
  }

  /**
   * Read one page's synthesized content by page id, shaped by `shapePage` so
   * the body arrives once. The endpoint omits the internal reflect trace that built
   * the page — that is 70-95% of the raw bytes and can blow past an MCP host's per-tool-result
   * token cap.
   */
  async getPage(pageId: string, opts: { timeoutMs?: number } = {}): Promise<unknown> {
    if (this.pagesSupported === false) throw new PagesUnavailableError();
    const r = await this.pagesReq(
      "GET",
      `/${encodeURIComponent(pageId)}`,
      undefined,
      [],
      opts.timeoutMs
    );
    if (!r) throw new PagesUnavailableError();
    if (r.status === 404) throw new Error(`page not found: ${pageId}`);
    return shapePage(await r.json());
  }

  /** Read one mental model's stored content (`{name, content, …}`); no LLM call. */
  async getMentalModel(id: string, opts: { timeoutMs?: number } = {}): Promise<unknown> {
    const r = await this.req(
      "GET",
      // detail=content: the default "full" also carries the reflect trace that built it.
      this.bankUrl(`/mental-models/${encodeURIComponent(id)}?detail=content`),
      undefined,
      [],
      opts.timeoutMs
    );
    if (r.status === 404) throw new Error(`mental model not found: ${id}`);
    return r.json();
  }

  /** Hybrid (BM25 + vector, RRF-fused) server-side search over the bank's pages.
   *  Returns page-level hits with a relevance snippet — the real search behind
   *  hindsight_search_pages. */
  async searchPages(
    query: string,
    opts: { limit?: number; timeoutMs?: number } = {}
  ): Promise<
    { id: string; name: string; source_query?: string; snippet: string; score: number }[]
  > {
    if (this.pagesSupported === false) throw new PagesUnavailableError();
    const q = `?q=${encodeURIComponent(query)}&limit=${opts.limit ?? this.pageSearchLimit}`;
    const r = await this.pagesReq("GET", `/search${q}`, undefined, [], opts.timeoutMs);
    // Routed through the same check as every other page endpoint. Without it a server with no
    // pages API parsed its own 404 body into zero hits and reported "nothing matched"
    // forever, which reads as an empty bank rather than a missing feature.
    if (!r) throw new PagesUnavailableError();
    if (r.status === 404) return []; // bank not created yet — no pages to match
    const j = (await r.json()) as {
      results?: {
        id: string;
        name: string;
        source_query?: string | null;
        snippet?: string;
        score?: number;
      }[];
    };
    return (j.results ?? []).map((x) => ({
      id: x.id,
      name: x.name,
      ...(x.source_query ? { source_query: x.source_query } : {}),
      snippet: x.snippet ?? "",
      score: x.score ?? 0,
    }));
  }

  /**
   * Seed the fixed page taxonomy as pages at the tree root, idempotently.
   *
   * Matched by NAME, not id: `POST /pages` mints its own `kp-…` id, so a stable
   * client-chosen id isn't available to match on (unlike the old mental-model path, which keyed
   * off a slug). Names are unique per folder server-side, which makes them a sound key.
   *
   * An existing page is PATCHed rather than recreated so a plugin upgrade that rewords a
   * `source_query` re-syncs onto the live page instead of orphaning its synthesized content —
   * which is how `pageScopeRule`'s repo name reaches banks seeded by an earlier version.
   */
  async seedPages(
    pageTrigger: PageTrigger = buildPageTrigger(),
    pagesConfig: PagesConfig = {},
    customPages: CustomPagesConfig = {}
  ): Promise<void> {
    // No project = a bank no single repository owns: the shared-bank clause. Pages seeded under the
    // old bank-named clause drift from it and are PATCHed below, which rebuilds them (#4490).
    const pages = pagesFor(this.project, pagesConfig, customPages, this.pageScope);
    const existing = new Map<string, PageNode>();
    let roots: PageNode[];
    try {
      roots = await this.tree();
    } catch (e) {
      if (e instanceof PagesUnavailableError) {
        this.log(`[bank] pages unavailable on ${this.apiUrl}; continuing without them`);
        return;
      }
      throw e;
    }
    for (const n of roots) {
      if (n.kind === "page" && n.name) existing.set(n.name.toLowerCase(), n);
    }
    let created = 0;
    let updated = 0;
    let vanished = 0; // deleted under us mid-run — neither re-synced nor unchanged
    for (const page of pages) {
      const hit = existing.get(page.name.toLowerCase());
      const body = {
        name: page.name,
        source_query: page.source_query,
        tags: page.tags,
        max_tokens: PAGE_MAX_TOKENS,
        // Resolved HERE, not in `buildPageTrigger`: a hashed cron (`H`) needs the page's identity,
        // and one trigger is built per session for all of them.
        trigger: pageTriggerFor(pageTrigger, this.bank, page.name),
      };
      if (!hit) {
        // 409 = another deepen run seeded this name between our tree read and this POST. That is
        // the outcome we wanted anyway, so tolerate it rather than failing the whole run.
        const r = await this.pagesReq("POST", "", body, [409]);
        if (!r) {
          this.log(`[bank] pages unavailable on ${this.apiUrl}; continuing without them`);
          return;
        }
        if (r.status === 404) {
          this.log(`[bank] ${this.bank} does not exist yet; pages seed on the next session`);
          return;
        }
        if (r.status !== 409) created++;
      } else {
        const sourceDrift = hit.description !== page.source_query;
        // Older servers omit trigger from the tree, so an absent value means unknown rather
        // than drift. Those servers also reject a trigger-only PATCH as an empty update.
        const triggerDrift = hit.trigger != null && pageTriggerDrifted(hit.trigger, body.trigger);
        if (!sourceDrift && !triggerDrift) continue;

        // The name IS the match key, so it can't drift; the source query and the trigger can.
        // The trigger is re-sent on ANY difference in the policy this plugin states — the refresh
        // schedule included, not just `tags_match` as before — because that is the only way a
        // changed default reaches a bank that was seeded under the old one (the hourly staggered
        // schedule that replaced auto-refresh would otherwise apply to new repos only). The
        // config is therefore the source of truth for these pages: a trigger edited in the
        // control plane is re-synced back on the next session, and a repo that wants a different
        // policy sets `pageTriggerType`/`pageTriggerCron`. Servers that do not report a page's
        // trigger leave its policy unknown; source-query drift can still be reconciled safely.
        const patch: { trigger?: PageTrigger; source_query?: string; tags?: string[] } = {};
        if (sourceDrift) {
          patch.source_query = page.source_query;
          patch.tags = page.tags;
          // Say so. This replaces a query edited through the API or the control plane, which used
          // to happen silently and read as the edit never having saved (#4460).
          this.log(
            `[bank] re-syncing "${page.name}" to its configured source_query — set ` +
              `pages[${JSON.stringify(page.name)}].source_query to keep your own wording`
          );
        }
        // The page's OWN resolved trigger (a hashed cron differs per page), not the shared one.
        if (triggerDrift) patch.trigger = pageTriggerPatch(body.trigger);
        const r = await this.pagesReq("PATCH", `/nodes/${encodeURIComponent(hit.id)}`, patch);
        if (!r) {
          this.log(`[bank] pages unavailable on ${this.apiUrl}; continuing without them`);
          return;
        }
        // The node vanished under us (a concurrent delete). Skip it — the remaining pages are
        // still worth syncing, and the run's summary line is still worth logging.
        if (r.status === 404) {
          vanished++;
          continue;
        }
        updated++;
      }
    }
    const initiatives = await this.resyncInitiativeTriggers(roots, pageTrigger);
    this.log(
      `[bank] pages seeded on ${this.bank} (scoped to ${this.project ?? "the shared bank"}): ` +
        `${created} created, ${updated} re-synced, ` +
        `${pages.length - created - updated - vanished} unchanged` +
        (vanished ? `, ${vanished} deleted under us` : "") +
        (initiatives ? `, ${initiatives} initiative pages re-synced` : "")
    );
  }

  /**
   * Bring the captured initiative pages onto the same refresh policy as the seeded taxonomy.
   *
   * `captureInitiative` stamps this very trigger when it creates a page, so on a bank seeded under
   * an older default they are the same drift as the taxonomy — and on a real repo they are most of
   * it: five taxonomy pages against one page per initiative, each an LLM synthesis per
   * consolidation under the auto-refresh that used to be the default (#3506).
   *
   * Their `name` and `source_query` are written once, from the initiative's own title, and
   * re-stating either would rebuild a page whose question never changed. Two exceptions. The scope
   * clause: a page captured while the clause named the BANK is scoped to a project no memory is
   * about and comes out empty (#4490), so exactly that clause is swapped for the current one — the
   * rest of the query, the user's wording included, is kept. And the question this plugin wrote
   * before #7007, which let a re-planned page list the dropped plan as current: it is replaced by
   * the current one, which rebuilds each such page once, on purpose. Pages in subfolders of
   * Initiatives are included (#6919). The tree read above is reused rather than re-fetched.
   */
  private async resyncInitiativeTriggers(
    roots: PageNode[],
    pageTrigger: PageTrigger
  ): Promise<number> {
    const folder = roots.find(
      (n) => n.kind === "folder" && (n.name || "").toLowerCase() === "initiatives"
    );
    const bankScope = pageScopeRule(this.bank);
    const scope = pageScopeRule(this.project, this.pageScope);
    let updated = 0;
    // Any depth: a page filed into a subfolder of Initiatives is still an initiative page (#6919).
    for (const page of pagesUnder(folder?.children ?? [])) {
      const patch: { trigger?: PageTrigger; source_query?: string } = {};
      // A query this plugin wrote is rebuilt whole, so a changed `pageScope` — custom wording
      // included, which leaves nothing to match on once it is gone — reaches it (#6526). One
      // edited by hand keeps its wording; only the old bank-named clause is swapped out of it.
      const ours = [initiativeQuery(page.name ?? ""), legacyInitiativeQuery(page.name ?? "")];
      const query = ours.some((q) => page.description?.startsWith(q))
        ? ours[0] + scope
        : page.description?.replace(bankScope, scope);
      if (query !== page.description) patch.source_query = query;
      // No trigger reported = policy unknown, not divergent (a server older than #3572).
      if (page.trigger != null) {
        const desired = pageTriggerFor(pageTrigger, this.bank, page.name);
        if (pageTriggerDrifted(page.trigger, desired)) patch.trigger = pageTriggerPatch(desired);
      }
      if (!patch.trigger && !patch.source_query) continue;
      const r = await this.pagesReq("PATCH", `/nodes/${encodeURIComponent(page.id)}`, patch);
      // 404 only: `req` throws on every other non-ok status it was not told to tolerate, so the
      // 405/501 this used to test for never arrive (see `pagesReq`). No latch here — a
      // node that has gone missing says nothing about the server's capabilities, and nothing about
      // the pages after it either, so skip it rather than abandoning the rest of the re-sync (this
      // `break`ed while the status still carried a server-wide meaning). If it is the BANK that
      // went rather than one node, this costs one wasted PATCH per initiative page instead of one
      // total — bounded by the folder's size, and the next session re-syncs from scratch anyway.
      if (!r || r.status === 404) continue;
      updated++;
    }
    return updated;
  }

  /** URL/id-safe slug: lowercase, non-alphanumerics → "-", trim dashes, cap length; fallback "initiative". */
  private slugify(s: string): string {
    return (
      s
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-+|-+$/g, "")
        .slice(0, 60) || "initiative"
    );
  }

  /**
   * Active-path capture: register a major feature as a per-initiative page + a marker memory.
   * New initiative → creates a page under the Initiatives folder.
   * Update (pageId, or a page under Initiatives with the same title) → no new page; only a marker
   * accruing to the existing page, so an enhancement or a mid-work plan change lands on the
   * initiative it belongs to.
   *
   * The title match is what stops a second page when the agent lost the id it got back (#6919):
   * the server's unique name per folder stops catching it once the first page is moved into a
   * subfolder, so the whole Initiatives subtree is searched, case-insensitively.
   *
   * The marker carries its page id in two places, neither of them a tag (#3641):
   * `metadata.relatedPageId` for provenance (visible on the document, and to a reflect loop that
   * expands one), and a `[[page:<id>]]` link in the retain CONTEXT, which is the only one of the
   * three channels a page synthesis actually reads — reflect's search results keep `context` and
   * `tags` but strip `metadata` (`_UNREAD_RESULT_FIELDS`), and the id has no business in a tag
   * vocabulary that exists to be matched with exact set-ops.
   */
  async captureInitiative(args: {
    title: string;
    summary: string;
    pageId?: string;
    stamp?: RetainStamp;
    /** Same refresh policy as the seeded pages — an initiative page is one of them, and used to
     *  carry its own hardcoded copy of this trigger. */
    pageTrigger?: PageTrigger;
  }): Promise<CaptureInitiativeResult> {
    // `POST /pages` mints its OWN page id (kp-…); we can't set it. So for a new initiative
    // we create the page first and adopt the server-assigned id — that id is what the return value
    // and the marker must use, or `hindsight_read_page(id)` 404s and the `[[page:<id>]]` link
    // points at nothing.
    let pageId = args.pageId;
    let folder: PageNode | undefined;
    if (!pageId) {
      // Fail-open like `ensureFolder`: no tree means no match, and the create below still runs.
      folder = findRootFolder(await this.tree().catch(() => []), "Initiatives");
      pageId = folder && findPageByName(folder.children ?? [], args.title);
    }
    const isUpdate = !!pageId;
    if (!pageId) {
      const folderId = folder?.id ?? (await this.ensureFolder("Initiatives"));
      // Same subject scoping and budget as the seeded pages: an initiative page synthesizes from
      // the same bank, which also holds facts about the dependencies this repo merely uses, and
      // "the project's memory" alone never said WHICH project (#3476). `max_tokens` is stated for
      // the same reason `seedPages` states it — leaving it implicit pins these pages to whatever
      // the server's page default happens to be, which is only coincidentally PAGE_MAX_TOKENS.
      const r = await this.pagesReq("POST", "", {
        name: args.title,
        source_query: initiativeQuery(args.title) + pageScopeRule(this.project, this.pageScope),
        parent_id: folderId,
        tags: ["knowledge:feature-work"],
        max_tokens: PAGE_MAX_TOKENS,
        trigger: pageTriggerFor(args.pageTrigger ?? buildPageTrigger(), this.bank, args.title),
      });
      try {
        const j = (await r?.json()) as { page_id?: string; id?: string } | undefined;
        pageId = j?.page_id ?? j?.id;
      } catch {
        /* fall through to the slug fallback below */
      }
      pageId ||= `initiative-${this.slugify(args.title)}`; // last resort if the response lacked an id
    }
    // "Update", not "Enhancement": a recapture is just as often a plan change (scope/goal/why
    // rewritten) as an addition, and this string is what the page synthesis reads.
    // Each marker says where it stands in time, because the creation marker is kept for good and
    // would otherwise read as the current plan long after a recapture replaced it (#7007).
    const content = isUpdate
      ? `Update to an existing initiative: ${args.title}. This is newer than the opening plan and ` +
        `replaces it where they differ: ${args.summary}`
      : `New initiative: ${args.title}. Its opening plan, as first approved (a later update ` +
        `replaces it where they differ): ${args.summary}`;
    // A STABLE id per initiative, so a recapture upserts instead of adding one more document every
    // call (#5076). Keyed on the page, not the title — a recapture may reword it — and two slots:
    // the creation marker keeps what the initiative set out to do, the update marker holds the
    // latest plan change (a newer update supersedes the older one).
    const markerId = `initiative-marker-${this.slugify(pageId)}${isUpdate ? "-update" : ""}`;
    const tags = [...new Set([...(args.stamp?.tags ?? []), "knowledge:feature-work"])];
    // The context rides on every fact extracted from this marker, verbatim (ExtractedFact.context),
    // so the Initiatives overview can link an initiative to its own page from what it retrieved.
    const context = `initiative marker for [[page:${pageId}]]`;
    await this.retain(content, context, markerId, tags, "document", {
      metadata: { ...(args.stamp?.metadata ?? {}), relatedPageId: pageId },
    });
    if (!isUpdate) return { page_id: pageId, action: "created" };
    return {
      page_id: pageId,
      action: "updated",
      // Said only when the agent did not name the page, so it learns the id it lost (#6919).
      ...(args.pageId
        ? {}
        : {
            note:
              `An initiative page titled "${args.title}" already existed, so this was recorded ` +
              `as an update to it. Pass page_id="${pageId}" on later captures of this initiative.`,
          }),
    };
  }

  /** Find a root folder by name (case-insensitive) or create it; returns its id. Fail-open to undefined. */
  async ensureFolder(name: string): Promise<string | undefined> {
    try {
      const r = await this.pagesReq("GET", TREE);
      const tree = (await r?.json()) as { roots?: PageNode[] } | undefined;
      const hit = findRootFolder(tree?.roots ?? [], name);
      if (hit?.id) return hit.id;
    } catch {
      /* fall through to create */
    }
    try {
      const r = await this.pagesReq("POST", "/folders", { name });
      return ((await r?.json()) as { id?: string } | undefined)?.id;
    } catch {
      return undefined;
    }
  }
}
