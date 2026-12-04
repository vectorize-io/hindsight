# Extensions

Extensions allow you to customize and extend Hindsight behavior without modifying core code. They enable multi-tenancy, custom authentication, additional HTTP endpoints, and operation hooks.

---

## Available Extensions

### TenantExtension

Handles multi-tenancy and API key authentication. Validates incoming requests and determines which PostgreSQL schema to use for database operations, enabling tenant isolation at the database level.

**Built-in: ApiKeyTenantExtension**

A simple implementation that validates API keys against an environment variable and uses the `public` schema for all authenticated requests.

```bash
HINDSIGHT_API_TENANT_EXTENSION=hindsight_api.extensions.builtin.tenant:ApiKeyTenantExtension
HINDSIGHT_API_TENANT_API_KEY=your-secret-key
```

**No longer built in: SupabaseTenantExtension**

Validates [Supabase](https://supabase.com) JWTs and gives each authenticated user their own PostgreSQL schema. It now lives in the [extensions registry](https://github.com/vectorize-io/hindsight/tree/main/hindsight-extensions/supabase-tenant), which documents its configuration and ships a Dockerfile that builds an image with it.

:::warning Breaking change in 0.9.3
Up to 0.9.2 this extension was built in, at `hindsight_api.extensions.builtin.supabase_tenant`. That path no longer exists, so an install still pointing at it fails at startup with `ModuleNotFoundError`. Add the extension to your image and set `HINDSIGHT_API_TENANT_EXTENSION=hindsight_ext_supabase_tenant:SupabaseTenantExtension`. All `HINDSIGHT_API_TENANT_*` settings and the schema naming are unchanged.
:::

**External: StaticKeysTenantExtension**

A fully self-hosted multi-user mode: users and their API keys are declared in environment variables (no external identity provider, no users table). Each user maps to their own PostgreSQL schema (`{prefix}_{user_id}`), provisioned lazily on first access, giving database-level memory isolation between users. Multiple API keys may map to the same user and schema.

User IDs are case-insensitive: they are lowercased (and dashes normalized to underscores) before building the schema name, so `Rafael`, `rafael` and `RAFAEL` all resolve to the same tenant schema.

It lives in the [extensions registry](https://github.com/vectorize-io/hindsight/tree/main/hindsight-extensions/static-keys-tenant), which documents its configuration and ships a Dockerfile that builds an image with it.

For other multi-tenant setups with separate schemas per tenant (e.g., custom JWT-based auth), implement a custom `TenantExtension`.

---

### HttpExtension

Adds custom HTTP endpoints under the `/ext/` path prefix. Useful for adding domain-specific APIs that integrate with Hindsight's memory engine.

Provides two router methods:
- `get_router(memory)` — returns a FastAPI router mounted at `/ext/`
- `get_root_router(memory)` — returns a FastAPI router mounted at the application root (for well-known endpoints or other paths that must be at specific locations). Returns `None` by default.

**No built-in implementation** - implement your own to add custom endpoints.

```bash
HINDSIGHT_API_HTTP_EXTENSION=mypackage.ext:MyHttpExtension
```

---

### OperationValidatorExtension

Hooks into retain/recall/reflect operations for validation and monitoring. Use cases include:
- Rate limiting and quota enforcement
- Permission checks and content filtering
- Audit logging and usage tracking
- Custom metrics collection

**No built-in implementation** - implement your own based on your requirements.

`self.context` is the process-wide extension context — use it for process-global handles such as `get_memory_engine()`. It holds no per-request state: take the tenant and bank from each hook's own argument (`ctx.bank_id` and `ctx.request_context`, the latter holding the identity resolved by the tenant extension).

```bash
HINDSIGHT_API_OPERATION_VALIDATOR_EXTENSION=mypackage.validators:MyValidator
```

---

### MCPExtension

Registers additional MCP (Model Context Protocol) tools on the Hindsight MCP server. Enables external packages to add custom tools without modifying core code.

**No built-in implementation** - implement your own to add custom MCP tools.

```bash
HINDSIGHT_API_MCP_EXTENSION=mypackage.mcp:MyMCPExtension
```

---

### LLMRequestExtension

Decides, per LLM call, which LLM the call goes to and with which credentials. Use it to:

- **Bill each customer on their own key.** Front your LLM spend with a gateway (LiteLLM proxy, Bifrost, OpenRouter, Portkey, ...) that gives each customer a virtual key, and send each bank's calls with its customer's key.
- **Pick the model per bank or per operation.** A cheap model for one bank's retain and a strong one for its reflect, a different provider or cloud account per customer.

It is asked once per LLM call with the tenant schema, the bank and the operation the call runs for — retain, reflect, consolidation, mental-model refresh — in the API process and in the worker alike. It answers with an `LLMRequestOverrides`, or `None` to use the server's own LLM. Raising refuses the call.

```bash
HINDSIGHT_API_LLM_REQUEST_EXTENSION=mypackage.llms:MyLLMs
```

An answer can carry:

| Field | Effect |
| --- | --- |
| `llm` | Send the call to this LLM instead of the server's: provider, model, base URL, key and the other per-LLM settings (`LLMMemberConfig`, the shape of a multi-LLM chain member). Fields left unset inherit the server's global LLM defaults, except its credentials (default headers, Vertex service account, Codex home, LiteLLM router config); timeouts and retries inherit the operation's. |
| `api_key` | The key for the LLM the call goes to (the server's, or `llm`'s — it fills an `llm` that has no key of its own). |
| `headers` | Extra request headers, e.g. a gateway's customer id. |

Things to know:

- **The choice is server-side.** Nothing comes from the API caller. If your extension builds an answer from something a caller can write (bank config, metadata), validate it — otherwise that is where an endpoint or a key would come from user input.
- **Credentials without `llm` cost no new client.** The key and headers go on a per-call copy of the existing SDK client that shares its connection pool. Supported on OpenAI-compatible endpoints (`openai`, `groq`, `deepseek`, `openrouter`, `fireworks`, `lmstudio`, any gateway set as `base_url`, ...), `anthropic` and `litellm` routed to a keyed backend (OpenAI, Anthropic, Azure, Gemini AI Studio, OpenRouter, a LiteLLM proxy, ...). A call to any other provider (`gemini`, `vertexai`, `ollama`, `bedrock`, `litellmrouter`, the OAuth/CLI providers) that the answer gives a key or headers to is **refused**, never sent on the configured credentials. To change the key of one of those, answer with a whole `llm` instead. A key is also refused when the server's default headers carry a credential (`Authorization`, `x-api-key`, `x-portkey-api-key`, ...) the answer does not override, since the SDK would send that one instead.
- **Asked once per LLM in a chain.** With a multi-LLM chain or a provider per operation, each LLM is asked separately; check `target.provider` before handing out a key meant for one of them.
- **Reflect prompt caching is off** while the extension is installed: Gemini's step-by-step reflect cache is created on the server's LLM, outside the calls the extension decides.
- **An `llm` answer is built once and reused**, up to 64 distinct LLMs per process (least recently used are dropped). An extension that answers with one LLM per user on a large user base should use a gateway and `api_key` instead.
- **No batch retain.** `HINDSIGHT_API_RETAIN_BATCH_ENABLED=true` with this extension fails at startup: batch jobs are submitted on the server's LLM.
- **LLM calls only.** Embeddings and reranking keep their own configuration.
- **Lifecycle:** `on_startup()` runs when the memory engine initializes, before any LLM call, and `on_shutdown()` when it closes.
- **Startup check:** the connection check at boot uses the server's own LLM. If it has no usable key (for example, the gateway has none for the server), set `HINDSIGHT_API_SKIP_LLM_VERIFICATION=true`.

Load the same extension in the API and in every worker: a worker without it runs consolidation and refreshes on the server's LLM.

The [`bank-llm-routing`](https://github.com/vectorize-io/hindsight/tree/main/hindsight-extensions/bank-llm-routing) community extension routes on bank-id and operation patterns from configuration, and is a working example of the interface.

---

### EmbeddingsExtension

Supplies the embeddings model the engine stores and searches with, in place of the one the server's `HINDSIGHT_API_EMBEDDINGS_*` settings describe. Use it to:

- **Use a provider Hindsight does not ship**, or a client with your own auth, pooling or telemetry.
- **Choose the model per tenant.** Route each call by the current tenant schema, for example to put new tenants on a new model while existing tenants keep the one their vectors were made with.

It is asked once, when the engine is built, and returns an `Embeddings`. Its argument builds the server's own model, so the extension can wrap it, fall back to it, or ignore it (it is only built if called). `self.context` is already set at that point, but the engine has not started: its database pool does not exist until `initialize()`.

```bash
HINDSIGHT_API_EMBEDDINGS_EXTENSION=mypackage.embeddings:MyEmbeddings
```

Things to know:

- **One dimension.** `dimension` sizes every schema's vector columns at startup. A routing model must only route to models of that dimension; each vector is checked against it, so a model of another dimension fails the call rather than storing a vector of the wrong size.
- **Vectors only compare within one model.** Give each tenant the same model for its whole life, or re-embed it. Refuse a call you cannot route instead of falling back to a default: a vector from the wrong model raises nothing, it just makes that tenant's recall worse.
- **Pass optional capabilities through.** Callers read `batch_size`, `max_concurrent_requests`, `tokenizer_encoding`, `query_prefix` and `passage_prefix` when present; a wrapper should expose its delegate's.
- **Configuration** comes from `HINDSIGHT_API_EMBEDDINGS_*`, the same prefix as the server's embeddings settings, so `config` holds those too. Give your own options names the server does not use.
- **Lifecycle:** the engine calls `initialize()` on the returned model at startup (a wrapper initializes the models it holds); the extension's `on_startup()` runs just before, and `on_shutdown()` when the engine closes.

Load the same extension in the API and in every worker: a worker without it embeds with the server's own model.

#### Example: a model per tenant

```python
from hindsight_api.engine.embeddings import Embeddings
from hindsight_api.engine.memory_engine import get_current_schema
from hindsight_api.extensions import EmbeddingsExtension


class PerTenantEmbeddings(Embeddings):
    def __init__(self, default: Embeddings, new: Embeddings, new_tenants: set[str]) -> None:
        self.default, self.new, self.new_tenants = default, new, new_tenants

    @property
    def provider_name(self) -> str:
        return "per-tenant"

    @property
    def dimension(self) -> int:
        return self.default.dimension

    async def initialize(self) -> None:
        await self.default.initialize()
        await self.new.initialize()
        if self.new.dimension != self.default.dimension:
            raise RuntimeError("both models must have the same dimension")

    def _model(self) -> Embeddings:
        return self.new if get_current_schema() in self.new_tenants else self.default

    async def encode(self, texts: list[str]) -> list[list[float]]:
        return await self._model().encode(texts)

    async def encode_query(self, texts: list[str]) -> list[list[float]]:
        return await self._model().encode_query(texts)

    async def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._model().encode_documents(texts)


class NewTenantsOnNewModel(EmbeddingsExtension):
    def create_embeddings(self, build_default):
        new = build_my_model(self.config["new_model_url"])  # HINDSIGHT_API_EMBEDDINGS_NEW_MODEL_URL
        return PerTenantEmbeddings(build_default(), new, load_new_tenants())
```

`get_current_schema()` is the tenant schema of the request or worker task being served (the configured default schema when there is none). Resolve the tenant's model from state you control and cache it: `encode` runs on every retain, recall and consolidation.

---

### ModelCallExtension

Receives every model call the server makes — LLM, embedding, rerank and decision-model calls, successes and failures — once it finishes, as a `ModelCall`: the tenant schema, bank, operation and trace it ran for, scope, provider and model, input / cached / output / thoughts tokens, duration, and the request and response themselves (plus the tool calls, when the model asked for tools). Use it to keep a per-call record of model spend and content outside the `llm_requests` table: object storage, a warehouse, an observability product.

```bash
HINDSIGHT_API_MODEL_CALL_EXTENSION=mypackage.calls:MyRecorder
```

Things to know:

- **`record()` runs on the call path, synchronously.** Only buffer there: no I/O, nothing that blocks. Send from a background task. An exception it raises never fails the call; it is swallowed and logged at DEBUG only, so catch and report your own errors.
- **Lifecycle:** `on_startup()` runs when the memory engine initializes, before any model call; `on_shutdown()` when it closes, after the workers have stopped, so a buffer can be written out completely.
- **It sees the same calls `llm_requests` tracing sees**, whether or not that table is written, and in the API and the worker alike. Load it in both.
- **`input` and `output` are the call's content** (prompts and memories included). Treat what you store accordingly.
- **Operation runs (optional):** override `record_operation(run)` to also receive an `OperationRun` when each retain, recall, reflect, consolidation or mental-model refresh ends, wherever it started (HTTP, MCP or a queued task). It carries the run's wall time, its success or error, the model calls it made (count, summed time and tokens), its calls into the memories store (count and summed time, measured at the store's interface), the engine's timed phases, and for a queued task its id and when it was queued. Every `ModelCall` made inside a run carries the run's id as `operation_id`, so the two join. A call made by a queued task also carries that task's background operation id as `metadata["operation_id"]`, the id the operations API and the request history use. A run opened inside another (a mental-model refresh's reflect pass) is its own run with `parent_id` set, and keeps only its own figures. Same rule as `record()`: buffer and return.
- **`current_operation_id()`** (`hindsight_api.operation_runs`) returns the run in progress, for a memories store that wants to tag its own requests with it.

---

### Custom LLM provider

Your own class as the LLM, for a backend no built-in provider speaks (or speaks almost right). Name it by import path wherever a provider goes:

```bash
HINDSIGHT_API_LLM_PROVIDER=mypackage.llm:MyLLM          # every operation
HINDSIGHT_API_RETAIN_LLM_PROVIDER=mypackage.llm:MyLLM   # or just one
```

Any value with a `:` is read as `package.module:ClassName`; it works in the global and per-operation settings, in a failover chain, and as the provider an `LLMRequestExtension` picks (which is how to choose one per bank). The class must subclass `LLMInterface` (`hindsight_api.engine.llm_interface`) and is constructed with keyword arguments: `provider`, `api_key`, `base_url`, `model`, `reasoning_effort` and `timeout` (stored by `LLMInterface.__init__`), plus `extra_body` and `default_headers`. A path that does not import, or a class that is not an `LLMInterface`, stops the server at startup.

Implement:

- **`call(...) -> LLMCallResult`**: one completion. With a `response_format` (a Pydantic model), return the parsed model as `content`, unless `skip_validation` is set. Tool calls also go through `call`, as a response schema, so there is nothing else to implement for reflect.
- **`verify_connection()`**: the startup check. Raise to refuse to start.
- **`cleanup()`**: close your clients.
- **Batch (optional)**: return `True` from `supports_batch_api()` and implement `submit_batch(requests: list[BatchRequest]) -> BatchSubmission`, `get_batch_status(batch_id) -> BatchStatus` and `retrieve_batch_results(batch_id) -> list[BatchResult]` (models in `hindsight_api.engine.response_models`). Each `BatchRequest.body` is an OpenAI chat-completions body. With `HINDSIGHT_API_RETAIN_BATCH_ENABLED=true`, retain then goes through your batch API.

To change one detail of a built-in provider, subclass it instead, and pass the parent the provider name of the wire dialect it speaks (the configured `provider` is your class path, which the built-in classes do not accept):

```python
from typing import Any

from hindsight_api.engine.providers.openai_compatible_llm import OpenAICompatibleLLM


class MyBatchHost(OpenAICompatibleLLM):
    def __init__(self, **kwargs: Any) -> None:
        kwargs["provider"] = "openai"
        super().__init__(**kwargs)
```

An OpenAI-compatible batch host that needs a `name` on batch creation and rejects `response_format` is such a subclass, overriding `verify_connection` and `submit_batch`.

No API key is required for a custom provider; check for one in `verify_connection` if yours needs it. `tests/test_custom_llm_provider.py` in the repository holds a complete, tested example (`EchoProvider`). Install the package the same way as any extension (see [Deploying Custom Extensions](#deploying-custom-extensions)).

:::caution
`LLMInterface` is an internal interface made public. It may change between minor versions; pin your Hindsight version and check the changelog when upgrading.
:::

---

## Writing Custom Extensions

### Extension Basics

Extensions are Python classes loaded via environment variables:

```bash
HINDSIGHT_API_<TYPE>_EXTENSION=mypackage.module:MyExtensionClass
```

Configuration is passed via prefixed environment variables:

```bash
HINDSIGHT_API_<TYPE>_SOME_CONFIG=value
# Extension receives: {"some_config": "value"}
```

All extensions support lifecycle hooks:
- `on_startup()` - Called when the application starts
- `on_shutdown()` - Called when the application shuts down

Extensions have access to an `ExtensionContext` that provides:
- `run_migration(schema)` - Run database migrations for a schema
- `get_memory_engine()` - Get the MemoryEngine interface

### Shipping your own database migrations

An extension that keeps state of its own returns the directory holding its Alembic
revision files, and they are applied in the same migration run as Hindsight's own —
same ordering guarantees, same `alembic_version` table:

```python
class MyExtension(TenantExtension):
    def alembic_version_locations(self) -> list[str]:
        return [str(Path(__file__).parent / "alembic" / "versions")]
```

The directory holds revision files only — there is no `env.py`; Hindsight's own
configures the schema and the connection. The tree is independent of Hindsight's: give
its first revision `down_revision = None` and a `branch_labels` naming your extension,
so an operator can address it (`alembic upgrade <label>@head`).

Independent branches have no ordering between them. A revision that needs a Hindsight
table to exist first must say so explicitly, which orders it without making Hindsight's
revision its parent:

```python
depends_on = ("a1b2c3d4e5f6",)   # a Hindsight revision id
```

A directory that does not exist is skipped with a warning rather than failing the
migration — a misconfigured extension must never leave a database unmigratable.

### Example: Custom TenantExtension with JWT

```python
import jwt
from hindsight_api.extensions import TenantExtension, TenantContext, AuthenticationError

class JwtTenantExtension(TenantExtension):
    def __init__(self, config: dict[str, str]):
        super().__init__(config)
        self.jwt_secret = config.get("jwt_secret")
        if not self.jwt_secret:
            raise ValueError("HINDSIGHT_API_TENANT_JWT_SECRET is required")

    async def authenticate(self, context: RequestContext) -> TenantContext:
        token = context.api_key
        if not token:
            # Optional headers dict is forwarded in HTTP/MCP error responses
            raise AuthenticationError("Bearer token required")

        try:
            payload = jwt.decode(token, self.jwt_secret, algorithms=["HS256"])
            tenant_id = payload.get("tenant_id")
            if not tenant_id:
                raise AuthenticationError("Missing tenant_id in token")
            return TenantContext(schema_name=f"tenant_{tenant_id}")
        except jwt.InvalidTokenError as e:
            raise AuthenticationError(str(e))
```

`AuthenticationError` accepts an optional `headers` dict that is forwarded in both HTTP and MCP error responses. This is useful for returning custom headers like `WWW-Authenticate`:

```python
raise AuthenticationError(
    "Authorization required",
    headers={"WWW-Authenticate": 'Bearer realm="example"'},
)
```

### Reading additional request headers

`RequestContext` carries the `Authorization` header as `api_key`. To authenticate on a *different* header — for instance when a gateway terminates auth with one shared identity and forwards the per-caller identity separately — name the headers you want forwarded:

```bash
HINDSIGHT_API_EXTENSION_PASSTHROUGH_HEADERS=x-user-assertion
```

They are available as `context.extra_headers`, keyed by lower-cased name:

```python
async def authenticate(self, context: RequestContext) -> TenantContext:
    assertion = context.extra_headers.get("x-user-assertion")
    if not assertion:
        raise AuthenticationError("x-user-assertion header required")

    user_id = verify_assertion(assertion)  # your verification
    return TenantContext(schema_name=f"tenant_{user_id}")
```

This works on both the HTTP and MCP transports, and the same `RequestContext` is passed to `OperationValidatorExtension` hooks, so a validator can enforce rules against the identity resolved here.

Only headers you list are forwarded, and only when present on the request. The variable is unset by default, so extensions see no header data unless you opt in.

A header sent **more than once** is not forwarded at all, and a warning is logged. There is no safe way to choose between the copies — a proxy may append its trusted value either before or after a client-supplied one — so an extension reading it sees nothing and fails the request, rather than silently accepting a value that may be spoofed. Make sure your proxy *replaces* the identity header it injects instead of appending to it.

:::caution Deferred operations
`extra_headers` describes the request being served. Operations that run later — a queued retain, a scheduled consolidation, a mental-model refresh — are executed by a background worker with no request behind them, so their `RequestContext` carries no headers. Authorize on the header at request time; do not rely on it inside work that continues after the response.
:::

### Example: Custom HttpExtension

```python
from fastapi import APIRouter
from hindsight_api.extensions import HttpExtension

class MyHttpExtension(HttpExtension):
    def get_router(self, memory: MemoryEngine) -> APIRouter:
        router = APIRouter()

        @router.get("/hello")
        async def hello():
            return {"message": "Hello from extension!"}

        @router.post("/custom/{bank_id}/action")
        async def custom_action(bank_id: str):
            # Access memory engine for database operations
            pool = await memory._get_pool()
            # ... custom logic
            return {"status": "ok"}

        return router

    def get_root_router(self, memory: MemoryEngine) -> APIRouter | None:
        """Optional: mount routes at the application root (not under /ext/)."""
        router = APIRouter()

        @router.get("/.well-known/my-metadata")
        async def metadata():
            return {"version": "1.0"}

        return router
```

Routes from `get_router` are available at `/ext/hello`, `/ext/custom/{bank_id}/action`, etc.
Routes from `get_root_router` are mounted at the app root (e.g., `/.well-known/my-metadata`).

### Example: Custom OperationValidatorExtension

```python
from hindsight_api.extensions import (
    OperationValidatorExtension,
    ValidationResult,
    PrecheckContext,
    RetainContext,
    RecallContext,
    ReflectContext,
    RetainResult,
)

class MyValidator(OperationValidatorExtension):
    # Pre-body validation (optional)
    async def precheck(self, ctx: PrecheckContext) -> ValidationResult:
        if ctx.content_length is not None and ctx.content_length > 10_000_000:
            return ValidationResult.reject("Payload is too large")
        return ValidationResult.accept()

    # Pre-operation validation (required)
    async def validate_retain(self, ctx: RetainContext) -> ValidationResult:
        # Implement your validation logic
        return ValidationResult.accept()
        # Or reject: return ValidationResult.reject("Reason")

    async def validate_recall(self, ctx: RecallContext) -> ValidationResult:
        return ValidationResult.accept()

    async def validate_reflect(self, ctx: ReflectContext) -> ValidationResult:
        return ValidationResult.accept()

    # Post-operation hooks (optional)
    async def on_retain_complete(self, result: RetainResult) -> None:
        # Log usage, update metrics, send notifications, etc.
        pass
```

`precheck` runs before the request body is read or deserialized. Its
`PrecheckContext.content_length` is the parsed `Content-Length` header as an
integer, or `None` when the header is missing or cannot be parsed (for example,
chunked transfer encoding). Use it for cheap size-aware quota or cost guards;
the full `validate_*` hooks still run after parsing and should enforce precise
per-operation limits.

#### Rejecting an operation

`ValidationResult.reject(reason, status_code=403)` refuses the operation before
it does any work. The caller gets `status_code` with `reason` as the error
detail, so pick the code that tells the client what to do: `403` for a policy
refusal, `402` or `429` for a quota. The refusal is counted on
`hindsight.operation.total` with `success="rejected"`, not `"false"`, so a
client that keeps calling after it has been refused does not show up as a rise
in the operation's failure rate (see [Monitoring](./monitoring.md)).

Only a rejection counts that way. If the validator itself raises (for example,
its quota service is down), the operation fails with a `500` and is counted as
`success="false"`.

#### Memory curation hooks

Curating a memory (`PATCH /v1/default/banks/{bank_id}/memories/{memory_id}`:
edit, invalidate, or revert) has its own pair of hooks, in addition to the
`validate_bank_write` access check that runs first:

- `validate_memory_update(ctx: MemoryUpdateContext)` runs before any work. The
  context carries the requested `text` (when editing it), the requested `state`,
  and `edits_fields`. Reject here to refuse the curation; the returned
  `status_code` is passed through to the HTTP response.
- `on_memory_update_complete(result: MemoryUpdateResult)` runs once the change
  has committed. `result.action` is `edit`, `invalidate`, `revert`, or `reason`,
  and `result.reembedded_tokens` is the size of the text the engine embedded
  again (0 for a plain invalidation or a reason-only update). An edit or revert
  re-embeds the memory and re-consolidates the bank, so this is the figure to
  meter if curation should cost the same as ingesting that text.

#### Knowledge bank metering hooks

Knowledge banks have their own post-operation hooks, so an extension can meter
them the way `on_recall_complete` meters a recall. Each defaults to doing
nothing, and each is best-effort: if the hook raises, the error is logged and
the operation still succeeds.

- `on_knowledge_bank_search_complete(result: KnowledgeBankSearchResult)` runs
  after a search returns. `result.results_tokens` is what the returned passages
  weigh (the trace's `tokens_used`, counted whether or not a trace was asked
  for), and `result.result_count` is how many results came back.
  `result.reranked` says whether a rerank request went to the knowledge
  reranker, so reranker calls can be metered on their own. Before the search,
  `validate_knowledge_bank_read` gets `ctx.rerank` for `SEARCH_KNOWLEDGE_BANK`:
  whether the search is to be reranked (a reranker is set up and the request did
  not send `"enable_reranking": false`). It is `None` for every other read. A
  search that is to be reranked can still send no request, when there is
  nothing to compare.
- `on_knowledge_bank_ingest_complete(result: KnowledgeBankIngestResult)` runs in
  the worker each time a batch of documents commits, with `result.passages`
  committed. The worker has no request context, so the caller's
  `tenant_id` / `api_key_id` (recorded when the ingest was queued) are on the
  result instead.
- `on_knowledge_bank_delete_complete(result: KnowledgeBankDeleteResult)` runs
  after a document (with the documents split out of it) or a whole bank is
  deleted, with `result.passages` removed.

#### Checking a mental model's new document

`validate_mental_model_candidate(ctx: MentalModelCandidateContext)` runs when a
refresh (full or delta) has produced its new document, just before it replaces
the stored one. `ctx.candidate_content` is the exact markdown that would be
stored; `ctx.current_content`, `ctx.max_tokens`, `ctx.refresh_mode` and
`ctx.candidate_structured` let you compare it with the page readers have now.
Use it to hold a page to rules the model can't be trusted to follow, such as a
hard length limit or "no repeated sections".

- **Accept** and the document is stored as is.
- **Reject** and the stored document, its structured view and its watermark all
  stay as they were. The operation fails with outcome
  `refresh_failed_candidate_rejected` and failure reason `candidate_rejected`,
  the rejection reason is in the model's history, and automatic refreshes pause
  until an explicit refresh succeeds.
- By default a rejection is final: the worker does not run the refresh again,
  because the same input tends to make the same kind of document.
- To get another draft instead, return
  `ValidationResult.reject(reason, retry=True)`. The refresh writes a new, full
  document straight away, with `reason` added to the prompt so the model knows
  what to fix, then calls the hook again. `ctx.attempt` says which draft this is
  (0 for the first) and `ctx.previous_rejections` lists the reasons given so
  far. After 3 redrafts a rejection is final, whatever `retry` says.

If the hook raises, the document is not stored either. The dry run does not
call this hook.

#### Memory review hooks

Two optional hooks let a validator see what is about to be written and drop it
or change its tags. Each returns one `MemoryReview(keep=True, tags=None)` per
item, in order, or `None` to keep everything as is. `tags=None` leaves the
item's tags as they are; a list replaces them, and `tags=[]` stores the item
with no tags at all — note an untagged memory matches the non-strict tag filters
(`any`, `all`), so clearing can widen who sees it. Text can't be changed.

- `filter_retain_facts(ctx: RetainFactsContext)` runs after a retain extracts
  its memories and before they are embedded and stored. `ctx.facts` holds each
  memory's `text`, `fact_type`, `tags` and `entities`, and `ctx.document_id`
  names the document. A large document is extracted in batches, so one retain
  can call the hook several times. When a document is retained again, the
  memories of its unchanged chunks are kept without passing through the hook,
  and they keep the tags the hook gave them. If the retain changes the
  document's tags, those memories lose only the tags the document dropped and
  gain the ones it added; a tags update on the document works the same way.
  The extraction dry run calls no validator hook, so its preview still lists
  the memories this hook would drop.
- `filter_consolidation_actions(ctx: ConsolidationActionsContext)` runs after a
  consolidation batch decides its observation writes and before they are
  applied. Each `ReviewedConsolidationAction` is a `create` or an `update` (of
  `observation_id`), with its `text`, `tags` and `source_memory_ids`. An update
  adds its tags to the observation's current ones. `merge_into` is set when
  the write will be folded into an existing near-duplicate. A fold keeps that
  observation's tags, so new tags have no effect there, but dropping the action
  still stops the fold. The source memories of a dropped action are still
  marked consolidated.

```python
class DropPasswords(OperationValidatorExtension):
    async def filter_retain_facts(self, ctx: RetainFactsContext):
        return [MemoryReview(keep="password" not in f.text.lower()) for f in ctx.facts]
```

#### Transfer-archive import hooks

Importing a transfer archive (a document import, or a whole-bank restore) brings
pre-extracted facts into a bank without running fact extraction:

- `validate_import(ctx: ImportContext)` runs at submission, before the archive
  is stored or queued. `ctx.documents` lists the archive's documents
  (`ImportArchiveDocument`: `document_id` and the original `content`), so a validator can size the import
  for a quota or cost check. A rejection reaches the caller directly. The
  default accepts.
- Each imported document is then reported to `on_retain_complete` with
  `result.source == RetainSource.IMPORT`, zero LLM token counts, and
  `processed_content_tokens=0`. Use `source` to tell an import apart from a
  re-retain whose chunks were all deduplicated, which also reports
  `processed_content_tokens=0`; ordinary retains report `RetainSource.RETAIN`.

Cloning a bank within the same instance is not an import: it is neither gated
by `validate_import` nor reported to `on_retain_complete`.

#### Confining a caller to a tag scope

When several people share one bank and tags separate what each may see,
`resolve_tag_scope` pins every operation of a caller to a tag filter. Return
the tag groups the caller's reachable data must satisfy (they are AND-ed), or
`None` for no restriction:

```python
from hindsight_api.engine.search.tags import TagGroupLeaf
from hindsight_api.extensions import OperationValidatorExtension, TagScopeContext


class TeamScopes(OperationValidatorExtension):
    async def resolve_tag_scope(self, ctx: TagScopeContext):
        user = ctx.request_context.api_key_id  # or whatever your tenant extension resolved
        # Dan reads his own memories plus the shared team rules.
        return [TagGroupLeaf(tags=[f"user:{user}", "kind:rule"], match="any_strict")]
```

The engine combines the scope with whatever filter the caller sends, so a
caller can narrow its view but never widen it:

- **Filtered reads** — recall, reflect (and every tool it runs), the memory,
  document and mental-model lists, observation scopes, tag lists, the memory
  graph, the timeseries, entities and the entity graph, and the page
  tree, search and export — only see rows inside the scope. Entity counts are
  recounted over the visible memories.
- **Reads and writes by id** — a memory, a document and its chunks, a mental
  model or page — answer `404` when the item is outside the scope.
  A retain that names an existing document outside the scope is refused (`403`),
  since replacing or appending to it would touch someone else's text.
- **Source text follows the document.** A memory can be visible through its own
  tags (say, a `kind:rule` fact extracted from someone's private note) while the
  note is not. Its chunk and document text are only returned when the
  *document's* tags pass the filter. This applies to every tag-filtered recall
  and reflect, with or without an extension.
- **Mental models and pages** created or updated by a scoped caller
  must carry tags inside the scope (`403` otherwise — the caller could not see
  what it made), and record the scope in their trigger (`scope_tag_groups`),
  which every refresh AND-s with the model's own filter, so they can never be
  built from memories their creator could not read. Background refreshes run
  unscoped and rely on that recorded scope. A recorded scope only ever narrows
  the model and is not editable through the API: to drop it, recreate the model.

Use a `_strict` match mode: the non-strict ones also admit untagged rows, and
an untagged mental model is built from the whole bank.

**Writing is a separate permission.** A caller can read a shared scope without
being allowed to change it. `resolve_write_tag_scope` returns the tags a caller
may write, as shell-style patterns (`user:dan`, `project:*`), or `None` for no
restriction (the default):

```python
class TeamScopes(OperationValidatorExtension):
    async def resolve_write_tag_scope(self, ctx: TagScopeContext):
        user = ctx.request_context.api_key_id
        # Everyone writes their own memories; only Kate writes the team rules.
        return [f"user:{user}", "kind:rule"] if user == "kate" else [f"user:{user}"]
```

Every tag on anything the caller writes or changes must match one of the
patterns, otherwise the write is refused with `403` (an item the caller cannot
even read still answers `404`). An untagged item belongs to everyone, so a
restricted writer cannot produce or change one. That covers:

- **retain** (text and files): each item's tags and the batch's `document_tags`,
  plus every tag the retain strategy's [entity labels](./api/memory-banks.md#entity-labels)
  with `tag: true` could add (`key:value` for each allowed value, `key:*` for an
  open vocabulary), and explicit `observation_scopes` (`"shared"` writes untagged
  observations). They are checked before extraction, so a refused retain costs
  no LLM call;
- **memories and documents**: editing, invalidating or clearing the observations
  of a memory; updating (including the new tags), reprocessing or deleting a
  document;
- **mental models and pages**: creating one (its tags), updating,
  refreshing, clearing or deleting one, and renaming, moving or deleting a
  page node (every page under it, and under the folder it moves into);
- **directives**: creating, updating or deleting one. An untagged directive
  steers everyone's reflect, so a restricted writer cannot create one.

Directives are read like reflect reads them: untagged directives apply to
everyone, tagged ones only inside the caller's read scope.

Whole-bank operations reach every memory regardless of tags, so a caller with a
read or write scope cannot run them at all (`403`): export, clone and import,
clearing the bank's memories or observations, deleting the bank, changing or
resetting its config, mission or disposition, and running (or retrying failed)
consolidation on request. The consolidation the engine queues after a scoped
caller's own writes still runs. Operation status never returns the raw task payload to a
scoped caller. Reads that are not tag-scoped (stats, webhooks) still go through
`validate_bank_read` / `validate_bank_write`, which can only allow or deny them.

#### Deferring an operation

In addition to `accept` and `reject`, a `validate_*` hook can ask the
worker to **requeue** the operation for a future time by raising
`DeferOperation`. Use this for backpressure (rate-limited upstream,
quota window not yet open, dependency warming up) — unlike a retry, it
does not increment `retry_count` or write `error_message`. The worker
sets `next_retry_at` to your `exec_date` and the task is invisible to
claim queries until that time.

```python
from datetime import datetime, timedelta, timezone

from hindsight_api.extensions import (
    DeferOperation,
    OperationValidatorExtension,
    RetainContext,
    ValidationResult,
)


class QuotaAwareValidator(OperationValidatorExtension):
    async def validate_retain(self, ctx: RetainContext) -> ValidationResult:
        if not await self._quota_available(ctx.bank_id):
            raise DeferOperation(
                exec_date=datetime.now(timezone.utc) + timedelta(minutes=5),
                reason="bank quota window exhausted",
            )
        return ValidationResult.accept()
```

`DeferOperation` is **worker-only**: do not raise it from
`validate_recall` or `validate_reflect` in synchronous HTTP request
paths — there is no queue to defer to and it will surface as a 500.

Inside the worker, `ctx.request_context.operation_id` is the id of the
operation being run (`None` on synchronous requests; for retains folded
into one execution, the primary operation's id). A hook that decides the
operation should not run at all, rather than fail, can cancel it with
`self.context.get_memory_engine().cancel_operation(...)` and
then raise `DeferOperation`: the row stays `cancelled` and no failure is
recorded.

### Example: Custom MCPExtension

```python
from mcp.server.fastmcp import FastMCP
from hindsight_api.extensions import MCPExtension
from hindsight_api.engine import MemoryEngine

class MyMCPExtension(MCPExtension):
    async def register_tools(self, mcp: FastMCP, memory: MemoryEngine) -> None:
        @mcp.tool()
        async def custom_search(query: str) -> str:
            """Custom MCP tool for specialized search."""
            # Access memory engine for operations
            pool = await memory._get_pool()
            # ... custom logic
            return f"Results for: {query}"
```

### Example: Custom LLMRequestExtension

```python
from hindsight_api.config import LLMMemberConfig
from hindsight_api.extensions import (
    LLMRequestExtension,
    LLMRequestOverrides,
    LLMRequestRefused,
    LLMRequestTarget,
)


class PerCustomerLLMs(LLMRequestExtension):
    def __init__(self, config: dict[str, str]) -> None:
        super().__init__(config)
        self.keys = load_keys(config["keys_file"])  # your own store: {(schema, bank_id): key}

    async def resolve(self, target: LLMRequestTarget) -> LLMRequestOverrides | None:
        key = self.keys.get((target.schema, target.bank_id))
        if key is None:
            # Refuse rather than return None: None sends the call on the server's own LLM.
            raise LLMRequestRefused(f"no LLM key for bank {target.bank_id!r}")
        if target.operation == "reflect":
            # A stronger model for reflect, on the customer's own account.
            return LLMRequestOverrides(llm=LLMMemberConfig(provider="anthropic", model="claude-sonnet-5-5", api_key=key))
        return LLMRequestOverrides(api_key=key, headers={"x-customer": target.bank_id})
```

`resolve` runs on every LLM call, so cache anything slow. Bank ids are unique per tenant schema only — a multi-tenant deployment must key on `target.schema` too, or one tenant can name a bank after another tenant's and be billed to its key. `LLMRequestOverrides` keeps the LLM and key out of its `repr`; keep them out of your own logs as well.

---

### Example: Custom ModelCallExtension

```python
import asyncio

from hindsight_api.extensions import ModelCall, ModelCallExtension


class JsonlFileRecorder(ModelCallExtension):
    """Appends every model call to a JSONL file, written once a second off the call path."""

    def __init__(self, config: dict[str, str]) -> None:
        super().__init__(config)
        self.path = config.get("path", "model_calls.jsonl")
        self.buffer: list[str] = []
        self.task: asyncio.Task | None = None

    def record(self, call: ModelCall) -> None:
        self.buffer.append(call.model_dump_json())  # buffer only

    async def on_startup(self) -> None:
        self.task = asyncio.create_task(self._flush_forever())

    async def on_shutdown(self) -> None:
        if self.task:
            self.task.cancel()
        self._flush()

    async def _flush_forever(self) -> None:
        while True:
            await asyncio.sleep(1)
            self._flush()

    def _flush(self) -> None:
        lines, self.buffer = self.buffer, []
        if lines:
            with open(self.path, "a") as f:
                f.write("\n".join(lines) + "\n")
```

Calls are recorded in the API and in every worker, from whichever event loop made them, so a production recorder should guard its buffer with a `threading.Lock` and write from a task of its own.

---

## Deploying Custom Extensions

### With Docker

Extensions are not bundled in the image. Build one on top of Hindsight that installs your extension's dependencies and copies it in. Install into the image's virtualenv explicitly — it was created by `uv sync` and ships no `pip` of its own, so a bare `pip install` lands where the server can't see it:

```dockerfile
FROM images.hindsight.ai/hindsight:latest

RUN uv pip install --python /app/api/.venv/bin/python --no-cache \
      'PyJWT[crypto]>=2.12.0' 'httpx>=0.27.0'

COPY my_extension /app/extensions/my_extension
ENV PYTHONPATH=/app/extensions

# Fail the build, not the first request, if it isn't importable.
RUN /app/api/.venv/bin/python -c "import my_extension"
```

Then point the service at that image and pass the extension's variables as environment. Give the API and worker containers the same extension configuration — the worker uses the tenant extension to enumerate schemas for background consolidation.

See the [extensions registry README](https://github.com/vectorize-io/hindsight/blob/main/hindsight-extensions/README.md#docker-packaging) for the full recipe.

### Bare Metal

Install your extension package in the same Python environment as Hindsight:

```bash
# Install Hindsight
pip install hindsight-api

# Install your extension package
pip install ./my-extensions
# or
pip install my-extensions-package

# Configure
export HINDSIGHT_API_TENANT_EXTENSION=my_extensions.auth:JwtTenantExtension
export HINDSIGHT_API_TENANT_JWT_SECRET=your-secret

# Run
hindsight-api
```

---

## Contributing Extensions

If you've built an extension that solves a common use case, for example:

- Authentication providers (OAuth, SAML, API gateways)
- Rate limiting or quota management
- Audit logging integrations
- Metrics exporters (Datadog, New Relic, etc.)
- Custom HTTP endpoints for specific platforms

[open a feature request](https://github.com/vectorize-io/hindsight/issues/new?template=feature_request.yml) with a link to your repository, and we can list it in the [extensions registry](https://github.com/vectorize-io/hindsight/blob/main/hindsight-extensions/README.md). Hindsight does not accept pull requests from outside the team, so the team adds registry entries. That README covers the extension layout, the development workflow, and Docker packaging.

Extensions live outside the server so that installing Hindsight does not pull in a vendor's client library, and so changing an extension does not require a Hindsight release. Only extensions that add no dependencies and are useful to any deployment (`ApiKeyTenantExtension`, `MemoryDefenseRegexExtension`) stay in `hindsight_api.extensions.builtin`.
