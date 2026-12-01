"""Fixtures for the system suite.

The shape every test takes: a real server process (session-scoped, because
starting one costs seconds), a rulebook reset between tests, and a client. Two
guards run after every test — an unmatched LLM call and a request the stub
rejected as malformed both fail the test that caused them, so neither can pass
silently.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from pathlib import Path

import pytest
from hindsight_client import Hindsight

from hindsight_system_tests import (
    LLMStub,
    Stubs,
    start_hindsight_server,
    start_hindsight_worker,
    start_stub_server,
    wait_until_settled,
)

SettleFn = Callable[[str], Awaitable[None]]

BANK_PREFIX = "systest-"


def pytest_addoption(parser: pytest.Parser) -> None:
    # Accept `-n` and ignore it. A shell or agent that exports `PYTEST_ADDOPTS=-n 3` to tame the
    # api-slim suite otherwise aborts this one with "unrecognized arguments: -n": pytest-xdist is
    # not installed here, and running in parallel would be wrong anyway, since every worker would
    # start its own server on the one fixed pg0 port. `_addoption` because pytest reserves
    # lowercase short flags for itself; it is the same call pytest-xdist makes to register `-n`.
    parser.getgroup("system-tests")._addoption("-n", dest="ignored_numprocesses", default=None)


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("ignored_numprocesses") is not None:
        config.issue_config_time_warning(
            pytest.PytestConfigWarning("-n is ignored: the system tests run serially against one server."),
            stacklevel=2,
        )


@pytest.fixture(scope="session")
def stubs() -> Stubs:
    return Stubs()


@pytest.fixture(scope="session")
def stub_server(stubs: Stubs) -> Iterator[object]:
    server = start_stub_server(stubs)
    yield server
    server.stop()


@pytest.fixture(scope="session")
def hindsight_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    log_path: Path = tmp_path_factory.mktemp("hindsight-server") / "server.log"
    server = start_hindsight_server(stub_url=stub_server.url, log_path=log_path)
    # Sweep before the first test rather than after the last one: a run killed
    # mid-test leaves banks behind, and only a sweep at startup catches those.
    asyncio.run(_delete_leftover_banks(server.url))
    yield server
    server.stop()


@pytest.fixture(scope="session")
def typesafe_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A second server whose reranker and decision model are TypeSafe, pointed at the stub.

    The reranker provider is server-level — it is not in `_CONFIGURABLE_FIELDS`, so
    no bank can switch to it — which is why this costs a whole process rather than a
    bank setting. Session-scoped and started lazily, so only the stories that ask
    for it pay for it.
    """
    log_path: Path = tmp_path_factory.mktemp("typesafe-server") / "server.log"
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=log_path,
        extra_env={
            "HINDSIGHT_API_RERANKER_PROVIDER": "typesafe",
            "HINDSIGHT_API_RERANKER_TYPESAFE_API_KEY": "stub-key",
            "HINDSIGHT_API_RERANKER_TYPESAFE_BASE_URL": stub_server.url,
            "HINDSIGHT_API_RERANKER_TYPESAFE_PRUNE_CANDIDATES": "true",
            # The decision model reflect uses: the same stub endpoint, set up for reflect only. Set up
            # globally it also turned on decision reranking for recall, and the reranker stories
            # stopped seeing the reranker's order.
            "HINDSIGHT_API_REFLECT_DECISION_MODEL_PROVIDER": "typesafe",
            "HINDSIGHT_API_REFLECT_DECISION_MODEL_API_KEY": "stub-key",
            "HINDSIGHT_API_REFLECT_DECISION_MODEL_BASE_URL": stub_server.url,
            # HTTP only. Both servers share one database, so a worker here claims the OTHER
            # server's queued work — every story's consolidation and refreshes — and runs it with
            # this server's reranker, pruning by whatever cut level a TypeSafe story last set. The
            # story then reads a result its own server never produced, and fails one run in a few
            # depending on which worker polled first.
            "HINDSIGHT_API_WORKER_ENABLED": "false",
        },
    )
    yield server
    server.stop()


#: The query-side model of ``split_embeddings_server``. The stub's embeddings are
#: model-agnostic, so both sides land in one vector space, as a real pairing must.
QUERY_EMBEDDINGS_MODEL = "stub-embeddings-query"


@pytest.fixture(scope="session")
def split_embeddings_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A server whose recall queries embed with their own model (#6078, Constella).

    Only the query side is specialized: it inherits the main embeddings config and
    overrides the model, so every other setting is the default server's. HTTP only, like
    ``decision_model_server``: the servers share one database.
    """
    log_path: Path = tmp_path_factory.mktemp("split-embeddings-server") / "server.log"
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=log_path,
        extra_env={
            "HINDSIGHT_API_QUERY_EMBEDDINGS_OPENAI_MODEL": QUERY_EMBEDDINGS_MODEL,
            "HINDSIGHT_API_WORKER_ENABLED": "false",
        },
    )
    yield server
    server.stop()


@pytest.fixture(scope="session")
def decision_model_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A server with a decision model set up, pointed at the stub: recall ranks with it.

    The decision model is server-level, so it costs a process. HTTP only, for the same
    reason as ``typesafe_server``: both share one database, and a worker here would run
    the other server's queued work with this server's ranking.
    """
    log_path: Path = tmp_path_factory.mktemp("decision-model-server") / "server.log"
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=log_path,
        extra_env={
            "HINDSIGHT_API_DECISION_MODEL_PROVIDER": "typesafe",
            "HINDSIGHT_API_DECISION_MODEL_API_KEY": "stub-key",
            "HINDSIGHT_API_DECISION_MODEL_BASE_URL": stub_server.url,
            "HINDSIGHT_API_WORKER_ENABLED": "false",
        },
    )
    yield server
    server.stop()


@pytest.fixture(scope="session")
def knowledge_reranker_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A server whose knowledge-bank search reranks with the stub's Cohere-style /rerank, pictures
    included. Only knowledge search: recall keeps its own reranker. HTTP only, as ``decision_model_server``."""
    log_path: Path = tmp_path_factory.mktemp("knowledge-reranker-server") / "server.log"
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=log_path,
        extra_env={
            "HINDSIGHT_API_KB_RERANKER_URL": f"{stub_server.url}/rerank",
            "HINDSIGHT_API_KB_RERANKER_API_KEY": "stub-key",
            "HINDSIGHT_API_KB_RERANKER_MODEL": "stub-reranker",
            "HINDSIGHT_API_WORKER_ENABLED": "false",
        },
    )
    yield server
    server.stop()


@pytest.fixture(scope="session")
def knowledge_reranker_opt_in_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """``knowledge_reranker_server`` with ``HINDSIGHT_API_KB_ENABLE_RERANKING=false``: the reranker is set
    up, but only a search that asks for it is reranked. A process of its own: the flag is server-level."""
    log_path: Path = tmp_path_factory.mktemp("knowledge-reranker-opt-in-server") / "server.log"
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=log_path,
        extra_env={
            "HINDSIGHT_API_KB_RERANKER_URL": f"{stub_server.url}/rerank",
            "HINDSIGHT_API_KB_RERANKER_API_KEY": "stub-key",
            "HINDSIGHT_API_KB_RERANKER_MODEL": "stub-reranker",
            "HINDSIGHT_API_KB_ENABLE_RERANKING": "false",
            "HINDSIGHT_API_WORKER_ENABLED": "false",
        },
    )
    yield server
    server.stop()


@pytest.fixture(scope="session")
def decision_model_prune_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """``decision_model_server`` with recall's prune flag on. A process of its own for the
    same reason: the flag is server-level."""
    log_path: Path = tmp_path_factory.mktemp("decision-model-prune-server") / "server.log"
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=log_path,
        extra_env={
            "HINDSIGHT_API_DECISION_MODEL_PROVIDER": "typesafe",
            "HINDSIGHT_API_DECISION_MODEL_API_KEY": "stub-key",
            "HINDSIGHT_API_DECISION_MODEL_BASE_URL": stub_server.url,
            "HINDSIGHT_API_RECALL_DECISION_MODEL_PRUNE": "true",
            "HINDSIGHT_API_WORKER_ENABLED": "false",
        },
    )
    yield server
    server.stop()


@pytest.fixture(scope="session")
def decision_model_fallback_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """``decision_model_server`` with recall's fallback on: a recall the decision model fails
    is ranked by the configured reranker (the stub's /rerank). Server-level, so a process."""
    log_path: Path = tmp_path_factory.mktemp("decision-model-fallback-server") / "server.log"
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=log_path,
        extra_env={
            "HINDSIGHT_API_DECISION_MODEL_PROVIDER": "typesafe",
            "HINDSIGHT_API_DECISION_MODEL_API_KEY": "stub-key",
            "HINDSIGHT_API_DECISION_MODEL_BASE_URL": stub_server.url,
            "HINDSIGHT_API_RECALL_DECISION_MODEL_FALLBACK": "true",
            "HINDSIGHT_API_WORKER_ENABLED": "false",
        },
    )
    yield server
    server.stop()


#: What the federated server presents at the token exchange — a projected
#: service-account token, in a real deployment.
WIF_IDENTITY_TOKEN = "systest-projected-sa-jwt"
WIF_FEDERATION_RULE_ID = "fdrl_systest"


@pytest.fixture(scope="session")
def wif_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A server on the Anthropic provider with no API key, authenticating through
    Workload Identity Federation against the stub (issue #5502).

    The LLM provider is server-level, hence a process. HTTP only, for the same reason
    as ``typesafe_server``: a worker here would run the other servers' queued work
    with this server's provider.
    """
    run_dir = tmp_path_factory.mktemp("wif-server")
    token_file = run_dir / "identity-token"
    token_file.write_text(WIF_IDENTITY_TOKEN)
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=run_dir / "server.log",
        extra_env={
            "HINDSIGHT_API_LLM_PROVIDER": "anthropic",
            # Empty overrides the stub key `stub_environment` sets: no static key at all.
            "HINDSIGHT_API_LLM_API_KEY": "",
            "HINDSIGHT_API_LLM_BASE_URL": stub_server.url,
            "ANTHROPIC_FEDERATION_RULE_ID": WIF_FEDERATION_RULE_ID,
            "ANTHROPIC_ORGANIZATION_ID": "org_systest",
            "ANTHROPIC_SERVICE_ACCOUNT_ID": "svac_systest",
            "ANTHROPIC_IDENTITY_TOKEN_FILE": str(token_file),
            "HINDSIGHT_API_WORKER_ENABLED": "false",
        },
    )
    yield server
    server.stop()


@pytest.fixture(scope="session")
def custom_llm_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A server whose LLM is an operator's own class, named by its import path.

    The LLM provider is server-level, hence a process. HTTP only, for the same reason
    as ``typesafe_server``: a worker here would run the other servers' queued work
    with this server's provider.
    """
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=tmp_path_factory.mktemp("custom-llm-server") / "server.log",
        extra_env={
            "HINDSIGHT_API_LLM_PROVIDER": "marked_llm:MarkedOpenAILLM",
            "PYTHONPATH": str(Path(__file__).resolve().parent.parent / "server_extensions"),
            "HINDSIGHT_API_WORKER_ENABLED": "false",
        },
    )
    yield server
    server.stop()


@pytest.fixture(scope="session")
def logged_out_primary_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A failover chain whose primary is a ChatGPT plan with no sign-in (issue #6095).

    The credentials directory is empty, which is what a refresh rejected with
    ``invalid_grant`` leaves behind after a restart. Member 1 is the stub. The provider
    is server-level, hence a process; HTTP only, for the same reason as ``wif_server``.
    """
    run_dir = tmp_path_factory.mktemp("logged-out-primary-server")
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=run_dir / "server.log",
        extra_env={
            "HINDSIGHT_API_LLM_PROVIDER": "chatgpt",
            "HINDSIGHT_API_LLM_MODEL": "gpt-5",
            "HINDSIGHT_API_LLM_CHATGPT_HOME": str(run_dir / "chatgpt"),
            "HINDSIGHT_API_LLM_STRATEGY": '{"mode": "failover"}',
            "HINDSIGHT_API_LLM_1_PROVIDER": "openai",
            "HINDSIGHT_API_LLM_1_MODEL": "stub-model",
            "HINDSIGHT_API_LLM_1_API_KEY": "stub-key",
            "HINDSIGHT_API_LLM_1_BASE_URL": f"{stub_server.url}/v1",
            "HINDSIGHT_API_WORKER_ENABLED": "false",
        },
    )
    yield server
    server.stop()


@pytest.fixture(scope="session")
def echo_primary_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A failover chain of two stub models, with no retry budget.

    The story answers member 0 (``stub-echo``) with the JSON schema instead of the facts,
    as Gemma 4 on vLLM sometimes does, and member 1 (``stub-model``) with the facts. With
    retries at 0 there is no re-ask, so only the chain can save the document. The chain
    is server-level, hence a process; HTTP only, for the same reason as ``wif_server``.
    """
    run_dir = tmp_path_factory.mktemp("echo-primary-server")
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=run_dir / "server.log",
        extra_env={
            "HINDSIGHT_API_LLM_MODEL": "stub-echo",
            "HINDSIGHT_API_LLM_MAX_RETRIES": "0",
            "HINDSIGHT_API_LLM_STRATEGY": '{"mode": "failover"}',
            "HINDSIGHT_API_LLM_1_PROVIDER": "openai",
            "HINDSIGHT_API_LLM_1_MODEL": "stub-model",
            "HINDSIGHT_API_LLM_1_API_KEY": "stub-key",
            "HINDSIGHT_API_LLM_1_BASE_URL": f"{stub_server.url}/v1",
            "HINDSIGHT_API_WORKER_ENABLED": "false",
        },
    )
    yield server
    server.stop()


#: The schema of the tag-scope server. Its own, so the validator also governs the work its
#: worker runs: on the shared schema the default server's worker (no validator) claimed about
#: half of its queued work, and its worker claimed other stories' work (issue #6387).
SCOPED_SCHEMA = "systest_scoped"


@pytest.fixture(scope="session")
def scoped_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A server whose operation validator confines each API key to ``user:<key>`` + ``kind:rule``.

    The validator (``server_extensions/tag_scope_validator.py``) is server-level, so it costs
    a process of its own. Session-scoped and started lazily, like ``typesafe_server``. Its
    stories retain and import asynchronously, so it keeps its worker, on a schema of its own.
    """
    log_path: Path = tmp_path_factory.mktemp("scoped-server") / "server.log"
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=log_path,
        extra_env={
            "HINDSIGHT_API_DATABASE_SCHEMA": SCOPED_SCHEMA,
            "HINDSIGHT_API_OPERATION_VALIDATOR_EXTENSION": "tag_scope_validator:UserTagScope",
            "PYTHONPATH": str(Path(__file__).resolve().parent.parent / "server_extensions"),
        },
    )
    asyncio.run(_delete_leftover_banks(server.url))
    yield server
    server.stop()


@pytest.fixture
async def scoped_bank(scoped_server) -> AsyncIterator[str]:
    """A bank of this test's own on ``scoped_server``, deleted when the test ends."""
    name = f"{BANK_PREFIX}{uuid.uuid4().hex[:12]}"
    yield name
    client = Hindsight(base_url=scoped_server.url)
    with contextlib.suppress(Exception):
        await client.banks.delete_bank(name)
    await client.aclose()


#: The schema of the publication-rules server. Its own, because the hook it tests runs in
#: the worker: on the shared schema the default server's worker (no validator) claimed its
#: refreshes about half the time and stored the page the validator would have refused.
PUBLISHING_SCHEMA = "systest_publishing"


#: Its own schema, so the default server's worker never claims (and stamps) this server's tasks.
OTEL_SCHEMA = "systest_otel"


@pytest.fixture(scope="session")
def otel_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A server with OpenTelemetry tracing on, so a caller's ``traceparent`` is honoured.

    Tracing only reads incoming trace context when an OTLP endpoint is set. Nothing listens on
    the one given here: exporting fails quietly in the background, and the stories only read the
    trace ids the server records, never the exported spans.
    """
    from hindsight_system_tests.server import free_port

    log_path: Path = tmp_path_factory.mktemp("otel-server") / "server.log"
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=log_path,
        extra_env={
            "HINDSIGHT_API_DATABASE_SCHEMA": OTEL_SCHEMA,
            "HINDSIGHT_API_OTEL_TRACES_ENABLED": "true",
            "HINDSIGHT_API_OTEL_EXPORTER_OTLP_ENDPOINT": f"http://127.0.0.1:{free_port()}",
        },
    )
    yield server
    server.stop()


@pytest.fixture
async def otel_client(otel_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=otel_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def otel_bank(otel_client: Hindsight) -> AsyncIterator[str]:
    """A bank of this test's own on ``otel_server``, deleted when the test ends."""
    name = f"{BANK_PREFIX}{uuid.uuid4().hex[:12]}"
    yield name
    with contextlib.suppress(Exception):
        await otel_client.banks.delete_bank(name)


@pytest.fixture(scope="session")
def publishing_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A server whose operation validator refuses mental-model pages that break a rule.

    The validator (``server_extensions/publication_rules_validator.py``) is server-level, so
    it costs a process of its own. Session-scoped and started lazily, like ``typesafe_server``.
    """
    log_path: Path = tmp_path_factory.mktemp("publishing-server") / "server.log"
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=log_path,
        extra_env={
            "HINDSIGHT_API_DATABASE_SCHEMA": PUBLISHING_SCHEMA,
            "HINDSIGHT_API_OPERATION_VALIDATOR_EXTENSION": "publication_rules_validator:PublicationRules",
            "PYTHONPATH": str(Path(__file__).resolve().parent.parent / "server_extensions"),
        },
    )
    yield server
    server.stop()


@pytest.fixture
async def publishing_client(publishing_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=publishing_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def publishing_bank(publishing_client: Hindsight) -> AsyncIterator[str]:
    """A bank of this test's own on ``publishing_server``, deleted when the test ends."""
    name = f"{BANK_PREFIX}{uuid.uuid4().hex[:12]}"
    yield name
    with contextlib.suppress(Exception):
        await publishing_client.banks.delete_bank(name)


@pytest.fixture(scope="session")
def retrying_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A server that will actually re-ask the extraction model once.

    ``stub_environment`` pins ``HINDSIGHT_API_LLM_MAX_RETRIES`` to 0 for every other
    story, because a retry would double the stubbed calls and prove nothing. The
    schema-drift recovery in #5280 lives *entirely* in the retry — the correction is
    what the second attempt carries — so with no budget there is no second attempt and
    the mechanism cannot be observed at all. The budget is server-level (it is not in
    ``_CONFIGURABLE_FIELDS``), hence a process rather than a bank setting. Scoped to
    retain, so recall, reflect and consolidation keep the suite's zero-retry rule.

    The worker stays enabled, unlike ``typesafe_server``: the only difference here is
    how many times a drifted extraction may be re-asked, and a story that never drifts
    is unaffected by this worker claiming its queued work.
    """
    log_path: Path = tmp_path_factory.mktemp("retrying-server") / "server.log"
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=log_path,
        extra_env={"HINDSIGHT_API_RETAIN_LLM_MAX_RETRIES": "1"},
    )
    yield server
    server.stop()


#: The tenant schema of the LLM-keys deployment. Its own, so its worker claims only its
#: own banks' work and the default server's worker never claims theirs.
KEYED_SCHEMA = "systest_llmkeys"

#: Bank-id prefix → the key the bank-llm-routing extension bills that bank's calls to.
KEYED_BANKS = {f"{BANK_PREFIX}alice-": "alice-key", f"{BANK_PREFIX}bob-": "bob-key"}

#: A bank prefix routed to a whole different LLM rather than a different key.
CARL_PREFIX = f"{BANK_PREFIX}carl-"
CARL_MODEL = "carl-model"
CARL_RETAIN_MODEL = "carl-retain-model"

BANK_LLM_ROUTING_EXTENSION_DIR = Path(__file__).resolve().parents[2] / "hindsight-extensions" / "bank-llm-routing"


@pytest.fixture(scope="session")
def keyed_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A split deployment — HTTP server plus a standalone worker — that sends each bank's
    LLM calls with its own key, or to its own LLM, through the ``bank-llm-routing``
    community extension.

    Split on purpose: the extension must hold in the API process (sync retain, reflect)
    and in the worker process (async retain, consolidation, mental-model refresh), and
    with the in-process worker on, a story could not tell which one ran a step.
    """
    routes = [
        {
            "bank": f"{prefix}*",
            "schema": KEYED_SCHEMA,
            "api_key": key,
            "headers": {"x-gateway-customer": key.removesuffix("-key")},
        }
        for prefix, key in KEYED_BANKS.items()
    ]
    # Carl's banks run on an LLM of their own — model, endpoint and key — and retain on a
    # different one again, so a story can tell the operations apart by the model they reached.
    carl_llm = {"provider": "openai", "base_url": f"{stub_server.url}/v1", "api_key": "carl-key"}
    routes += [
        {
            "bank": f"{CARL_PREFIX}*",
            "schema": KEYED_SCHEMA,
            "operation": "retain",
            "llm": {**carl_llm, "model": CARL_RETAIN_MODEL},
        },
        {"bank": f"{CARL_PREFIX}*", "schema": KEYED_SCHEMA, "llm": {**carl_llm, "model": CARL_MODEL}},
    ]
    env = {
        "HINDSIGHT_API_DATABASE_SCHEMA": KEYED_SCHEMA,
        "HINDSIGHT_API_LLM_REQUEST_EXTENSION": "hindsight_ext_bank_llm_routing:BankLLMRoutingExtension",
        "HINDSIGHT_API_LLM_REQUEST_ROUTES": json.dumps(routes),
        "HINDSIGHT_API_LLM_REQUEST_UNMATCHED": "deny",
        "PYTHONPATH": str(BANK_LLM_ROUTING_EXTENSION_DIR),
    }
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=tmp_path_factory.mktemp("keyed-server") / "server.log",
        extra_env={**env, "HINDSIGHT_API_WORKER_ENABLED": "false"},
    )
    worker = start_hindsight_worker(
        stub_url=stub_server.url,
        log_path=tmp_path_factory.mktemp("keyed-worker") / "worker.log",
        extra_env=env,
    )
    yield server
    worker.stop()
    server.stop()


#: The schema of the server that retries failed work. Its own, so its worker claims
#: only its own banks' operations and never replays another story's failure.
WORKER_RETRY_SCHEMA = "systest_worker_retry"


@pytest.fixture(scope="session")
def worker_retry_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A server whose worker re-runs a failed operation, as production does.

    ``stub_environment`` pins ``HINDSIGHT_API_WORKER_MAX_RETRIES`` to 0, which makes
    every failure terminal on the first attempt — so a story about *which* failures
    are retried cannot be told there at all. Two retries one second apart keep the
    story fast; its own schema keeps this worker off every other story's work.
    """
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=tmp_path_factory.mktemp("worker-retry-server") / "server.log",
        extra_env={
            "HINDSIGHT_API_DATABASE_SCHEMA": WORKER_RETRY_SCHEMA,
            "HINDSIGHT_API_WORKER_MAX_RETRIES": "2",
            "HINDSIGHT_API_WORKER_TASK_RETRY_BACKOFF_SECONDS": "1",
        },
    )
    yield server
    server.stop()


@pytest.fixture
async def worker_retry_client(worker_retry_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=worker_retry_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def worker_retry_bank(worker_retry_client: Hindsight) -> AsyncIterator[str]:
    """A bank of this test's own on ``worker_retry_server``, deleted when the test ends."""
    name = f"{BANK_PREFIX}{uuid.uuid4().hex[:12]}"
    yield name
    with contextlib.suppress(Exception):
        await worker_retry_client.banks.delete_bank(name)


@pytest.fixture
async def keyed_client(keyed_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=keyed_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def retrying_client(retrying_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=retrying_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def wif_client(wif_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=wif_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def custom_llm_client(custom_llm_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=custom_llm_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def logged_out_primary_client(logged_out_primary_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=logged_out_primary_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def echo_primary_client(echo_primary_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=echo_primary_server.url)
    yield client
    await client.aclose()


@pytest.fixture(scope="session")
def failover_server(stub_server, tmp_path_factory: pytest.TempPathFactory) -> Iterator[object]:
    """A server whose primary reranker is unreachable, with ``rrf`` as the next member.

    It also names the serving reranker in recall traces, which is off by default.
    Both settings are server-level, so this costs a process of its own. Session-scoped
    and started lazily, like ``typesafe_server``.
    """
    log_path: Path = tmp_path_factory.mktemp("failover-server") / "server.log"
    server = start_hindsight_server(
        stub_url=stub_server.url,
        log_path=log_path,
        extra_env={
            # Port 9 (discard) refuses the connection at once, so the primary fails fast.
            "HINDSIGHT_API_RERANKER_SILICONFLOW_BASE_URL": "http://127.0.0.1:9",
            "HINDSIGHT_API_RERANKER_1_PROVIDER": "rrf",
            "HINDSIGHT_API_RECALL_TRACE_RERANKER_PROVIDER": "true",
            # HTTP only, for the same reason as `typesafe_server`: a worker here would claim
            # the other server's queued work and run it with this server's broken reranker.
            "HINDSIGHT_API_WORKER_ENABLED": "false",
        },
    )
    yield server
    server.stop()


@pytest.fixture
async def failover_client(failover_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=failover_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def typesafe_client(typesafe_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=typesafe_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def split_embeddings_client(split_embeddings_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=split_embeddings_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def decision_model_client(decision_model_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=decision_model_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def knowledge_reranker_client(knowledge_reranker_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=knowledge_reranker_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def knowledge_reranker_opt_in_client(knowledge_reranker_opt_in_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=knowledge_reranker_opt_in_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def decision_model_fallback_client(decision_model_fallback_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=decision_model_fallback_server.url)
    yield client
    await client.aclose()


@pytest.fixture
async def decision_model_prune_client(decision_model_prune_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=decision_model_prune_server.url)
    yield client
    await client.aclose()


@pytest.fixture
def llm(stubs: Stubs) -> LLMStub:
    """The chat-completions rulebook. Declare what the model says before acting."""
    return stubs.llm


@pytest.fixture(autouse=True)
def _reset_stubs(stubs: Stubs) -> Iterator[None]:
    stubs.reset()
    yield
    # A net, not the mechanism: ``async with llm.hold(...)`` releases inside the story,
    # which is what keeps a parked call from outliving the bank it belongs to. This
    # catches the story that never entered the block, or died before it — the stub
    # server and its rulebook are session-scoped, so one wedged request would
    # otherwise reach the next test.
    stubs.llm.release_all()


@pytest.fixture(autouse=True)
def _no_unstubbed_calls(stubs: Stubs, request: pytest.FixtureRequest) -> Iterator[None]:
    """Fail a test that let a call through unscripted, or sent a malformed request.

    Both are silent-success hazards. An unmatched call means the test proved less
    than it claims; a rejected request means we sent something a real provider
    would have refused. Neither is allowed to be a warning.
    """
    yield

    if request.node.stash.get(_ALREADY_FAILED, False):
        return

    if stubs.llm.unmatched:
        suggestions = "\n".join(f"    {call.suggestion()}" for call in stubs.llm.unmatched)
        pytest.fail(
            f"{len(stubs.llm.unmatched)} LLM call(s) matched no stub rule. Add:\n{suggestions}",
            pytrace=False,
        )

    if stubs.rejected_requests:
        rejections = "\n".join(f"    {reason}" for reason in stubs.rejected_requests)
        pytest.fail(
            "The server sent request(s) the stub rejected as malformed — a real provider\n"
            f"would have returned 400 too:\n{rejections}",
            pytrace=False,
        )


_ALREADY_FAILED = pytest.StashKey[bool]()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo) -> Iterator[None]:
    """Remember a failure, so the guards above don't bury the real error."""
    outcome = yield
    report = outcome.get_result()
    if report.when == "call" and report.failed:
        item.stash[_ALREADY_FAILED] = True


@pytest.fixture
async def client(hindsight_server) -> AsyncIterator[Hindsight]:
    client = Hindsight(base_url=hindsight_server.url)
    yield client
    await client.aclose()


@pytest.fixture
def settled(client: Hindsight) -> SettleFn:
    """Wait for the bank's background work to finish.

    Retain returns before the worker has run consolidation, so a test that asserts
    straight after it is racing. Await this first.
    """

    async def _settled(bank_id: str) -> None:
        await wait_until_settled(client, bank_id)

    return _settled


@pytest.fixture
async def bank_id(client: Hindsight) -> AsyncIterator[str]:
    """A bank of this test's own, deleted when the test ends.

    Isolation is half the reason; the other half is that the database outlives the
    run. A bank left behind with an unfinished consolidation is picked up by the
    worker the *next* time the server starts, and its LLM call arrives during some
    later test's setup — an unmatched call attributed to a test that never asked
    for it. Deleting the bank here, and sweeping leftovers at session start, keeps
    one run's failures out of the next one's results.
    """
    name = f"{BANK_PREFIX}{uuid.uuid4().hex[:12]}"
    yield name
    with contextlib.suppress(Exception):
        await client.banks.delete_bank(name)


async def _delete_leftover_banks(base_url: str) -> None:
    client = Hindsight(base_url=base_url)
    try:
        banks = await client.banks.list_banks()
        for bank in banks.banks:
            if bank.bank_id.startswith(BANK_PREFIX):
                with contextlib.suppress(Exception):
                    await client.banks.delete_bank(bank.bank_id)
    finally:
        await client.aclose()
