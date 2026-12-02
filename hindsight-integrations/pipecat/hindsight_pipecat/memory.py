"""Hindsight memory service for Pipecat voice AI pipelines.

Provides a FrameProcessor that slots between the user context aggregator
and the LLM service to add persistent memory via Hindsight.

Placement::

    user_aggregator → HindsightMemoryService → LLM service

On each turn the service:
1. Retains any new complete user+assistant turn pairs (fire-and-forget).
2. Recalls relevant memories for the current user query.
3. Puts recalled memories in a system message just before that query,
   replacing (or, when nothing was recalled, removing) the previous turn's.
"""

from __future__ import annotations

import asyncio
import logging
from importlib import metadata
from typing import Any

from hindsight_client import Hindsight
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from .config import get_config
from .errors import HindsightPipecatError

logger = logging.getLogger(__name__)

try:
    _VERSION = metadata.version("hindsight-pipecat")
except metadata.PackageNotFoundError:
    _VERSION = "0.0.0"
_USER_AGENT = f"hindsight-pipecat/{_VERSION}"

_MEMORY_MARKER = "<hindsight_memories>"
_MEMORY_END = "</hindsight_memories>"


def _is_memory_block(msg: Any) -> bool:
    """True for the system message this service wrote, and nothing else.

    Matches the whole wrapper so a user's own system prompt that merely
    mentions ``<hindsight_memories>`` is never replaced or removed.
    """
    if not isinstance(msg, dict) or msg.get("role") != "system":
        return False
    content = msg.get("content")
    return isinstance(content, str) and content.startswith(f"{_MEMORY_MARKER}\n") and content.endswith(_MEMORY_END)


def _role(msg: Any) -> str | None:
    """Role of a standard message; None for ``LLMSpecificMessage`` and other non-dicts."""
    return msg.get("role") if isinstance(msg, dict) else None


def _resolve_client(
    client: Hindsight | None,
    hindsight_api_url: str | None,
    api_key: str | None,
) -> Hindsight:
    """Resolve a Hindsight client from explicit args or global config."""
    if client is not None:
        return client

    config = get_config()
    url = hindsight_api_url or (config.hindsight_api_url if config else None)
    key = api_key or (config.api_key if config else None)

    if url is None:
        raise HindsightPipecatError(
            "No Hindsight API URL configured. Pass client= or hindsight_api_url=, or call configure() first."
        )

    kwargs: dict[str, Any] = {"base_url": url, "timeout": 30.0, "user_agent": _USER_AGENT}
    if key:
        kwargs["api_key"] = key
    return Hindsight(**kwargs)


class HindsightMemoryService(FrameProcessor):
    """Pipecat frame processor that adds Hindsight persistent memory.

    Place this between the user context aggregator and the LLM service::

        pipeline = Pipeline([
            transport.input(),
            stt_service,
            user_aggregator,
            HindsightMemoryService(bank_id="user-123", hindsight_api_url="..."),
            llm_service,
            assistant_aggregator,
            tts_service,
            transport.output(),
        ])

    On each ``LLMContextFrame``:

    1. Retains any new complete user+assistant pairs from prior turns
       (non-blocking, fire-and-forget).
    2. Recalls relevant memories using the latest user message as the query.
    3. Puts memories in a ``<hindsight_memories>`` system message right
       before the latest user message, replacing the previous turn's block, or
       removing it when this turn recalled nothing. The context's own leading
       system prompt stays first, so LLM adapters that lift ``messages[0]``
       into the system instruction (Anthropic, Gemini, ...) still find it.

    Args:
        bank_id: Hindsight memory bank to read from and write to.
        client: Pre-configured Hindsight client (preferred).
        hindsight_api_url: API URL (used if no client provided).
        api_key: API key (used if no client provided).
        recall_budget: Recall budget level — ``"low"``, ``"mid"``, ``"high"``.
            Defaults to the ``configure()`` value, else ``"mid"``.
        recall_max_tokens: Maximum tokens for recall results. Defaults to the
            ``configure()`` value, else 4096.
        enable_recall: Inject recalled memories before each LLM call.
        enable_retain: Store conversation turns after each exchange.
        memory_prefix: Text prepended to the recalled memory block.
    """

    def __init__(
        self,
        bank_id: str,
        *,
        client: Hindsight | None = None,
        hindsight_api_url: str | None = None,
        api_key: str | None = None,
        recall_budget: str | None = None,
        recall_max_tokens: int | None = None,
        enable_recall: bool = True,
        enable_retain: bool = True,
        memory_prefix: str = "Relevant memories from past conversations:\n",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._bank_id = bank_id
        self._client = _resolve_client(client, hindsight_api_url, api_key)
        config = get_config()
        self._recall_budget = recall_budget or (config.recall_budget if config else "mid")
        self._recall_max_tokens = recall_max_tokens or (config.recall_max_tokens if config else 4096)
        self._enable_recall = enable_recall
        self._enable_retain = enable_retain
        self._memory_prefix = memory_prefix
        # How many conversation messages (memory blocks excluded) have already
        # been scanned for user+assistant pairs to retain.
        self._last_retained_count: int = 0
        # Strong references, so fire-and-forget retains are not garbage-collected mid-flight.
        self._retain_tasks: set[asyncio.Task[None]] = set()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            await self._handle_context_frame(frame)
        else:
            await self.push_frame(frame, direction)

    async def _handle_context_frame(self, frame: LLMContextFrame) -> None:
        messages: list[Any] = frame.context.messages

        # 1. Retain any new complete turns (user+assistant pairs) non-blockingly.
        if self._enable_retain:
            pairs = self._extract_new_turn_pairs(messages)
            for pair_content in pairs:
                task = asyncio.create_task(self._retain(pair_content))
                self._retain_tasks.add(task)
                task.add_done_callback(self._retain_tasks.discard)

        # 2. Recall for the current user query. The block always reflects this
        #    turn: an empty or failed recall removes the previous turn's block.
        if self._enable_recall:
            query = self._extract_last_user_message(messages)
            memories = await self._recall(query) if query else None
            self._set_memories(messages, memories)

        await self.push_frame(frame, FrameDirection.DOWNSTREAM)

    def _extract_last_user_message(self, messages: list[Any]) -> str | None:
        """Return the text of the last user message (text parts joined), or None."""
        for msg in reversed(messages):
            if _role(msg) == "user":
                return self._extract_content_text(msg) or None
        return None

    def _extract_new_turn_pairs(self, messages: list[Any]) -> list[str]:
        """Return formatted strings for any new complete user+assistant turn pairs.

        A complete pair is a user message immediately followed by an assistant
        message. Updates ``_last_retained_count`` to skip already-retained pairs.
        """
        # Skip our own memory block: it is added and removed between turns,
        # which would otherwise shift the saved position.
        messages = [m for m in messages if not _is_memory_block(m)]
        pairs: list[str] = []
        i = self._last_retained_count

        while i < len(messages) - 1:
            msg = messages[i]
            next_msg = messages[i + 1]
            if _role(msg) == "user" and _role(next_msg) == "assistant":
                user_text = self._extract_content_text(msg)
                assistant_text = self._extract_content_text(next_msg)
                if user_text and assistant_text:
                    pairs.append(f"User: {user_text}\nAssistant: {assistant_text}")
                self._last_retained_count = i + 2
                i += 2
            else:
                i += 1

        return pairs

    def _extract_content_text(self, msg: Any) -> str:
        """Extract plain text from a message content field."""
        content = msg.get("content", "") if isinstance(msg, dict) else ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
            return " ".join(texts)
        return ""

    def _set_memories(self, messages: list[Any], memories: str | None) -> None:
        """Replace this service's memory block, or drop it when ``memories`` is None.

        Edits ``messages`` (the live context list) in place. The new block goes
        right before the latest user message, never at position 0.

        Before 0.1.3 the block was prepended at position 0 and only replaced
        when a recall returned something. Pipecat's Anthropic/Gemini adapters
        lift ``messages[0]`` into the system instruction, so the block displaced
        the app's own system prompt (and was discarded outright when the LLM
        service sets ``system_instruction``); and an empty recall left the
        previous turn's memories in place (#7050).
        """
        messages[:] = [m for m in messages if not _is_memory_block(m)]
        if not memories:
            return
        at = next(
            (i for i in range(len(messages) - 1, -1, -1) if _role(messages[i]) == "user"),
            len(messages),
        )
        messages.insert(at, {"role": "system", "content": f"{_MEMORY_MARKER}\n{memories}\n{_MEMORY_END}"})

    async def _recall(self, query: str) -> str | None:
        """Call Hindsight recall and return a formatted string of memories, or None."""
        try:
            response = await self._client.arecall(
                bank_id=self._bank_id,
                query=query,
                budget=self._recall_budget,
                max_tokens=self._recall_max_tokens,
            )
            if not response.results:
                return None
            lines = [self._memory_prefix]
            for i, result in enumerate(response.results, 1):
                lines.append(f"{i}. {result.text}")
            return "\n".join(lines)
        except Exception as e:
            logger.warning(f"Hindsight recall failed (continuing without memories): {e}")
            return None

    async def _retain(self, content: str) -> None:
        """Call Hindsight retain (fire-and-forget — errors are logged and swallowed)."""
        try:
            await self._client.aretain(
                bank_id=self._bank_id,
                content=content,
            )
        except Exception as e:
            logger.warning(f"Hindsight retain failed: {e}")
