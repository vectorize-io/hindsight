"""
Tool schema definitions for the reflect agent.

These are OpenAI-format tool definitions; the model calls them through a response schema
(see providers/tools_via_schema.py), never as native tool calls.
The reflect agent uses a hierarchical retrieval strategy:
1. search_mental_models - User-curated stored reflect responses (highest quality, if applicable)
2. search_observations - Consolidated knowledge with freshness awareness
3. recall - Raw facts (world/experience) as ground truth fallback
"""

import copy

from .prompts import NO_IDS_IN_TEXT_RULE

# Tool definitions in OpenAI format

TOOL_SEARCH_MENTAL_MODELS = {
    "type": "function",
    "function": {
        "name": "search_mental_models",
        "description": (
            "Search user-curated mental models (stored reflect responses). These are high-quality, manually created "
            "summaries about specific topics. Use FIRST when the question might be covered by an "
            "existing mental model. Returns the best-matching pages IN FULL (`content`) as far as a token budget "
            "allows, and only a SNIPPET (`snippet`, the page opening) of each other hit with its size and last "
            "refresh time — call read_mental_models to read in full any of those that look like they answer "
            "the question."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Brief explanation of why you're making this search (for debugging)",
                },
                "query": {
                    "type": "string",
                    "description": "Search query to find relevant mental models",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of mental models to return (default 5)",
                },
            },
            "required": ["reason", "query"],
        },
    },
}

TOOL_SEARCH_OBSERVATIONS = {
    "type": "function",
    "function": {
        "name": "search_observations",
        "description": (
            "Search consolidated observations (auto-generated knowledge). These are automatically "
            "synthesized from memories. Returns observations with freshness info (updated_at, is_stale). "
            "If an observation is STALE, you should ALSO use recall() to verify with current facts. "
            "IMPORTANT: If search_mental_models is available, you MUST call it FIRST before using this tool."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Brief explanation of why you're making this search (for debugging)",
                },
                "query": {
                    "type": "string",
                    "description": "Search query to find relevant observations",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Maximum tokens for results (default 5000). Use higher values for broader searches.",
                },
            },
            "required": ["reason", "query"],
        },
    },
}

TOOL_RECALL = {
    "type": "function",
    "function": {
        "name": "recall",
        "description": (
            "Search raw memories (facts and experiences). This is the ground truth data. "
            "Use when: (1) no reflections/mental models exist, (2) mental models are stale, "
            "(3) you need specific details not in synthesized knowledge. "
            "Returns individual memory facts with their timestamps."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Brief explanation of why you're making this search (for debugging)",
                },
                "query": {
                    "type": "string",
                    "description": "Search query string",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Optional limit on result size (default 2048). Use higher values for broader searches.",
                },
                "max_chunk_tokens": {
                    "type": "integer",
                    "description": "Maximum tokens for raw source chunk text included alongside each memory fact (default 1000, min 1000). Chunks provide the surrounding context the fact was extracted from. Increase for broader context.",
                },
            },
            "required": ["reason", "query"],
        },
    },
}

TOOL_READ_MENTAL_MODELS = {
    "type": "function",
    "function": {
        "name": "read_mental_models",
        "description": (
            "Read mental models in full, by id, after search_mental_models showed you their snippets. "
            "Ask only for the ones whose snippet looks relevant: a page is long, and every page you read "
            "stays in the conversation for the rest of this reflect."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Brief explanation of why you're reading these (for debugging)",
                },
                "mental_model_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ids of the mental models to read, exactly as search_mental_models gave them",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Token budget for the pages returned (default 6000). A page that would "
                    "cross it is not read and comes back under not_read; the first page is always read.",
                },
            },
            "required": ["reason", "mental_model_ids"],
        },
    },
}

TOOL_EXPAND = {
    "type": "function",
    "function": {
        "name": "expand",
        "description": "Get more context for one or more memories. Memory hierarchy: memory -> chunk -> document.",
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Brief explanation of why you need more context (for debugging)",
                },
                "memory_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Array of memory IDs from recall results (batch multiple for efficiency)",
                },
                "depth": {
                    "type": "string",
                    "enum": ["chunk", "document"],
                    "description": "chunk: surrounding text chunk, document: full source document",
                },
            },
            "required": ["reason", "memory_ids", "depth"],
        },
    },
}

# The done tool's own source-language rule, read at the moment the model writes the
# answer. Mutually exclusive with a configured output language, like the rule in every
# prompt (see prompt_utils.default_language_section): with a language set it is removed by
# _done_tool_for_output_language, and the directive takes its place on the tool. Left in,
# it out-ranked the directive from the very last position in the model's context — and it
# pointed at "a language directive in the system prompt", where the directive no longer
# lives (#3776).
_DONE_ANSWER_DEFAULT_LANGUAGE = (
    " LANGUAGE: By default, write in the SAME language as the user's question. However, if a "
    "language directive in the system prompt specifies a different language, follow that directive instead."
)

#: Appended to both ``done`` descriptions. The stopping condition is what the
#: model weighs at the moment it picks this tool over another search, and
#: "gathered enough information" alone left *enough* undefined — so a page that
#: merely shared the question's topic read as enough, and the reflect loop had
#: already released the forced lower layers (see agent.py's short-circuit, and
#: #4567). The retrieval-levels section of the system prompt carries the same
#: rule once; this is the copy at the decision point. Measured on the reporter's
#: banks, this wording alone did not make the model recall before a negative, so
#: the absence half is also enforced in code through ``answer_found`` below.
_DONE_SUFFICIENCY_GATE = (
    " You have NOT gathered enough while the levels you searched do not STATE the answer: a result that only "
    "shares the question's topic is not an answer, so search the next level (search_observations, then recall) "
    "instead of answering around it. Never call done to report that nothing is known unless recall has already "
    "run on the question's key terms."
)

#: The model's own verdict on whether it found the answer. Prose can't be
#: checked, a bool can: when it is false and recall has not run yet, the agent
#: loop refuses the ``done`` and forces a recall first (#4567).
_DONE_ANSWER_FOUND_PROPERTY = {
    "type": "boolean",
    "description": (
        "true if what you retrieved states the answer to the question. false if you are reporting that "
        "nothing (or not enough) is known about it."
    ),
}

TOOL_DONE_ANSWER = {
    "type": "function",
    "function": {
        "name": "done",
        "description": (
            "Signal completion with your final answer. Use this when you have gathered enough information "
            "to answer the question." + _DONE_SUFFICIENCY_GATE
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "description": (
                        "Your response as well-formatted markdown. Use headers, lists, bold/italic, and code blocks "
                        "for clarity. NEVER include memory IDs, UUIDs, or 'Memory references' in this text - put IDs "
                        f"only in memory_ids array.{_DONE_ANSWER_DEFAULT_LANGUAGE}"
                    ),
                },
                "memory_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Array of memory IDs that support your answer (put IDs here, NOT in answer text)",
                },
                "mental_model_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Array of mental model IDs that support your answer",
                },
                "observation_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Array of observation IDs that support your answer",
                },
                "answer_found": _DONE_ANSWER_FOUND_PROPERTY,
            },
            "required": ["answer", "answer_found"],
        },
    },
}


# The same document, written as markdown and split into sections by its headings
# (``structured_doc.split_markdown``, lossless). For a forced done asked for through a
# response schema: a model held to the grammar wrote the nested section array thinner
# than it writes markdown, and a judge preferred the markdown pages (98 to 37, against
# 65 to 63 for the same request twice).
_DONE_MARKDOWN_PROPERTY = {
    "type": "string",
    "description": (
        "Your response as a markdown document: a '## ' heading per section, then its paragraphs, "
        "lists, tables or code fences. " + NO_IDS_IN_TEXT_RULE
    ),
}


def _done_tool_for_markdown_document(base: dict) -> dict:
    """Swap a done tool's free-text ``answer`` for the document as ``markdown``.

    The fields run answer_found, markdown, then the cited ids: a schema-enforced reply
    is written in field order, so the citations come after the text they support.
    """
    tool = copy.deepcopy(base)
    params = tool["function"]["parameters"]
    properties = params["properties"]
    properties.pop("answer", None)
    ids = {name: prop for name, prop in properties.items() if name.endswith("_ids")}
    rest = {name: prop for name, prop in properties.items() if not name.endswith("_ids") and name != "answer_found"}
    params["properties"] = {
        "answer_found": properties["answer_found"],
        "markdown": _DONE_MARKDOWN_PROPERTY,
        **rest,
        **ids,
    }
    # Every field required, the id lists included (empty when nothing is cited): held to a
    # schema, a model skips what it may skip, and optional citations came back 0.5 a page
    # against 11.5 required.
    params["required"] = list(params["properties"])
    tool["function"]["description"] = (
        "Signal completion with your final answer, as a markdown document. Use this when you have "
        "gathered enough information to answer the question." + _DONE_SUFFICIENCY_GATE
    )
    return tool


def _done_tool_for_output_language(base: dict, language: str) -> dict:
    """Replace a done tool's default source-language rule with the configured language.

    The directive goes on the tool's own description rather than the ``answer`` field so it
    reaches every variant the same way — the document variant has no ``answer`` field and
    the directive-aware variant's ``answer`` carries the compliance rules instead.
    """
    tool = copy.deepcopy(base)
    answer = tool["function"]["parameters"]["properties"].get("answer")
    if answer is not None:
        answer["description"] = answer["description"].replace(_DONE_ANSWER_DEFAULT_LANGUAGE, "")
    tool["function"]["description"] += (
        f" LANGUAGE: Write the answer exclusively in {language}, whatever language the question "
        "and the retrieved memories are in."
    )
    return tool


def _build_done_tool_with_directives(directive_rules: list[str]) -> dict:
    """
    Build the done tool schema with directive compliance field.

    When directives are present, adds a required field that forces the agent
    to confirm compliance with each directive before submitting.

    Args:
        directive_rules: List of directive rule strings
    """
    # Build rules list for description
    rules_list = "\n".join(f"  {i + 1}. {rule}" for i, rule in enumerate(directive_rules))

    # Build the tool with directive compliance field
    return {
        "type": "function",
        "function": {
            "name": "done",
            "description": (
                "Signal completion with your final answer. IMPORTANT: You must confirm directive compliance before submitting. "
                "Your answer will be REJECTED if it violates any directive."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": (
                            "Your response as well-formatted markdown. Use headers, lists, bold/italic, and code blocks for clarity. "
                            "NEVER include memory IDs, UUIDs, or 'Memory references' in this text - put IDs only in memory_ids array. "
                            f"MANDATORY: Your answer MUST comply with ALL directives:\n{rules_list}"
                        ),
                    },
                    "memory_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Array of memory IDs that support your answer (put IDs here, NOT in answer text)",
                    },
                    "mental_model_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Array of mental model IDs that support your answer",
                    },
                    "observation_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Array of observation IDs that support your answer",
                    },
                    "answer_found": _DONE_ANSWER_FOUND_PROPERTY,
                    "directive_compliance": {
                        "type": "string",
                        "description": f"REQUIRED: Confirm your answer complies with ALL directives. List each directive and how your answer follows it:\n{rules_list}\n\nFormat: 'Directive 1: [how answer complies]. Directive 2: [how answer complies]...'",
                    },
                },
                "required": ["answer", "answer_found", "directive_compliance"],
            },
        },
    }


#: ``_DONE_SUFFICIENCY_GATE`` for the tool that decides to stop when that is answer_ready.
_READY_SUFFICIENCY_GATE = _DONE_SUFFICIENCY_GATE.replace("call done", "call answer_ready")

#: Tool text that assumes recall is offered (it names recall, or the level below
#: observations), cut when the reflect does not offer it: a page refresh is
#: observation-only, and told to call a tool it does not have, the model re-runs the
#: search it has with reworded queries instead.
_TEXT_ASSUMING_RECALL = (
    "If an observation is STALE, you should ALSO use recall() to verify with current facts. ",
    ", so search the next level (search_observations, then recall) instead of answering around it",
    " from recall results",
    " Never call done to report that nothing is known unless recall has already run on the question's key terms.",
    " Never call answer_ready to report that nothing is known unless recall has already run on the question's key "
    "terms.",
)


def _without_recall(tool: dict) -> dict:
    """A copy of ``tool`` with the text that assumes recall cut from its descriptions."""
    tool = copy.deepcopy(tool)
    function = tool["function"]
    for holder in [function, *function["parameters"]["properties"].values()]:
        for text in _TEXT_ASSUMING_RECALL:
            if "description" in holder:
                holder["description"] = holder["description"].replace(text, "")
    return tool


#: The stop signal for reflects whose answer is written by the closing step: a turn that
#: wrote the answer itself (as prose or as ``done``) was thrown away and written again
#: there, so the model's last free turn cost as much as the answer (#5832).
TOOL_ANSWER_READY = {
    "type": "function",
    "function": {
        "name": "answer_ready",
        # The sufficiency gate moves here with the stop decision: done is only called once asked.
        "description": (
            "Call this when what you retrieved is enough to answer. You will then be asked for the answer "
            "through done. Do not write the answer before you are asked for it." + _READY_SUFFICIENCY_GATE
        ),
        # The one argument is done's own verdict, so the "nothing is known needs recall first"
        # gate (#4567) still sees it: the answer itself is only written in the closing step.
        "parameters": {
            "type": "object",
            "properties": {"answer_found": _DONE_ANSWER_FOUND_PROPERTY},
            "required": ["answer_found"],
        },
    },
}


def get_reflect_tools(
    directive_rules: list[str] | None = None,
    include_mental_models: bool = True,
    include_observations: bool = True,
    include_recall: bool = True,
    include_expand: bool = True,
    answer_as_document: bool = False,
    llm_output_language: str | None = None,
    answer_ready: bool = False,
) -> list[dict]:
    """
    Get the list of tools for the reflect agent.

    The tools support a hierarchical retrieval strategy:
    1. search_mental_models - User-curated stored reflect responses (try first)
    2. search_observations - Consolidated knowledge with freshness
    3. recall - Raw facts as ground truth

    Args:
        directive_rules: Optional list of directive rule strings. If provided,
                        the done() tool will require directive compliance confirmation.
        include_mental_models: Whether to include the search_mental_models tool.
        include_observations: Whether to include the search_observations tool.
        include_recall: Whether to include the recall tool.
        include_expand: Whether to include the expand tool. Disabled when raw
            document/chunk text is not stored, since expand only reads back
            source text and would return empty results.
        answer_as_document: Have ``done`` take a structured ``document`` instead
            of a markdown ``answer``. Used when the answer is stored as a
            document (mental-model refresh) so the model never writes the
            markdown that gets persisted.
        llm_output_language: Configured output language. Swaps ``done``'s default
            answer-in-the-question's-language rule for a directive to write in it.
        answer_ready: Offer ``answer_ready``, the stop signal (one ``answer_found``
            bool), for a reflect whose answer the closing step writes.

    Returns:
        List of tool definitions in OpenAI format
    """
    tools = []

    if include_mental_models:
        tools.append(TOOL_SEARCH_MENTAL_MODELS)
        # Search returns snippets; this is how the model gets a page in full.
        tools.append(TOOL_READ_MENTAL_MODELS)
    if include_observations:
        tools.append(TOOL_SEARCH_OBSERVATIONS if include_recall else _without_recall(TOOL_SEARCH_OBSERVATIONS))
    if include_recall:
        tools.append(TOOL_RECALL)

    if include_expand:
        tools.append(TOOL_EXPAND if include_recall else _without_recall(TOOL_EXPAND))
    if answer_ready:
        tools.append(TOOL_ANSWER_READY if include_recall else _without_recall(TOOL_ANSWER_READY))

    # Use directive-aware done tool if directives are present
    if directive_rules:
        done_tool = _build_done_tool_with_directives(directive_rules)
    else:
        done_tool = TOOL_DONE_ANSWER
    if answer_as_document:
        done_tool = _done_tool_for_markdown_document(done_tool)
    if answer_ready:
        done_tool = copy.deepcopy(done_tool)
        form = ""
        if answer_as_document:
            form = ", as a markdown document"
        # Keeps the sufficiency gate: dropping it with the rest of the old description let the
        # closing answer infer a value the evidence did not state (system eval hq-absent-2024).
        done_tool["function"]["description"] = (
            f"Your final answer{form}. Call this only when "
            "you are asked for the answer; until then, call "
            "answer_ready once you have enough." + _DONE_SUFFICIENCY_GATE
        )
    # After the document and answer_ready swaps: those replace the description this appends to.
    if llm_output_language:
        done_tool = _done_tool_for_output_language(done_tool, llm_output_language)
    if not include_recall:
        done_tool = _without_recall(done_tool)
    tools.append(done_tool)

    return tools
