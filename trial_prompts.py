"""Candidate planning instructions for the OpenRouter prompt trials."""

import json

from pipeline_schema import TOOLS

_TOOL_INVENTORY = (
    "Available tools: query (split, expand, select, distinct, filter, lower, trim, "
    "union, intersect, difference), inspect (up to 20 rows per page), submit (final dataset).\n"
)

_TOOL_DEFINITIONS = "Available tool definitions:\n" + json.dumps(
    [dict(type="function", function=tool) for tool in TOOLS],
    ensure_ascii=False,
    separators=(",", ":"),
) + "\n"

_PLAIN = (
    "Write a complete plan in plain text before taking any action. Explain how you will "
    "verify coverage of the entire dataset using only the available tools. Do not simulate "
    "tool calls. Before filtering, establish the full range of values in the relevant fields. "
    "A sample is insufficient. Verify your selection against the data."
)

_FINISH = _PLAIN.removesuffix("Verify your selection against the data.") + (
    "A dataset containing just the requested record IDs is a complete result. "
    "During execution, use only tool calls. Once the result is ready, call submit "
    "immediately without recomputing it or writing a report."
)

_COMPACT = (
    "Plan in at most four short lines of plain text. Before filtering, review every "
    "different value in the relevant fields across the entire dataset. A sample is "
    "insufficient. During execution combine operations into as few queries as possible. "
    "Submit the first complete set of matching IDs immediately. Do not double-check or explain it."
)

_NEUTRAL = (
    "Write a short plain-text plan using the available operations. Before filtering, "
    "review every different value in the relevant fields across the entire dataset. "
    "For arrays, consider individual elements. During execution, use only tool calls. "
    "A set of record IDs is a complete answer. Submit it immediately once computed."
)

_PAGES = _NEUTRAL.replace(
    "For arrays, consider individual elements.",
    "For arrays, consider individual elements. If results are paginated, continue until no pages remain.",
)

_OBSERVED = (
    "Plan briefly in plain text. Do not propose any concrete filter values or examples in "
    "your plan. Only values returned by tools during this task may be used as filter values. "
    "Before filtering, review the complete set of different values in each relevant field "
    "across all records, treating array elements individually. During execution use only "
    "native tool calls and immediately submit the resulting IDs."
)

_EACH = _OBSERVED + (
    " Read every page before filtering. Evaluate each observed value independently "
    "against the exact user request. Check for both incorrect inclusions and omissions "
    "before applying your filter."
)

_EVIDENCE = (
    "Write a complete plan in plain text without calling tools. Explain how you will discover "
    "and review every different value in the relevant fields across all records before "
    "choosing selection criteria. Use prior knowledge only to interpret observed values. "
    "Verify the final selection against the data."
)

# Keys are trial names. Values are complete system-prompt suffixes, with any tool
# inventory already included. Each value is appended as a single string.
PROMPTS: dict[str, str] = {
    "plain": _PLAIN,
    "schema": _TOOL_DEFINITIONS + _PLAIN,
    "schema-evidence": _TOOL_DEFINITIONS + _EVIDENCE,
    "inventory": _TOOL_INVENTORY + _PLAIN,
    "finish": _TOOL_INVENTORY + _FINISH,
    "schema-finish": _TOOL_DEFINITIONS + _FINISH,
    "compact": _TOOL_INVENTORY + _COMPACT,
    "compact-schema": _TOOL_DEFINITIONS + _COMPACT,
    "compact-repeat": _TOOL_INVENTORY + _COMPACT,
    "neutral": _TOOL_INVENTORY + _NEUTRAL,
    "neutral-schema": _TOOL_DEFINITIONS + _NEUTRAL,
    "pages": _TOOL_INVENTORY + _PAGES,
    "observed": _TOOL_INVENTORY + _OBSERVED,
    "each": _TOOL_INVENTORY + _EACH,
    "each-schema": _TOOL_DEFINITIONS + _EACH,
    "observed-schema": _TOOL_DEFINITIONS + _OBSERVED,
    "observed-pages": _TOOL_INVENTORY + _OBSERVED + (
        " Read every page of the value set before filtering. "
        "Combine operations in a single query whenever possible."
    ),
    "evidence": _TOOL_INVENTORY + _EVIDENCE,
    "coverage": _TOOL_INVENTORY + _EVIDENCE + (
        " For each step name the tool and operations, the output fields, and how you will "
        "know you have reached the end. Keep original record identifiers available for "
        "the final result."
    ),
}
