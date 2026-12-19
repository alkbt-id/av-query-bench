"""Apply the compact inspection contract to a native benchmark request."""
from copy import deepcopy

RULE = (
    "Base each inclusion on what the full value denotes. Exclude related items "
    "that do not themselves meet the requested criterion. Check the entire "
    "list for omissions and false inclusions."
)
PAGE_LIMIT = "up to 256 rows per page for a dataset with a single text column, otherwise 20"


def adapt(body):
    """body (dict) is a local, OpenRouter, Anthropic, or OpenAI request with
    one leading system instruction and an optional ordered native tools list.
    Return a deep copy with the compact system and inspect instructions.
    """
    result = deepcopy(body)
    if "system" in result:
        system, key = result, "system"
    elif "instructions" in result:
        system, key = result, "instructions"
    else:
        system, key = result["messages"][0], "content"
    content = system[key].replace("up to 20 rows per page", PAGE_LIMIT)
    prefix, marker, suffix = content.partition("During execution")
    if not marker:
        raise ValueError("Missing execution instruction boundary")
    system[key] = prefix + RULE + " " + marker + suffix

    for wrapper in result.get("tools", ()):
        tool = wrapper.get("function", wrapper)
        if tool["name"] == "inspect":
            tool["description"] = tool["description"].replace(
                "Read up to 20 rows from a dataset.",
                "Read " + PAGE_LIMIT + ".",
            )
    return result
