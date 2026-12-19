import re


# Match lexical units that can contain a parenthesis without opening a group.
_NON_GROUP_TOKEN = re.compile(
    r"\\[\s\S]|\[\^?\]?(?:\\[\s\S]|[^\\\]])*\]|"
    r"\(\?\#(?:\\[\s\S]|[^\\)])*\)|\(\?[aiLmsux]+\)"
)


def _has_group(pattern: str, verbose: bool) -> bool:
    """Check a valid Python regex for a group outside escapes and comments.

    Args:
        pattern: A string already accepted by Python's regex compiler.
        verbose: A boolean that indicates whether global verbose mode is on.

    Returns:
        A boolean indicating whether the pattern contains a group.
    """
    index = 0
    while index < len(pattern):
        token = _NON_GROUP_TOKEN.match(pattern, index)
        if token:
            index = token.end()
        elif verbose and pattern[index] == "#":
            end = pattern.find("\n", index)
            index = len(pattern) if end == -1 else end + 1
        elif pattern[index] == "(":
            return True
        else:
            index += 1
    return False


def evaluate(cards: list[dict], query: dict) -> dict[str, list[str]]:
    """Select cards whose requested field matches a Python regular expression.

    Args:
        cards: A list of card dictionaries in input order. Each card has
            strings "name", "user", and "software", a list of strings
            "hardware", and a boolean "expected" used as metadata.
        query: A dictionary with exactly two keys. "field" is a string equal
            to "name", "user", "hardware", or "software". "pattern" is a
            nonempty Python regex string containing at least one group.
            Search runs over the entire field, with hardware entries joined
            by newlines. Ignore-case and dot-all are enabled by default.

    Returns:
        A dictionary with one key, "selected", and a list of matching card
        names (strings) in their original input order.

    Raises:
        ValueError: The query structure, field, or pattern is invalid.
    """
    if not isinstance(query, dict) or query.keys() != {"field", "pattern"}:
        raise ValueError("query must contain field and pattern")

    field = query["field"]
    pattern = query["pattern"]
    if not isinstance(field, str) or field not in ("name", "user", "hardware", "software"):
        raise ValueError("field must be name, user, hardware, or software")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("pattern must be a nonempty string")

    try:
        regex = re.compile(pattern, re.IGNORECASE | re.DOTALL)
    except (re.error, OverflowError, RecursionError) as exc:
        raise ValueError(f"invalid regex pattern: {exc}") from exc

    if not _has_group(pattern, bool(regex.flags & re.VERBOSE)):
        raise ValueError("pattern must contain at least one regex group")

    selected = []
    for card in cards:
        value = card[field]
        if field == "hardware":
            value = "\n".join(value)
        if regex.search(value) is not None:
            selected.append(card["name"])
    return {"selected": selected}


def evaluate_matched(cards: list[dict], query: dict) -> dict[str, list[str]]:
    """Select cards according to whether their entire field has a regex match.

    Args:
        cards: A list of card dictionaries in input order. Each card has
            string fields "name", "user", and "software", a list of strings
            "hardware", and a boolean "expected" used as metadata.
        query: A dictionary with exactly three keys. "field" is one of the
            strings "name", "user", "hardware", or "software". "pattern" is
            a nonempty Python regex string containing at least one group.
            Search uses ignore-case and dot-all and joins hardware entries
            with newlines. "matched" is a bool that selects cards with a
            match when true and cards without a match when false.

    Returns:
        A dictionary with one key, "selected", whose value is a list of card
        names (strings) in input order, including repeated names.

    Raises:
        ValueError: The query structure or any of its values is invalid.
    """
    if not isinstance(query, dict) or query.keys() != {"field", "pattern", "matched"}:
        raise ValueError("query must contain field, pattern, and matched")

    matched = query["matched"]
    if type(matched) is not bool:
        raise ValueError("matched must be a boolean")

    regex_query = {"field": query["field"], "pattern": query["pattern"]}
    if matched or not cards:
        return evaluate(cards, regex_query)

    # Evaluate each card separately so repeated names can have different matches.
    return {
        "selected": [
            card["name"] for card in cards if not evaluate([card], regex_query)["selected"]
        ]
    }
