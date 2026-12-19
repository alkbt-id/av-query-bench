"""Add field-vocabulary guidance to the compact benchmark prompt."""
from compact_prompt import adapt as compact_adapt

RULE = (
    "To review a field’s vocabulary use query with distinct and fields, then "
    "inspect that result starting at offset 0. For an array, distinct returns "
    "its individual values. Selecting the field alone keeps one array per "
    "record. Use exact observed values for category membership."
)


def adapt(body):
    """body (dict) is a native provider request with a system instruction.
    Return a copied compact request with the vocabulary guidance inserted.
    """
    result = compact_adapt(body)
    if "system" in result:
        system, key = result, "system"
    elif "instructions" in result:
        system, key = result, "instructions"
    else:
        system, key = result["messages"][0], "content"
    prefix, marker, suffix = system[key].partition("During execution")
    system[key] = prefix + RULE + " " + marker + suffix
    return result
