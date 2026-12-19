"""Native tools for station records in one agent session."""

from agent_data import Inventory


def _tool(name, description, required, properties):
    """Return a tool dict from its name and description strings, required property names
    in a list of strings, and a dict mapping property names to JSON Schema objects.
    """
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


_DATASET = {"type": "string", "description": 'Dataset handle. "all" contains every station.'}
TOOLS = [
    _tool(
        "search",
        "Select stations by applying a Python regex to the full field text. "
        "Matching is case-insensitive and dot matches newlines. "
        "List fields are joined with newlines. Returns a dataset handle and count.",
        ["field", "pattern"],
        {
            "dataset": {**_DATASET, "default": "all"},
            "field": {"type": "string", "description": "Station field name."},
            "pattern": {"type": "string", "description": "Python regular expression."},
            "matched": {
                "type": "boolean", "default": True,
                "description": "Keep matches if true and nonmatches if false.",
            },
        },
    ),
    _tool(
        "inspect",
        "Read up to 20 rows from a dataset, including each station ID. "
        "Returns rows, offset, total, and next_offset (null at the end).",
        ["dataset"],
        {
            "dataset": _DATASET,
            "offset": {"type": "integer", "minimum": 0, "default": 0,
                       "description": "Zero-based row offset."},
            "fields": {"type": "array", "items": {"type": "string"},
                       "description": "Station field names to include. Omit for all fields."},
        },
    ),
    _tool(
        "combine",
        "Combine two datasets by station ID. Difference keeps IDs in left absent from right. "
        "Returns a dataset handle and count.",
        ["left", "right", "operation"],
        {
            "left": _DATASET,
            "right": _DATASET,
            "operation": {"type": "string", "enum": ["union", "intersection", "difference"]},
        },
    ),
    _tool("count", "Return the number of stations in a dataset.", ["dataset"], {
        "dataset": _DATASET,
    }),
    _tool(
        "submit",
        "Finish with the final station selection. Supply exactly one of dataset or ids. "
        "Returns the number of distinct submitted stations.",
        [],
        {
            "dataset": _DATASET,
            "ids": {"type": "array", "items": {"type": "string"},
                    "description": "Explicit list of station IDs."},
        },
    ),
]
_PARAMETERS = {tool["name"]: tool["parameters"] for tool in TOOLS}


class StationInventory:
    """Station datasets and final submitted IDs for one agent session."""

    def __init__(self, cards):
        """Initialize from cards, an ordered list of station dictionaries with unique string IDs."""
        self._inventory = Inventory(cards)

    @property
    def submitted(self):
        """Return the unordered set of submitted station ID strings, or None before submission."""
        return self._inventory.submitted

    def execute(self, action):
        """Run action, a dict with a string op and the named inputs defined in TOOLS.

        Return a JSON-ready dict containing a dataset handle and count for search
        or combine, an ordered page and offsets for inspect, or a count for count
        or submit.
        """
        if not isinstance(action, dict):
            raise ValueError("action must be an object")
        op = action.get("op")
        if not isinstance(op, str) or op not in _PARAMETERS:
            raise ValueError("unknown station operation")
        parameters = _PARAMETERS[op]
        arguments = action.keys() - {"op"}
        if arguments - parameters["properties"].keys():
            raise ValueError(f"unexpected arguments for {op}")
        if set(parameters["required"]) - arguments:
            raise ValueError(f"missing required arguments for {op}")
        if op == "search":
            action = {"dataset": "all", **action}
        if op == "inspect" and "fields" in action and not isinstance(action["fields"], list):
            raise ValueError("fields must be a list of station field names")
        return self._inventory.execute(action, None)
