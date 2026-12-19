"""Native tool schemas for querying, inspecting, and submitting datasets."""
from copy import deepcopy
from common import SYSTEM

TEXT_INVENTORY = SYSTEM.split("To complete")[0]
ARRAY_INVENTORY = """You are working with inventory records for Windows workstations.
name is the workstation name, user is the user, and hardware lists equipment.
software is an array of strings listing only third-party software.
Each element is one installed application's name as registered in Windows.
The array excludes Windows components.
Example value of the software field on one workstation:
["Mozilla Firefox", "Mozilla Thunderbird", "7-Zip"]

"""

_DATASET = {"type": "string", "description": 'Dataset handle. "all" is the original dataset.'}
_FIELDS = {"type": "array", "items": {"type": "string"}}

_LEGACY_STEP = {
    "type": "object",
    "required": ["op"],
    "additionalProperties": False,
    "properties": {
        "op": {
            "type": "string",
            "enum": [
                "split", "expand", "select", "distinct", "filter", "lower",
                "trim", "union", "intersect", "difference",
            ],
            "description": (
                "Operation to apply to the current rows. Supply only the arguments "
                "listed for the operation. split requires field and separator and replaces "
                "the string with an array in the same field. expand requires field and "
                "emits one row per array element, replacing the array in that field. "
                "select requires fields and retains only those fields. distinct takes "
                "no arguments and removes duplicate whole rows. filter requires field, "
                "test, and value and accepts optional negate. lower and trim each require "
                "field and lowercase or strip leading and trailing whitespace from its "
                "string values in place. union, intersect, and difference each require "
                "dataset with the same fields as the current rows and compare whole rows. "
                "union keeps rows from either side, intersect keeps rows present in both, "
                "and difference keeps current rows absent from the supplied dataset."
            ),
        },
        "field": {"type": "string", "description": "Name of the field to operate on."},
        "separator": {
            "type": "string",
            "minLength": 1,
            "description": "Literal nonempty separator for split.",
        },
        "fields": {**_FIELDS, "description": "Ordered field names to retain for select."},
        "test": {
            "type": "string",
            "enum": ["equals", "contains", "in", "matches"],
            "description": (
                "Filter a string field by exact equality, substring containment, "
                "membership in the supplied array, or Python regex search. Regex matching "
                "uses IGNORECASE and DOTALL. Other comparisons are case-sensitive."
            ),
        },
        "value": {
            "anyOf": [{"type": "string"}, _FIELDS],
            "description": "Array of strings for in. String for equals, contains, and matches.",
        },
        "negate": {
            "type": "boolean",
            "default": False,
            "description": "Invert the filter result when true.",
        },
        "dataset": {**_DATASET, "description": "Right-hand dataset handle for a set operation."},
    },
}


_STEP = deepcopy(_LEGACY_STEP)
_OP = _STEP["properties"]["op"]
_OP["description"] = _OP["description"].replace(
    "distinct takes no arguments and removes duplicate whole rows.",
    "distinct requires fields and returns only those fields, one row per unique combination of their values.",
)
_STEP["properties"]["fields"].update(
    minItems=1, uniqueItems=True,
    description="Required for select and distinct. List the columns to keep in output order.",
)
_STEP["anyOf"] = [
    {"properties": {"op": {"enum": ["select", "distinct"]}}, "required": ["fields"]},
    {"properties": {"op": {"enum": [op for op in _OP["enum"] if op not in ("select", "distinct")]}}},
]


def text_request(body):
    """body is a nested-function request dict with a leading system message.
    Return an independent copy using the archived text inventory description.
    """
    result = deepcopy(body)
    system = result["messages"][0]
    if system["content"].startswith(ARRAY_INVENTORY):
        system["content"] = TEXT_INVENTORY + system["content"][len(ARRAY_INVENTORY):]
    elif not system["content"].startswith(TEXT_INVENTORY):
        raise ValueError("Unexpected inventory instructions")
    return result


def legacy_request(body):
    """body is a native request dict with nested function tools.
    Return a deep copy using the historical query schema for frozen controls.
    """
    result = text_request(body)
    for tool in result["tools"]:
        fn = tool["function"]
        if fn["name"] == "query":
            steps = fn["parameters"]["properties"]["steps"]
            if steps["items"] not in (_STEP, _LEGACY_STEP):
                raise ValueError("Unexpected query schema")
            steps["items"] = deepcopy(_LEGACY_STEP)
    return result


def element_request(body):
    """Return a copy of a native request with the array-aware distinct description.

    body is a request dict whose tools list contains nested function schemas.
    The returned dict has the same structure and order. Only the description
    of the query operation changes.
    """
    result = deepcopy(body)
    query, = (tool["function"] for tool in result["tools"]
              if tool["function"]["name"] == "query")
    operation = query["parameters"]["properties"]["steps"]["items"]["properties"]["op"]
    sentence = "distinct requires fields and returns only those fields, one row per unique combination of their values."
    addition = (
        " For array fields, distinct returns individual elements. "
        "Multiple array fields produce combinations within each input row."
    )
    if operation["description"].count(sentence) != 1:
        raise ValueError("Unexpected query operation description")
    operation["description"] = operation["description"].replace(sentence, sentence + addition)
    return result


def array_request(body):
    """Copy a native request for the contract that operates directly on arrays.

    body is a request dict with a leading system message and a list of nested
    function schemas. The result preserves the request structure and omits
    expand from the tool inventory and the query schema.
    """
    result = element_request(body)
    system = result["messages"][0]
    system["content"] = system["content"].replace(", expand", "")
    query, = (tool["function"] for tool in result["tools"]
              if tool["function"]["name"] == "query")
    step = query["parameters"]["properties"]["steps"]["items"]
    operation = step["properties"]["op"]
    operation["enum"].remove("expand")
    for condition in step["anyOf"]:
        allowed = condition["properties"]["op"]["enum"]
        if "expand" in allowed:
            allowed.remove("expand")
    operation["description"] = operation["description"].replace(
        "split requires field and separator and replaces "
        "the string with an array in the same field. expand requires field and "
        "emits one row per array element, replacing the array in that field.",
        "split requires field and separator, accepts only a text field, "
        "and replaces its text with an array in the same field.",
    ).replace(
        "test, and value and accepts optional negate. lower and trim each require "
        "field and lowercase or strip leading and trailing whitespace from its "
        "string values in place.",
        "test, and value and accepts optional negate. filter keeps the whole row. "
        "For an array, a row matches if any element matches. An empty array never "
        "matches. Apply negate after checking whether the row matches. lower and "
        "trim require field and apply lowercase or whitespace trimming in place "
        "to text or to each element of an array.",
    )
    step["properties"]["test"]["description"] = (
        "Test text by exact equality, substring containment, membership in the "
        "supplied array, or Python regex search. For an array field, test each "
        "element and match when any element matches. Empty arrays do not match. "
        "Regex uses IGNORECASE and DOTALL. Other comparisons are case-sensitive."
    )
    step["properties"]["negate"]["description"] = (
        "Invert the row match after evaluating the test, including for empty arrays."
    )
    return result


def _tool(name, description, required, properties):
    """Return a native tool schema as a dict.

    name and description are strings. required is a list of required argument
    names. properties maps each argument name to a JSON Schema dict.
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


TOOLS = [
    _tool(
        "query",
        "Apply the steps in order. Returns dataset (handle), count (row count), "
        "and fields (ordered field names).",
        ["steps"],
        {
            "dataset": {**_DATASET, "default": "all"},
            "steps": {
                "type": "array",
                "minItems": 1,
                "maxItems": 12,
                "items": _STEP,
                "description": "Ordered list of operations, applied from first to last.",
            },
        },
    ),
    _tool(
        "inspect",
        "Read up to 20 rows from a dataset. Returns rows in dataset order, offset, "
        "total, and next_offset (null at the end).",
        ["dataset"],
        {
            "dataset": _DATASET,
            "offset": {
                "type": "integer",
                "minimum": 0,
                "default": 0,
                "description": "Zero-based offset of the first row to read.",
            },
            "fields": {**_FIELDS, "description": "Field names to read. Omit for all fields."},
        },
    ),
    _tool(
        "submit",
        "Submit a final dataset. Its rows must retain the original id field and values.",
        ["dataset"],
        {"dataset": _DATASET},
    ),
]
