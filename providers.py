"""Build benchmark requests and normalize responses from each provider."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import http.client
import json
import os

from common import MATCH_TOOL, QUESTIONS, SYSTEM


class ThinkingUnsupported(RuntimeError):
    """Ollama explicitly rejected the requested thinking mode."""


class ToolsUnsupported(RuntimeError):
    """Ollama explicitly rejected native tool calling."""


class RateLimited(RuntimeError):
    """A provider returned HTTP 429."""

    def __init__(self, message, retry_after=None):
        """message is an error string. retry_after is seconds (int, float) or None."""
        super().__init__(message)
        self.retry_after = retry_after


def _retry_after(header):
    """Convert a Retry-After header string or None into seconds or None."""
    if not header:
        return None
    value = header.strip()
    try:
        if value.isascii() and value.isdecimal():
            return int(value)
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())
    except (ValueError, OverflowError):
        return None


def json_request(body):
    """body is an Ollama chat request dict. Return a new request for search arguments as JSON."""
    tool = MATCH_TOOL["function"]
    schema = tool["parameters"]
    intro = SYSTEM.split("To complete the task,")[0]
    instruction = (intro + tool["description"] +
                   "\nReturn only one JSON object containing the arguments for search. "
                   "Use this JSON schema:\n" + json.dumps(schema, ensure_ascii=False))
    result = dict(body, format=schema, messages=[dict(role="system", content=instruction),
                                                body["messages"][-1]])
    result.pop("tools", None)
    return result


CLOUD = {
    "openai": ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"],
    "anthropic": ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"],
    "hf": ["Qwen/Qwen3.5-397B-A17B:deepinfra", "Qwen/Qwen3.8-2.4T-A95B:modal",
           "openai/gpt-oss-120b:deepinfra", "deepseek-ai/DeepSeek-V3.2:deepinfra"],
}
KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "hf": "HF_API_KEY"}
ENDPOINTS = {
    "openrouter": ("openrouter.ai", "/api/v1/chat/completions"),
    "openai": ("api.openai.com", "/v1/responses"),
    "anthropic": ("api.anthropic.com", "/v1/messages"),
    "hf": ("router.huggingface.co", "/v1/chat/completions"),
    "ollama": ("127.0.0.1:11434", "/api/chat"),
}


def payload(provider, model, target):
    """provider is an endpoint name (str), model a model ID (str), and target a bool
    selecting the question about workstations with (True) or without (False) antivirus.

    Returns the JSON-ready provider request dict. It contains the question,
    inventory schema, tool definition and provider settings.
    """
    question = {"role": "user", "content": QUESTIONS[int(target)]}
    system = {"role": "system", "content": SYSTEM}
    tool = MATCH_TOOL["function"]
    if provider == "anthropic":
        return dict(model=model, system=SYSTEM, messages=[question], max_tokens=128000,
                    thinking={"type": "adaptive", "display": "summarized"},
                    output_config={"effort": "medium"},
                    tools=[dict(name=tool["name"], description=tool["description"],
                                input_schema=tool["parameters"])])
    if provider == "openai":
        return dict(model=model, instructions=SYSTEM, input=[question], store=False,
                    reasoning={"effort": "medium"},
                    tools=[dict(type="function", strict=False, **tool)])
    if provider == "hf":
        body = dict(model=model, temperature=0, stream=False, tools=[MATCH_TOOL],
                    messages=[system, question])
        if model != CLOUD["hf"][1]:
            body["seed"] = 42
        if model in CLOUD["hf"][1:3]:
            body["reasoning_effort"] = "medium"
        else:
            body["reasoning"] = {"enabled": True, "exclude": False}
        return body
    if provider == "ollama":
        return dict(model=model, stream=False, shift=False, keep_alive="0s",
                    options=dict(temperature=0.0, seed=42, num_predict=-1),
                    think="medium" if model.startswith("gpt-oss:") else True,
                    messages=[system, question], tools=[MATCH_TOOL])
    raise ValueError("Unknown provider.")


def _request(provider, body=None):
    """provider is an endpoint name (str). body is a JSON-ready inference dict
    or None for Ollama discovery. Returns the decoded response object (dict).
    """
    host, path = ENDPOINTS[provider]
    headers = {}
    if provider in KEYS or provider == "openrouter":
        key_name = "OPEN_ROUTER_API_KEY" if provider == "openrouter" else KEYS[provider]
        key = os.environ.get(key_name)
        if not key or not key.isascii() or any(not char.isprintable() or char.isspace() for char in key):
            raise RuntimeError(f"Missing or invalid {key_name}.")
        if provider == "anthropic":
            headers = {"x-api-key": key, "anthropic-version": "2026-10-21"}
        else:
            headers = {"Authorization": f"Bearer {key}"}
    data = None
    if body is None:
        method, path = "GET", "/api/tags"
    else:
        method = "POST"
        if provider == "ollama" and set(body) == {"model", "verbose"}:
            path = "/api/show"
        headers["Content-Type"] = "application/json"
        data = json.dumps(body, allow_nan=False).encode("utf-8")
    connection_type = http.client.HTTPConnection if provider == "ollama" else http.client.HTTPSConnection
    connection = connection_type(host, timeout=None)
    try:
        connection.request(method, path, body=data, headers=headers)
        with connection.getresponse() as response:
            if not 200 <= response.status < 300:
                if response.status == 429:
                    raise RateLimited(f"{provider} HTTP 429.", _retry_after(response.getheader("Retry-After")))
                if provider == "ollama" and response.status == 400:
                    raw_error = response.read(16384)
                    for feature, label in ((b"thinking", "нет рассуждений"), (b"tools", "нет поддержки tools")):
                        if b"does not support " + feature in raw_error:
                            if feature == b"thinking":
                                raise ThinkingUnsupported("HTTP 400 · нет рассуждений")
                            raise ToolsUnsupported(f"HTTP 400 · {label}")
                raise RuntimeError(f"{provider} HTTP {response.status}.")
            raw = response.read()
    except (OSError, http.client.HTTPException, ValueError):
        raise RuntimeError(f"{provider} transport error.") from None
    finally:
        connection.close()
    try:
        decoded = json.loads(raw)
    except (ValueError, RecursionError):
        raise RuntimeError(f"{provider} returned invalid JSON.") from None
    if not isinstance(decoded, dict) or decoded.get("error"):
        raise RuntimeError(f"{provider} returned an API error.")
    return decoded


def _is_remote(model, record):
    """model is a tag string and record an Ollama /api/tags model dict.
    Returns True when the name or metadata identifies a remotely hosted model.
    """
    return (model.lower().endswith(("-cloud", ":cloud"))
            or bool(record.get("remote_host") or record.get("remote_model"))
            or record.get("size") == 0)


def discover(with_counts=False):
    """with_counts (bool) requests fresh model metadata for each local tag.
    Returns locally installed Ollama models as a list of dicts with model
    (nonempty str) and details (metadata dict), in catalog order.
    """
    models = _request("ollama").get("models")
    if not isinstance(models, list):
        raise RuntimeError("Ollama returned an invalid model catalog.")
    installed = []
    for record in models:
        if not isinstance(record, dict):
            continue
        model = record.get("model") or record.get("name")
        if isinstance(model, str) and model and not _is_remote(model, record):
            details = record.get("details")
            details = dict(details) if isinstance(details, dict) else {}
            if with_counts:
                try:
                    info = _request("ollama", {"model": model, "verbose": False})
                except RuntimeError:
                    info = {}
                extra = info.get("details")
                if isinstance(extra, dict):
                    for key in ("parameter_size", "quantization_level", "format", "runner"):
                        if extra.get(key):
                            details[key] = extra[key]
                meta = info.get("model_info")
                if isinstance(meta, dict):
                    count = meta.get("general.parameter_count")
                    if type(count) is int and count > 0:
                        details["parameter_count"] = count
            installed.append(dict(model=model, details=details))
    return installed


def _call(name, arguments):
    """name is a tool name (str or None). arguments is a JSON object or encoded
    string. Returns one replay tool-call dict with object arguments or None.
    """
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, RecursionError):
            arguments = None
    return dict(function=dict(name=name, arguments=arguments if isinstance(arguments, dict) else None))


def _usage(raw):
    """raw is a usage dict. Returns integer token counts and nested token-count
    dictionaries, excluding other response metadata.
    """
    usage = {}
    for key, value in raw.items():
        if key.endswith("_tokens") and type(value) is int:
            usage[key] = value
        elif key.endswith("_tokens_details") and isinstance(value, dict):
            usage[key] = {k: v for k, v in value.items() if k.endswith("_tokens") and type(v) is int}
    return usage


def _normalize(provider, raw):
    """provider is an endpoint name (str). raw is its decoded response dict.
    Returns a replay response dict with tool calls, stop reason, a thinking
    marker and token counts.
    """
    usage = _usage(raw.get("usage") or {})
    calls = []
    if provider == "anthropic":
        stop = raw.get("stop_reason")
        done = "stop" if stop in ("tool_use", "end_turn") else "interrupted"
        items = raw.get("content", [])
        thought = bool(usage.get("output_tokens_details", {}).get("thinking_tokens", 0) > 0) or any(
            i.get("type") in ("thinking", "redacted_thinking")
            and any(i.get(key) for key in ("thinking", "signature", "data")) for i in items
        )
        calls = [_call(i.get("name"), i.get("input")) for i in items if i.get("type") == "tool_use"]
    elif provider == "openai":
        stop = raw.get("status")
        done = "stop" if stop == "completed" else "interrupted"
        stop = (raw.get("incomplete_details") or {}).get("reason") or stop
        items = raw.get("output", [])
        thought = bool(usage.get("output_tokens_details", {}).get("reasoning_tokens")) or any(
            i.get("type") == "reasoning" and (i.get("summary") or i.get("content")) for i in items
        )
        calls = [_call(i.get("name"), i.get("arguments")) for i in items if i.get("type") == "function_call"]
    else:
        if provider == "hf":
            choice = raw["choices"][0]
            stop = choice.get("finish_reason")
            message = choice["message"]
            done = "stop" if stop == "tool_calls" else stop
            if done not in ("stop", "length"):
                done = "interrupted"
        else:
            stop = raw.get("done_reason")
            done = stop if stop in ("stop", "length") else "interrupted"
            message = raw["message"]
            usage = {name: raw[key] for name, key in (("input_tokens", "prompt_eval_count"),
                     ("output_tokens", "eval_count")) if type(raw.get(key)) is int}
        thought = any(isinstance(message.get(key), str) and message[key].strip()
                      for key in ("thinking", "reasoning", "reasoning_content"))
        thought = thought or any(isinstance(item, dict)
                                and any(isinstance(item.get(key), str) and item[key].strip()
                                        for key in ("text", "summary", "data"))
                                for item in message.get("reasoning_details") or [])
        thought = thought or bool(usage.get("completion_tokens_details", {}).get("reasoning_tokens"))
        calls = [_call(call["function"].get("name"), call["function"].get("arguments"))
                 for call in message.get("tool_calls") or []]
    return dict(model=raw.get("model"), done_reason=done, finish_detail=stop, usage=usage,
                message=dict(thinking="present" if thought else "", tool_calls=calls))


def send(provider, body):
    """provider is an endpoint name (str) and body a JSON-ready request dict.
    Returns a normalized response dict for offline replay. Raises RuntimeError
    for transport, API or malformed response failures.
    """
    if provider not in ENDPOINTS or not isinstance(body, dict):
        raise ValueError("Expected a supported provider and a request object.")
    answer = _request(provider, body)
    try:
        if provider == "ollama" and "format" in body and "tools" not in body:
            message = answer["message"]
            arguments = _call("search", message.get("content"))
            message["tool_calls"] = [arguments] if not message.get("tool_calls") else []
        return _normalize(provider, answer)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError):
        raise RuntimeError(f"{provider} returned an invalid response structure.") from None
