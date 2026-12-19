"""Request a plain-text answer with the benchmark's provider settings."""

from time import monotonic

import providers


CLOUD_MODELS = {"openai": "gpt-6.1-terra", "anthropic": "claude-haiku-5-5"}


def _answer_parts(provider, response):
    """Read text blocks and token counts from a complete provider response.

    provider is a provider name (str). response is the decoded response object
    (dict). Returns (parts, usage), where parts is a list of text strings in
    response order and usage is a dict with input_tokens and output_tokens.
    """
    if provider == "ollama":
        if response["done_reason"] != "stop":
            raise RuntimeError("Ollama did not complete the answer.")
        return [response["message"]["content"]], {
            "input_tokens": response.get("prompt_eval_count"),
            "output_tokens": response.get("eval_count"),
        }

    if provider == "anthropic":
        if response["stop_reason"] not in ("end_turn", "stop_sequence"):
            raise RuntimeError("Anthropic did not complete the answer.")
        parts = [block["text"] for block in response["content"] if block["type"] == "text"]
    else:
        if response["status"] != "completed":
            raise RuntimeError("OpenAI did not complete the answer.")
        parts = [
            block["text"]
            for item in response["output"] if item["type"] == "message" and item["role"] == "assistant"
            for block in item["content"] if block["type"] == "output_text"
        ]
    return parts, response.get("usage") or {}


def ask(provider, model, system, prompt):
    """Request an assistant answer for one prompt.

    Args:
        provider (str): Endpoint name: ollama, anthropic or openai.
        model (str): Ollama model tag or the allowed cloud model ID for provider.
        system (str): System instructions for this request.
        prompt (str): User message for this request.

    Returns:
        tuple[str, dict]: Final assistant text followed by a dictionary with
        input_tokens and output_tokens (int or None), think_requested (bool
        indicating whether thinking was requested on the successful attempt),
        and seconds (float elapsed across the initial call and any fallback).

    Raises:
        ValueError: The provider or model is outside the allowed set.
        RuntimeError: The request fails or returns incomplete or invalid text.
    """
    if provider == "ollama":
        if not model or providers._is_remote(model, {}):
            raise ValueError("Expected a local Ollama model tag.")
    elif provider not in CLOUD_MODELS or model != CLOUD_MODELS[provider]:
        raise ValueError("Unsupported provider and model pair.")

    body = providers.payload(provider, model, False)
    body.pop("tools")
    question = {"role": "user", "content": prompt}
    if provider == "openai":
        body.update(instructions=system, input=[question])
    elif provider == "anthropic":
        body.update(system=system, messages=[question])
    else:
        body.update(keep_alive="5m", messages=[{"role": "system", "content": system}, question])

    started = monotonic()
    think_requested = True
    try:
        response = providers._request(provider, body)
    except providers.ThinkingUnsupported:
        if provider != "ollama":
            raise
        fallback_body = dict(body)
        fallback_body.pop("think")
        think_requested = False
        response = providers._request(provider, fallback_body)
    seconds = monotonic() - started

    try:
        parts, usage = _answer_parts(provider, response)
        answer = "".join(parts)
        counts = {key: usage.get(key) for key in ("input_tokens", "output_tokens")}
    except (AttributeError, KeyError, TypeError):
        raise RuntimeError(f"{provider} returned an invalid response structure.") from None
    if not answer.strip():
        raise RuntimeError(f"{provider} returned no assistant text.")
    return answer, dict(counts, think_requested=think_requested, seconds=seconds)
