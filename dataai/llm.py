"""Local Ollama inference client for DataAI."""

import threading
import time
from dataclasses import dataclass
from typing import Any

import requests

from config import (
    OLLAMA_BASE_URL,
    OLLAMA_CONTEXT_SIZE,
    OLLAMA_MAX_TOKENS,
    OLLAMA_MODEL,
    OLLAMA_TEMPERATURE,
    OLLAMA_TIMEOUT,
)


# --------------------------------------------------
# Local inference concurrency control
# --------------------------------------------------

_INFERENCE_LOCK = threading.Lock()


# --------------------------------------------------
# LLM exceptions
# --------------------------------------------------

class LLMError(RuntimeError):
    """Base exception for local language model errors."""


class LLMConnectionError(LLMError):
    """Raised when Ollama cannot be reached."""


class LLMTimeoutError(LLMError):
    """Raised when inference exceeds the configured timeout."""


class LLMResponseError(LLMError):
    """Raised when Ollama returns an invalid response."""


class LLMBusyError(LLMError):
    """Raised when another local inference request is active."""


# --------------------------------------------------
# Structured inference result
# --------------------------------------------------

@dataclass(frozen=True)
class LLMResponse:
    """Represent a completed local inference request."""

    content: str
    model: str
    prompt_tokens: int
    generated_tokens: int
    total_tokens: int
    inference_time_ms: float
    model_load_time_ms: float
    tokens_per_second: float
    finish_reason: str

    def metrics(self) -> dict:
        """Return JSON-compatible execution metrics."""

        return {
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "total_tokens": self.total_tokens,
            "inference_time_ms": self.inference_time_ms,
            "model_load_time_ms": self.model_load_time_ms,
            "tokens_per_second": self.tokens_per_second,
            "finish_reason": self.finish_reason,
        }


# --------------------------------------------------
# Ollama communication
# --------------------------------------------------

def _request_ollama(
    method: str,
    endpoint: str,
    payload: dict | None = None,
    timeout: int = OLLAMA_TIMEOUT,
) -> dict:
    """Send an HTTP request to the configured local Ollama API."""

    url = f"{OLLAMA_BASE_URL.rstrip('/')}/{endpoint.lstrip('/')}"

    try:
        with requests.Session() as session:

            # Avoid routing local dataset metadata through
            # environment-configured HTTP proxies.
            session.trust_env = False

            response = session.request(
                method=method,
                url=url,
                json=payload,
                timeout=(5, timeout),
                allow_redirects=False,
            )

    except requests.exceptions.Timeout as exc:
        raise LLMTimeoutError(
            "The local Ollama request timed out."
        ) from exc

    except requests.exceptions.ConnectionError as exc:
        raise LLMConnectionError(
            "Unable to connect to Ollama. "
            "Make sure Ollama is running locally."
        ) from exc

    except requests.exceptions.RequestException as exc:
        raise LLMConnectionError(
            "The local Ollama request failed."
        ) from exc

    try:
        data = response.json()

    except ValueError as exc:
        raise LLMResponseError(
            "Ollama returned an invalid JSON response."
        ) from exc

    if not isinstance(data, dict):
        raise LLMResponseError(
            "Ollama returned an unexpected response structure."
        )

    if response.status_code != 200:

        error_message = str(
            data.get("error", "Unknown Ollama error.")
        )

        raise LLMResponseError(
            f"Ollama returned HTTP {response.status_code}: "
            f"{error_message[:300]}"
        )

    if data.get("error"):
        raise LLMResponseError(
            f"Ollama error: {str(data['error'])[:300]}"
        )

    return data


# --------------------------------------------------
# Model availability
# --------------------------------------------------

def list_models() -> list[str]:
    """Return all available local Ollama model names."""

    data = _request_ollama(
        method="GET",
        endpoint="/api/tags",
        timeout=10,
    )

    models = data.get("models")

    if not isinstance(models, list):
        raise LLMResponseError(
            "Ollama returned an invalid model list."
        )

    return [
        model["name"]
        for model in models
        if isinstance(model, dict)
        and isinstance(model.get("name"), str)
    ]


def check_ollama() -> dict:
    """Check local Ollama connectivity and model availability."""

    models = list_models()

    return {
        "available": True,
        "model": OLLAMA_MODEL,
        "model_available": OLLAMA_MODEL in models,
        "installed_models": models,
    }


# --------------------------------------------------
# Metrics processing
# --------------------------------------------------

def _read_metric(
    data: dict,
    key: str,
) -> int:
    """Read a non-negative integer metric from Ollama."""

    value = data.get(key, 0)

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
    ):
        return 0

    return value


# --------------------------------------------------
# Response processing
# --------------------------------------------------

def _parse_ollama_response(
    data: dict,
    elapsed_ms: float,
) -> LLMResponse:
    """Validate an Ollama response and extract inference metrics."""

    if data.get("done") is not True:
        raise LLMResponseError(
            "Ollama returned an incomplete response."
        )

    finish_reason = data.get("done_reason", "unknown")

    if finish_reason == "length":
        raise LLMResponseError(
            "The model reached its output token limit "
            "before completing the response."
        )

    message = data.get("message")

    if not isinstance(message, dict):
        raise LLMResponseError(
            "Ollama response does not contain a valid message."
        )

    content = message.get("content")

    if not isinstance(content, str) or not content.strip():
        raise LLMResponseError(
            "The language model returned an empty response."
        )

    prompt_tokens = _read_metric(
        data,
        "prompt_eval_count",
    )

    generated_tokens = _read_metric(
        data,
        "eval_count",
    )

    evaluation_duration = _read_metric(
        data,
        "eval_duration",
    )

    load_duration = _read_metric(
        data,
        "load_duration",
    )

    if evaluation_duration > 0:

        tokens_per_second = (
            generated_tokens
            / (evaluation_duration / 1_000_000_000)
        )

    else:
        tokens_per_second = 0.0

    return LLMResponse(
        content=content.strip(),
        model=str(data.get("model", OLLAMA_MODEL)),
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        total_tokens=prompt_tokens + generated_tokens,
        inference_time_ms=round(elapsed_ms, 3),
        model_load_time_ms=round(
            load_duration / 1_000_000,
            3,
        ),
        tokens_per_second=round(tokens_per_second, 2),
        finish_reason=str(finish_reason),
    )


# --------------------------------------------------
# Structured local inference
# --------------------------------------------------

def generate_structured(
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
) -> LLMResponse:
    """Generate a schema-constrained response using local Ollama."""

    if (
        not isinstance(system_prompt, str)
        or not system_prompt.strip()
    ):
        raise ValueError(
            "A non-empty system prompt is required."
        )

    if (
        not isinstance(user_prompt, str)
        or not user_prompt.strip()
    ):
        raise ValueError(
            "A non-empty user prompt is required."
        )

    if not isinstance(schema, dict) or not schema:
        raise ValueError(
            "A valid JSON schema is required."
        )

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt.strip(),
            },
            {
                "role": "user",
                "content": user_prompt.strip(),
            },
        ],
        "format": schema,
        "stream": False,
        "keep_alive": "5m",
        "options": {
            "temperature": OLLAMA_TEMPERATURE,
            "num_ctx": OLLAMA_CONTEXT_SIZE,
            "num_predict": OLLAMA_MAX_TOKENS,
        },
    }

    if OLLAMA_MODEL.startswith("qwen3:"):
        payload["think"] = False

    acquired = _INFERENCE_LOCK.acquire(blocking=False)

    if not acquired:
        raise LLMBusyError(
            "Another local inference request is active. "
            "Please wait for it to finish."
        )

    try:
        start_time = time.perf_counter()

        data = _request_ollama(
            method="POST",
            endpoint="/api/chat",
            payload=payload,
            timeout=OLLAMA_TIMEOUT,
        )

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return _parse_ollama_response(
            data,
            elapsed_ms,
        )

    finally:
        _INFERENCE_LOCK.release()
