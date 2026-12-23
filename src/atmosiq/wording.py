"""Bounded Groq wording with deterministic, fact-preserving templates."""

import json
import os
import re
from dataclasses import dataclass
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from atmosiq.model_selection import document_hash

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
MODEL_NAME = re.compile(r"[a-zA-Z0-9_.:/-]{1,100}")
LIMIT = 8192


@dataclass(frozen=True)
class Wording:
    model: str
    transport: object
    timeout: float = 5
    attempts: int = 2

    def __post_init__(self):
        if (
            not MODEL_NAME.fullmatch(self.model)
            or self.model.startswith("gsk_")
            or not callable(self.transport)
            or not 0 < self.timeout <= 15
            or not 1 <= self.attempts <= 3
        ):
            raise ValueError("invalid LLM model or retry policy")

    def choose(self, ledger, run_id, document_id, agent, subject, choices):
        prompt = {
            "instruction": "Select a headline index. Return only a JSON object with key choice.",
            "subject": subject,
            "headlines": list(choices),
        }
        for attempt in range(self.attempts):
            call_id = f"call:{document_hash([document_id, self.model, attempt])}"
            saved = ledger.activity_event(call_id)
            if saved is None:
                started = monotonic()
                choice, reason = None, None
                try:
                    response = json.loads(self.transport(self.model, prompt, self.timeout))
                    if (
                        not isinstance(response, dict)
                        or response.keys() != {"choice"}
                        or type(response["choice"]) is not int
                        or not 0 <= response["choice"] < len(choices)
                    ):
                        raise ValueError("invalid response schema")
                    choice = response["choice"]
                except HTTPError as exc:
                    reason = (
                        "provider_retryable"
                        if exc.code in (408, 429) or exc.code >= 500
                        else "provider_rejected"
                    )
                except (TimeoutError, URLError) as exc:
                    why = exc.reason if isinstance(exc, URLError) else exc
                    reason = "timeout" if isinstance(why, TimeoutError) else "connection"
                except (ValueError, TypeError, KeyError, IndexError):
                    reason = "invalid_response"
                saved = ledger.record_activity(
                    run_id,
                    call_id,
                    "llm_call",
                    {
                        "agent": agent,
                        "model": self.model,
                        "attempt": attempt + 1,
                        "prompt": prompt,
                        "response": None if choice is None else {"choice": choice},
                        "latency_ms": round((monotonic() - started) * 1000),
                        "status": "failed" if reason else "ok",
                        "failure": reason,
                    },
                )
            outcome = saved["record"]
            if outcome["status"] == "ok":
                return choices[outcome["response"]["choice"]], "llm_selected"
            if outcome["failure"] in ("invalid_response", "provider_rejected"):
                break
        return choices[0], "deterministic_fallback"


def groq_wording(*, owner_confirmed):
    if not owner_confirmed:
        raise PermissionError("live LLM calls require owner confirmation")
    key = os.environ.get("GROQ_API_KEY")
    model = os.environ.get("GROQ_MODEL")
    if not key or not model or key in model:
        raise ValueError("live wording requires securely provisioned GROQ_API_KEY and GROQ_MODEL")

    def transport(model, prompt, timeout):
        body = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": json.dumps(prompt)}],
                "response_format": {"type": "json_object"},
                "max_completion_tokens": 32,
            }
        ).encode()
        request = Request(
            GROQ_ENDPOINT,
            data=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
        )
        with urlopen(request, timeout=timeout) as response:
            data = response.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise ValueError("provider response exceeds size limit")
        return json.loads(data)["choices"][0]["message"]["content"]

    return Wording(model, transport)
