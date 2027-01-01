"""Protected Groq qualification with deterministic fallback and sanitized evidence."""

import argparse
import hmac
import json
import os
import re
import signal
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, build_opener, getproxies, proxy_bypass

from atmosiq.alerts import RULES, assess
from atmosiq.feature_store import (
    ACTIVITY,
    capture_inputs,
    exception_context,
    hosted_feature_store,
    make_frame,
    publish_sample,
    quiet_sdk_output,
    raw_at_issue,
)
from atmosiq.forecast import Issue, forecast
from atmosiq.ledger import Ledger, issue_health
from atmosiq.model_selection import document_hash
from atmosiq.pipeline_store import (
    CAPTURE_SHA256,
    CAPTURE_SIZE,
    READBACK_DATASET,
    READBACK_SLOT,
    key,
    restore_capture,
)
from atmosiq.prospective import _connect
from atmosiq.qualification import PILOT_PROJECT, admit, pinned_download
from atmosiq.registry import routing
from atmosiq.targets import OUTPUTS
from atmosiq.time import timestamp
from atmosiq.wording import (
    OPENROUTER_FREE_MODEL,
    USER_AGENT,
    NoRedirect,
    openrouter_free_reply,
    openrouter_wording,
    request_openrouter,
)

MODEL = "openai/gpt-oss-20b"
ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
MODEL_METADATA_ENDPOINT = "https://api.groq.com/openai/v1/models/"
TIMEOUT = 5
MAX_RESPONSE = 16_384
MAX_ERROR = 4_096
MODEL_ACCESS_CODES = frozenset(
    {"model_permission_blocked_org", "model_permission_blocked_project", "model_terms_required"}
)
FIXTURE_SHA256 = "8cab50835b39649d304f3d67ed37ee527e11d0bd3b146fc21bfeec64b1cbe76a"


class CompletionRejected(Exception):
    def __init__(self, diagnostics):
        super().__init__("Provider rejected the completion request")
        self.diagnostics = diagnostics


def _deadline(signum, frame):
    raise TimeoutError("structured wording request exceeded its deadline")


@contextmanager
def request_deadline():
    previous_handler = signal.signal(signal.SIGALRM, _deadline)
    signal.setitimer(signal.ITIMER_REAL, TIMEOUT)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def _request_id(headers):
    for name in ("x-request-id", "x-groq-request-id"):
        value = headers.get(name, "")
        if re.fullmatch(
            r"req_[a-zA-Z0-9]{16,64}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", value
        ):
            return value
    return None


def safe_api_error(error):
    headers = error.headers or {}
    content_type = headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
    result = {
        "http_status": error.code,
        "service_code": None,
        "body_kind": "other",
        "request_id": _request_id(headers),
    }
    if content_type == "text/html":
        result["body_kind"] = "html"
    if content_type != "application/json":
        return result
    result["body_kind"] = "json"
    try:
        data = error.read(MAX_ERROR + 1)
        if len(data) <= MAX_ERROR:
            code = json.loads(data)["error"]["code"]
            if isinstance(code, str) and code in MODEL_ACCESS_CODES:
                result["service_code"] = code
    except (OSError, ValueError, KeyError, TypeError, HTTPException):
        pass
    return result


def probe_headers(headers):
    headers = headers or {}
    server = headers.get("Server", "").strip().lower()
    known_server = re.fullmatch(
        r"(cloudflare|envoy|nginx|istio-envoy|amazons3|awselb|microsoft-iis)"
        r"(?:/[0-9.]{1,12})?",
        server,
    )
    ray = headers.get("CF-Ray", "")
    return {
        "server": known_server[1] if known_server else ("other" if server else None),
        "via_present": bool(headers.get("Via")),
        "cf_ray": ray if re.fullmatch(r"[a-fA-F0-9]{16,32}-[A-Z]{3}", ray) else None,
    }


def credential_equivalence(key):
    tag = os.getenv("GROQ_EQUIVALENCE_TAG", "")
    release = os.getenv("GITHUB_SHA", "")
    run = os.getenv("GITHUB_RUN_ID", "")
    if (
        not re.fullmatch(r"[a-f0-9]{64}", tag)
        or not re.fullmatch(r"[a-f0-9]{40}", release)
        or not re.fullmatch(r"[0-9]{1,20}", run)
    ):
        raise ValueError("credential comparison is missing or invalid")
    challenge = f"AtmosIQ/Groq/v1\nikramullahrumi/AtmosIQ\n{release}\n{run}"
    actual = hmac.new(key.encode("utf-8"), challenge.encode("ascii"), "sha256").hexdigest()
    return "match" if hmac.compare_digest(actual, tag) else "mismatch"


def verify_groq_model_access(key):
    request = Request(
        MODEL_METADATA_ENDPOINT + quote(MODEL, safe=""),
        headers={
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="GET",
    )
    with request_deadline():
        try:
            with build_opener(NoRedirect()).open(request, timeout=TIMEOUT) as response:
                data = response.read(MAX_RESPONSE + 1)
                status = response.status
                request_id = _request_id(getattr(response, "headers", {}))
        except HTTPError as error:
            with error:
                return {"model": MODEL, "status": "model_access_rejected", **safe_api_error(error)}
    if status != 200 or len(data) > MAX_RESPONSE or json.loads(data)["id"] != MODEL:
        raise ValueError("unexpected Groq model metadata")
    return {
        "model": MODEL,
        "status": "model_access_verified",
        "http_status": status,
        "request_id": request_id,
    }


def _complete(payload, key, *, probe=False):
    request = Request(
        ENDPOINT,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
    )
    with request_deadline():
        try:
            with build_opener(NoRedirect()).open(request, timeout=TIMEOUT) as response:
                data = response.read(MAX_RESPONSE + 1)
                status = response.status
                headers = response.headers
        except HTTPError as error:
            with error:
                diagnostics = safe_api_error(error)
                if probe:
                    diagnostics["response_headers"] = probe_headers(error.headers)
                raise CompletionRejected(diagnostics) from None
    if status != 200 or len(data) > MAX_RESPONSE:
        raise ValueError("unexpected completion response")
    return json.loads(data), status, headers


def verify_groq_completion(key):
    start = monotonic()
    using_proxy = bool(getproxies().get("https")) and not proxy_bypass("api.groq.com")
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Reply with exactly CONNECTION SUCCESSFUL."}],
        "max_completion_tokens": 128,
    }
    try:
        reply, status, headers = _complete(payload, key, probe=True)
        content = reply["choices"][0]["message"]["content"]
        result = {
            "status": (
                "completion_verified"
                if isinstance(content, str) and content.strip() == "CONNECTION SUCCESSFUL"
                else "unexpected_completion"
            ),
            "http_status": status,
            "request_id": _request_id(headers),
            "response_headers": probe_headers(headers),
        }
    except CompletionRejected as error:
        result = {"status": "completion_rejected", **error.diagnostics}
    return {
        "model": MODEL,
        "latency_ms": round((monotonic() - start) * 1000),
        "https_proxy_selected": using_proxy,
        **result,
    }


def verify_openrouter_completion(key):
    """Qualify one hosted request to the exact free catalog entry."""
    start = monotonic()
    try:
        with request_deadline():
            reply, status, headers = request_openrouter(
                "Reply with exactly CONNECTION SUCCESSFUL.", key, TIMEOUT
            )
    except HTTPError as error:
        with error:
            result = {
                "status": "completion_rejected",
                **safe_api_error(error),
                "response_headers": probe_headers(error.headers),
            }
    else:
        free_route = openrouter_free_reply(reply)
        content = reply["choices"][0]["message"]["content"]
        if not free_route:
            verdict = "free_route_unverified"
        elif isinstance(content, str) and content.strip() == "CONNECTION SUCCESSFUL":
            verdict = "completion_verified"
        else:
            verdict = "unexpected_completion"
        result = {
            "status": verdict,
            "http_status": status,
            "zero_cost_verified": free_route,
            "request_id": _request_id(headers),
            "response_headers": probe_headers(headers),
        }
    return {
        "provider": "openrouter",
        "model": OPENROUTER_FREE_MODEL,
        "latency_ms": round((monotonic() - start) * 1000),
        **result,
    }


def transport(prompt, key):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": json.dumps(prompt, sort_keys=True)}],
        "response_format": {"type": "json_object"},
        "reasoning_effort": "low",
        "max_completion_tokens": 256,
    }
    reply, _, _ = _complete(payload, key)
    return json.loads(reply["choices"][0]["message"]["content"])


def evaluate(fixture, send):
    records = []
    for phase in ("alert", "report"):
        prompt = fixture["proposed_protected_prompts"][phase]
        facts = prompt.get("facts", ())
        default = (
            {"choice": 0}
            if phase == "alert"
            else {
                "choice": 0,
                "fact_order": list(range(len(facts))),
            }
        )
        start = monotonic()
        failure = None
        diagnostics = {
            "http_status": None,
            "service_code": None,
            "body_kind": None,
            "request_id": None,
        }
        try:
            reply = send(prompt)
            if (
                not isinstance(reply, dict)
                or set(reply) != set(default)
                or type(reply["choice"]) is not int
                or not 0 <= reply["choice"] < len(prompt["headlines"])
            ):
                raise ValueError("invalid structured headline")
            if phase == "report":
                indices = reply["fact_order"]
                if (
                    not isinstance(indices, list)
                    or any(type(index) is not int for index in indices)
                    or sorted(indices) != default["fact_order"]
                ):
                    raise ValueError("the report must retain each fact exactly once")
        except CompletionRejected as error:
            diagnostics = error.diagnostics
            failure = "provider_http_failure"
        except (OSError, URLError, HTTPException):
            failure = "request_failed"
        except (ValueError, KeyError, TypeError, IndexError):
            failure = "invalid_response"
        used = default if failure else reply
        records.append(
            {
                "phase": phase,
                "prompt": prompt,
                "accepted_response": None if failure else reply,
                "headline": prompt["headlines"][used["choice"]],
                "rendered_facts": [facts[index] for index in used.get("fact_order", ())],
                "assessment": prompt.get("subject") if phase == "alert" else None,
                "latency_ms": round((monotonic() - start) * 1000),
                "status": failure or "accepted",
                **diagnostics,
            }
        )
        if failure:
            break
    return records


def self_test(fixture):
    def mock(prompt):
        result = {"choice": 1}
        if "facts" in prompt:
            result["fact_order"] = list(reversed(range(len(prompt["facts"]))))
        return result

    records = evaluate(fixture, mock)
    assert len(records) == 2 and all(row["status"] == "accepted" for row in records)
    assert records[0]["assessment"]["severity_already_assessed"] == 3
    assert sorted(records[1]["rendered_facts"]) == sorted(records[1]["prompt"]["facts"])

    def timeout(prompt):
        raise TimeoutError("synthetic transport detail")

    failed = evaluate(fixture, timeout)
    assert len(failed) == 1 and failed[0]["status"] == "request_failed"
    assert (
        failed[0]["accepted_response"] is None
        and failed[0]["assessment"] == records[0]["assessment"]
    )
    assert failed[0]["headline"] == failed[0]["prompt"]["headlines"][0]

    def bad_order(prompt):
        response = mock(prompt)
        if "facts" in prompt:
            response["fact_order"] = [0] * len(prompt["facts"])
        return response

    rejected = evaluate(fixture, bad_order)
    assert len(rejected) == 2 and rejected[1]["status"] == "invalid_response"
    assert rejected[1]["rendered_facts"] == rejected[1]["prompt"]["facts"]
    print("Verified two simulated calls, deterministic timeout fallback, and schema rejection.")


def capture_forecast(marker):
    policy = routing()
    records = capture_inputs(raw_at_issue(marker, include_horizons=True))
    issue = Issue(
        "lahore",
        timestamp(READBACK_SLOT),
        max(row.published_issue_at for row in records),
        policy.version,
    )
    return issue, tuple(forecast(issue, policy, records, {}, provider_fallback=OUTPUTS))


def capture_fixture(marker):
    from atmosiq.agents import forecast_highlights

    issue, values = capture_forecast(marker)
    forecasts = [item.row(issue) for item in values]
    (rule,) = (rule for rule in RULES if rule.name == "us_aqi")
    hazard = assess(forecasts, rule, as_of=issue.cutoff)
    maximum = max(hazard["triggers"], key=lambda item: item["value"])
    facts = [
        f"{item['output'].replace('_', ' ')}: {item['low']:g} to {item['peak']:g} "
        f"{item['unit']}. Peak valid time {item['peak_time']}."
        for item in forecast_highlights(forecasts)
    ]
    return {
        "capture_sha256": CAPTURE_SHA256,
        "slot": READBACK_SLOT,
        "data_mode": "provider fallback and persistence from a retained capture",
        "live_groq_calls": 0,
        "alerts": [{"rule": rule.name, "severity": hazard["severity"]}],
        "report": {
            "forecast_keys": len(forecasts),
            "health": issue_health("completed", forecasts),
            "numeric_values": sum(row["value"] is not None for row in forecasts),
        },
        "proposed_protected_prompts": {
            "alert": {
                "instruction": (
                    "Select a headline index. Return only a JSON object with key choice."
                ),
                "headlines": ["Lahore air quality advisory", "Air quality outlook for Lahore"],
                "subject": {
                    "rule": hazard["rule"],
                    "severity_already_assessed": hazard["severity"],
                    "thresholds_fixed_by_atmosiq": hazard["thresholds"],
                    "peak_forecast": {
                        "value": maximum["value"],
                        "unit": hazard["unit"],
                        "valid_time": maximum["valid_time"],
                        "model": maximum["model"],
                    },
                    "source_class": "provider modeled estimate",
                },
            },
            "report": {
                "instruction": (
                    "Choose a headline and order every forecast fact for a useful report. "
                    "Return choice and fact_order as JSON indices, using each fact exactly once."
                ),
                "headlines": ["Lahore forecast report", "Lahore weather and air-quality outlook"],
                "facts": facts,
            },
        },
    }


def qualify_openrouter_agents(issue, forecasts, work, wording):
    """Check actual agent events against a deterministic replay of the same inputs."""
    from atmosiq.agents import Agents

    rule = next(rule for rule in RULES if rule.name == "us_aqi")
    baseline = Ledger(work / "baseline.sqlite")
    assisted = Ledger(work / "openrouter.sqlite")
    for ledger, client in ((baseline, None), (assisted, wording)):
        state = Agents(ledger, rules=(rule,), wording=client).run(
            issue, ingested=True, predict=lambda: forecasts, as_of=issue.cutoff,
        )
        if state.status != "completed":
            raise ValueError("qualification agent run did not complete")
    (expected_alert,) = (event["record"] for event in baseline.activities("alert"))
    (alert,) = (event["record"] for event in assisted.activities("alert"))
    (expected_report,) = (event["record"] for event in baseline.activities("report"))
    (report,) = (event["record"] for event in assisted.activities("report"))
    expected_report["text"] = expected_report["text"].replace(
        f"{expected_alert['title']}:", f"{alert['title']}:", 1
    )
    for record in (expected_alert, alert, expected_report, report):
        record.pop("title")
    alert_wording, report_wording = alert.pop("wording"), report.pop("wording")
    expected_alert.pop("wording")
    expected_report.pop("wording")
    if alert != expected_alert or report != expected_report:
        print(json.dumps({"deterministic_facts_verified": False}))
        raise ValueError("LLM wording changed deterministic forecast or hazard facts")
    calls = [event["record"] for event in assisted.activities("llm_call")]
    if (
        len(calls) != 2
        or {call["agent"] for call in calls} != {"alert", "report"}
        or any(
            call["status"] != "ok" or call["attempt"] != 1 or call["model"] != OPENROUTER_FREE_MODEL
            for call in calls
        )
        or alert_wording != "llm_selected"
        or report_wording != "llm_selected"
    ):
        print(json.dumps({
            "deterministic_facts_verified": True,
            "wording_calls": [
                {key: call[key] for key in ("agent", "status", "failure", "latency_ms")}
                for call in calls
            ],
        }, sort_keys=True))
        raise ValueError("the two bounded OpenRouter wording calls did not both qualify")
    receipt = {
        "alert_severity": alert["severity"],
        "report_forecast_keys": report["expected_keys"],
        "report_numeric_values": report["values"],
        "report_highlights": len(report["highlights"]),
        "wording_calls": len(calls),
        "zero_cost_verified": True,
        "deterministic_facts_verified": True,
    }
    evidence = [
        {**call, "phase": call["agent"], "zero_cost_verified": True}
        for call in sorted(calls, key=lambda call: call["agent"])
    ]
    return receipt, evidence


def log_wording_calls(records, workflow_run, *, openrouter=False):
    model = OPENROUTER_FREE_MODEL if openrouter else MODEL
    provider = "openrouter" if openrouter else "groq"
    if (
        not re.fullmatch(r"[0-9]{1,20}", workflow_run)
        or [row["phase"] for row in records] not in (["alert"], ["alert", "report"])
    ):
        raise ValueError("expected the protected workflow instance and bounded wording evidence")
    if openrouter and (
        len(records) != 2
        or any(
            row.get("model") != model or row.get("zero_cost_verified") is not True
            for row in records
        )
    ):
        raise ValueError("expected exact zero-cost OpenRouter agent activity")
    run_id = f"{provider}-qualification:{workflow_run}"
    rows = [
        {
            "event_id": f"{run_id}:{record['phase']}",
            "run_id": run_id,
            "kind": "llm_call",
            "issue_time": READBACK_SLOT,
            "recorded_at": datetime.now(UTC),
            "payload": json.dumps(
                {"model": model, "capture_sha256": CAPTURE_SHA256, **record},
                sort_keys=True,
            ),
        }
        for record in records
    ]

    def connect():
        return hosted_feature_store(expected_project=PILOT_PROJECT)

    with quiet_sdk_output(close_connection=True):
        return publish_sample(
            connect(), ACTIVITY, rows, make_frame, fresh_store=connect, allow_create=False
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=(
            "fetch", "prepare", "send", "offline", "access", "completion", "openrouter", "log",
            "openrouter-agents", "log-openrouter",
        ),
    )
    parser.add_argument("fixture", type=Path, nargs="?")
    parser.add_argument("evidence", type=Path, nargs="?")
    args = parser.parse_args()
    try:
        if args.operation != "offline":
            admit()
        if args.operation == "openrouter":
            openrouter_key = os.getenv("OPENROUTER_API_KEY")
            if not openrouter_key or os.getenv("OPENROUTER_MODEL") != OPENROUTER_FREE_MODEL:
                raise ValueError("expected the protected OpenRouter key and exact free model")
            result = verify_openrouter_completion(openrouter_key)
            print(json.dumps(result, sort_keys=True))
            return int(result["status"] != "completion_verified")
        if args.operation in ("access", "completion"):
            groq_key = os.getenv("GROQ_API_KEY")
            if not groq_key or os.getenv("GROQ_MODEL") != MODEL:
                raise ValueError("expected the exact protected Groq key and model configuration")
            if args.operation == "access":
                result = verify_groq_model_access(groq_key)
                expected = "model_access_verified"
            else:
                comparison = credential_equivalence(groq_key)
                print(json.dumps({"credential_equivalence": comparison}))
                if comparison != "match":
                    return 1
                result = verify_groq_completion(groq_key)
                expected = "completion_verified"
            print(json.dumps(result, sort_keys=True))
            return int(result["status"] != expected)
        if args.fixture is None:
            raise ValueError("an exact wording fixture or evidence path is required")
        if args.operation in ("log", "log-openrouter"):
            records = json.loads(args.fixture.read_bytes())
            result = log_wording_calls(
                records, os.environ["GITHUB_RUN_ID"], openrouter=args.operation == "log-openrouter"
            )
            print(json.dumps(result, sort_keys=True))
            return 0
        slot = timestamp(READBACK_SLOT)
        if args.operation == "fetch":
            path = f"{READBACK_DATASET}/{key(slot, 'capture.json')}"
            with quiet_sdk_output(close_connection=True):
                _, client = _connect()
                data = pinned_download(client, path, CAPTURE_SIZE, CAPTURE_SHA256)
            with args.fixture.open("xb") as output:
                output.write(data)
            return 0
        if args.operation in ("prepare", "openrouter-agents"):
            raw = args.fixture.read_bytes()
            if sha256(raw).hexdigest() != CAPTURE_SHA256 or args.evidence is None:
                raise ValueError("approved capture and new packet path required")
            with TemporaryDirectory() as work:
                marker = restore_capture(Path(work), slot, json.loads(raw))
                if args.operation == "openrouter-agents":
                    issue, forecasts = capture_forecast(marker)
                    client = openrouter_wording(owner_confirmed=True, attempts=1)
                    receipt, logs = qualify_openrouter_agents(
                        issue, forecasts, Path(work), client
                    )
                    with args.evidence.open("x", encoding="utf-8") as output:
                        json.dump(logs, output)
                    print(json.dumps(receipt, sort_keys=True))
                    return 0
                fixture = capture_fixture(marker)
        else:
            fixture = json.loads(args.fixture.read_bytes())
        if document_hash(fixture) != FIXTURE_SHA256:
            raise ValueError("fixture differs from the approved one")
        if args.operation == "prepare":
            with args.evidence.open("x", encoding="utf-8") as output:
                json.dump(fixture, output)
            return 0
        if args.operation == "offline":
            self_test(fixture)
            return 0
        groq_key = os.getenv("GROQ_API_KEY")
        if not groq_key or args.evidence is None:
            raise ValueError("protected Groq credential and private evidence path required")
        with args.evidence.open("x", encoding="utf-8") as output:
            records = evaluate(fixture, lambda prompt: transport(prompt, groq_key))
            json.dump(records, output, indent=2)
        summary = [
            {
                **{
                    key: row[key]
                    for key in (
                        "phase",
                        "status",
                        "http_status",
                        "service_code",
                        "body_kind",
                        "request_id",
                        "latency_ms",
                        "accepted_response",
                    )
                },
                "prompt_sha256": document_hash(row["prompt"]),
                "rendered_facts": len(row["rendered_facts"]),
            }
            for row in records
        ]
        print(json.dumps({"model": MODEL, "attempts": len(records), "calls": summary}, indent=2))
        return int(len(records) != 2 or any(row["status"] != "accepted" for row in records))
    except Exception as error:
        print(f"stage=wording_{args.operation} {exception_context(error)}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
