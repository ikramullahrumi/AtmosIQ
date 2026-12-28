"""Verify the exact capture project lookup without starting a full SDK session."""

import argparse
import json
import logging
import os
import re
from functools import partial

from atmosiq.feature_store import exception_context

HOST = "eu-west.cloud.hopsworks.ai"
PROJECT = "atmosiq_pilot"
PROJECT_PATH = ("project", "getProjectInfo", PROJECT)
DATA_SCOPES = {"PROJECT", "FEATURESTORE", "DATASET_VIEW", "DATASET_CREATE", "KAFKA"}


def required_scopes(error):
    if getattr(error, "error_code", None) not in (320004, "320004"):
        return ()
    message = getattr(error, "user_message", None)
    if not isinstance(message, str) or len(message) > 200:
        return ()
    match = re.fullmatch(
        r"No valid scope found for this invocation\. Valid scope for this invocation is: "
        r"\[([A-Z_]+(?:, [A-Z_]+)*)\]",
        message,
    )
    if match is None:
        return ()
    scopes = tuple(match[1].split(", "))
    return scopes if set(scopes) <= DATA_SCOPES else ()


def project_lookup(key):
    from hopsworks_common.client.external import Client

    if Client.REST_ENDPOINT in os.environ:
        raise RuntimeError("expected the external API key path")
    # The pinned login uses this client for getProjectInfo. Leave project unset
    # to avoid unrelated identity and certificate calls during initialization.
    client = Client(
        host=HOST,
        port=443,
        project=None,
        engine="python",
        hostname_verification=True,
        trust_store_path=None,
        cert_folder=None,
        api_key_file=None,
        api_key_value=key,
    )
    with client._session as session:
        session.trust_env = False
        session.send = partial(session.send, allow_redirects=False)
        with client._send_request("GET", list(PROJECT_PATH), stream=True, timeout=(5, 20)) as reply:
            project = reply.json()
            if not isinstance(project, dict) or project.get("projectName") != PROJECT:
                raise ValueError("unexpected project identity")
            return reply.status_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner-confirmed", action="store_true", required=True)
    parser.parse_args(argv)
    key = os.getenv("HOPSWORKS_API_KEY")
    if not key or (os.getenv("HOPSWORKS_HOST"), os.getenv("HOPSWORKS_PROJECT")) != (HOST, PROJECT):
        parser.exit(1, "stage=configuration capture credential or target is invalid\n")
    route = f"GET {'/'.join(PROJECT_PATH)}"
    previous = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        status = project_lookup(key)
    except Exception as error:
        scopes = required_scopes(error)
        scope_note = f" accepted_scopes={','.join(scopes)}" if scopes else ""
        status = getattr(getattr(error, "response", None), "status_code", None)
        redirect = f" http_status={status}" if type(status) is int and 300 <= status < 400 else ""
        parser.exit(
            1, f"stage=project_lookup {route} {exception_context(error)}{redirect}{scope_note}\n"
        )
    finally:
        logging.disable(previous)
    receipt = {
        "host": HOST,
        "project": PROJECT,
        "path": route,
        "http_status": status,
        "hosted_writes": 0,
        "provider_requests": 0,
    }
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
