"""Read one hosted snapshot in an isolated process with a total time limit."""

import subprocess
import sys
from time import monotonic
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from atmosiq.publication import LIMIT

DEADLINE = 6.0


def require_https(url):
    location = urlsplit(url)
    if (
        location.scheme != "https"
        or not location.hostname
        or location.username is not None
        or location.password is not None
    ):
        raise ValueError("invalid HTTPS snapshot endpoint")


class HTTPSRedirect(HTTPRedirectHandler):
    max_redirections = 2
    max_repeats = 1

    def redirect_request(self, request, response, code, message, headers, new_url):
        require_https(new_url)
        return super().redirect_request(request, response, code, message, headers, new_url)


def run_reader(command, data, *, seconds):
    deadline = monotonic() + seconds
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    ) as worker:
        try:
            body, _ = worker.communicate(data, timeout=max(0, deadline - monotonic()))
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.communicate()
            raise TimeoutError("snapshot retrieval deadline exceeded") from None
        if monotonic() >= deadline:
            raise TimeoutError("snapshot retrieval deadline exceeded")
        if worker.returncode == 2 or len(body) > LIMIT:
            raise ValueError("public snapshot exceeds the size limit")
        if worker.returncode:
            raise OSError("HTTPS snapshot retrieval failed")
        return body


def read_https(url):
    require_https(url)
    return run_reader(
        [sys.executable, "-m", "atmosiq.snapshot_transport"], url.encode(), seconds=DEADLINE
    )


def main():
    try:
        url = sys.stdin.buffer.read().decode()
        require_https(url)
        request = Request(url, headers={"Cache-Control": "no-cache"})
        with build_opener(HTTPSRedirect()).open(request, timeout=3) as response:
            if response.length is not None and response.length > LIMIT:
                return 2
            body = response.read(LIMIT + 1)
        if len(body) > LIMIT:
            return 2
        sys.stdout.buffer.write(body)
    except (OSError, ValueError):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
