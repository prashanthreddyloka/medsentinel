"""One polite HTTP session for every collector: a clear user agent, timeouts and retries."""

from __future__ import annotations

import time

from . import config


def session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    s = requests.Session()
    s.headers["User-Agent"] = config.USER_AGENT
    retry = Retry(total=4, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def get_json(s, url: str, params: dict | None = None, pause: float = 0.3) -> dict:
    resp = s.get(url, params=params, timeout=90)
    if resp.status_code == 404:
        return {}
    resp.raise_for_status()
    time.sleep(pause)
    return resp.json()
