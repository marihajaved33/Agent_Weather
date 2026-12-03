import logging
import time

import requests

log = logging.getLogger(__name__)


def get_json(url, params=None, retries=4, timeout=30):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f'status {r.status_code}')
            r.raise_for_status()
            return r.json()
        except Exception as e:
            wait = 2 ** attempt
            log.warning('GET failed (%s) attempt %d/%d, retry in %ds', e, attempt + 1, retries, wait)
            time.sleep(wait)
    raise RuntimeError(f'GET failed after {retries} attempts: {url}')