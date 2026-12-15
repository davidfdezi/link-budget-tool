"""HTTP requests that survive the rate limits and transient failures of public data services.

Every download (orbital archives, weather, elevations) goes through `get_within_limits`.
"""

import logging
import time

import requests

# Open-Meteo's free API allows 600 calls a minute, 5000 an hour and 10000 a day,
# and counts long requests as several calls. Large grids reach the minute limit:
# a year of 998 sites took one hour, waits included. Its 429 reason names the
# exceeded limit; the request waits that long and retries, up to RATE_LIMIT_WAITS times.
# Other services that answer 429 wait the minute as well.
RATE_LIMIT_WAIT_S = {'minutely': 60, 'hourly': 600, 'daily': 3600}
RATE_LIMIT_WAITS = 100
SERVER_ERROR_RETRIES = 5
SERVER_ERROR_WAIT_S = 30


def get_within_limits(url, params, sleep=time.sleep):
    """GET that waits out rate limits and retries server errors and lost connections; other errors raise."""
    waits = retries = 0
    while True:
        try:
            response = requests.get(url, params=params, timeout=120)
        except (requests.ConnectionError, requests.Timeout):
            response = None
        if response is not None and response.status_code == 429 and waits < RATE_LIMIT_WAITS:
            reason = response.text.strip()
            wait = next((s for limit, s in RATE_LIMIT_WAIT_S.items() if limit in reason.lower()),
                        RATE_LIMIT_WAIT_S['minutely'])
            logging.warning('Rate limit (%s); waiting %d s', reason, wait)
            waits += 1
            sleep(wait)
        elif (response is None or response.status_code >= 500) and retries < SERVER_ERROR_RETRIES:
            logging.warning('Service unavailable (%s); retrying in %d s',
                            'no response' if response is None else response.status_code, SERVER_ERROR_WAIT_S)
            retries += 1
            sleep(SERVER_ERROR_WAIT_S)
        else:
            if response is None:
                raise requests.ConnectionError(f'No response from {url}')
            response.raise_for_status()
            return response
