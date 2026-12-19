"""Helpers shared by API clients: key lookup, error redaction and retry policy."""

import os
import random

from openai import APIStatusError

API_KEY_VARIABLES = ('OPENAI_API_KEY', 'LABELER_API_KEY', 'JUDGE_API_KEY')


def api_key():
    return os.getenv('LABELER_API_KEY') or os.getenv('OPENAI_API_KEY')


def redact_error(error):
    """Return the error text with API keys from the environment masked."""
    text = str(error)
    for key in API_KEY_VARIABLES:
        value = os.getenv(key)
        if value:
            text = text.replace(value, '[redacted]')
    return text


def backoff(attempt):
    return min(30, 2**attempt + random.random())


def is_retryable(exc):
    """Connection errors, rate limits and server errors are worth retrying."""
    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or 500 <= exc.status_code < 600
    return True
