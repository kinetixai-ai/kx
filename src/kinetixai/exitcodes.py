"""Exit codes kx promises to scripts. They only ever gain new numbers; an
existing number never changes meaning (see the README).

  0  success (an empty result is still success)
  1  something failed that is not covered below
  2  usage: a bad flag, value or argument
  3  sign-in needed, or the token was refused
  4  your plan or quota does not cover this right now
  5  a service could not be reached, timed out or is down
  6  the thing you asked for does not exist
"""
OK = 0
ERROR = 1
USAGE = 2
AUTH = 3
PLAN = 4
NETWORK = 5
NOT_FOUND = 6


def for_status(status: int | None) -> int:
    """Map an HTTP status from the KinetixAI API to an exit code."""
    if status in (401, 403):
        return AUTH
    if status in (402, 429):
        return PLAN
    if status == 404:
        return NOT_FOUND
    if status is None or status >= 500:
        return NETWORK
    return ERROR
