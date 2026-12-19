"""Keep the computer awake while an AI trains.

A training can take hours. If Windows puts the computer to sleep in the middle, the
games stop and the training does not come back by itself (this is how a night's
training once stopped at update 840 of 924). Programs that must not be interrupted
(video players, downloads) tell Windows "I am busy" with SetThreadExecutionState:
while that is on, Windows does not go to sleep by itself after some idle time. The
screen may still turn off, and closing the lid or choosing Sleep still works.

The request belongs to the thread that makes it (the training's own thread) and ends
when that thread says so, or ends. On other systems this does nothing.

    with keep_awake():
        ...the training...
"""

import contextlib
import sys

# Windows' flags (winbase.h): keep the request until it is changed / the system is busy
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _set_state(flags: int) -> bool:
    """Ask Windows for this state; False where there is no such thing (or it failed)."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(flags))
    except (AttributeError, OSError):
        return False


@contextlib.contextmanager
def keep_awake():
    """While inside: no going to sleep on its own. Afterwards: back to normal."""
    _set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        _set_state(ES_CONTINUOUS)   # (only "continuous": nothing is required any more)
