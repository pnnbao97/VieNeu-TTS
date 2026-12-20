"""Experimental EOS recovery for native, non-streaming v3 Turbo batches."""
import math
from collections.abc import Sequence
from itertools import pairwise

# Candidate parameters, not calibrated across languages or voices.
_PEAK = -math.log(8)
_FLOOR = -math.log(32)
_NEAR_STOP = -math.log(1.5)  # EOS accounts for at least 40% of the two scores after softmax
_CONFIRM = 3  # Additional non-terminal frames after the near-stop pair.
_WINDOW = 8  # 640 ms at 12.5 frames per second


def stop_length(margins: Sequence[float], minimum: int) -> int:
    """Choose an RVQ prefix from EOS minus continue logits on a completed row.

    Keep normal transitions. Only reconsider an earlier local peak if EOS
    odds stayed above 1:32 for a full window before the eventual stop.
    Require two adjacent near-stop frames within that window because a
    single high score can also occur during a mid-sentence pause.
    Leave ordinary transitions alone when EOS wins soon after the pair.
    This decision never changes the codes sampled for another row.
    """
    n = len(margins)
    if not n or not all(map(math.isfinite, margins)) or margins[-1] <= 0:
        return n
    for i in range(max(1, minimum - 1), n - _WINDOW):
        peak = margins[i]
        if peak < _PEAK or not margins[i - 1] < peak > margins[i + 1]:
            continue
        if _has_sustained_stop(margins, i):
            return i + 1
    return n


def _has_sustained_stop(margins: Sequence[float], start: int) -> bool:
    """Check for a near-stop pair followed by sustained evidence, even past the window."""
    window = margins[start:start + _WINDOW]
    if not all(_FLOOR <= score < 0 for score in window):
        return False
    for j, (left, right) in enumerate(pairwise(window), start=start + 1):
        if min(left, right) < _NEAR_STOP:
            continue
        following = margins[j + 1:j + 1 + _CONFIRM]
        if len(following) == _CONFIRM and all(_FLOOR <= s < 0 for s in following):
            return True
    return False
