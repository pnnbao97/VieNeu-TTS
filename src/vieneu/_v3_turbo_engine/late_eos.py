"""Experimental EOS recovery for native, non-streaming v3 Turbo batches."""
import math
from collections.abc import Sequence

# Candidate parameters, not calibrated across languages or voices.
_PEAK = -math.log(8)
_FLOOR = -math.log(32)
_WINDOW = 8  # 640 ms at 12.5 frames per second


def stop_length(margins: Sequence[float], minimum: int) -> int:
    """Choose an RVQ prefix from EOS minus continue logits on a completed row.

    Keep normal transitions. Only reconsider an earlier local peak if EOS
    odds stayed above 1:32 for a full window before the eventual stop.
    A single high score can also occur during an ordinary mid-sentence pause.
    """
    n = len(margins)
    if not n or not all(map(math.isfinite, margins)) or margins[-1] <= 0:
        return n
    for i in range(max(1, minimum - 1), n - _WINDOW):
        peak = margins[i]
        if peak < _PEAK or not margins[i - 1] < peak > margins[i + 1]:
            continue
        if all(_FLOOR <= score < 0 for score in margins[i:i + _WINDOW]):
            return i + 1
    return n
