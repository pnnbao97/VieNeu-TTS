"""Reading-style head token lookup for v3 Turbo (torch-free).

Every prompt starts with one style token. The model config names the ones the
checkpoint was trained on in ``style_labels`` (the released v3 Turbo has
``tu_nhien``, ``tin_tuc`` and ``doc_truyen``). These are reading styles, not
emotions.
"""
from typing import Mapping, Optional


def resolve_reading_style(reading_style: Optional[str], style_labels: Mapping[str, int]) -> Optional[int]:
    """Token id for ``reading_style``; ``None`` keeps the engine's default token.

    Raises ``ValueError`` for a name the loaded checkpoint does not declare,
    so a request is never silently synthesised in another style.
    """
    if reading_style is None:
        return None
    if not isinstance(reading_style, str) or reading_style not in style_labels:
        available = ", ".join(sorted(style_labels, key=style_labels.get)) or "none"
        raise ValueError(
            f"reading_style={reading_style!r} is not supported by this checkpoint "
            f"(available: {available})"
        )
    return int(style_labels[reading_style])
