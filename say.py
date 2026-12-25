"""Synthesize speech to a WAV file — one-shot CLI or warm stdin with optional workers.

One-shot::

    python say.py "xin chào" out.wav
    python say.py "xin chào" out.wav "Thùy Dung"

Warm (model stays loaded; ``--workers N`` for concurrent jobs — use unique ``OUT`` paths)::

    python say.py --warm
    python say.py --warm --workers 4

Warm stdin: each line is ``TEXT<TAB>OUT`` or ``TEXT<TAB>OUT<TAB>VOICE`` (no tabs in text).
End with ``quit``, ``exit``, or EOF.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional, TextIO

from vieneu import Vieneu

DEFAULT_VOICE = "Thùy Dung"
_PRINT_LOCK = threading.Lock()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--warm",
        action="store_true",
        help="keep the model loaded; read synthesis jobs from stdin",
    )
    ap.add_argument(
        "--mode",
        default="v3turbo",
        help="Vieneu mode (default: v3turbo)",
    )
    ap.add_argument(
        "--voice",
        dest="session_voice",
        default=None,
        help="default preset voice when a job omits VOICE",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        metavar="N",
        help="warm only: concurrent worker threads (default: 1)",
    )
    ap.add_argument(
        "--list-voices",
        action="store_true",
        help="load the engine, print preset voices, and exit",
    )
    ap.add_argument("text", nargs="?", help="text to speak (one-shot)")
    ap.add_argument("out", nargs="?", help="output .wav path (one-shot)")
    ap.add_argument("voice", nargs="?", help="preset voice name (one-shot)")
    args = ap.parse_args(argv)

    if args.list_voices:
        if args.warm or args.text or args.out or args.voice:
            ap.error("--list-voices cannot be used with synthesis arguments")
        return args

    if args.warm:
        if args.text or args.out or args.voice:
            ap.error("--warm cannot be used with TEXT OUT [VOICE] positionals")
        return args

    if not args.text or not args.out:
        ap.error("one-shot usage: say.py TEXT OUT [VOICE]  (or use --warm)")
    if args.workers != 1:
        ap.error("--workers is only valid with --warm")

    return args


def resolve_voice(tts: Any, name: Optional[str]) -> Optional[str]:
    """Return canonical preset name or None if unknown."""
    if name is None:
        return None
    fn = getattr(tts, "resolve_voice_name", None)
    if callable(fn):
        return fn(name)
    voices = {vid for _, vid in tts.list_preset_voices()}
    return name if name in voices else None


def validate_voice_or_exit(tts: Any, voice: str) -> str:
    canonical = resolve_voice(tts, voice)
    if canonical is None:
        print(f"error: unknown voice {voice!r}", file=sys.stderr)
        raise SystemExit(2)
    return canonical


def _log(line: str, *, file: Optional[TextIO] = None) -> None:
    with _PRINT_LOCK:
        print(line, file=file or sys.stdout)


def synthesize(
    tts: Any,
    text: str,
    out: str,
    voice: Optional[str],
) -> None:
    if not text.strip():
        raise ValueError("empty text")
    kw: dict[str, Any] = {}
    if voice is not None:
        kw["voice"] = voice
    t0 = time.perf_counter()
    audio = tts.infer(text, **kw)
    tts.save(audio, out)
    _log(f"done {out} {round(time.perf_counter() - t0, 1)} s")


def list_voices(tts: Any) -> None:
    for desc, vid in tts.list_preset_voices():
        _log(f"{vid}\t{desc}")


def run_list_voices(mode: str) -> None:
    with Vieneu(mode=mode) as tts:
        list_voices(tts)


def run_oneshot(
    mode: str,
    text: str,
    out: str,
    voice_arg: Optional[str],
    session_voice: Optional[str],
) -> None:
    voice_name = voice_arg or session_voice or DEFAULT_VOICE
    with Vieneu(mode=mode) as tts:
        voice = validate_voice_or_exit(tts, voice_name)
        synthesize(tts, text, out, voice)


def _parse_warm_line(
    line: str,
    session_voice: Optional[str],
) -> Optional[tuple[str, str, Optional[str]]]:
    raw = line.rstrip("\n")
    if raw.lower() in ("quit", "exit"):
        return None
    if not raw.strip():
        return ("", "", None)

    parts = raw.split("\t", 2)
    if len(parts) < 2:
        raise ValueError("expected TAB-separated fields: TEXT\\tOUT or TEXT\\tOUT\\tVOICE")
    text, out_path = parts[0], parts[1]
    if len(parts) == 3:
        voice = parts[2].strip() or session_voice
    else:
        voice = session_voice
    return text, out_path, voice


def _resolve_job_voice(tts: Any, voice: Optional[str], session_default: Optional[str]) -> str:
    name = voice or session_default or DEFAULT_VOICE
    canonical = resolve_voice(tts, name)
    if canonical is None:
        raise ValueError(f"unknown voice {name!r}")
    return canonical


def _run_warm_job_safe(
    tts: Any,
    text: str,
    out: str,
    voice: Optional[str],
    session_default: Optional[str],
) -> None:
    try:
        resolved = _resolve_job_voice(tts, voice, session_default)
        synthesize(tts, text, out, resolved)
    except Exception as exc:
        _log(f"error: {out!r}: {exc}", file=sys.stderr)


def run_warm(mode: str, workers: int, session_voice: Optional[str]) -> None:
    n = max(1, int(workers))
    if n > 32:
        warnings.warn(
            f"--workers {n} is high; GPU streaming is usually capped near 32 streams",
            stacklevel=1,
        )

    futures = []
    with Vieneu(mode=mode) as tts, ThreadPoolExecutor(max_workers=n) as pool:
        if session_voice is not None:
            session_voice = validate_voice_or_exit(tts, session_voice)

        inp = sys.stdin
        if sys.stdin.isatty():
            _log("warm> lines: TEXT\\tOUT or TEXT\\tOUT\\tVOICE — quit/exit/EOF to finish")

        try:
            for line in inp:
                try:
                    parsed = _parse_warm_line(line, session_voice)
                except ValueError as exc:
                    _log(f"error: {exc}", file=sys.stderr)
                    continue
                if parsed is None:
                    break
                text, out_path, voice = parsed
                if text == "" and out_path == "":
                    continue
                futures.append(
                    pool.submit(
                        _run_warm_job_safe,
                        tts,
                        text,
                        out_path,
                        voice,
                        session_voice,
                    )
                )
        except KeyboardInterrupt:
            _log("interrupted; waiting for in-flight jobs…", file=sys.stderr)

        for fut in futures:
            fut.result()


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)

    if args.list_voices:
        run_list_voices(args.mode)
        return

    if args.warm:
        run_warm(args.mode, args.workers, args.session_voice)
        return

    run_oneshot(args.mode, args.text, args.out, args.voice, args.session_voice)


if __name__ == "__main__":
    main()