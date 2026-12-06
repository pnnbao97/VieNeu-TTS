"""Explicit, bounded Vietnamese verbalization of a small mathematical grammar.

This module parses notation; it never evaluates expressions or executes TeX.
Unsupported input raises MathTextError instead of silently dropping symbols.
"""
import re


class MathTextError(ValueError):
    """An explicitly marked expression cannot be read without guessing."""


_LETTERS = dict(zip("abcdefghijklmnopqrstuvwxyz", (
    "a", "bê", "xê", "dê", "e", "ép", "giê", "hát", "i", "giây", "ca",
    "e lờ", "em mờ", "en nờ", "o", "pê", "quy", "e rờ", "ét", "tê", "u",
    "vê", "vê kép", "ích", "i dài", "giét",
)))
_DIGITS = dict(zip("0123456789", "không một hai ba bốn năm sáu bảy tám chín".split()))
_NAMES = {"\\alpha": "an pha", "\\beta": "bê ta", "\\gamma": "gam ma",
          "\\theta": "thê ta", "\\pi": "pi", "\\infty": "vô cùng"}
_OPERATORS = {
    "=": "bằng", "+": "cộng", "-": "trừ", "*": "nhân", "/": "chia",
    "<": "nhỏ hơn", ">": "lớn hơn", "\\le": "nhỏ hơn hoặc bằng",
    "\\leq": "nhỏ hơn hoặc bằng", "\\ge": "lớn hơn hoặc bằng",
    "\\geq": "lớn hơn hoặc bằng", "\\ne": "khác", "\\neq": "khác",
    "\\times": "nhân", "\\cdot": "nhân", "\\cap": "giao",
    "\\cup": "hợp", "\\in": "thuộc", "\\notin": "không thuộc",
    "\\pm": "cộng trừ", "\\approx": "xấp xỉ bằng",
}
_UNICODE = {"≥": "\\ge", "≤": "\\le", "≠": "\\ne", "≈": "\\approx",
            "×": "\\times", "·": "\\cdot", "∩": "\\cap", "∪": "\\cup",
            "∈": "\\in", "∉": "\\notin", "±": "\\pm", "−": "-",
            "∞": "\\infty", "√": "\\sqrt", "∛": "\\cbrt",
            "α": "\\alpha", "β": "\\beta", "γ": "\\gamma", "θ": "\\theta", "π": "\\pi",
            "∑": "\\sum", "∫": "\\int",
            "²": "^ { 2 }", "³": "^ { 3 }"}
_TOKEN = re.compile(r"\\[A-Za-z]+|\\[,;! ]|(?a:\d+(?:\.\d+)?)|[^\s]")
_CLOSE = {"{": "}", "(": ")", "[": "]"}
_SPACING = {r"\,", r"\;", r"\!", "\\ ", r"\quad", r"\qquad", r"\left", r"\right"}


def _number(token):
    if token in _DIGITS:
        return _DIGITS[token]
    if "." in token:
        whole, decimal = token.split(".")
        return f"{_number(whole)} phẩy " + " ".join(_DIGITS[d] for d in decimal)
    return token  # The existing Vietnamese normalizer reads larger integers.


def _interval_reading(opening, end, left, right):
    if end not in (")", "]"):
        raise MathTextError("Unclosed interval")
    if opening == "[" and end == "]":
        return f"đoạn từ {left} đến {right}"
    if opening == "(" and end == ")":
        return f"khoảng từ {left} đến {right}"
    side = "trái" if opening == "[" else "phải"
    return f"nửa khoảng từ {left} đến {right}, đóng bên {side}"


class _Parser:
    def __init__(self, expression):
        if not expression.strip() or len(expression) > 4096:
            raise MathTextError("Math expressions must contain 1–4096 characters")
        # A Unicode radical covers the following contiguous symbol/number run.
        expression = re.sub(r"([√∛])([A-Za-z]+|(?a:\d+(?:\.\d+)?))",
                            lambda m: (r"\sqrt[3]" if m[1] == "∛" else r"\sqrt")
                            + "{" + m[2] + "}", expression)
        expression = "".join(f" {_UNICODE[c]} " if c in _UNICODE else c for c in expression)
        self.tokens = [t for t in _TOKEN.findall(expression) if t not in _SPACING]
        self.pos, self.depth = 0, 0
        if len(self.tokens) > 2048:
            raise MathTextError("Math expression exceeds 2048 tokens")

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self):
        token = self.peek()
        if token is None:
            raise MathTextError("Incomplete mathematical expression")
        self.pos += 1
        return token

    def expect(self, token):
        if self.take() != token:
            raise MathTextError(f"Expected {token!r} in mathematical expression")

    def argument(self):
        if self.peek() == "{":
            self.take()
            result = self.expression({"}"})
            self.expect("}")
            return result
        token = self.peek()
        if token and token[0] in "0123456789" and len(token) > 1:
            raise MathTextError("Use braces around a multi-digit argument, e.g. x^{12}")
        return self.atom()

    def expression(self, stops=frozenset(), differential=False):
        self.depth += 1
        if self.depth > 32:
            raise MathTextError("Math nesting exceeds 32 levels")
        parts = [self.factor()]
        while self.peek() is not None and self.peek() not in stops:
            if differential and self._at_differential(stops):
                break
            token = self.peek()
            if token in _OPERATORS:
                parts.extend((_OPERATORS[self.take()], self.factor()))
            elif token == ",":
                self.take()
                parts.extend((",", self.factor()))
            else:
                parts.extend(("nhân", self.factor()))
        self.depth -= 1
        return " ".join(parts).replace(" ,", ",")

    def _at_differential(self, stops):
        remaining = self.tokens[self.pos:]
        return (len(remaining) >= 2 and remaining[0] == "d"
                and remaining[1] in _LETTERS
                and (len(remaining) == 2 or remaining[2] in stops))

    def factor(self):
        base = self.atom()
        seen = set()
        while self.peek() in ("^", "_"):
            operator = self.take()
            if operator in seen:
                raise MathTextError("Repeated subscript or exponent requires explicit grouping")
            seen.add(operator)
            start = self.pos
            value = self.argument()
            if self.pos - start > 3:
                value = f"mở ngoặc {value} đóng ngoặc"
            if operator == "_":
                base += " chỉ số " + value
            elif value in ("hai", "ba"):
                base += " bình phương" if value == "hai" else " lập phương"
            else:
                base += " mũ " + value
        return base

    def atom(self):
        self.depth += 1
        if self.depth > 32:
            raise MathTextError("Math nesting exceeds 32 levels")
        try:
            return self._atom()
        finally:
            self.depth -= 1

    def _atom(self):
        token = self.take()
        if token in ("+", "-", r"\pm"):
            return {"+": "dương", "-": "âm", r"\pm": "cộng trừ"}[token] + " " + self.factor()
        if token.isascii() and token.isalpha() and len(token) == 1:
            return self.letter(token.lower())
        if token[0] in "0123456789":
            return _number(token)
        if token in _NAMES:
            return _NAMES[token]
        if token == r"\frac":
            numerator, denominator = self.argument(), self.argument()
            return f"phân số, tử là {numerator}, mẫu là {denominator}, hết phân số"
        if token in (r"\sqrt", r"\cbrt"):
            degree = "ba" if token == r"\cbrt" else "hai"
            if self.peek() == "[":
                self.take()
                degree = self.expression({"]"})
                self.expect("]")
            return f"căn bậc {degree} của {self.argument()}, hết căn"
        if token in (r"\sum", r"\int"):
            return self.large_operator(token)
        if token in _CLOSE:
            return self.group(token)
        raise MathTextError(f"Unsupported mathematical token: {token!r}")

    def letter(self, token):
        name = _LETTERS[token]
        if token not in "fgh" or self.peek() != "(":
            return name
        self.take()
        value = self.expression({")"})
        self.expect(")")
        return f"{name} của mở ngoặc {value} đóng ngoặc"

    def group(self, opening):
        closing = _CLOSE[opening]
        if opening in ("[", "("):
            # Both [a,b), (a,b] and closed/open intervals are supported.
            left = self.expression({",", ")", "]"})
            if self.peek() == ",":
                self.take()
                right = self.expression({")", "]", ","})
                end = self.take()
                return _interval_reading(opening, end, left, right)
            self.expect(closing)
            return f"mở ngoặc {left} đóng ngoặc"
        inside = self.expression({closing})
        self.expect(closing)
        return f"mở ngoặc {inside} đóng ngoặc"

    def large_operator(self, token):
        bounds = {}
        while self.peek() in ("_", "^"):
            key = self.take()
            if key in bounds:
                raise MathTextError("Repeated operator bound")
            bounds[key] = self.argument()
        if set(bounds) not in (set(), {"_", "^"}):
            raise MathTextError("Provide both lower and upper operator bounds")
        name = "tổng" if token == r"\sum" else "tích phân"
        if bounds:
            name += f" từ {bounds['_']} đến {bounds['^']}"
        stops = {"}", ")", "]"}
        body = self.expression(stops, differential=token == r"\int")
        if token == r"\sum":
            return f"{name} của {body}, hết tổng"
        if not self._at_differential(stops):
            raise MathTextError("An integral must end with an explicit differential, e.g. dx")
        self.take()
        variable = _LETTERS[self.take()]
        return f"{name} của {body} theo {variable}, hết tích phân"


def verbalize_math(expression: str) -> str:
    """Read one explicit formula in Vietnamese; unsupported notation raises.

    Adjacent variables mean multiplication; decimal numbers use a dot, while
    commas separate interval endpoints. Scope markers make nesting audible.
    """
    parser = _Parser(expression)
    result = parser.expression()
    if parser.peek() is not None:
        raise MathTextError("Unconsumed mathematical input")
    return result


def normalize_math_text(text: str) -> str:
    """Replace only explicit math spans in prose, before ordinary normalization.

    Accepts ``<math>…</math>``, ``$…$``, ``$$…$$``, ``\\(…\\)`` and ``\\[…\\]``.
    Unmarked prose (including emotion tags) is retained verbatim. The caller
    chooses math mode; an unmatched opener or unsupported expression raises.
    Pass SRT cue text, not timestamps or complete subtitle files.
    """
    delimiters = {"<math>": "</math>", "$$": "$$", "$": "$",
                  r"\(": r"\)", r"\[": r"\]"}
    opener = re.compile(r"<math>|(?<!\\)\${1,2}|\\\(|\\\[")
    pieces, pos = [], 0
    while pos < len(text):
        match = opener.search(text, pos)
        if match is None:
            pieces.append(text[pos:])
            break
        index, start = match.start(), match.group()
        end = delimiters[start]
        stop = text.find(end, index + len(start))
        if stop < 0:
            raise MathTextError(f"Unclosed math delimiter: {start!r}")
        pieces.extend((text[pos:index], " ", verbalize_math(text[index + len(start):stop]), " "))
        pos = stop + len(end)
    return "".join(pieces)
