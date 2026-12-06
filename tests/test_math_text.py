"""Issue #178 examples and conservative handling of unsupported notation."""
import pytest

from vieneu_utils.math_text import MathTextError, normalize_math_text, verbalize_math


@pytest.mark.parametrize("formula,expected", [
    (r"A \cap B", "a giao bê"),
    ("A∩B", "a giao bê"),
    (r"A \cup B", "a hợp bê"),
    ("[0,2]", "đoạn từ không đến hai"),
    ("(0,2)", "khoảng từ không đến hai"),
    ("[0,2)", "nửa khoảng từ không đến hai, đóng bên trái"),
    ("(0,2]", "nửa khoảng từ không đến hai, đóng bên phải"),
    ("x∈[0,2]", "ích thuộc đoạn từ không đến hai"),
    (r"\frac{a+b}{c}", "phân số, tử là a cộng bê, mẫu là xê, hết phân số"),
    ("x^2", "ích bình phương"),
    ("x²", "ích bình phương"),
    ("x³", "ích lập phương"),
    ("y_1", "i dài chỉ số một"),
    (r"x^{a+b}", "ích mũ mở ngoặc a cộng bê đóng ngoặc"),
    (r"x_{i+1}", "ích chỉ số mở ngoặc i cộng một đóng ngoặc"),
    (r"\sqrt{x}", "căn bậc hai của ích, hết căn"),
    (r"\sqrt[3]{ABC}", "căn bậc ba của a nhân bê nhân xê, hết căn"),
    ("∛ABC", "căn bậc ba của a nhân bê nhân xê, hết căn"),
    ("√x", "căn bậc hai của ích, hết căn"),
    (r"\sum_{i=1}^{n} a_i", "tổng từ i bằng một đến en nờ của a chỉ số i, hết tổng"),
    (r"\int_a^b f(x)\,dx",
     "tích phân từ a đến bê của ép của mở ngoặc ích đóng ngoặc theo ích, hết tích phân"),
    ("-2≤x", "âm hai nhỏ hơn hoặc bằng ích"),
    (r"a \times b \ne c", "a nhân bê khác xê"),
    ("1.50", "một phẩy năm không"),
    (r"\left[0,2\right]", "đoạn từ không đến hai"),
    (r"\alpha+\beta≈π", "an pha cộng bê ta xấp xỉ bằng pi"),
    ("12.50+1", "12 phẩy năm không cộng một"),
    ("√12.50", "căn bậc hai của 12 phẩy năm không, hết căn"),
    ("A\u00a0∩\u2003B", "a giao bê"),
])
def test_formulas(formula, expected):
    assert verbalize_math(formula) == expected


def test_nested_fraction_retains_both_scopes():
    assert verbalize_math(r"\frac{1}{\frac{a}{b}}") == (
        "phân số, tử là một, mẫu là phân số, tử là a, mẫu là bê, "
        "hết phân số, hết phân số")


def test_complete_issue_inequality_keeps_both_sides():
    assert verbalize_math(r"\frac{a+b}{c} \ge \sqrt{x}") == (
        "phân số, tử là a cộng bê, mẫu là xê, hết phân số "
        "lớn hơn hoặc bằng căn bậc hai của ích, hết căn")


@pytest.mark.parametrize("formula", [
    "", " ", "x+", "{x", "x}", "[0,2", "()", r"\frac{x}", r"\sqrt{}",
    r"\unknown{x}", r"\input{file}", r"\begin{matrix}a\end{matrix}",
    "x^^2", "x_1_2", r"\sum_{i=1}a_i", r"\int_a^b f(x)", "x^12", "√", "(1,2,3)",
    "x" * 4097, "{" * 40 + "x" + "}" * 40, r"\sqrt" * 40 + "x",
    "١٢", "１２", "√١٢",
])
def test_invalid_or_unsupported_formulas_raise_without_dropping_tokens(formula):
    with pytest.raises(MathTextError):
        verbalize_math(formula)


@pytest.mark.parametrize("start,end", [("<math>", "</math>"), ("$", "$"),
                                        ("$$", "$$"), (r"\(", r"\)"), (r"\[", r"\]")])
def test_explicit_math_delimiters(start, end):
    assert normalize_math_text(f"Ta có {start}x^2{end}.") == "Ta có  ích bình phương ."


def test_srt_cue_with_several_formula_spans():
    cue = r"<math>A \cap B</math>, <math>B \cap C</math>, <math>[0,2]</math>, <math>m</math>."
    assert normalize_math_text(cue) == (
        " a giao bê ,  bê giao xê ,  đoạn từ không đến hai ,  em mờ .")


@pytest.mark.parametrize("text", ["", "Chào bạn. [cười]", "Giá 50.000đ/cp.", "x^2 + y_1", r"Giá \$5."])
def test_unmarked_prose_is_retained_exactly(text):
    assert normalize_math_text(text) == text


@pytest.mark.parametrize("text", ["Ta có $x^2", "<math>x</math><math>y", r"\(x", r"\[x"])
def test_unclosed_marked_span_raises(text):
    with pytest.raises(MathTextError):
        normalize_math_text(text)


def test_later_invalid_span_rejects_the_complete_input():
    with pytest.raises(MathTextError):
        normalize_math_text(r"$x^2$ rồi $\unknown{x}$")
