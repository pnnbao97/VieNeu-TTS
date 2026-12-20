"""Native v3 Turbo stop selection, without any voice data or model downloads."""
import pytest

from vieneu._v3_turbo_engine.late_eos import stop_length


# Rounded EOS minus continue logits from the end of the #213 FP32 replay.
TAIL = [-9.81, -6.66, -1.84, -2.82, -3.18, -2.47, -0.37, -0.29,
        -1.40, -1.92, -0.83, -0.36, -0.95, -0.97, -0.19, 0.20]


def test_delayed_stop_keeps_the_first_peak_frame():
    assert stop_length([-10.] * 37 + TAIL, minimum=16) == 40


@pytest.mark.parametrize("scores", [
    [], [0.2], [-10., -1., 0.4], TAIL[:-1],
    [-8., -1., -2., -8., -9., -10., -9., -8., -7., -1., 0.1],
    [-3., -2., -1.8, -1.7, -1.6, -1.5, -1.4, -1.3, -1., 0.3],
    [float("nan")] + TAIL, TAIL + [float("inf")],
])
def test_no_recovery_for_ambiguous_or_normal_stops(scores):
    assert stop_length(scores, minimum=1) == len(scores)


def test_no_recovery_below_minimum_duration():
    assert stop_length(TAIL, minimum=12) == len(TAIL)


@pytest.mark.parametrize("pair, expected", [
    ([-0.40, -0.40], 2),
    ([-0.41, -0.40], 13),
    ([-0.40, -0.41], 13),
    ([-1.00, -1.00], 13),
])
def test_recovery_requires_adjacent_near_stops(pair, expected):
    scores = [-8., -1., -2., -2., -2., -2., -2., *pair, -1., -1., -1., 0.3]
    assert stop_length(scores, minimum=2) == expected


def test_isolated_near_stops_do_not_count_as_a_pair():
    scores = [-8., -1., -2., -0.1, -2., -0.2, -2., -2., -2., 0.3]
    assert stop_length(scores, minimum=2) == len(scores)


def test_short_pause_after_please_wait_is_preserved():
    scores = [-8.] * 7 + [-0.85, -1.11, -1.86, -1.31, -0.65, -0.44, -0.11, -2.58, 0.38]
    assert stop_length(scores, minimum=4) == len(scores)

@pytest.mark.parametrize("following", [[], [-1.], [-1., -1.], [-1., -5., -1.]])
def test_leave_normal_endings_and_fading_stop_signals_alone(following):
    scores = [-8., -1., -2., -2., -2., -2., -2., -0.35, -0.2, *following, 0.3]
    assert stop_length(scores, minimum=2) == len(scores)
