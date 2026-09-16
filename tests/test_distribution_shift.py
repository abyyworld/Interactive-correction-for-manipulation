"""The distribution-shift measurement has to be arithmetic, not vibes.

These run without the simulator: the interesting failure is getting the two
distributions the wrong way round, or scoring the driver against itself, and
both show up against hand-computed numbers.
"""

import numpy as np

from icm.eval.distribution_shift import ShiftResult, _l1, _nearest_neighbour_error


def test_l1_is_mean_absolute_error_per_element():
    assert _l1(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.0
    # |1-0| + |2-0| over two elements.
    assert _l1(np.array([1.0, 2.0]), np.array([0.0, 0.0])) == 1.5


def test_nearest_neighbour_excludes_the_point_itself():
    """Leave-one-out, or every point predicts itself and the bound is zero."""
    states = np.array([[0.0], [0.1], [5.0], [5.1]])
    actions = np.array([[0.0], [0.0], [1.0], [1.0]])
    # Each point's closest *other* point carries the same action, so a correct
    # implementation returns 0. One that matched a point to itself would also
    # return 0, which is why the next test separates them.
    assert _nearest_neighbour_error(states, actions) == 0.0


def test_nearest_neighbour_is_not_free():
    """A neighbour with a different action costs exactly that difference."""
    states = np.array([[0.0], [1.0]])
    actions = np.array([[0.0], [2.0]])
    # Two points, each other's only neighbour: both are wrong by 2.
    assert _nearest_neighbour_error(states, actions) == 2.0


def test_nearest_neighbour_needs_two_points():
    assert np.isnan(_nearest_neighbour_error(np.array([[0.0]]), np.array([[0.0]])))


def test_ratio_is_policy_over_expert():
    """The headline is the ratio, so it must not silently invert."""
    r = ShiftResult(
        expert_states=0.05,
        policy_states=0.20,
        nearest_neighbour=0.10,
        n_expert_states=10,
        n_policy_states=20,
        episodes=2,
    )
    assert r.ratio == 4.0
    assert r.to_dict()["ratio"] == 4.0


def test_ratio_does_not_divide_by_zero():
    r = ShiftResult(0.0, 0.2, 0.1, 1, 1, 1)
    assert np.isnan(r.ratio)
