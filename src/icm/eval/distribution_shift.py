"""Where the behaviour-cloning error actually lives.

A policy can fit its demonstrations well and still fail, because it is scored
on states the *demonstrator* visited and then asked to drive from states it
reaches itself. Quoting one number without the other makes a distribution
problem look like a fitting problem, so both are measured here, on the same
policy, against the same expert.

Three quantities, all mean absolute error per action dimension:

``expert_states``
    The policy's error at states the scripted expert drives through. This is
    the training distribution, and the number a validation split reports.
``policy_states``
    The policy's error at states the policy itself drives into, with the
    expert queried at each one for what it would have done. Nothing about the
    policy changed; only where it is being asked.
``nearest_neighbour``
    A reference point for ``expert_states``. Each expert state is predicted by
    the action of its closest *other* expert state. A learned policy that
    cannot beat "copy the nearest demonstration" has not fitted anything, so
    this separates "fits badly" from "fits well and is asked the wrong
    question".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class ShiftResult:
    expert_states: float
    policy_states: float
    nearest_neighbour: float
    n_expert_states: int
    n_policy_states: int
    episodes: int

    @property
    def ratio(self) -> float:
        """How much worse the policy is where it actually goes."""
        return self.policy_states / self.expert_states if self.expert_states else float("nan")

    def to_dict(self) -> dict:
        return {**asdict(self), "ratio": self.ratio}


def _l1(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.abs(np.asarray(pred) - np.asarray(target)).mean())


def _nearest_neighbour_error(
    states: np.ndarray, actions: np.ndarray, episodes: np.ndarray | None = None
) -> float:
    """Predict each action from the closest state in a *different* episode.

    Leaving out only the point itself makes this bound far too strong: at 20 Hz
    the previous frame of the same trajectory is nearly the same state with
    nearly the same action, so the "nearest neighbour" is really the same
    demonstration one step earlier. Excluding the whole source episode asks the
    question that matters, which is whether a *different* demonstration
    generalises to this state.
    """
    if len(states) < 2:
        return float("nan")
    # Squared euclidean via the expansion, so this stays one matmul rather than
    # a python loop over what can be tens of thousands of frames.
    sq = (states**2).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * states @ states.T
    if episodes is None:
        np.fill_diagonal(d2, np.inf)
    else:
        d2[episodes[:, None] == episodes[None, :]] = np.inf
    nearest = d2.argmin(1)
    usable = np.isfinite(d2[np.arange(len(d2)), nearest])
    if not usable.any():
        return float("nan")
    return _l1(actions[nearest[usable]], actions[usable])


class _Recorder:
    """Drives with one agent while asking the other what it would have done."""

    def __init__(self, driver, queried, state_key: str = "privileged"):
        self.driver, self.queried = driver, queried
        self.state_key = state_key
        self.driver_actions: list[np.ndarray] = []
        self.queried_actions: list[np.ndarray] = []
        self.states: list[np.ndarray] = []

    def reset(self, env, seed=None):
        self.driver.reset(env, seed=seed)
        self.queried.reset(env, seed=seed)

    def act(self, env, obs, info, step):
        action = self.driver.act(env, obs, info, step)
        # Queried first-hand at this state rather than replayed from a
        # recording: the scripted expert is a function of the environment, not
        # of a stored observation.
        self.queried_actions.append(np.asarray(self.queried.act(env, obs, info, step)))
        self.driver_actions.append(np.asarray(action))
        self.states.append(np.asarray(obs[self.state_key], dtype=np.float64))
        return action


def measure(
    policy_agent,
    expert_agent,
    env,
    *,
    episodes: int = 50,
    seed: int = 0,
    state_key: str = "privileged",
) -> ShiftResult:
    """Roll both distributions and score the policy on each."""
    from .rollout import rollout

    expert_states: list[np.ndarray] = []
    expert_targets: list[np.ndarray] = []
    expert_episode: list[int] = []
    expert_err: list[float] = []
    policy_err: list[float] = []
    n_policy = 0

    for i in range(episodes):
        # Expert drives: the training distribution.
        pair = _Recorder(expert_agent, policy_agent, state_key)
        rollout(env, pair, seed=seed * 1000 + i, record_agent_as="expert")
        expert_targets.extend(pair.driver_actions)
        expert_states.extend(pair.states)
        expert_episode.extend([i] * len(pair.states))
        expert_err.extend(
            _l1(p, e) for p, e in zip(pair.queried_actions, pair.driver_actions, strict=True)
        )

        # Policy drives: where it actually goes.
        pair2 = _Recorder(policy_agent, expert_agent, state_key)
        rollout(env, pair2, seed=seed * 1000 + i)
        policy_err.extend(
            _l1(p, e) for p, e in zip(pair2.driver_actions, pair2.queried_actions, strict=True)
        )
        n_policy += len(pair2.driver_actions)

    states = np.asarray(expert_states, dtype=np.float64)
    actions = np.asarray(expert_targets, dtype=np.float64)
    return ShiftResult(
        expert_states=float(np.mean(expert_err)),
        policy_states=float(np.mean(policy_err)),
        nearest_neighbour=_nearest_neighbour_error(
            states, actions, np.asarray(expert_episode)
        ),
        n_expert_states=len(actions),
        n_policy_states=n_policy,
        episodes=episodes,
    )



__all__ = ["ShiftResult", "measure"]
