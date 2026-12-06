"""
Validated payoff tables and deterministic indexing of monomorphic states.
"""

from dataclasses import dataclass
from itertools import product
from math import prod
from operator import index

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _integer(value: object, name: str) -> int:
    """
    Accept integer indices, including NumPy integers, but reject booleans.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, not a boolean")
    try:
        return index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc


@dataclass(frozen=True)
class ProfileSpace:
    """
    Index profiles in lexicographic order, with the last coordinate varying fastest.
    """

    strategy_counts: tuple[int, ...]

    def __post_init__(self):
        counts = tuple(_integer(n, "strategy count") for n in self.strategy_counts)
        if not counts or any(n < 1 for n in counts):
            raise ValueError("strategy counts must be nonempty and positive")
        object.__setattr__(self, "strategy_counts", counts)

    @property
    def size(self) -> int:
        """
        Return the number of joint profiles.
        """
        return prod(self.strategy_counts)

    def __iter__(self):
        return product(*(range(n) for n in self.strategy_counts))

    def encode(self, profile: tuple[int, ...]) -> int:
        """
        Convert a zero-based profile to its flat state index.
        """
        profile = tuple(profile)
        if len(profile) != len(self.strategy_counts):
            raise ValueError("profile must have one coordinate per population")
        result = 0
        for coordinate, count in zip(profile, self.strategy_counts):
            coordinate = _integer(coordinate, "profile coordinate")
            if not 0 <= coordinate < count:
                raise ValueError("profile coordinate out of bounds")
            result = result * count + coordinate
        return result

    def decode(self, state: int) -> tuple[int, ...]:
        """
        Convert a flat state index to its zero-based profile.
        """
        state = _integer(state, "state index")
        if not 0 <= state < self.size:
            raise ValueError("state index out of bounds")
        coordinates = []
        for count in reversed(self.strategy_counts):
            state, coordinate = divmod(state, count)
            coordinates.append(coordinate)
        return tuple(reversed(coordinates))


def _payoff_array(values: ArrayLike) -> NDArray[np.float64]:
    """
    Copy finite real payoffs into a read-only float64 array.
    """
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise ValueError("payoffs must contain real numbers")
    array = np.array(raw, dtype=np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError("payoffs must be finite")
    array.setflags(write=False)
    return array


def _labels(values, count: int) -> tuple[str, ...]:
    """
    Validate unique strategy names within a population.
    """
    labels = tuple(str(i) for i in range(count)) if values is None else tuple(values)
    if len(labels) != count or any(not isinstance(s, str) or not s.strip() for s in labels):
        raise ValueError("provide one nonempty string label per strategy")
    if len(set(labels)) != count:
        raise ValueError("strategy labels must be unique within each population")
    return labels


@dataclass(frozen=True, eq=False)
class SymmetricGame:
    """
    Single-population pairwise game: payoffs[i, j] is the row strategy's payoff.

    The other player's payoff is payoffs[j, i]; the matrix itself need not
    equal its transpose. States are individual strategies, not strategy pairs.
    """

    payoffs: ArrayLike
    strategy_labels: tuple[str, ...] | None = None

    def __post_init__(self):
        payoffs = _payoff_array(self.payoffs)
        if payoffs.ndim != 2 or payoffs.shape[0] != payoffs.shape[1] or not payoffs.size:
            raise ValueError("symmetric mode requires a nonempty square payoff matrix")
        object.__setattr__(self, "payoffs", payoffs)
        object.__setattr__(self, "strategy_labels", _labels(self.strategy_labels, payoffs.shape[0]))

    @property
    def profiles(self) -> ProfileSpace:
        """
        Return the single-population state space.
        """
        return ProfileSpace((self.payoffs.shape[0],))


@dataclass(frozen=True, eq=False)
class MultiPopulationGame:
    """
    One payoff tensor per player, all using the same player-axis order.

    payoffs[k][s] gives player k's payoff at joint profile s. For two players,
    both matrices have shape (row strategies, column strategies).
    """

    payoffs: tuple[ArrayLike, ...]
    strategy_labels: tuple[tuple[str, ...], ...] | None = None

    def __post_init__(self):
        payoffs = tuple(_payoff_array(values) for values in self.payoffs)
        if not payoffs:
            raise ValueError("provide at least one payoff tensor")
        shape = payoffs[0].shape
        if len(shape) != len(payoffs) or any(n == 0 for n in shape):
            raise ValueError("each payoff tensor must have one nonempty axis per player")
        if any(values.shape != shape for values in payoffs):
            raise ValueError("all payoff tensors must have the same shape")
        labels = self.strategy_labels
        if labels is None:
            labels = (None,) * len(shape)
        else:
            labels = tuple(labels)
        if len(labels) != len(shape):
            raise ValueError("provide strategy labels for each population")
        object.__setattr__(self, "payoffs", payoffs)
        object.__setattr__(self, "strategy_labels", tuple(_labels(v, n) for v, n in zip(labels, shape)))

    @property
    def profiles(self) -> ProfileSpace:
        """
        Return the joint strategy-profile space.
        """
        return ProfileSpace(self.payoffs[0].shape)
