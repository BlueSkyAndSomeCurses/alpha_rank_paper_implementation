"""
Kuhn and Leduc poker with exact solvers, written from the rules in section 3.4.

Each game is a small immutable state class. GameTree enumerates it once, after which
expected payoffs, best responses, and equilibria are array operations.
"""

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_array, hstack


CHANCE = -1
TERMINAL = -2


@dataclass(frozen=True)
class Kuhn:
    """
    Kuhn poker for two or more players with a deck of one card more than players.

    Everyone antes 1 chip and gets one card. Players pass or bet their last chip
    until someone bets; then each other player passes (folds) or bets (calls) once.
    The highest card still in wins the pot. Actions: 0 passes, 1 bets.
    """

    players: int
    cards: tuple[int, ...] = ()
    bets: tuple[int, ...] = ()

    @property
    def player(self) -> int:
        """
        Return the player to act, CHANCE during the deal, or TERMINAL.
        """
        if len(self.cards) < self.players:
            return CHANCE
        limit = self.bets.index(1) + self.players if 1 in self.bets else self.players
        return TERMINAL if len(self.bets) == limit else len(self.bets) % self.players

    @property
    def actions(self) -> tuple[int, ...]:
        """
        List legal actions, or the undealt cards, which are equally likely.
        """
        if self.player == CHANCE:
            return tuple(card for card in range(self.players + 1) if card not in self.cards)
        return (0, 1)

    def child(self, action: int) -> "Kuhn":
        """
        Deal a card or take an action.
        """
        if self.player == CHANCE:
            return Kuhn(self.players, self.cards + (action,))
        return Kuhn(self.players, self.cards, self.bets + (action,))

    @property
    def infoset(self) -> tuple:
        """
        Return what the player to act knows: their card and the betting so far.
        """
        return self.cards[self.player], self.bets

    @property
    def returns(self) -> tuple[int, ...]:
        """
        Return each player's net winnings at the end of the game.
        """
        # A player's only bet, if any, is in their last action.
        put_in = [1 + (1 in self.bets[k::self.players]) for k in range(self.players)]
        contenders = [k for k in range(self.players) if 1 not in self.bets or put_in[k] == 2]
        winner = max(contenders, key=lambda k: self.cards[k])
        return tuple(sum(put_in) * (k == winner) - put_in[k] for k in range(self.players))


@dataclass(frozen=True)
class Leduc:
    """
    Two-player Leduc poker with jack, queen, and king in two suits.

    Everyone antes 1 chip and gets one card. Raises are 2 chips in the first round and
    4 in the second, at most two per round; a public card is shown in between. Player 0
    starts both rounds. Pairing the public card wins, then the higher rank; equal
    ranks split the pot. Actions: 0 folds, 1 checks or calls, 2 bets or raises.
    """

    cards: tuple[int, ...] = ()
    rounds: tuple[tuple[int, ...], ...] = ((),)

    @staticmethod
    def closed(bets: tuple[int, ...]) -> bool:
        """
        Report whether a betting round ended with a call or with two checks.
        """
        return len(bets) >= 2 and bets[-1] == 1

    @property
    def player(self) -> int:
        """
        Return the player to act, CHANCE during a deal, or TERMINAL.
        """
        if len(self.cards) < 2:
            return CHANCE
        bets = self.rounds[-1]
        if 0 in bets:
            return TERMINAL
        if self.closed(bets):
            return CHANCE if len(self.rounds) == 1 else TERMINAL
        return len(bets) % 2

    @property
    def actions(self) -> tuple[int, ...]:
        """
        List legal actions, or the undealt cards, which are equally likely.
        """
        if self.player == CHANCE:
            return tuple(card for card in range(6) if card not in self.cards)
        bets = self.rounds[-1]
        facing_raise = bool(bets) and bets[-1] == 2
        return (0,) * facing_raise + (1,) + (2,) * (bets.count(2) < 2)

    def child(self, action: int) -> "Leduc":
        """
        Deal a card or take an action.
        """
        if self.player == CHANCE:
            rounds = self.rounds + ((),) if len(self.cards) == 2 else self.rounds
            return Leduc(self.cards + (action,), rounds)
        return Leduc(self.cards, self.rounds[:-1] + (self.rounds[-1] + (action,),))

    @property
    def infoset(self) -> tuple:
        """
        Return what the player to act knows: private card, public card, and betting.
        """
        return self.cards[self.player], self.cards[2:], self.rounds

    @property
    def returns(self) -> tuple[int, ...]:
        """
        Return each player's net winnings at the end of the game.
        """
        put_in = [1, 1]
        for size, bets in zip((2, 4), self.rounds):
            level = max(put_in)
            for turn, action in enumerate(bets):
                if action == 2:
                    level += size
                if action:
                    put_in[turn % 2] = level
        if 0 in self.rounds[-1]:
            loser = (len(self.rounds[-1]) - 1) % 2
        else:
            # Cards 2r and 2r+1 share rank r.
            ranks = [card // 2 for card in self.cards]
            strength = [(rank == ranks[2], rank) for rank in ranks[:2]]
            if strength[0] == strength[1]:
                return 0, 0
            loser = strength.index(min(strength))
        return (-put_in[0], put_in[0]) if loser == 0 else (put_in[1], -put_in[1])


class GameTree:
    """
    All terminal histories of a game, in sequence form.

    A sequence is a pair (information set, action), numbered per player from 1;
    sequence 0 means that the player has not acted. Policies are arrays with one
    probability per sequence. Arrays over terminals:

    chance: probability of the cards.
    returns: net winnings, one row per player.
    paths[k]: player k's sequences in order, padded with sequence 0.
    """

    def __init__(self, root):
        self.players = len(self._first_terminal(root).returns)
        self.root = root
        # Per player: information set to its index, legal actions, first sequence, parent sequence.
        self.infosets = [{} for _ in range(self.players)]
        self.legal = [[] for _ in range(self.players)]
        self.first = [[] for _ in range(self.players)]
        self.parent = [[] for _ in range(self.players)]
        self.sequences = [1] * self.players
        rows = []
        self._walk(root, 1.0, ((),) * self.players, rows)
        self.chance = np.array([row[0] for row in rows])
        self.returns = np.array([row[1] for row in rows], dtype=float).T
        self.paths = []
        for k in range(self.players):
            paths = [row[2][k] for row in rows]
            width = max(map(len, paths))
            self.paths.append(np.array([path + (0,) * (width - len(path)) for path in paths]))
        self.last = [np.array([row[2][k][-1] if row[2][k] else 0 for row in rows]) for k in range(self.players)]

    @staticmethod
    def _first_terminal(state):
        while state.player != TERMINAL:
            state = state.child(state.actions[0])
        return state

    def _walk(self, state, chance, paths, rows):
        if state.player == TERMINAL:
            rows.append((chance, state.returns, paths))
            return
        if state.player == CHANCE:
            for card in state.actions:
                self._walk(state.child(card), chance / len(state.actions), paths, rows)
            return
        k, key = state.player, state.infoset
        if key not in self.infosets[k]:
            self.infosets[k][key] = len(self.legal[k])
            self.legal[k].append(state.actions)
            self.first[k].append(self.sequences[k])
            self.parent[k].append(paths[k][-1] if paths[k] else 0)
            self.sequences[k] += len(state.actions)
        start = self.first[k][self.infosets[k][key]]
        for offset, action in enumerate(state.actions):
            path = paths[k] + (start + offset,)
            self._walk(state.child(action), chance, paths[:k] + (path,) + paths[k + 1:], rows)

    def uniform(self, player: int) -> np.ndarray:
        """
        Return the policy that picks every legal action with equal probability.
        """
        policy = np.ones(self.sequences[player])
        for start, legal in zip(self.first[player], self.legal[player]):
            policy[start:start + len(legal)] = 1 / len(legal)
        return policy

    def reach(self, player: int, policy: np.ndarray) -> np.ndarray:
        """
        Return the player's own contribution to the probability of each terminal.
        """
        return policy[self.paths[player]].prod(axis=1)

    def best_response(self, player: int, weights: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Maximize the sum of weights * returns over the player's deterministic policies.

        weights holds chance times the other players' reach. Ties, including all
        unreachable information sets, go to the lowest-numbered action.
        """
        values = np.bincount(self.last[player], weights * self.returns[player], self.sequences[player])
        policy = np.zeros(self.sequences[player])
        policy[0] = 1
        # Children are numbered after their parents, so work backwards.
        for start, legal, parent in reversed(list(zip(self.first[player], self.legal[player], self.parent[player]))):
            options = values[start:start + len(legal)]
            best = int(np.argmax(options))
            policy[start + best] = 1
            values[parent] += options[best]
        return policy, float(values[0])

    def metagame(self, policies: list[list[np.ndarray]]) -> np.ndarray:
        """
        Return expected payoffs, indexed by player and then by each player's policy.
        """
        reaches = [np.stack([self.reach(k, policy) for policy in options]) for k, options in enumerate(policies)]
        # Leave out a constant chance factor until the end. Kuhn sums are then exact, so ties stay ties.
        constant = np.all(self.chance == self.chance[0])
        joint = self.returns * (1 if constant else self.chance)
        for reach in reaches:
            # Add one strategy axis just before the terminal axis.
            joint = joint[..., None, :] * reach
        return joint.sum(axis=-1) * (self.chance[0] if constant else 1)

    @cached_property
    def value(self) -> float:
        """
        Solve a two-player zero-sum game exactly by linear programming in sequence form.

        This is the first player's payoff under any Nash equilibrium.
        """
        if self.players != 2 or np.any(self.returns.sum(axis=0)):
            raise ValueError("value needs a two-player zero-sum game")
        payoff = coo_array((self.chance * self.returns[0], (self.last[0], self.last[1])), shape=tuple(self.sequences)).tocsr()

        def flows(player):
            rows, columns, entries = [0], [0], [1.0]
            for i, (start, legal, parent) in enumerate(zip(self.first[player], self.legal[player], self.parent[player]), 1):
                rows += [i] * (len(legal) + 1)
                columns += [parent, *range(start, start + len(legal))]
                entries += [-1.0] + [1.0] * len(legal)
            return coo_array((entries, (rows, columns)), shape=(len(self.legal[player]) + 1, self.sequences[player])).tocsr()

        own, other = flows(0), flows(1)
        # Maximize v[0] subject to F'v <= A'x, Ex = e, x >= 0.
        x_size, v_size = own.shape[1], other.shape[0]
        cost = np.zeros(x_size + v_size)
        cost[x_size] = -1
        target = np.zeros(own.shape[0])
        target[0] = 1
        solution = linprog(
            cost, A_ub=hstack([-payoff.T, other.T]).tocsr(), b_ub=np.zeros(other.shape[1]),
            A_eq=hstack([own, coo_array((own.shape[0], v_size))]).tocsr(), b_eq=target,
            bounds=[(0, None)] * x_size + [(None, None)] * v_size, method="highs",
        )
        if not solution.success:
            raise ArithmeticError(solution.message)
        return -solution.fun


@lru_cache
def kuhn_tree(players: int) -> GameTree:
    """
    Enumerate Kuhn poker once per player count.
    """
    return GameTree(Kuhn(players))


@lru_cache
def leduc_tree() -> GameTree:
    """
    Enumerate Leduc poker once.
    """
    return GameTree(Leduc())


def fictitious_play(tree: GameTree, rounds: int) -> list[list[np.ndarray]]:
    """
    Run extensive-form fictitious play and return every player's oracles.

    Oracle 0 is uniform random. Oracle t is a best response when each opponent mixes
    uniformly over their oracles 0 to t-1. Summing reach instead of averaging it only
    rescales the objective, and for Kuhn poker keeps all values exact in float64
    apart from the common chance probability, which is therefore left out too.
    """
    if np.ptp(tree.chance) > 1e-15:
        raise ValueError("this implementation assumes equally likely deals")
    oracles = [[tree.uniform(k)] for k in range(tree.players)]
    for _ in range(rounds):
        mixtures = [sum(tree.reach(k, policy) for policy in options) for k, options in enumerate(oracles)]
        responses = []
        for k in range(tree.players):
            others = np.prod([mixtures[j] for j in range(tree.players) if j != k], axis=0)
            responses.append(tree.best_response(k, others)[0])
        for options, response in zip(oracles, responses):
            options.append(response)
    return oracles


def sample_metagame(tree: GameTree, policies: list[list[np.ndarray]], episodes: int, seed: int) -> np.ndarray:
    """
    Play episodes for every joint profile and return each player's total winnings.

    Each card and action uses one draw from NumPy's legacy generator, in playing
    order, even when only one outcome is possible. OpenSpiel does the same, which
    makes the paper's sample reproducible.
    """
    rng = np.random.RandomState(seed)
    shape = tuple(map(len, policies))
    totals = np.zeros((tree.players, *shape), dtype=int)
    children = defaultdict(dict)
    details = {}

    def describe(state):
        if state not in details:
            k = state.player
            start = tree.first[k][tree.infosets[k][state.infoset]] if k >= 0 else None
            details[state] = k, start, None if k == TERMINAL else state.actions, state.returns if k == TERMINAL else None
        return details[state]

    for profile in product(*map(range, shape)):
        chosen = [options[strategy] for options, strategy in zip(policies, profile)]
        for _ in range(episodes):
            state = tree.root
            while True:
                k, start, actions, returns = describe(state)
                if k == TERMINAL:
                    break
                draw = rng.random_sample()
                if k == CHANCE:
                    index = int(draw * len(actions))
                else:
                    index, total = 0, chosen[k][start]
                    while draw >= total and index < len(actions) - 1:
                        index += 1
                        total += chosen[k][start + index]
                if index not in children[state]:
                    children[state][index] = state.child(actions[index])
                state = children[state][index]
            totals[(slice(None), *profile)] += returns
    return totals
