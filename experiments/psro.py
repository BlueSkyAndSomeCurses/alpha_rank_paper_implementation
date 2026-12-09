"""
Policy-Space Response Oracles for Leduc poker, after Lanctot et al. 2017.

Agents always choose among fold, call, and raise. An illegal choice costs 14 chips and is
replaced by a random legal move, so agents must learn the rules too and the game is
not zero-sum. Oracles are small neural networks trained with deep Q-learning.
"""

from dataclasses import dataclass

import numpy as np

from experiments.poker import CHANCE, TERMINAL, Leduc, leduc_tree


ACTIONS = 3
PENALTY = -14.0


@dataclass(frozen=True)
class Settings:
    """
    Training settings.

    Values marked (paper) come from Lanctot et al. 2017, appendix on two-player Leduc.
    The learning algorithm is simpler: DQN instead of ReActor, without an LSTM layer.
    """

    epochs: int = 3
    episodes: int = 25_000  # per oracle (paper: 25,000, increased later to 250,000)
    hidden: int = 128  # two hidden layers of this size (paper)
    learning_rate: float = 5e-4  # (paper)
    target_period: int = 1000  # updates between target network copies (paper)
    gamma: float = 0.4  # least total weight spread over all policies by the meta-solver (paper's best)
    parallel: int = 64  # simultaneous games
    batch: int = 128
    updates: int = 4  # gradient steps per round of simultaneous decisions
    final_exploration: float = 0.1  # reached halfway through training


class LeducTable:
    """
    Leduc poker as lookup arrays, for playing many games at once.
    """

    def __init__(self):
        self.tree = leduc_tree()
        states, index = [Leduc()], {Leduc(): 0}
        children = []
        for state in states:  # grows while iterating
            row = []
            if state.player != TERMINAL:
                for action in state.actions:
                    child = state.child(action)
                    index[child] = len(states)
                    states.append(child)
                    row.append(index[child])
            children.append(row)
        self.player = np.array([state.player for state in states])
        self.returns = np.array([state.returns if state.player == TERMINAL else (0, 0) for state in states], dtype=float)
        self.infoset = np.array([self.tree.infosets[state.player][state.infoset] if state.player >= 0 else 0
                                 for state in states])
        self.width = np.array([len(row) for row in children])
        self.deal = np.zeros((len(states), 6), dtype=int)
        self.move = np.full((len(states), ACTIONS), -1)
        for i, (state, row) in enumerate(zip(states, children)):
            if state.player == CHANCE:
                self.deal[i, :len(row)] = row
            elif state.player >= 0:
                self.move[i, list(state.actions)] = row
        count = len(self.tree.legal[0])
        self.legal = np.zeros((2, count, ACTIONS), dtype=bool)
        self.features = np.zeros((2, count, 36))
        for k in range(2):
            for (card, public, rounds), i in self.tree.infosets[k].items():
                self.legal[k, i, list(self.tree.legal[k][i])] = True
                self.features[k, i, card] = 1
                for shown in public:
                    self.features[k, i, 6 + shown] = 1
                for r, bets in enumerate(rounds):
                    for turn, action in enumerate(bets):
                        self.features[k, i, 12 + 12 * r + 3 * turn + action] = 1

    def legalize(self, player: int, policy: np.ndarray) -> np.ndarray:
        """
        Return the probabilities of the moves actually made, after replacing illegal ones.
        """
        legal = self.legal[player]
        illegal = (policy * ~legal).sum(axis=1, keepdims=True)
        return np.where(legal, policy + illegal / legal.sum(axis=1, keepdims=True), 0)

    def play(self, nodes: np.ndarray, actions: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
        """
        Apply chosen actions at decision nodes; return the next nodes and penalties.
        """
        following = self.move[nodes, actions]
        illegal = following < 0
        if illegal.any():
            options = self.move[nodes[illegal]] >= 0
            following[illegal] = self.move[nodes[illegal], np.argmax(rng.random(options.shape) * options, axis=1)]
        return following, illegal * PENALTY

    def advance(self, nodes: np.ndarray, learner: int, opponents: np.ndarray, choice: np.ndarray, rng) -> np.ndarray:
        """
        Deal cards and play the opponent's moves until the learner acts or the game ends.

        opponents stacks policy tables; choice says which one each game uses.
        """
        nodes = nodes.copy()
        while True:
            dealing = np.flatnonzero(self.player[nodes] == CHANCE)
            if dealing.size:
                here = nodes[dealing]
                nodes[dealing] = self.deal[here, (rng.random(dealing.size) * self.width[here]).astype(int)]
            moving = np.flatnonzero(self.player[nodes] == 1 - learner)
            if moving.size:
                here = nodes[moving]
                cumulative = opponents[choice[moving], self.infoset[here]].cumsum(axis=1)
                actions = (rng.random((moving.size, 1)) * cumulative[:, -1:] >= cumulative[:, :-1]).sum(axis=1)
                nodes[moving] = self.play(here, actions, rng)[0]
            if not dealing.size and not moving.size:
                return nodes

    def metagame(self, policies: list[list[np.ndarray]]) -> np.ndarray:
        """
        Compute both players' exact expected payoffs, including penalties.
        """
        tree = self.tree
        reaches, penalties = [], []
        for k in range(2):
            owner = np.repeat(np.arange(len(tree.legal[k])), [len(legal) for legal in tree.legal[k]])
            mine, costs = [], []
            for policy in policies[k]:
                # Sequence 0 pads paths: probability 1 and no penalty.
                moves = np.concatenate([[1], self.legalize(k, policy)[self.legal[k]]])
                illegal = np.concatenate([[0], (policy * ~self.legal[k]).sum(axis=1)[owner]])
                mine.append(tree.reach(k, moves))
                costs.append(PENALTY * illegal[tree.paths[k]].sum(axis=1))
            reaches.append(np.stack(mine))
            penalties.append(np.stack(costs))
        base = [tree.chance * returns for returns in tree.returns]
        rows, columns = reaches
        return np.stack([
            (rows * (base[0] + tree.chance * penalties[0])) @ columns.T,
            rows @ (columns * (base[1] + tree.chance * penalties[1])).T,
        ])

    def best_response(self, player: int, opponents: list[np.ndarray], mixture: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Compute an exact best response to a mixture of opponent policies, and its payoff.

        An illegal choice only adds a cost to a random legal move, so it is never better.
        """
        tree, other = self.tree, 1 - player
        reach = sum(weight * tree.reach(other, np.concatenate([[1], self.legalize(other, policy)[self.legal[other]]]))
                    for weight, policy in zip(mixture, opponents))
        sequence, value = tree.best_response(player, tree.chance * reach)
        policy = np.zeros((len(tree.legal[player]), ACTIONS))
        policy[self.legal[player]] = sequence[1:]
        return policy, value


class Network:
    """
    A ReLU network with two hidden layers, trained with Adam on chosen outputs.
    """

    def __init__(self, inputs: int, hidden: int, outputs: int, rng):
        sizes = (inputs, hidden, hidden, outputs)
        self.weights = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.weights[-1] *= 0.01
        self.weights += [np.zeros(b) for b in sizes[1:]]
        self.moments = [(np.zeros_like(w), np.zeros_like(w)) for w in self.weights]
        self.steps = 0

    def copy_weights(self) -> list[np.ndarray]:
        """
        Copy the weights for use as a target network.
        """
        return [w.copy() for w in self.weights]

    def forward(self, x: np.ndarray, weights=None) -> list[np.ndarray]:
        """
        Return the activations of every layer, ending with the outputs.
        """
        w = self.weights if weights is None else weights
        first = np.maximum(x @ w[0] + w[3], 0)
        second = np.maximum(first @ w[1] + w[4], 0)
        return [x, first, second, second @ w[2] + w[5]]

    def gradients(self, x: np.ndarray, actions: np.ndarray, targets: np.ndarray) -> list[np.ndarray]:
        """
        Differentiate the mean Huber loss between chosen outputs and targets.
        """
        x, first, second, out = self.forward(x)
        rows = np.arange(len(x))
        error = np.zeros_like(out)
        error[rows, actions] = np.clip(out[rows, actions] - targets, -1, 1) / len(x)
        back2 = (error @ self.weights[2].T) * (second > 0)
        back1 = (back2 @ self.weights[1].T) * (first > 0)
        return [x.T @ back1, first.T @ back2, second.T @ error, back1.sum(0), back2.sum(0), error.sum(0)]

    def train(self, x: np.ndarray, actions: np.ndarray, targets: np.ndarray, learning_rate: float) -> None:
        """
        Take one Adam step.
        """
        self.steps += 1
        scale = learning_rate * np.sqrt(1 - 0.999 ** self.steps) / (1 - 0.9 ** self.steps)
        for w, (mean, square), gradient in zip(self.weights, self.moments, self.gradients(x, actions, targets)):
            mean += 0.1 * (gradient - mean)
            square += 0.001 * (gradient ** 2 - square)
            w -= scale * mean / (np.sqrt(square) + 1e-8)


def train_oracle(table: LeducTable, learner: int, opponents: list[np.ndarray], mixture: np.ndarray,
                 settings: Settings, rng) -> np.ndarray:
    """
    Learn an approximate best response by playing; return its greedy policy table.

    The learner sees only its own observations and rewards. Each game draws one opponent
    policy from the mixture. Rewards are divided by 14.
    """
    features = table.features[learner]
    network = Network(features.shape[1], settings.hidden, ACTIONS, rng)
    target = network.copy_weights()
    opponents = np.stack(opponents)
    size = settings.parallel
    # Store every decision: information set, action, reward, and the next information set or -1.
    memory = np.zeros((settings.episodes * 5, 4))
    stored = updates = finished = 0

    def start(count):
        choice = rng.choice(len(mixture), size=count, p=mixture)
        return table.advance(np.zeros(count, dtype=int), learner, opponents, choice, rng), choice

    nodes, choice = start(size)
    while finished < settings.episodes:
        # An opponent can fold before the learner ever acts.
        while (over := np.flatnonzero(table.player[nodes] == TERMINAL)).size:
            finished += over.size
            nodes[over], choice[over] = start(over.size)
        here = table.infoset[nodes]
        explore = max(settings.final_exploration, 1 - 2 * (1 - settings.final_exploration) * finished / settings.episodes)
        actions = network.forward(features[here])[-1].argmax(axis=1)
        wander = rng.random(size) < explore
        actions[wander] = rng.integers(ACTIONS, size=wander.sum())
        nodes, rewards = table.play(nodes, actions, rng)
        nodes = table.advance(nodes, learner, opponents, choice, rng)
        ended = table.player[nodes] == TERMINAL
        rewards = rewards + table.returns[nodes, learner]
        if stored + size > len(memory):
            memory = np.concatenate([memory, np.zeros_like(memory)])
        memory[stored:stored + size] = np.stack(
            [here, actions, rewards / -PENALTY, np.where(ended, -1, table.infoset[nodes])], axis=1)
        stored += size
        for _ in range(settings.updates):
            rows = memory[rng.integers(stored, size=settings.batch)]
            state, action, following = (rows[:, i].astype(int) for i in (0, 1, 3))
            future = network.forward(features[following], target)[-1].max(axis=1)
            network.train(features[state], action, rows[:, 2] + np.where(following < 0, 0, future), settings.learning_rate)
            updates += 1
            if updates % settings.target_period == 0:
                target = network.copy_weights()
    policy = np.zeros((len(features), ACTIONS))
    policy[np.arange(len(features)), network.forward(features)[-1].argmax(axis=1)] = 1
    return policy


def project(x: np.ndarray, floor: float) -> np.ndarray:
    """
    Find the closest distribution whose entries are all at least floor.
    """
    mass = 1 - floor * len(x)
    shifted = x - floor
    ordered = np.sort(shifted)[::-1]
    excess = (ordered.cumsum() - mass) / np.arange(1, len(x) + 1)
    return np.maximum(shifted - excess[np.flatnonzero(ordered > excess)[-1]], 0) + floor


def projected_replicator(payoffs: np.ndarray, gamma: float, steps: int = 20_000, rate: float = 1e-2) -> list[np.ndarray]:
    """
    Run projected replicator dynamics from uniform and return time-averaged meta-strategies.

    Averaging matters when the dynamics cycle. Payoffs are divided by their range.
    """
    first, second = payoffs / max(np.ptp(payoffs), 1e-12)
    x, y = (np.full(n, 1 / n) for n in first.shape)
    totals = [np.zeros_like(x), np.zeros_like(y)]
    for _ in range(steps):
        gain_x, gain_y = first @ y, x @ second
        x, y = (project(p + rate * p * (gain - p @ gain), gamma / len(p)) for p, gain in ((x, gain_x), (y, gain_y)))
        totals[0] += x
        totals[1] += y
    return [total / total.sum() for total in totals]


@dataclass
class PSRORun:
    """
    Policies and payoffs from one PSRO run. Policy 0 of each player is uniform random.

    quality has one row per epoch and player: the oracle's payoff against the
    opponents it trained on, the exact best-response payoff, and the uniform policy's payoff.
    """

    policies: list[list[np.ndarray]]
    payoffs: np.ndarray
    mixtures: list[list[np.ndarray]]
    quality: list[dict]


def psro(settings: Settings = Settings(), seed: int = 0, exact: bool = False, table: LeducTable | None = None) -> PSRORun:
    """
    Grow both policy sets by one oracle per epoch, starting from uniform random.

    With exact=True, oracles are exact best responses instead of trained networks.
    """
    table = table or LeducTable()
    rng = np.random.default_rng(seed)
    count = len(table.tree.legal[0])
    policies = [[np.full((count, ACTIONS), 1 / ACTIONS)] for _ in range(2)]
    payoffs = table.metagame(policies)
    mixtures, quality = [], []
    for epoch in range(1, settings.epochs + 1):
        mixture = projected_replicator(payoffs, settings.gamma)
        mixtures.append(mixture)
        oracles = []
        for k in range(2):
            opponents, weights = policies[1 - k], mixture[1 - k]
            best, value = table.best_response(k, opponents, weights)
            oracle = best if exact else train_oracle(table, k, opponents, weights, settings, rng)
            oracles.append(oracle)
            tested = [[oracle, policies[k][0]], opponents]
            table_k = table.metagame(tested if k == 0 else tested[::-1])[k]
            earned = table_k @ weights if k == 0 else weights @ table_k
            quality.append({"epoch": epoch, "player": k, "oracle": float(earned[0]),
                            "best_response": value, "uniform": float(earned[1])})
        for options, oracle in zip(policies, oracles):
            options.append(oracle)
        payoffs = table.metagame(policies)
    return PSRORun(policies, payoffs, mixtures, quality)
