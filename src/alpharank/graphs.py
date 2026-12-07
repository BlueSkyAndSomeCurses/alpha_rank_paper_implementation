"""
Weak-response graphs and deterministic strongly connected component analysis.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, issparse
from scipy.sparse.csgraph import connected_components

from alpharank.games import MultiPopulationGame, SymmetricGame
from alpharank.transitions import _deviations


@dataclass(frozen=True)
class GraphComponents:
    """
    Components and sink components as tuples of original state indices.
    """

    components: tuple[tuple[int, ...], ...]
    sinks: tuple[tuple[int, ...], ...]


def graph_components(adjacency) -> GraphComponents:
    """
    Find SCCs and those with no outgoing edges, including isolated vertices.

    Positive entries denote edges. Accept dense or sparse nonnegative adjacency;
    weights do not affect connectivity. Component ordering is deterministic.
    """
    if issparse(adjacency):
        if adjacency.dtype.kind not in "biuf":
            raise ValueError("adjacency must contain real nonnegative values")
        graph = csr_matrix(adjacency, dtype=float, copy=True)
    else:
        raw = np.asarray(adjacency)
        if raw.ndim != 2 or raw.dtype.kind not in "biuf":
            raise ValueError("adjacency must be a real square matrix")
        graph = csr_matrix(raw, dtype=float)
    if graph.shape[0] != graph.shape[1] or graph.shape[0] == 0:
        raise ValueError("adjacency must be nonempty and square")
    if not np.isfinite(graph.data).all() or (graph.data < 0).any():
        raise ValueError("adjacency must contain finite nonnegative values")
    graph.eliminate_zeros()
    count, labels = connected_components(graph, directed=True, connection="strong")
    groups = [[] for _ in range(count)]
    for state, label in enumerate(labels):
        groups[label].append(state)
    components = tuple(sorted(tuple(group) for group in groups))
    closed = np.ones(count, dtype=bool)
    sources, targets = graph.nonzero()
    exits = labels[sources] != labels[targets]
    closed[labels[sources[exits]]] = False
    sinks = tuple(component for component in components if closed[labels[component[0]]])
    return GraphComponents(components, sinks)


def response_graph(game: SymmetricGame | MultiPopulationGame) -> csr_matrix:
    """
    Build weak-improvement edges in the state order of game.profiles.

    Multi-population edges follow Definition 2.4.20: one player's deviation
    weakly increases their payoff. Single-population mode uses the pairwise
    invasion comparison from Appendix 5.3. Exact ties create edges in both
    directions. Self-loops are omitted. This payoff-based graph is distinct
    from the positive-transition graph at finite alpha.
    """
    if not isinstance(game, (SymmetricGame, MultiPopulationGame)):
        raise TypeError("game must be a SymmetricGame or MultiPopulationGame")
    indices, indptr = [], [0]
    profiles = game.profiles
    for resident in profiles:
        for mutant, new, old in _deviations(game, resident):
            if new >= old:
                indices.append(profiles.encode(mutant))
        indptr.append(len(indices))
    result = csr_matrix((np.ones(len(indices), dtype=bool), indices, indptr),
                        shape=(profiles.size, profiles.size))
    result.sort_indices()
    return result
