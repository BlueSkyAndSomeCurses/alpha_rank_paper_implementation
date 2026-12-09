"""
Rule tests for the Heroes III battle simulator and its tournaments.
"""

import pytest

from experiments import heroes3_study as study
from experiments.heroes3 import (
    DISTANCE, NEIGHBORS, TOWNS, Battle, army, behind, creatures, footprint, index, town_creatures, xy)
from experiments.heroes3_tactics import TACTICS


def idle(battle, stack):
    """
    A tactic that never does anything.
    """
    return ("defend",)


def duel(a, b, count_a=10, count_b=10, seed=0):
    """
    Put two single stacks on the field with idle tactics.
    """
    return Battle([[(a, count_a)], [(b, count_b)]], [idle, idle], seed=seed, log=True)


def place(battle, uid, x, y):
    battle.stacks[uid].head = index(x, y)


def test_fixture_has_seven_upgraded_creatures_per_town():
    assert len([c for c in creatures().values() if c.town]) == 63
    for town in TOWNS:
        assert [c.level for c in town_creatures(town)] == list(range(1, 8))
    # Shadow of Death values, not Horn of the Abyss ones.
    assert creatures()["Phoenix"].growth == 2
    assert creatures()["Magic Elemental"].cost == 800
    assert creatures()["Archangel"].size == 2


def test_hex_geometry():
    assert all(len(NEIGHBORS[index(x, y)]) == 6 for x in range(1, 14) for y in range(1, 10))
    for a in range(0, 165, 7):
        for b in NEIGHBORS[a]:
            assert DISTANCE[a][b] == 1 and a in NEIGHBORS[b]
    assert DISTANCE[index(0, 0)][index(14, 0)] == 14
    assert DISTANCE[index(0, 0)][index(14, 10)] == DISTANCE[index(14, 0)][index(0, 10)]
    assert xy(behind(index(5, 5), index(6, 5))) == (7, 5)
    assert footprint(index(1, 3), 2, 0) == (index(1, 3), index(0, 3))
    assert footprint(index(13, 3), 2, 1) == (index(13, 3), index(14, 3))
    assert footprint(index(0, 3), 2, 0) is None


def test_expected_damage_follows_the_formula():
    battle = duel("Halberdier", "Gnoll Marauder")
    halberdiers, gnolls = battle.stacks
    # 10 creatures, mean damage 2.5, attack 6 against defense 6.
    assert battle.damage(halberdiers, gnolls, False, expected=True) == pytest.approx(25)
    # 30 creatures: ten rolls scaled by three.
    assert battle.damage(halberdiers, gnolls, False, expected=True, count=30) == pytest.approx(75)
    battle = duel("Archangel", "Sprite")
    angels, sprites = battle.stacks
    # Attack 30 against defense 2 gives +140%.
    assert battle.damage(angels, sprites, False, expected=True) == pytest.approx(10 * 50 * 2.4)
    # Defense 30 against attack 2 is capped at -70%.
    assert battle.damage(sprites, angels, False, expected=True) == pytest.approx(10 * 2 * 0.3)


def test_hate_elements_jousting_and_penalties():
    battle = duel("Archangel", "Arch Devil", 1, 1)
    angel, devil = battle.stacks
    assert battle.damage(angel, devil, False, expected=True) == pytest.approx(50 * (1 + 0.1 + 0.5))
    battle = duel("Storm Elemental", "Magma Elemental", 1, 1)
    storm, magma = battle.stacks
    assert battle.damage(storm, magma, True, expected=True, penalty=False) == pytest.approx(5 * 0.95 * 2)
    battle = duel("Champion", "Halberdier", 1, 1)
    champion, halberdier = battle.stacks
    assert battle.damage(champion, halberdier, False, moved=6, expected=True) == pytest.approx(22.5 * 1.55)
    battle = duel("Champion", "Gnoll Marauder", 1, 1)
    champion, gnoll = battle.stacks
    assert battle.damage(champion, gnoll, False, moved=6, expected=True) == pytest.approx(22.5 * (1.5 + 0.3))
    battle = duel("Marksman", "Gnoll Marauder", 1, 1)
    marksman, gnoll = battle.stacks
    # Marksmen and Gnolls start 14 hexes apart: beyond 10, shots are halved.
    assert battle.penalised(marksman, gnoll, True)
    assert battle.penalised(marksman, gnoll, False)


def test_retaliation_once_per_round_unless_unlimited():
    battle = duel("Gnoll Marauder", "Halberdier", 50, 50)
    gnolls, halberdiers = battle.stacks
    place(battle, 0, 6, 5)
    place(battle, 1, 7, 5)
    battle._start_round()
    battle.melee(gnolls, halberdiers, gnolls.head)
    battle.melee(gnolls, halberdiers, gnolls.head)
    assert [e[1] for e in battle.log].count("retaliation") == 1

    battle = duel("Gnoll Marauder", "Royal Griffin", 50, 50)
    gnolls, griffins = battle.stacks
    place(battle, 0, 6, 5)
    place(battle, 1, 8, 5)
    battle._start_round()
    battle.melee(gnolls, griffins, gnolls.head)
    battle.melee(gnolls, griffins, gnolls.head)
    assert [e[1] for e in battle.log].count("retaliation") == 2


def test_no_retaliation_and_double_strike():
    battle = duel("Naga Queen", "Halberdier", 1, 50)
    naga, halberdiers = battle.stacks
    place(battle, 0, 6, 5)
    place(battle, 1, 7, 5)
    battle._start_round()
    battle.melee(naga, halberdiers, naga.head)
    assert "retaliation" not in [e[1] for e in battle.log]

    battle = duel("Crusader", "Halberdier", 10, 50)
    crusaders, halberdiers = battle.stacks
    place(battle, 0, 6, 5)
    place(battle, 1, 7, 5)
    battle._start_round()
    battle.melee(crusaders, halberdiers, crusaders.head)
    assert [e[1] for e in battle.log].count("melee") == 2


def test_adjacent_enemy_blocks_shooting():
    battle = duel("Marksman", "Gnoll Marauder")
    marksmen, gnolls = battle.stacks
    assert battle.can_shoot(marksmen)
    place(battle, 1, 1, 5)
    assert not battle.can_shoot(marksmen)


def test_morale():
    battle = Battle([army("Castle"), army("Necropolis")], [idle, idle])
    castle = [s for s in battle.stacks if s.side == 0]
    necropolis = [s for s in battle.stacks if s.side == 1]
    # Same town and Archangels, minus the Ghost Dragons' penalty.
    assert {battle.morale(s) for s in castle} == {1}
    assert {battle.morale(s) for s in necropolis} == {0}
    battle = Battle([army("Dungeon"), army("Tower")], [idle, idle])
    assert {s.c.name: battle.morale(s) for s in battle.stacks}["Minotaur King"] == 1
    assert {s.c.name: battle.morale(s) for s in battle.stacks}["Iron Golem"] == 0


def test_attacker_wins_speed_ties_then_sides_alternate():
    battle = Battle([[("Halberdier", 1), ("Halberdier", 1)], [("Halberdier", 1), ("Halberdier", 1)]],
                    [idle, idle])
    battle._start_round()
    order, acted = [], set()
    for _ in range(4):
        stack = battle._next([s for s in battle.stacks if s.uid not in acted], fastest=True)
        acted.add(stack.uid)
        battle.last_side = stack.side
        order.append((stack.side, stack.slot))
    assert order == [(0, 0), (1, 0), (0, 1), (1, 1)]


def test_phoenix_rebirth_keeps_a_fifth():
    battle = duel("Gnoll Marauder", "Phoenix", 1, 10)
    phoenix = battle.stacks[1]
    battle.wound(phoenix, phoenix.total_hp)
    assert phoenix.count >= 2 and phoenix.reborn
    battle.wound(phoenix, phoenix.total_hp)
    assert not phoenix.alive


def test_battles_are_seeded_and_finish():
    for tactic in TACTICS:
        first = Battle([army("Rampart"), army("Fortress")], [TACTICS[tactic], TACTICS["trader"]], 7).play()
        again = Battle([army("Rampart"), army("Fortress")], [TACTICS[tactic], TACTICS["trader"]], 7).play()
        assert first == again
        assert first["rounds"] <= 60


def test_equal_gold_armies_cost_about_the_same():
    budget = study.budget(2)
    for town in TOWNS:
        assert army(town, 2, budget) and abs(sum(
            creatures()[n].cost * k for n, k in army(town, 2, budget)) / budget - 1) < 0.1


def test_matches_expand_outcome_counts():
    records = [{"a": "x", "b": "y", "town": None, "a_attacks": True, "wins": 2, "draws": 1,
                "losses": 0, "rounds": 9}]
    assert [m["score"] for m in study.matches(records)] == [1.0, 1.0, 0.5]


def test_recorded_tournaments_cover_every_pair():
    recorded = study.load()["tournaments"]
    assert set(recorded) == set(study.settings())
    for name, setting in recorded.items():
        names = TOWNS if setting["kind"] == "towns" else tuple(TACTICS)
        pairs = {frozenset((r["a"], r["b"])) for r in setting["records"]}
        assert len(pairs) == len(names) * (len(names) + 1) // 2
        played = sum(r["wins"] + r["draws"] + r["losses"] for r in setting["records"])
        assert played == len(pairs) * setting["reps"] * (1 if setting["kind"] == "towns" else len(TOWNS))


def test_tracing_does_not_change_the_battle():
    armies = [army("Inferno"), army("Conflux")]
    tactics = [TACTICS["trader"], TACTICS["bait"]]
    plain = Battle(armies, tactics, 11).play()
    traced = Battle(armies, tactics, 11, trace=True)
    assert traced.play() == plain
    kinds = {event["kind"] for event in traced.trace}
    assert {"round", "act", "hit", "end"} <= kinds
    for event in traced.trace:
        if event["kind"] == "move":
            path = event["path"]
            assert all(DISTANCE[a][b] == 1 for a, b in zip(path, path[1:])) or len(path) == 2


def test_replay_plays_a_typical_battle_to_the_end():
    pytest.importorskip("PIL")
    from experiments import heroes3_replay as replay

    clip = replay.CLIPS[0]
    seed, first_attacks = replay.typical(clip, seeds=6)
    armies, tactics, order = replay.setup(clip, first_attacks)
    battle = Battle(armies, tactics, seed, trace=True)
    result = battle.play()
    assert order[result["winner"]] == 0  # Castle, the favourite in this matchup.
    painter = replay.Painter(list(clip.towns), list(clip.tactics), clip.title)
    frames = replay.count_frames(replay.Replay(clip, painter, battle.trace, order, 1.0))
    assert frames > 30 * 10
