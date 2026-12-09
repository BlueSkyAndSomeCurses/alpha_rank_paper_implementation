"""
Battle tactics for the Heroes III simulator.

A tactic is a function (battle, stack) -> action, called whenever one of its stacks
acts. Actions are ("shoot", target), ("melee", target, head hex), ("move", head hex),
("cast", spell, friend), ("wait",) and ("defend",).

Every tactic except random uses its casters the same way (see special), so the
tactics differ only in how they fight: whom they attack, and when and where they move.
"""

import math

from experiments.heroes3 import BENEFICIAL, DISTANCE, NEIGHBOR_SETS, WIDTH, xy


def expected(battle, stack, target, ranged: bool, moved: int = 0) -> float:
    """
    Predict mean damage without rolling dice.
    """
    return battle.damage(stack, target, ranged, moved=moved, expected=True)


def gain(target, damage: float) -> float:
    """
    Value of the hit points a strike removes, in AI value.
    """
    return target.c.ai * min(damage, target.total_hp) / target.max_hp


def shot_value(battle, stack, target) -> float:
    """
    Score a shot: value destroyed, counting Fireball and Death Cloud splash on both sides.
    """
    total = gain(target, expected(battle, stack, target, True))
    for other in battle._splash(stack, target, True, None):
        if stack.c.has("death_cloud") and other.c.undead:
            continue
        if stack.c.has("fireball") and other.c.has("fire_immune"):
            continue
        value = gain(other, expected(battle, stack, other, True))
        total += value if other.side != stack.side else -value
    return total


def retaliation_loss(battle, stack, target, damage: float) -> float:
    """
    Predict the value lost to the retaliation that follows a strike.
    """
    if stack.c.has("no_retaliation"):
        return 0.0
    if target.retaliations <= 0 and not target.c.has("unlimited_retaliation"):
        return 0.0
    if battle.disabled(target):
        return 0.0
    left = target.total_hp - damage
    if left <= 0:
        return 0.0
    count = math.ceil(left / target.max_hp)
    hit = battle.damage(target, stack, False, count=count, expected=True,
                        penalty=battle.penalised(target, stack, False))
    return gain(stack, hit)


def trade(battle, stack, target, moved: int = 0) -> float:
    """
    Score a melee attack as value destroyed minus value lost to retaliation.
    """
    damage = expected(battle, stack, target, False, moved)
    return gain(target, damage) - retaliation_loss(battle, stack, target, damage)


def melee_choices(battle, stack) -> list[tuple]:
    """
    List one (target, head, moved) per reachable enemy, at the best hex to attack from.

    Champions take the longest run-up. Hydras, Magic Elementals and Cerberi stand
    next to as many enemies as possible; everyone else as few as possible.
    """
    enemy_cells = {h: e for e in battle.enemies(stack) for h in e.hexes()}
    multi = stack.c.has("attack_all") or stack.c.has("three_heads")
    best = {}
    for target, head, moved in battle.melee_options(stack):
        near = set().union(*(NEIGHBOR_SETS[h] for h in stack.hexes(head)))
        others = len({enemy_cells[h].uid for h in near if h in enemy_cells} - {target.uid})
        key = (moved if stack.c.has("jousting") else 0, others if multi else -others, -moved)
        if target.uid not in best or key > best[target.uid][0]:
            best[target.uid] = (key, (target, head, moved))
    return [choice for _, choice in best.values()]


def advance(battle, stack, goals, avoid: set[int] | None = None):
    """
    Move as close as possible to the goal stacks, optionally staying off avoided hexes.

    Defend instead when no move gets closer.
    """
    goal_cells = [h for g in goals for h in g.hexes()]
    if not goal_cells:
        return ("defend",)
    reach = battle.reachable(stack)

    def gap(head):
        return min(DISTANCE[a][b] for a in stack.hexes(head) for b in goal_cells)

    options = [h for h in reach if avoid is None or not (set(stack.hexes(h)) & avoid)]
    if not options:
        return ("defend",)
    head = min(options, key=lambda h: (gap(h), reach[h]))
    if head == stack.head or gap(head) >= gap(stack.head):
        return ("defend",)
    return ("move", head)


def special(battle, stack):
    """
    Use casters and once-per-battle specials the way the game's own AI would.

    Master Genies cast a random helpful spell. Ogre Magi Bloodlust the strongest melee
    stack. Archangels resurrect when at least half their capacity would be used, and
    Pit Lords summon Demons from the largest dead stack.
    """
    options = battle.cast_options(stack)
    if not options:
        return None
    c = stack.c
    if c.has("genie"):
        spell, friend = battle.rng.choice([o for o in options if o[0] in BENEFICIAL])
        return ("cast", spell, friend)
    if c.has("bloodlust_caster"):
        lust = [f for s, f in options if s == "bloodlust"]
        if lust:
            return ("cast", "bloodlust", max(lust, key=lambda f: f.value))
    if c.has("resurrect"):
        capacity = c.abilities["resurrect"] * stack.count

        def restored(friend):
            missing = friend.start_count * friend.c.health - friend.total_hp
            return min(capacity, missing)

        raise_ = [f for s, f in options if s == "resurrect" and restored(f) >= capacity / 2]
        if raise_:
            return ("cast", "resurrect", max(raise_, key=lambda f: restored(f) * f.c.ai / f.c.health))
    if c.has("summon_demons"):
        summon = [f for s, f in options if s == "summon"]
        if summon:
            return ("cast", "summon", max(summon, key=lambda f: battle._demons(stack, f)))
    return None


def shooters(stacks) -> list:
    return [s for s in stacks if s.c.shooter and s.shots > 0]


def nearest(battle, stack, stacks):
    return min(stacks, key=lambda e: min(DISTANCE[a][b] for a in stack.hexes() for b in e.hexes()))


# ---------------------------------------------------------------- tactics


def random_tactic(battle, stack):
    """
    Pick a kind of action uniformly, then one action of that kind uniformly.
    """
    rng = battle.rng
    kinds = {"wait": [("wait",)], "defend": [("defend",)]}
    if battle.can_shoot(stack):
        kinds["shoot"] = [("shoot", e) for e in battle.enemies(stack)]
    melee = battle.melee_options(stack)
    if melee:
        kinds["melee"] = [("melee", t, h) for t, h, _ in melee]
    moves = [("move", h) for h in battle.reachable(stack) if h != stack.head]
    if moves:
        kinds["move"] = moves
    casts = battle.cast_options(stack)
    if casts:
        kinds["cast"] = [("cast", s, f) for s, f in casts]
    return rng.choice(kinds[rng.choice(sorted(kinds))])


def rush(battle, stack):
    """
    Attack whatever gives the most damage now, otherwise charge the nearest enemy.
    """
    return special(battle, stack) or _greedy(battle, stack, lambda t, moved, ranged: shot_value(
        battle, stack, t) if ranged else gain(t, expected(battle, stack, t, False, moved))) or advance(
        battle, stack, [nearest(battle, stack, battle.enemies(stack))])


def trader(battle, stack):
    """
    Attack where damage dealt minus retaliation taken is largest; otherwise charge.
    """
    return special(battle, stack) or _greedy(battle, stack, _trade_score(battle, stack)) or advance(
        battle, stack, [nearest(battle, stack, battle.enemies(stack))])


def focus(battle, stack):
    """
    Every stack goes for the most valuable enemy stack and shooters always shoot it.
    """
    act = special(battle, stack)
    if act:
        return act
    enemies = battle.enemies(stack)
    priority = max(enemies, key=lambda e: e.value)
    if battle.can_shoot(stack):
        return ("shoot", priority)
    choices = melee_choices(battle, stack)
    for target, head, _ in choices:
        if target is priority:
            return ("melee", target, head)
    return _greedy(battle, stack, _trade_score(battle, stack), choices) or advance(
        battle, stack, [priority])


def finisher(battle, stack):
    """
    Prefer strikes that destroy a whole stack, then those that kill the largest share.

    Fewer enemy stacks means fewer enemy actions and retaliations.
    """
    def score(target, moved, ranged):
        damage = expected(battle, stack, target, ranged, moved)
        if ranged and shot_value(battle, stack, target) < 0:
            return (False, -1.0, -1.0)
        return (damage >= target.total_hp, min(1.0, damage / target.total_hp), gain(target, damage))

    return special(battle, stack) or _greedy(battle, stack, score) or advance(
        battle, stack, [min(battle.enemies(stack), key=lambda e: e.total_hp)])


def hunter(battle, stack):
    """
    Go after enemy shooters first: shoot them, and send melee stacks at them.
    """
    act = special(battle, stack)
    if act:
        return act
    prey = shooters(battle.enemies(stack))
    score = _trade_score(battle, stack)
    if not prey:
        return trader(battle, stack)
    if battle.can_shoot(stack):
        return ("shoot", max(prey, key=lambda e: shot_value(battle, stack, e)))
    choices = melee_choices(battle, stack)
    on_prey = [c for c in choices if c[0] in prey]
    if on_prey:
        return _greedy(battle, stack, score, on_prey)
    if battle.blocked(stack):
        return _greedy(battle, stack, score, choices)
    return advance(battle, stack, [nearest(battle, stack, prey)])


def guard(battle, stack):
    """
    Keep melee stacks in a home zone around the shooters and let the enemy come.

    Melee stacks only attack enemies they can reach without leaving the four columns
    nearest their own edge, and defend otherwise. Without shooters there is nothing
    to guard, so the army plays like trader.
    """
    if not shooters(battle.friends(stack)):
        return trader(battle, stack)
    act = special(battle, stack)
    if act:
        return act
    if battle.can_shoot(stack):
        return _greedy(battle, stack, _trade_score(battle, stack))

    def home(head):
        return all((xy(h)[0] <= 4) if stack.side == 0 else (xy(h)[0] >= WIDTH - 5) for h in stack.hexes(head))

    choices = [c for c in melee_choices(battle, stack) if home(c[1])]
    return _greedy(battle, stack, _trade_score(battle, stack), choices) or ("defend",)


def bait(battle, stack):
    """
    Wait, then step to the edge of the enemy's reach so the enemy must come to us.

    Melee stacks attack at once only if the trade is favourable. Otherwise they wait;
    in the waiting phase they attack if they can, or else move as close as they can
    while staying out of reach of every enemy melee stack, so they strike first next round.
    """
    act = special(battle, stack)
    if act:
        return act
    score = _trade_score(battle, stack)
    if battle.can_shoot(stack):
        return _greedy(battle, stack, score)
    choices = melee_choices(battle, stack)
    if not battle.waiting:
        good = [c for c in choices if score(c[0], c[2], False) >= 0]
        return _greedy(battle, stack, score, good) or ("wait",)
    if choices:
        return _greedy(battle, stack, score, choices)
    return advance(battle, stack, battle.enemies(stack), avoid=danger(battle, stack))


def danger(battle, stack) -> set[int]:
    """
    Hexes that some enemy melee stack could attack next turn.
    """
    cells = set()
    for enemy in battle.enemies(stack):
        if battle.disabled(enemy) or (enemy.c.shooter and enemy.shots > 0):
            continue
        for head in battle.reachable(enemy):
            for h in enemy.hexes(head):
                cells |= NEIGHBOR_SETS[h]
    return cells


def _trade_score(battle, stack):
    def score(target, moved, ranged):
        if ranged:
            return shot_value(battle, stack, target)
        return trade(battle, stack, target, moved)
    return score


def _greedy(battle, stack, score, choices=None):
    """
    Shoot or strike the target with the highest score; None if nothing is in reach.
    """
    if choices is None and battle.can_shoot(stack):
        return ("shoot", max(battle.enemies(stack), key=lambda e: score(e, 0, True)))
    choices = melee_choices(battle, stack) if choices is None else choices
    if not choices:
        return None
    target, head, _ = max(choices, key=lambda c: score(c[0], c[2], False))
    return ("melee", target, head)


TACTICS = {
    "random": random_tactic,
    "rush": rush,
    "trader": trader,
    "focus": focus,
    "finisher": finisher,
    "hunter": hunter,
    "guard": guard,
    "bait": bait,
}
