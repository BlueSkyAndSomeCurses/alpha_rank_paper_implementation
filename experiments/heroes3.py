"""
A Heroes of Might and Magic III battle simulator written from the published rules.

Creature statistics come from experiments/fixtures/heroes3_creatures.json (Shadow of
Death values). The rules follow the Heroes III wiki: speed order with wait and defend,
the damage formula, one retaliation per round, shooters and their penalties, morale,
two-hex creatures, and the special abilities of the 63 upgraded town creatures.

Left out on purpose: heroes (no skills, spells or artifacts), war machines, obstacles,
terrain, sieges and luck. Without heroes, luck is always zero, and negative luck only
exists in the Horn of the Abyss mod. docs/heroes3-results.md lists the simplified rules.
"""

from dataclasses import dataclass, field
from functools import cache
import json
import math
from pathlib import Path
import random


DATA = Path(__file__).resolve().parent / "fixtures" / "heroes3_creatures.json"
WIDTH, HEIGHT = 15, 11
TOWNS = ("Castle", "Rampart", "Tower", "Inferno", "Necropolis", "Dungeon", "Stronghold",
         "Fortress", "Conflux")
START_ROWS = (0, 2, 4, 5, 6, 8, 10)
MAX_ROUNDS = 60
STALL_ROUNDS = 12
OPPOSITE = {"air": "earth", "earth": "air", "water": "fire", "fire": "water"}
MORALE = {1: 1 / 24, 2: 1 / 12, 3: 1 / 8, -1: 1 / 12, -2: 1 / 6, -3: 1 / 4}
GENIE_SPELLS = ("bless", "bloodlust", "stone_skin", "haste", "prayer", "precision", "shield",
                "air_shield", "fortune", "mirth")
BENEFICIAL = set(GENIE_SPELLS)
CASTER_ROUNDS = 6
CREATURE_EFFECT_ROUNDS = 3


@dataclass(frozen=True)
class Creature:
    """
    One creature type with its statistics and special abilities.
    """

    name: str
    town: str | None
    level: int
    attack: int
    defense: int
    min_damage: int
    max_damage: int
    health: int
    speed: int
    growth: int
    ai: int
    cost: int
    size: int
    abilities: dict = field(hash=False, compare=False)

    def has(self, ability: str) -> bool:
        """
        Tell whether the creature has an ability.
        """
        return ability in self.abilities

    @property
    def shooter(self) -> bool:
        """
        Tell whether the creature has a ranged attack.
        """
        return "shots" in self.abilities

    @property
    def undead(self) -> bool:
        """
        Tell whether the creature is undead.
        """
        return "undead" in self.abilities

    @property
    def living(self) -> bool:
        """
        Tell whether the creature is alive: not undead, a golem, a gargoyle or an elemental.
        """
        return not ({"undead", "nonliving", "element"} & self.abilities.keys())

    @property
    def flies(self) -> bool:
        """
        Tell whether the creature ignores paths when it moves.
        """
        return "flying" in self.abilities or "teleport" in self.abilities


@cache
def creatures() -> dict[str, Creature]:
    """
    Load every town creature and summon from the fixture, keyed by name.
    """
    data = json.loads(DATA.read_text())
    return {row["name"]: Creature(**row) for row in data["creatures"] + data["summons"]}


def town_creatures(town: str) -> list[Creature]:
    """
    List a town's seven upgraded creatures from level 1 to 7.
    """
    return sorted((c for c in creatures().values() if c.town == town), key=lambda c: c.level)


def army(town: str, weeks: float = 1, budget: float | None = None) -> list[tuple[str, int]]:
    """
    Build a town's army from whole weeks of basic growth.

    With budget, scale every stack by the same factor so that the army costs about
    budget gold; this compares towns at equal price instead of equal time.
    """
    stacks = town_creatures(town)
    scale = 1.0
    if budget is not None:
        scale = budget / sum(c.growth * weeks * c.cost for c in stacks)
    return [(c.name, max(1, round(c.growth * weeks * scale))) for c in stacks]


def army_cost(stacks: list[tuple[str, int]]) -> int:
    """
    Price an army in gold.
    """
    return sum(creatures()[name].cost * count for name, count in stacks)


# ---------------------------------------------------------------- hex geometry


def xy(hex_: int) -> tuple[int, int]:
    """
    Convert a hex index to (column, row).
    """
    return hex_ % WIDTH, hex_ // WIDTH


def index(x: int, y: int) -> int:
    """
    Convert (column, row) to a hex index.
    """
    return y * WIDTH + x


def inside(x: int, y: int) -> bool:
    """
    Tell whether a column and row lie on the battlefield.
    """
    return 0 <= x < WIDTH and 0 <= y < HEIGHT


def _cube(hex_: int) -> tuple[int, int]:
    """
    Axial coordinates. Odd rows are shifted half a hex to the right.
    """
    x, y = xy(hex_)
    return x - (y - (y & 1)) // 2, y


def _from_cube(q: int, r: int) -> tuple[int, int]:
    """
    Convert axial coordinates back to (column, row).
    """
    return q + (r - (r & 1)) // 2, r


HEXES = range(WIDTH * HEIGHT)
NEIGHBORS = []
for _hex in HEXES:
    _x, _y = xy(_hex)
    _shift = _y & 1
    _cells = [(_x - 1, _y), (_x + 1, _y), (_x - 1 + _shift, _y - 1), (_x + _shift, _y - 1),
              (_x - 1 + _shift, _y + 1), (_x + _shift, _y + 1)]
    NEIGHBORS.append(tuple(index(x, y) for x, y in _cells if inside(x, y)))
NEIGHBOR_SETS = [frozenset(n) for n in NEIGHBORS]


def distance(a: int, b: int) -> int:
    """
    Count the hex steps between two hexes on an empty field.
    """
    (q1, r1), (q2, r2) = _cube(a), _cube(b)
    return (abs(q1 - q2) + abs(r1 - r2) + abs(q1 + r1 - q2 - r2)) // 2


DISTANCE = [[distance(a, b) for b in HEXES] for a in HEXES]


def behind(source: int, target: int) -> int | None:
    """
    Return the hex beyond target when attacking from the adjacent hex source.
    """
    (q1, r1), (q2, r2) = _cube(source), _cube(target)
    x, y = _from_cube(2 * q2 - q1, 2 * r2 - r1)
    return index(x, y) if inside(x, y) else None


def footprint(head: int, size: int, side: int) -> tuple[int, ...] | None:
    """
    Return the hexes a stack covers, or None if it does not fit.

    Two-hex creatures face the enemy, so the tail is behind the head: to the left
    for the attacker (side 0) and to the right for the defender (side 1).
    """
    if size == 1:
        return (head,)
    x, y = xy(head)
    tail = x - 1 if side == 0 else x + 1
    return (head, index(tail, y)) if 0 <= tail < WIDTH else None


# ---------------------------------------------------------------- battle state


class Stack:
    """
    A group of identical creatures on the battlefield.
    """

    def __init__(self, uid: int, side: int, slot: int, creature: Creature, count: int, head: int):
        self.uid, self.side, self.slot, self.c = uid, side, slot, creature
        self.count = self.start_count = count
        self.max_hp = creature.health
        self.top_hp = creature.health
        self.head = head
        self.effects: dict[str, tuple[int, float]] = {}
        self.retaliations = 1
        self.shots = creature.abilities.get("shots", 0)
        self.casts = creature.abilities.get("genie", 0) or creature.abilities.get("bloodlust_caster", 0)
        self.special_used = False
        self.reborn = False
        self.defending = False
        self.poison = 0
        self.bound: tuple[int, int] | None = None
        self.morale = 0

    def __repr__(self) -> str:
        return f"{self.c.name} x{self.count} (side {self.side}, hex {xy(self.head)})"

    @property
    def alive(self) -> bool:
        return self.count > 0

    @property
    def total_hp(self) -> int:
        return (self.count - 1) * self.max_hp + self.top_hp if self.count else 0

    @property
    def value(self) -> float:
        """
        AI value of the creatures still standing, counting a wounded top creature in part.
        """
        return self.c.ai * self.total_hp / self.max_hp if self.count else 0.0

    def hexes(self, head: int | None = None) -> tuple[int, ...]:
        return footprint(self.head if head is None else head, self.c.size, self.side)


class Battle:
    """
    One battle between two armies, each controlled by a tactic.

    armies are lists of (creature name, count) in slot order. tactics are callables
    (battle, stack) -> action; see experiments/heroes3_tactics.py for the actions.
    Side 0 attacks from the left and wins speed ties on the first turn.
    """

    def __init__(self, armies, tactics, seed: int = 0, log: bool = False, trace: bool = False):
        self.rng = random.Random(seed)
        self.tactics = tactics
        self.round = 0
        self.stacks: list[Stack] = []
        for side, stacks in enumerate(armies):
            rows = START_ROWS if len(stacks) == 7 else _spread(len(stacks))
            for slot, ((name, count), row) in enumerate(zip(stacks, rows)):
                c = creatures()[name]
                x = (c.size - 1) if side == 0 else WIDTH - c.size
                self._add(Stack(len(self.stacks), side, slot, c, count, index(x, row)))
        self.last_side = 1
        self.log: list | None = [] if log else None
        self.trace: list | None = [] if trace else None
        self._pending: list = []
        self.damage_this_round = 0
        self.waiting = False
        self._set_morale()

    # ------------------------------------------------------------ bookkeeping

    def _add(self, stack: Stack) -> None:
        self.stacks.append(stack)

    def occupied(self, ignore: Stack | None = None) -> dict[int, Stack]:
        """
        Map each covered hex to its living stack.
        """
        return {h: s for s in self.stacks if s.alive and s is not ignore for h in s.hexes()}

    def alive(self, side: int | None = None) -> list[Stack]:
        return [s for s in self.stacks if s.alive and (side is None or s.side == side)]

    def enemies(self, stack: Stack) -> list[Stack]:
        return self.alive(1 - stack.side)

    def friends(self, stack: Stack) -> list[Stack]:
        return self.alive(stack.side)

    def winner(self) -> int | None:
        """
        Return the winning side, or None while both sides have stacks.
        """
        sides = {s.side for s in self.stacks if s.alive}
        return None if len(sides) == 2 else (sides.pop() if sides else 1)

    def note(self, *entry) -> None:
        if self.log is not None:
            self.log.append((self.round, *entry))

    def event(self, kind: str, **data) -> None:
        """
        With trace=True, record an event and the state of every stack after it, for replays.
        """
        if self.trace is None:
            return
        self.trace.append({"round": self.round, "kind": kind, **data, "stacks": [
            {"uid": s.uid, "side": s.side, "name": s.c.name, "count": s.count, "start": s.start_count,
             "head": s.head, "size": s.c.size, "hp": s.total_hp, "defending": s.defending,
             "effects": sorted(n for n in s.effects if self.effect(s, n))} for s in self.stacks]})
        while self._pending and kind == "hit":
            pending_kind, pending_data = self._pending.pop(0)
            self.event(pending_kind, **pending_data)

    def _hit(self, attacker: Stack, victim: Stack, dealt: int, killed: int, how: str) -> None:
        self.note(how, attacker.c.name, victim.c.name, dealt, killed)
        self.event("hit", attacker=attacker.uid, target=victim.uid, damage=dealt, killed=killed, how=how)

    def route(self, stack: Stack, head: int) -> list[int]:
        """
        Return the hexes a stack passes through on its way to head, both ends included.

        Flying and teleporting creatures go straight.
        """
        if stack.c.flies or head == stack.head:
            return [stack.head, head]
        taken = self.occupied(ignore=stack)
        parent, frontier = {stack.head: None}, [stack.head]
        while frontier and head not in parent:
            following = []
            for h in frontier:
                for n in NEIGHBORS[h]:
                    cells = stack.hexes(n)
                    if n not in parent and cells is not None and not any(c in taken for c in cells):
                        parent[n] = h
                        following.append(n)
            frontier = following
        path = [head]
        while parent.get(path[-1]) is not None:
            path.append(parent[path[-1]])
        return path[::-1]

    def effect(self, stack: Stack, name: str) -> float:
        """
        Return the value of an active effect, or 0.
        """
        found = stack.effects.get(name)
        return found[1] if found and found[0] >= self.round else 0

    def give(self, stack: Stack, name: str, value: float, rounds: int) -> None:
        stack.effects[name] = (self.round + rounds - 1, value)

    def _set_morale(self) -> None:
        """
        Apply the same-town bonus, Archangels, Ghost Dragons and Minotaur Kings.
        """
        for side in (0, 1):
            own = [s for s in self.stacks if s.side == side]
            # Every army here comes from one town; mixed armies are not modelled.
            bonus = 1 if len({s.c.town for s in own}) == 1 else 0
            if any(s.c.undead for s in own) and any(s.c.living for s in own):
                bonus -= 1
            bonus += any(s.c.has("morale_aura") for s in own)
            bonus -= any(s.c.has("morale_drain") for s in self.stacks if s.side != side)
            for s in own:
                if s.c.undead or s.c.has("golem") or s.c.has("element"):
                    s.morale = 0
                else:
                    s.morale = max(-3, min(3, bonus))
                    if s.c.has("min_morale"):
                        s.morale = max(s.morale, s.c.abilities["min_morale"])

    def speed(self, stack: Stack) -> int:
        return stack.c.speed + int(self.effect(stack, "haste")) + int(self.effect(stack, "prayer"))

    def morale(self, stack: Stack) -> int:
        if stack.c.undead or stack.c.has("golem") or stack.c.has("element"):
            return 0
        return max(-3, min(3, stack.morale + int(self.effect(stack, "mirth"))))

    def disabled(self, stack: Stack) -> bool:
        return any(self.effect(stack, name) for name in ("blind", "paralyze", "petrify"))

    def bound(self, stack: Stack) -> bool:
        if stack.bound is None:
            return False
        uid, head = stack.bound
        binder = self.stacks[uid]
        if not binder.alive or binder.head != head:
            stack.bound = None
        return stack.bound is not None

    # ------------------------------------------------------------ movement

    def reachable(self, stack: Stack) -> dict[int, int]:
        """
        Map every head hex the stack can reach this turn to the steps it takes.
        """
        if self.bound(stack):
            return {stack.head: 0}
        taken = self.occupied(ignore=stack)
        speed = self.speed(stack)

        def fits(head):
            cells = stack.hexes(head)
            return cells is not None and not any(h in taken for h in cells)

        if stack.c.flies:
            return {h: DISTANCE[stack.head][h] for h in HEXES
                    if DISTANCE[stack.head][h] <= speed and fits(h)}
        steps = {stack.head: 0}
        frontier = [stack.head]
        for step in range(1, speed + 1):
            following = []
            for h in frontier:
                for n in NEIGHBORS[h]:
                    if n not in steps and fits(n):
                        steps[n] = step
                        following.append(n)
            frontier = following
        return steps

    def adjacent(self, a_hexes, b_hexes) -> bool:
        return any(b in NEIGHBOR_SETS[a] for a in a_hexes for b in b_hexes)

    def blocked(self, stack: Stack) -> bool:
        """
        Tell whether an enemy stands next to the stack, which stops it from shooting.
        """
        cells = stack.hexes()
        return any(self.adjacent(cells, e.hexes()) for e in self.enemies(stack))

    def can_shoot(self, stack: Stack) -> bool:
        return stack.c.shooter and stack.shots > 0 and not self.blocked(stack)

    def melee_options(self, stack: Stack, reach: dict[int, int] | None = None):
        """
        List (target, head hex to attack from, steps moved) for every possible melee attack.
        """
        reach = self.reachable(stack) if reach is None else reach
        options = []
        for enemy in self.enemies(stack):
            cells = enemy.hexes()
            near = set().union(*(NEIGHBOR_SETS[h] for h in cells))
            for head, moved in reach.items():
                if any(h in near for h in stack.hexes(head)):
                    options.append((enemy, head, moved))
        return options

    def move(self, stack: Stack, head: int) -> int:
        """
        Move a stack and return the hexes travelled.
        """
        reach = self.reachable(stack)
        if head not in reach:
            raise ValueError(f"{stack} cannot reach {xy(head)}")
        path = self.route(stack, head) if self.trace is not None and reach[head] else None
        stack.head = head
        if reach[head]:
            self.note("move", stack.c.name, xy(head))
            self.event("move", uid=stack.uid, path=path)
        return reach[head]

    # ------------------------------------------------------------ damage

    def attack_value(self, stack: Stack, ranged: bool) -> int:
        value = stack.c.attack + self.effect(stack, "prayer") - self.effect(stack, "disease") \
            - self.effect(stack, "weakness")
        value += self.effect(stack, "precision") if ranged else self.effect(stack, "bloodlust")
        return max(0, int(value))

    def defense_value(self, stack: Stack) -> int:
        value = stack.c.defense + self.effect(stack, "stone_skin") + self.effect(stack, "prayer") \
            - self.effect(stack, "disease")
        value = max(0, int(value))
        return value + max(1, value // 5) if stack.defending else value

    def damage(self, attacker: Stack, target: Stack, ranged: bool, *, moved: int = 0,
               factor: float = 1.0, count: int | None = None, expected: bool = False,
               penalty: bool | None = None, death_blow: bool = False, luck: bool = False) -> float:
        """
        Apply the Heroes III damage formula.

        With expected=True return the mean damage without rolling dice; count overrides
        the attacker's size, which lets tactics predict retaliation after a strike.
        """
        c = attacker.c
        n = attacker.count if count is None else count
        if n <= 0:
            return 0
        low, high = c.min_damage, c.max_damage
        if self.effect(attacker, "curse"):
            low = high = max(1, c.min_damage - 1)
        elif self.effect(attacker, "bless"):
            low = high
        rolls = min(n, 10)
        if expected:
            base = rolls * (low + high) / 2
        else:
            base = sum(self.rng.randint(low, high) for _ in range(rolls))
        if n > 10:
            base = base * n / 10 if expected else math.floor(base * n / 10)
        a = self.attack_value(attacker, ranged)
        d = self.defense_value(target)
        if c.has("ignore_defense"):
            d -= int(d * c.abilities["ignore_defense"])
        bonus = min(3.0, 0.05 * (a - d)) if a > d else 0.0
        reduction = [min(0.7, 0.025 * (d - a))] if d > a else []
        if c.has("hates") and target.c.name in c.abilities["hates"]:
            bonus += 0.5
        element, other = c.abilities.get("element"), target.c.abilities.get("element")
        if element in OPPOSITE and OPPOSITE[element] == other:
            bonus += 1.0
        if c.has("jousting") and not target.c.has("joust_immune"):
            bonus += 0.05 * moved
        if death_blow:
            bonus += 1.0
        if luck:
            bonus += 1.0
        if expected and c.has("death_blow"):
            bonus += c.abilities["death_blow"]
        if penalty is None:
            penalty = self.penalised(attacker, target, ranged)
        if penalty:
            reduction.append(0.5)
        if ranged and self.effect(target, "air_shield"):
            reduction.append(0.5)
        if not ranged and self.effect(target, "shield"):
            reduction.append(0.3)
        if self.effect(target, "petrify"):
            reduction.append(0.5)
        if c.has("half_vs_magic_immune") and target.c.abilities.get("spell_immunity", 0) >= 5:
            reduction.append(0.5)
        result = base * (1 + bonus) * factor
        for r in reduction:
            result *= 1 - r
        return result if expected else max(1, math.floor(result))

    def penalised(self, attacker: Stack, target: Stack, ranged: bool) -> bool:
        """
        Halve shots over more than 10 hexes and shooters' melee attacks.
        """
        if ranged:
            return min(DISTANCE[a][b] for a in attacker.hexes() for b in target.hexes()) > 10
        return attacker.c.shooter and not attacker.c.has("no_melee_penalty")

    def wound(self, target: Stack, amount: int) -> tuple[int, int]:
        """
        Remove hit points from the top of a stack; return (damage dealt, creatures killed).
        """
        before, total = target.count, target.total_hp
        dealt = min(amount, total)
        left = total - dealt
        target.count = -(-left // target.max_hp) if left > 0 else 0
        target.top_hp = left - (target.count - 1) * target.max_hp if target.count else 0
        self.damage_this_round += dealt
        if not target.alive:
            self.note("dies", target.c.name)
            if target.c.has("rebirth") and not target.reborn:
                self._rebirth(target, before)
        return dealt, before - target.count

    def heal(self, stack: Stack, amount: float, limit: int | None = None) -> None:
        """
        Restore hit points and raise dead creatures, never beyond the starting count.
        """
        limit = stack.start_count if limit is None else limit
        total = min(stack.total_hp + int(amount), limit * stack.max_hp)
        if total <= stack.total_hp:
            return
        stack.count = -(-total // stack.max_hp)
        stack.top_hp = total - (stack.count - 1) * stack.max_hp

    def _rebirth(self, stack: Stack, count: int) -> None:
        """
        Bring back a fifth of a dead Phoenix stack once per battle.
        """
        stack.reborn = True
        chance = stack.c.abilities["rebirth"]
        guaranteed, rest = divmod(count, round(1 / chance))
        raised = guaranteed + sum(self.rng.random() < chance for _ in range(rest))
        if raised:
            stack.count, stack.top_hp = raised, stack.max_hp
            stack.effects.clear()
            self.note("rebirth", stack.c.name, raised)
            self._pending.append(("rebirth", {"uid": stack.uid, "count": raised}))

    def resists(self, target: Stack, spell: str, level: int, school: str | None = None,
                mind: bool = False) -> bool:
        """
        Tell whether a hostile spell from a creature fails against the target.
        """
        c = target.c
        if c.abilities.get("spell_immunity", 0) >= level:
            return True
        if school == "fire" and c.has("fire_immune"):
            return True
        if mind and (c.undead or c.has("golem") or c.has("element") or c.has("mind_immune")):
            return True
        if spell == "curse" and c.undead:
            return True
        if spell == "lightning" and c.abilities.get("element") == "air":
            return True
        chance = c.abilities.get("magic_resistance", 0)
        for friend in self.friends(target):
            if friend is not target and friend.c.has("resistance_aura") and self.adjacent(
                    friend.hexes(), target.hexes()):
                chance = max(chance, friend.c.abilities["resistance_aura"])
        return self.rng.random() < chance

    # ------------------------------------------------------------ attacks

    def strike(self, attacker: Stack, target: Stack, ranged: bool, *, moved: int = 0,
               retaliation: bool = False, factor: float = 1.0, source: int | None = None) -> None:
        """
        Resolve one attack, including splash targets and on-hit abilities.
        """
        c = attacker.c
        kind = "retaliation" if retaliation else "shot" if ranged else "melee"
        targets = [target] + self._splash(attacker, target, ranged, source)
        death_blow = not retaliation and c.has("death_blow") and self.rng.random() < c.abilities["death_blow"]
        luck = self.effect(attacker, "fortune") and self.rng.random() < 1 / 12
        dealt_main = 0
        for victim in targets:
            if not victim.alive:
                continue
            if ranged and victim is not target and c.has("death_cloud") and victim.c.undead:
                continue
            if c.has("fireball") and victim is not target and victim.c.has("fire_immune"):
                continue
            amount = self.damage(attacker, victim, ranged, moved=moved, factor=factor,
                                 death_blow=death_blow, luck=luck)
            dealt, killed = self.wound(victim, amount)
            self._hit(attacker, victim, dealt, killed, kind if victim is target else "splash")
            if victim is target:
                dealt_main = dealt
            if not ranged and victim.c.has("fire_shield") and not c.has("fire_immune") and dealt:
                reflected = math.floor(dealt * victim.c.abilities["fire_shield"])
                if reflected and attacker.alive:
                    self._hit(victim, attacker, *self.wound(attacker, reflected), "fire shield")
            for name in ("petrify", "paralyze", "blind"):
                # Being attacked wakes a disabled stack.
                if victim.alive and name in victim.effects and self.effect(victim, name):
                    del victim.effects[name]
        if target.alive and attacker.alive:
            self._on_hit(attacker, target, ranged, retaliation, dealt_main)

    def _splash(self, attacker: Stack, target: Stack, ranged: bool, source: int | None) -> list[Stack]:
        """
        List the other stacks a breath, three-headed, all-round or area attack hits.
        """
        c = attacker.c
        taken = self.occupied(ignore=attacker)
        found = []

        def add(h):
            s = taken.get(h)
            if s is not None and s is not target and s not in found:
                found.append(s)

        if ranged:
            if c.has("death_cloud") or c.has("fireball"):
                for h in NEIGHBORS[target.head]:
                    add(h)
            return found
        mine, theirs = attacker.hexes(), target.hexes()
        if c.has("attack_all"):
            for h in set().union(*(NEIGHBOR_SETS[m] for m in mine)):
                if h in taken and taken[h].side != attacker.side:
                    add(h)
        pairs = [(a, t) for a in mine for t in theirs if t in NEIGHBOR_SETS[a]]
        if c.has("three_heads") and pairs:
            a, t = pairs[0]
            for h in NEIGHBOR_SETS[a] & NEIGHBOR_SETS[t]:
                if h in taken and taken[h].side != attacker.side:
                    add(h)
        if c.has("breath") and pairs:
            # Pick the direction that burns an enemy if there is one.
            options = [behind(a, t) for a, t in pairs]
            options = [h for h in options if h is not None and h in taken and taken[h] is not target]
            enemies = [h for h in options if taken[h].side != attacker.side]
            if enemies or options:
                add((enemies or options)[0])
        return found

    def _on_hit(self, attacker: Stack, target: Stack, ranged: bool, retaliation: bool, dealt: int) -> None:
        """
        Roll the abilities that trigger after a creature hits its main target.
        """
        a, rng = attacker.c.abilities, self.rng
        living = target.c.living
        if not ranged and not retaliation:
            if "life_drain" in a and living and dealt:
                self.heal(attacker, dealt)
            if "lightning" in a and rng.random() < a["lightning"] and not self.resists(target, "lightning", 2):
                amount = 10 * attacker.count * target.c.abilities.get("spell_damage", 1)
                self._hit(attacker, target, *self.wound(target, max(1, int(amount))), "lightning")
            if "disease" in a and living and target.c.abilities.get("spell_immunity", 0) < 2 \
                    and rng.random() < a["disease"]:
                self.give(target, "disease", 2, CREATURE_EFFECT_ROUNDS)
            if "curse" in a and rng.random() < a["curse"] and not self.resists(target, "curse", 1, "fire"):
                self.give(target, "curse", 1, CREATURE_EFFECT_ROUNDS)
            if "weakness" in a:
                for name in BENEFICIAL:
                    target.effects.pop(name, None)
                if not self.resists(target, "weakness", 2):
                    self.give(target, "weakness", 6, CREATURE_EFFECT_ROUNDS)
            if "aging" in a and living and rng.random() < a["aging"]:
                self.give(target, "aging", 1, CREATURE_EFFECT_ROUNDS)
                self._refresh_health(target)
            if "blind" in a and rng.random() < a["blind"] and target.alive and \
                    not self.resists(target, "blind", 2, "fire", mind=True):
                self.give(target, "blind", 1, CREATURE_EFFECT_ROUNDS)
            if "paralyze" in a and target.c.abilities.get("spell_immunity", 0) < 4 \
                    and rng.random() < a["paralyze"]:
                self.give(target, "paralyze", 1, CREATURE_EFFECT_ROUNDS)
            if "bind" in a:
                target.bound = (attacker.uid, attacker.head)
        if not ranged:
            if "petrify" in a and not target.c.has("petrify_immune") and \
                    target.c.abilities.get("spell_immunity", 0) < 4 and rng.random() < a["petrify"]:
                self.give(target, "petrify", 1, CREATURE_EFFECT_ROUNDS)
            if "poison" in a and living and target.poison < 5 and rng.random() < a["poison"]:
                self.give(target, "poisoned", 1, CREATURE_EFFECT_ROUNDS)
                self._poison(target)
        if "death_stare" in a and living and target.alive and not ranged:
            chance = a["death_stare"]
            killed = sum(rng.random() < chance for _ in range(attacker.count))
            killed = min(killed, math.ceil(attacker.count * chance))
            if killed:
                self._hit(attacker, target, *self.wound(target, (killed - 1) * target.max_hp + target.top_hp),
                          "death stare")

    def _refresh_health(self, stack: Stack) -> None:
        """
        Recompute maximum health per creature from poison and aging.
        """
        new = stack.c.health * (1 - 0.1 * stack.poison)
        if self.effect(stack, "aging"):
            new /= 2
        new = max(1, int(new))
        stack.top_hp = max(1, min(stack.top_hp, new))
        stack.max_hp = new

    def _poison(self, stack: Stack) -> None:
        if stack.poison < 5:
            stack.poison += 1
            before = stack.max_hp
            self._refresh_health(stack)
            stack.top_hp = max(1, stack.top_hp - (before - stack.max_hp))

    def retaliate(self, attacker: Stack, target: Stack, disabled_before: set[str]) -> None:
        """
        Let the target strike back once, unless the attacker prevents it.
        """
        if not (target.alive and attacker.alive) or attacker.c.has("no_retaliation"):
            return
        if target.retaliations <= 0 and not target.c.has("unlimited_retaliation"):
            return
        if {"paralyze", "petrify", "blind"} & {n for n in target.effects if self.effect(target, n)}:
            # Disabled by this very attack.
            return
        factor = 0.25 if "paralyze" in disabled_before else 0.5 if "blind" in disabled_before else 1.0
        target.retaliations -= 1
        self.strike(target, attacker, False, retaliation=True, factor=factor)

    def melee(self, attacker: Stack, target: Stack, head: int) -> None:
        """
        Move next to the target, attack, take retaliation, and strike again if able.
        """
        start = attacker.head
        moved = self.move(attacker, head)
        for repeat in range(2 if attacker.c.has("double_strike") else 1):
            if not (attacker.alive and target.alive):
                break
            disabled = {n for n in ("paralyze", "blind", "petrify") if self.effect(target, n)}
            self.strike(attacker, target, False, moved=moved if repeat == 0 else 0)
            self.retaliate(attacker, target, disabled)
        if attacker.c.has("strike_and_return") and attacker.alive and start != attacker.head:
            if all(h not in self.occupied(ignore=attacker) for h in attacker.hexes(start)):
                path = [attacker.head, start]
                attacker.head = start
                self.event("move", uid=attacker.uid, path=path)

    def shoot(self, attacker: Stack, target: Stack) -> None:
        for _ in range(2 if attacker.c.has("double_shot") else 1):
            if attacker.shots <= 0 or not (attacker.alive and target.alive):
                break
            attacker.shots -= 1
            self.strike(attacker, target, True)

    # ------------------------------------------------------------ spells and specials

    def cast_options(self, stack: Stack) -> list[tuple[str, Stack]]:
        """
        List the spells and specials a stack could use now.
        """
        c, options = stack.c, []
        if stack.casts and c.has("genie"):
            for friend in self.friends(stack):
                for spell in GENIE_SPELLS:
                    if self._accepts(friend, spell):
                        options.append((spell, friend))
        if stack.casts and c.has("bloodlust_caster"):
            for friend in self.friends(stack):
                if self._accepts(friend, "bloodlust"):
                    options.append(("bloodlust", friend))
        if not stack.special_used and c.has("resurrect"):
            for friend in self.stacks:
                if friend.side == stack.side and friend.c.living and friend.count < friend.start_count \
                        and self._fits(friend):
                    options.append(("resurrect", friend))
        if not stack.special_used and c.has("summon_demons"):
            for friend in self.stacks:
                if friend.side == stack.side and not friend.alive and friend.c.name != "Demon" \
                        and self._demons(stack, friend) and self._fits(friend):
                    options.append(("summon", friend))
        return options

    def _fits(self, stack: Stack) -> bool:
        if stack.alive:
            return True
        taken = self.occupied()
        return all(h not in taken for h in stack.hexes())

    def _demons(self, lord: Stack, dead: Stack) -> int:
        demon = creatures()["Demon"]
        pool = min(lord.c.abilities["summon_demons"] * lord.count, dead.start_count * dead.c.health)
        return pool // demon.health

    def _accepts(self, stack: Stack, spell: str) -> bool:
        c = stack.c
        if self.effect(stack, spell) or c.abilities.get("spell_immunity", 0) >= 5:
            return False
        if c.abilities.get("spell_immunity", 0) >= 4:
            return False
        if spell == "bloodlust" and (c.has("fire_immune") or c.shooter and not c.has("no_melee_penalty")):
            return False
        if spell == "precision" and not c.shooter:
            return False
        if spell == "mirth" and self.morale(stack) >= 3:
            return False
        if spell == "mirth" and (c.undead or c.has("golem") or c.has("element")):
            return False
        return True

    def cast(self, stack: Stack, spell: str, friend: Stack) -> None:
        values = {"bless": 1, "bloodlust": 6, "stone_skin": 6, "haste": 5, "prayer": 4,
                  "precision": 6, "shield": 1, "air_shield": 1, "fortune": 2, "mirth": 2}
        if spell == "resurrect":
            stack.special_used = True
            if not friend.alive:
                friend.top_hp, friend.max_hp, friend.effects = friend.c.health, friend.c.health, {}
                friend.poison, friend.bound = 0, None
            self.heal(friend, stack.c.abilities["resurrect"] * stack.count)
        elif spell == "summon":
            stack.special_used = True
            demon = creatures()["Demon"]
            count = self._demons(stack, friend)
            new = Stack(len(self.stacks), stack.side, friend.slot, demon, count, friend.head)
            new.morale = stack.morale
            friend.start_count = 0
            self._add(new)
            friend = new
        else:
            stack.casts -= 1
            self.give(friend, spell, values[spell], CASTER_ROUNDS)
        self.note("cast", stack.c.name, spell, friend.c.name)
        self.event("cast", uid=stack.uid, spell=spell, target=friend.uid)

    # ------------------------------------------------------------ turns

    def act(self, stack: Stack, waited: bool) -> str:
        """
        Ask the stack's tactic for an action and perform it; return its kind.
        """
        self.waiting = waited
        action = self.tactics[stack.side](self, stack)
        kind = action[0]
        if kind == "wait" and waited:
            kind, action = "defend", ("defend",)
        target = action[1].uid if kind in ("shoot", "melee") else action[2].uid if kind == "cast" else None
        self.event("act", uid=stack.uid, action=kind, target=target, waited=waited)
        if kind == "shoot":
            if not self.can_shoot(stack):
                raise ValueError(f"{stack} cannot shoot")
            self.shoot(stack, action[1])
        elif kind == "melee":
            _, target, head = action
            self.melee(stack, target, head)
        elif kind == "move":
            self.move(stack, action[1])
        elif kind == "cast":
            self.cast(stack, action[1], action[2])
        elif kind == "defend":
            stack.defending = True
        elif kind != "wait":
            raise ValueError(f"unknown action {action}")
        return kind

    def _next(self, pool: list[Stack], fastest: bool) -> Stack:
        """
        Pick who moves next: speed first, then the side that did not move last, then slot.
        """
        speeds = {s.uid: self.speed(s) for s in pool}
        best = (max if fastest else min)(speeds.values())
        tied = [s for s in pool if speeds[s.uid] == best]
        sides = {s.side for s in tied}
        side = (1 - self.last_side) if len(sides) == 2 else sides.pop()
        return min((s for s in tied if s.side == side), key=lambda s: s.slot)

    def _start_round(self) -> None:
        self.round += 1
        self.damage_this_round = 0
        for s in self.alive():
            s.retaliations = 1
            if s.c.has("regenerate"):
                s.top_hp = s.max_hp
            if self.effect(s, "poisoned") and s.effects["poisoned"][0] - self.round < 2:
                self._poison(s)
            if "aging" in s.effects and not self.effect(s, "aging"):
                del s.effects["aging"]
                self._refresh_health(s)
            for name in [n for n, (last, _) in s.effects.items() if last < self.round]:
                del s.effects[name]

    def turn(self, stack: Stack, waited: bool) -> bool:
        """
        Give a stack its turn; return True if it chose to wait.
        """
        stack.defending = False
        self.last_side = stack.side
        if self.disabled(stack):
            self.event("skip", uid=stack.uid)
            return False
        morale = self.morale(stack)
        if not waited and morale < 0 and self.rng.random() < MORALE[morale]:
            self.note("bad morale", stack.c.name)
            self.event("morale", uid=stack.uid, good=False)
            return False
        kind = self.act(stack, waited)
        if kind == "wait":
            return True
        if kind != "defend" and morale > 0 and stack.alive and self.winner() is None \
                and self.rng.random() < MORALE[morale]:
            self.note("good morale", stack.c.name)
            self.event("morale", uid=stack.uid, good=True)
            stack.defending = False
            kind = self.act(stack, True)
        return False

    def play(self) -> dict:
        """
        Fight until one side is destroyed, the round limit, or a long stall.

        Return the winner (None for a draw), rounds played and the surviving value.
        """
        stalled = 0
        while self.winner() is None and self.round < MAX_ROUNDS and stalled < STALL_ROUNDS:
            self._start_round()
            self.event("round")
            acted, waiting = set(), []
            while self.winner() is None:
                pool = [s for s in self.alive() if s.uid not in acted]
                if not pool:
                    break
                stack = self._next(pool, fastest=True)
                acted.add(stack.uid)
                if self.turn(stack, waited=False):
                    waiting.append(stack)
            while self.winner() is None:
                pool = [s for s in waiting if s.alive and s.uid in acted]
                if not pool:
                    break
                stack = self._next(pool, fastest=False)
                acted.discard(stack.uid)
                self.turn(stack, waited=True)
            stalled = stalled + 1 if self.damage_this_round == 0 else 0
        self.event("end", winner=self.winner())
        return {"winner": self.winner(), "rounds": self.round,
                "value": [sum(s.value for s in self.alive(side)) for side in (0, 1)]}


def _spread(n: int) -> tuple[int, ...]:
    """
    Spread n stacks evenly over the 11 rows.
    """
    return tuple(round(i * (HEIGHT - 1) / max(1, n - 1)) for i in range(n)) if n > 1 else (5,)


def fight(armies, tactics, seed: int = 0) -> dict:
    """
    Play one battle and return its summary.
    """
    return Battle(armies, tactics, seed).play()
