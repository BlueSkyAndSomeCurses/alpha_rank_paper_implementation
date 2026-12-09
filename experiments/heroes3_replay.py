"""
Render replay videos of simulated Heroes III battles for presentations.

Each clip replays one typical battle: the matchup's usual winner wins, and the battle
lasts about the median number of rounds. Stacks are drawn as plain coloured tokens; no
game art is used. Run from the repository root:

    uv run --group experiments python -m experiments.heroes3_replay

Videos go to experiments/outputs/heroes3/videos/. Needs ffmpeg with libx264.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import statistics
import subprocess

from PIL import Image, ImageDraw, ImageFont

from experiments.heroes3 import HEIGHT, WIDTH, Battle, army, creatures, xy
from experiments.heroes3_study import load
from experiments.heroes3_tactics import TACTICS


OUTPUT = Path("experiments/outputs/heroes3/videos")
W, H = 1920, 1080
SS = 2  # Draw at twice the size, then downscale for smooth edges.
FPS = 30
MAX_SECONDS = 55
SIDE_COLORS = ((47, 111, 222), (217, 72, 59))
SIDE_LIGHT = ((214, 228, 252), (250, 221, 217))
INK, MUTED, FIELD, GRID, PAPER = (25, 25, 25), (110, 110, 110), (236, 232, 220), (205, 198, 180), (250, 249, 245)
GOLD = (240, 181, 40)
FONT = "/System/Library/Fonts/Avenir Next.ttc"
FACES = {"bold": 0, "demi": 2, "medium": 5, "regular": 7, "heavy": 8}


@dataclass(frozen=True)
class Clip:
    """
    One replay: which armies and tactics fight, and why the clip is worth showing.
    """

    id: str
    title: str
    note: str
    towns: tuple[str, str]
    tactics: tuple[str, str]
    tournament: str


CLIPS = (
    Clip("1-towns-trader-castle-vs-tower", "Castle vs Tower, both play trader",
         "With greedy play, Castle has the strongest army.",
         ("Castle", "Tower"), ("trader", "trader"), "towns-2w"),
    Clip("2-towns-guard-castle-vs-tower", "Castle vs Tower, both play guard",
         "When nobody charges, Tower's shooters decide the battle.",
         ("Castle", "Tower"), ("guard", "guard"), "towns-2w-guard"),
    Clip("3-cycle-castle-vs-tower", "Hunter cycle 1/3: Castle vs Tower",
         "With hunter play, Castle beats Tower...",
         ("Castle", "Tower"), ("hunter", "hunter"), "towns-2w-hunter"),
    Clip("4-cycle-tower-vs-conflux", "Hunter cycle 2/3: Tower vs Conflux",
         "...Tower beats Conflux...",
         ("Tower", "Conflux"), ("hunter", "hunter"), "towns-2w-hunter"),
    Clip("5-cycle-conflux-vs-castle", "Hunter cycle 3/3: Conflux vs Castle",
         "...and Conflux beats Castle.",
         ("Conflux", "Castle"), ("hunter", "hunter"), "towns-2w-hunter"),
    Clip("6-tactics-guard-vs-focus", "guard vs focus, both with Castle's army",
         "focus sends every stack at one target, straight into the enemy's reach.",
         ("Castle", "Castle"), ("guard", "focus"), "tactics"),
    Clip("7-tactics-bait-vs-rush", "bait vs rush, both with Rampart's army",
         "bait waits just outside the enemy's reach and strikes first.",
         ("Rampart", "Rampart"), ("bait", "rush"), "tactics"),
)


# ---------------------------------------------------------------- choosing a battle


def tournament_score(clip: Clip) -> tuple[float, int]:
    """
    Return the first army's mean score in the recorded tournament and the battle count.
    """
    records = load()["tournaments"][clip.tournament]["records"]
    kind = "tactics" if clip.tournament == "tactics" else "towns"
    a, b = clip.tactics if kind == "tactics" else clip.towns
    score = battles = 0
    for r in records:
        if kind == "tactics" and r["town"] != clip.towns[0]:
            continue
        n = r["wins"] + r["draws"] + r["losses"]
        if (r["a"], r["b"]) == (a, b):
            score, battles = score + r["wins"] + r["draws"] / 2, battles + n
        elif (r["a"], r["b"]) == (b, a):
            score, battles = score + r["losses"] + r["draws"] / 2, battles + n
    return score / battles, battles


def setup(clip: Clip, first_attacks: bool):
    armies = [army(town, 2) for town in clip.towns]
    tactics = [TACTICS[t] for t in clip.tactics]
    order = (0, 1) if first_attacks else (1, 0)
    return [armies[i] for i in order], [tactics[i] for i in order], order


def typical(clip: Clip, seeds: int = 40) -> tuple[int, bool]:
    """
    Pick a battle the usual winner wins, with about the median number of rounds.

    Both sides of the field are tried; ties go to the lower seed.
    """
    favourite = 0 if tournament_score(clip)[0] >= 0.5 else 1
    found = []
    for first_attacks in (True, False):
        armies, tactics, order = setup(clip, first_attacks)
        for seed in range(seeds):
            result = Battle(armies, tactics, seed).play()
            if result["winner"] is not None and order[result["winner"]] == favourite:
                found.append((result["rounds"], seed, first_attacks))
    median = statistics.median(r for r, _, _ in found)
    _, seed, first_attacks = min(found, key=lambda f: (abs(f[0] - median), f[1], not f[2]))
    return seed, first_attacks


# ---------------------------------------------------------------- drawing


class Painter:
    """
    Draw battle frames at SS times the output size.
    """

    def __init__(self, names: list[str], tactics: list[str], title: str):
        self.names, self.tactics, self.title = names, tactics, title
        self.fonts = {}
        self.r = 46 * SS
        self.w = math.sqrt(3) * self.r
        field_w = (WIDTH + 0.5) * self.w
        field_h = (HEIGHT * 1.5 + 0.5) * self.r
        self.ox = (W * SS - field_w) / 2
        self.oy = 128 * SS + (790 * SS - field_h) / 2
        self.background = self._background()

    def font(self, size: int, face: str = "medium"):
        key = (size, face)
        if key not in self.fonts:
            self.fonts[key] = ImageFont.truetype(FONT, size * SS, index=FACES[face])
        return self.fonts[key]

    def center(self, hex_: int) -> tuple[float, float]:
        x, y = xy(hex_)
        return (self.ox + self.w * (x + 0.5 * (y & 1)) + self.w / 2,
                self.oy + self.r + 1.5 * self.r * y)

    def corners(self, cx: float, cy: float, scale: float = 1.0):
        r = self.r * scale
        return [(cx + r * math.cos(math.radians(60 * k - 30)), cy + r * math.sin(math.radians(60 * k - 30)))
                for k in range(6)]

    def outline(self, centers) -> list[tuple[float, float]]:
        """
        Outline one hex, or two neighbouring hexes in a row as a single shape.
        """
        if len(centers) == 1:
            return self.corners(*centers[0], 0.94)
        (lx, ly), (rx, ry) = sorted(centers)
        left, right = self.corners(lx, ly, 0.94), self.corners(rx, ry, 0.94)
        mid = (lx + rx) / 2
        # Corners run clockwise from the upper right: 0 upper right, 1 lower right, 2 bottom,
        # 3 lower left, 4 upper left, 5 top.
        return [left[5], (mid, left[0][1]), right[5], right[0], right[1], right[2], (mid, left[1][1]),
                left[2], left[3], left[4]]

    def _background(self) -> Image.Image:
        image = Image.new("RGB", (W * SS, H * SS), PAPER)
        draw = ImageDraw.Draw(image)
        for h in range(WIDTH * HEIGHT):
            draw.polygon(self.corners(*self.center(h)), fill=FIELD, outline=GRID, width=2 * SS)
        draw.text((W * SS / 2, 34 * SS), self.title, font=self.font(40, "demi"), fill=INK, anchor="mt")
        for side in (0, 1):
            x = (40 if side == 0 else W - 40) * SS
            anchor = "la" if side == 0 else "ra"
            role = "Attacker" if side == 0 else "Defender"
            draw.text((x, 30 * SS), f"{role}", font=self.font(20, "medium"), fill=MUTED, anchor=anchor)
            draw.text((x, 56 * SS), f"{self.names[side]} · {self.tactics[side]}", font=self.font(30, "bold"),
                      fill=SIDE_COLORS[side], anchor=anchor)
        return image

    def token(self, draw, stack: dict, centers: list[tuple[float, float]], *, alpha: float = 1.0,
              active: bool = False, flash: float = 0.0) -> None:
        side = stack["side"]
        base = SIDE_COLORS[side]
        if "petrify" in stack["effects"] or "paralyze" in stack["effects"] or "blind" in stack["effects"]:
            base = (140, 140, 150)
        mix = lambda c, t, k: tuple(round(a + (b - a) * k) for a, b in zip(c, t))
        fill = mix(base, FIELD, 1 - alpha)
        if flash:
            fill = mix(fill, (255, 255, 255), flash)
        outline = GOLD if active else mix((255, 255, 255), FIELD, 1 - alpha)
        width = (5 if active else 3) * SS
        shape = self.outline(centers)
        draw.polygon(shape, fill=fill)
        draw.line(shape + shape[:1], fill=outline, width=width, joint="curve")
        cx = sum(c[0] for c in centers) / len(centers)
        cy = centers[0][1]
        text = mix((255, 255, 255), FIELD, 1 - alpha)
        name = short(stack["name"], len(centers) == 2)
        room = self.w * (0.82 if len(centers) == 1 else 1.75)
        size = 15 if len(centers) == 1 else 17
        while size > 10 and self.font(size, "demi").getlength(name) > room:
            size -= 1
        draw.text((cx, cy - 12 * SS), name, font=self.font(size, "demi"), fill=text, anchor="mm")
        draw.text((cx, cy + 14 * SS), str(stack["count"]), font=self.font(24, "heavy"), fill=text, anchor="mm")
        if stack["defending"] and alpha > 0.5:
            bx, by = max(c[0] for c in centers) + self.w * 0.34, cy + self.r * 0.62
            draw.rounded_rectangle((bx - 19 * SS, by - 9 * SS, bx + 19 * SS, by + 9 * SS), 5 * SS,
                                   fill=(255, 255, 255), outline=base, width=2 * SS)
            draw.text((bx, by), "DEF", font=self.font(11, "bold"), fill=base, anchor="mm")

    def frame(self, stacks, positions, *, round_: int, caption: str, active=None, alphas=None, flashes=None,
              popups=(), projectile=None, banner=None, speed: float = 1.0, values=(1.0, 1.0)) -> Image.Image:
        image = self.background.copy()
        draw = ImageDraw.Draw(image)
        alphas, flashes = alphas or {}, flashes or {}
        for stack in sorted(stacks, key=lambda s: s["uid"] == active):
            alpha = alphas.get(stack["uid"], 1.0 if stack["count"] > 0 else 0.0)
            if alpha <= 0:
                continue
            self.token(draw, stack, positions[stack["uid"]], alpha=alpha, active=stack["uid"] == active,
                       flash=flashes.get(stack["uid"], 0.0))
        if projectile:
            (x1, y1), (x2, y2), t, color = projectile
            px, py = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
            tail = max(0.0, t - 0.12)
            draw.line((x1 + (x2 - x1) * tail, y1 + (y2 - y1) * tail, px, py), fill=color, width=6 * SS)
            draw.ellipse((px - 9 * SS, py - 9 * SS, px + 9 * SS, py + 9 * SS), fill=color)
        for x, y, text, color, size in popups:
            draw.text((x, y), text, font=self.font(size, "heavy"), fill=color, anchor="mm",
                      stroke_width=4 * SS, stroke_fill=(20, 20, 20))
        draw.text((W * SS / 2, 86 * SS), f"Round {round_}", font=self.font(22, "medium"), fill=MUTED, anchor="mt")
        self._bars(draw, values)
        draw.text((W * SS / 2, (H - 44) * SS), caption, font=self.font(28, "medium"), fill=INK, anchor="mm")
        if speed > 1.01:
            draw.text(((W - 40) * SS, (H - 44) * SS), f"{speed:.1f}× speed", font=self.font(18, "medium"),
                      fill=MUTED, anchor="rm")
        if banner:
            text, k = banner
            box = (W * SS / 2 - 260 * SS, H * SS / 2 - 60 * SS, W * SS / 2 + 260 * SS, H * SS / 2 + 60 * SS)
            draw.rounded_rectangle(box, 18 * SS, fill=(25, 25, 25))
            draw.text((W * SS / 2, H * SS / 2), text, font=self.font(52, "bold"), fill=(255, 255, 255), anchor="mm")
        return image.reduce(SS)

    def _bars(self, draw, values) -> None:
        y = (H - 92) * SS
        half = 600 * SS
        for side, value in enumerate(values):
            x0 = W * SS / 2 - 20 * SS - half if side == 0 else W * SS / 2 + 20 * SS
            draw.rounded_rectangle((x0, y, x0 + half, y + 14 * SS), 7 * SS, fill=(225, 222, 212))
            length = half * max(0.0, min(1.0, value))
            if length > 14 * SS:
                start = x0 + half - length if side == 0 else x0
                draw.rounded_rectangle((start, y, start + length, y + 14 * SS), 7 * SS, fill=SIDE_COLORS[side])
            label_x = x0 - 12 * SS if side == 0 else x0 + half + 12 * SS
            draw.text((label_x, y + 7 * SS), f"{value:.0%}", font=self.font(18, "demi"), fill=SIDE_COLORS[side],
                      anchor="rm" if side == 0 else "lm")
        draw.text((W * SS / 2, y + 7 * SS), "army", font=self.font(14, "medium"), fill=MUTED, anchor="mm")

    def card(self, lines: list[tuple[str, int, str, tuple]]) -> Image.Image:
        image = Image.new("RGB", (W * SS, H * SS), PAPER)
        draw = ImageDraw.Draw(image)
        y = sum(size * 1.9 for _, size, _, _ in lines)
        y = (H * SS - y * SS) / 2
        for text, size, face, color in lines:
            draw.text((W * SS / 2, y), text, font=self.font(size, face), fill=color, anchor="mt")
            y += size * 1.9 * SS
        return image.reduce(SS)


SHORT = {"Royal Griffin": "Griffin", "Master Gremlin": "Gremlin", "Obsidian Gargoyle": "Gargoyle",
         "Iron Golem": "Golem", "Arch Mage": "Arch Mage", "Master Genie": "Genie", "Naga Queen": "Naga",
         "Centaur Captain": "Centaur", "Battle Dwarf": "Dwarf", "Grand Elf": "Elf", "Silver Pegasus": "Pegasus",
         "Dendroid Soldier": "Dendroid", "War Unicorn": "Unicorn", "Gold Dragon": "Gold Dragon",
         "Horned Demon": "Demon", "Efreet Sultan": "Efreet", "Arch Devil": "Arch Devil",
         "Skeleton Warrior": "Skeleton", "Vampire Lord": "Vampire", "Power Lich": "Lich",
         "Dread Knight": "Dread Knight", "Ghost Dragon": "Ghost Dragon", "Infernal Troglodyte": "Troglodyte",
         "Harpy Hag": "Harpy", "Medusa Queen": "Medusa", "Minotaur King": "Minotaur",
         "Black Dragon": "Black Dragon", "Wolf Raider": "Wolf Raider", "Orc Chieftain": "Orc",
         "Ogre Mage": "Ogre Mage", "Cyclops King": "Cyclops", "Ancient Behemoth": "Behemoth",
         "Gnoll Marauder": "Gnoll", "Lizard Warrior": "Lizardman", "Dragon Fly": "Dragon Fly",
         "Greater Basilisk": "Basilisk", "Mighty Gorgon": "Gorgon", "Wyvern Monarch": "Wyvern",
         "Chaos Hydra": "Hydra", "Storm Elemental": "Storm El.", "Ice Elemental": "Ice El.",
         "Energy Elemental": "Energy El.", "Magma Elemental": "Magma El.", "Magic Elemental": "Magic El.",
         "Halberdier": "Halberdier", "Marksman": "Marksman", "Archangel": "Archangel"}


def short(name: str, wide: bool) -> str:
    return name if wide and len(name) <= 16 else SHORT.get(name, name)


# ---------------------------------------------------------------- animation


class Replay:
    """
    Turn a battle trace into frames, timing each event.
    """

    def __init__(self, clip: Clip, painter: Painter, trace: list[dict], order: tuple[int, int], speed: float):
        self.clip, self.p, self.trace, self.order, self.speed = clip, painter, trace, order, speed
        self.stacks = trace[0]["stacks"]
        self.round = 1
        self.caption = ""
        self.active = None
        self.start_value = [self._value(trace[0]["stacks"], side) for side in (0, 1)]

    @staticmethod
    def _value(stacks, side) -> float:
        found = creatures()
        return sum(found[s["name"]].ai * s["hp"] / found[s["name"]].health for s in stacks if s["side"] == side)

    def values(self, stacks=None):
        stacks = self.stacks if stacks is None else stacks
        return tuple(self._value(stacks, side) / self.start_value[side] for side in (0, 1))

    def positions(self, stacks, override=None):
        found = {}
        for s in stacks:
            if override and s["uid"] in override:
                found[s["uid"]] = override[s["uid"]]
                continue
            head = self.p.center(s["head"])
            if s["size"] == 2:
                x, y = xy(s["head"])
                tail = self.p.center(s["head"] - 1 if s["side"] == 0 else s["head"] + 1)
                found[s["uid"]] = [head, tail]
            else:
                found[s["uid"]] = [head]
        return found

    def label(self, uid, stacks=None) -> str:
        stack = (self.stacks if stacks is None else stacks)[uid]
        return f"{stack['name']} ×{stack['count']}"

    def side_name(self, uid) -> str:
        side = self.stacks[uid]["side"]
        return self.p.names[side]

    def frames(self, seconds: float):
        return max(1, round(seconds / self.speed * FPS))

    def draw(self, stacks=None, **kwargs) -> Image.Image:
        stacks = self.stacks if stacks is None else stacks
        kwargs.setdefault("positions", self.positions(stacks))
        positions = kwargs.pop("positions")
        return self.p.frame(stacks, positions, round_=self.round, caption=self.caption, active=self.active,
                            speed=self.speed, values=kwargs.pop("values", self.values(stacks)), **kwargs)

    def hold(self, seconds: float, **kwargs):
        image = self.draw(**kwargs)
        for _ in range(self.frames(seconds)):
            yield image

    def run(self):
        for event in self.trace:
            kind = event["kind"]
            after = event["stacks"]
            if len(after) > len(self.stacks):
                self.stacks = self.stacks + after[len(self.stacks):]
            handler = getattr(self, f"on_{kind}", None)
            if handler:
                yield from handler(event, after)
            self.stacks = after

    # Each handler animates from self.stacks (before) to after.

    def on_round(self, event, after):
        self.round = event["round"]
        self.active = None
        self.caption = ""
        n = self.frames(0.7)
        for i in range(n):
            yield self.draw(banner=(f"Round {self.round}", 1.0))

    def on_act(self, event, after):
        self.active = event["uid"]
        action, target = event["action"], event["target"]
        who = f"{self.side_name(event['uid'])}: {self.label(event['uid'])}"
        verb = {"melee": "attacks", "shoot": "shoots", "move": "moves", "defend": "defends",
                "wait": "waits"}.get(action)
        if action == "cast":
            verb = "casts a spell"
        self.caption = f"{who} {verb}" + (f" {self.label(target)}" if action in ("melee", "shoot") else "")
        yield from self.hold(0.12 if action in ("defend", "wait") else 0.25)

    def on_skip(self, event, after):
        self.active = event["uid"]
        self.caption = f"{self.label(event['uid'])} cannot act"
        yield from self.hold(0.3)

    def on_morale(self, event, after):
        self.active = event["uid"]
        self.caption = f"{self.label(event['uid'])}: " + ("good morale, acts again!" if event["good"]
                                                          else "bad morale, loses its turn")
        yield from self.hold(0.6)

    def on_move(self, event, after):
        uid, path = event["uid"], event["path"]
        stack = self.stacks[uid]
        points = [self.p.center(h) for h in path]
        steps = max(1, len(points) - 1)
        seconds = min(1.0, 0.09 * steps) if len(points) > 2 else min(1.0, 0.25 + 0.04 * hex_gap(path))
        n = self.frames(seconds)
        dx = self.p.w if stack["side"] == 1 else -self.p.w
        for i in range(n):
            t = ease((i + 1) / n) * steps
            k = min(int(t), steps - 1)
            f = t - k
            (x1, y1), (x2, y2) = points[k], points[k + 1]
            head = (x1 + (x2 - x1) * f, y1 + (y2 - y1) * f)
            cells = [head] if stack["size"] == 1 else [head, (head[0] + dx, head[1])]
            yield self.draw(positions=self.positions(self.stacks, {uid: cells}))
        self.stacks = after

    def on_hit(self, event, after):
        a, t, how = event["attacker"], event["target"], event["how"]
        before_pos = self.positions(self.stacks)
        target_xy = mean_point(before_pos[t])
        source_xy = mean_point(before_pos[a])
        if how == "shot":
            n = self.frames(0.3)
            for i in range(n):
                yield self.draw(projectile=(source_xy, target_xy, (i + 1) / n, (60, 60, 60)))
        elif how in ("melee", "retaliation"):
            n = self.frames(0.18)
            for i in range(n):
                k = math.sin(math.pi * (i + 1) / n) * 0.35
                moved = [(x + (target_xy[0] - source_xy[0]) * k, y + (target_xy[1] - source_xy[1]) * k)
                         for x, y in before_pos[a]]
                yield self.draw(positions=self.positions(self.stacks, {a: moved}))
        elif how == "lightning":
            n = self.frames(0.25)
            for i in range(n):
                yield self.draw(projectile=((target_xy[0], self.p.oy), target_xy, (i + 1) / n, GOLD))
        label = f"−{event['damage']}"
        extra = {"fire shield": "fire shield", "lightning": "lightning", "death stare": "death stare",
                 "retaliation": "retaliation"}.get(how)
        if how == "retaliation":
            self.caption = f"{self.label(a)} retaliates"
        died = after[t]["count"] == 0 and self.stacks[t]["count"] > 0
        n = self.frames(0.6 if not died else 0.8)
        for i in range(n):
            k = (i + 1) / n
            rise = self.p.r * 0.95 + 36 * k * SS
            popups = [(target_xy[0], target_xy[1] - rise - 26 * SS, label, (255, 255, 255), 30)]
            if event["killed"]:
                popups.append((target_xy[0], target_xy[1] - rise + 4 * SS, f"{event['killed']} killed",
                               (255, 214, 120), 20))
            if extra and how != "retaliation":
                popups.append((target_xy[0], target_xy[1] - rise - 56 * SS, extra, (255, 170, 90), 18))
            alphas = {t: 1 - ease(k)} if died else None
            stacks = after if not died else [dict(s, count=self.stacks[t]["count"]) if s["uid"] == t else s
                                             for s in after]
            yield self.draw(stacks, positions=self.positions(after), flashes={t: max(0.0, 0.7 - k)},
                            popups=popups, alphas=alphas, values=self.values(after))
        if died:
            self.caption = f"{self.label(t)} is destroyed"
        self.stacks = after

    def on_cast(self, event, after):
        spell = event["spell"].replace("_", " ")
        who, target = event["uid"], event["target"]
        if spell == "resurrect":
            self.caption = f"{self.label(who)} resurrects {after[target]['name']}"
        elif spell == "summon":
            self.caption = f"{self.label(who)} summons {after[target]['count']} Demons"
        else:
            self.caption = f"{self.label(who)} casts {spell.title()} on {self.label(target)}"
        n = self.frames(0.7)
        center = mean_point(self.positions(after)[target])
        for i in range(n):
            k = (i + 1) / n
            yield self.draw(after, flashes={target: 0.6 * (1 - k)},
                            popups=[(center[0], center[1] - (40 + 30 * k) * SS, spell, (190, 255, 190), 20)])
        self.stacks = after

    def on_rebirth(self, event, after):
        self.caption = f"{after[event['uid']]['name']} rises from the ashes: {event['count']} reborn"
        yield from self.hold(0.9, stacks=after, flashes={event["uid"]: 0.5})

    def on_end(self, event, after):
        self.active = None
        winner = event["winner"]
        if winner is None:
            self.caption = "Draw"
        else:
            self.caption = f"{self.p.names[winner]} wins"
        yield from self.hold(1.5, stacks=after)


def ease(t: float) -> float:
    return t * t * (3 - 2 * t)


def mean_point(points):
    return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))


def hex_gap(path) -> int:
    from experiments.heroes3 import DISTANCE
    return DISTANCE[path[0]][path[-1]]


def count_frames(replay: Replay) -> int:
    """
    Count frames at normal speed without drawing them.
    """
    replay.draw = lambda *args, **kwargs: None
    return sum(1 for _ in replay.run())


def render(clip: Clip, output: Path) -> Path:
    """
    Pick a typical battle, replay it, and encode the video.
    """
    seed, first_attacks = typical(clip)
    armies, tactics, order = setup(clip, first_attacks)
    battle = Battle(armies, tactics, seed, trace=True)
    result = battle.play()
    names = [clip.towns[i] for i in order]
    tactic_names = [clip.tactics[i] for i in order]
    score, battles = tournament_score(clip)
    painter = Painter(names, tactic_names, clip.title)
    probe = Replay(clip, painter, battle.trace, order, 1.0)
    seconds = count_frames(probe) / FPS
    speed = max(1.0, seconds / MAX_SECONDS)
    replay = Replay(clip, painter, battle.trace, order, speed)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{clip.id}.mp4"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "24",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    first, second = clip.towns if clip.tournament != "tactics" else clip.tactics
    if score < 0.5:
        first, second, score = second, first, 1 - score
    if clip.tournament == "tactics":
        record = f"Over {battles} battles with {clip.towns[0]}'s army, {first} scored {score:.0%} against {second}."
    else:
        record = f"Over {battles} battles, {first} scored {score:.0%} against {second}."
    winner = "Draw" if result["winner"] is None else f"{names[result['winner']]} ({tactic_names[result['winner']]}) wins"
    intro = painter.card([
        ("Heroes of Might and Magic III · simulated battle", 26, "medium", MUTED),
        (clip.title, 52, "bold", INK),
        (clip.note, 30, "medium", INK),
        (record, 26, "regular", MUTED),
        (f"Attacker (left): {names[0]} · {tactic_names[0]}     Defender (right): {names[1]} · {tactic_names[1]}",
         24, "regular", MUTED),
        ("Two weeks of creature growth. No heroes, spells, war machines or obstacles.", 20, "regular", MUTED),
    ])
    outro = painter.card([
        (winner, 56, "bold", INK if result["winner"] is None else SIDE_COLORS[result["winner"]]),
        (f"after {result['rounds']} rounds", 30, "medium", MUTED),
        (record, 26, "regular", MUTED),
        ("A typical battle: the usual winner wins, in about the median number of rounds.", 20, "regular", MUTED),
    ])
    try:
        for image, seconds_ in ((intro, 4.0),):
            for _ in range(round(seconds_ * FPS)):
                ffmpeg.stdin.write(image.tobytes())
        for image in replay.run():
            ffmpeg.stdin.write(image.tobytes())
        for _ in range(round(3.5 * FPS)):
            ffmpeg.stdin.write(outro.tobytes())
    finally:
        ffmpeg.stdin.close()
        ffmpeg.wait()
    if ffmpeg.returncode:
        raise RuntimeError(f"ffmpeg failed for {clip.id}")
    return path


def _render(args):
    clip, output = args
    path = render(clip, output)
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("clips", nargs="*", help="clip ids or number prefixes; all by default")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    chosen = [c for c in CLIPS if not args.clips or any(c.id == a or c.id.startswith(a + "-") for a in args.clips)]
    with ProcessPoolExecutor(min(len(chosen), 8)) as pool:
        paths = list(pool.map(_render, [(clip, args.output) for clip in chosen]))
    for path in paths:
        print(path)
    if len(chosen) == len(CLIPS):
        listing = args.output / "clips.txt"
        listing.write_text("".join(f"file '{Path(p).name}'\n" for p in paths))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-c", "copy", str(args.output / "all-clips.mp4")], check=True)
        listing.unlink()
        print(args.output / "all-clips.mp4")


if __name__ == "__main__":
    main()
