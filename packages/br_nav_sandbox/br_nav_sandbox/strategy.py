"""Rules-checked match plan for the Builder Robot (BR). Pure Python, no ROS imports.

World model + action set + `check(state, action) -> [Violation]` + `apply(state, action)`, and two
plan generators: `opening_plan()` (the team's opening) and `later_plan()` (3-block deliveries, Level 2 first).

Rule numbers refer to the ABU Robocon 2027 rulebook V1.1.
Spot coordinates match packages/br_nav_sandbox/worlds/robocon_2027_l1_sandbox.sdf (red-side BR).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Spot:
    name: str
    x: float
    y: float
    z: float          # top-surface height of the spot marker in the SDF (m)
    level: int
    owner: str

    @property
    def shared(self) -> bool:
        return self.owner == "shared"


def _spot(name, x, y, z, level, owner):
    return name, Spot(name, x, y, z, level, owner)


SPOTS: Dict[str, Spot] = dict([
    _spot("l1_red_north",     -2.72,  2.72, 0.605, 1, "red"),
    _spot("l1_red_south",     -2.72, -2.72, 0.605, 1, "red"),
    _spot("l1_blue_north",     2.72,  2.72, 0.605, 1, "blue"),
    _spot("l1_blue_south",     2.72, -2.72, 0.605, 1, "blue"),
    _spot("l1_shared_south",   0.00, -2.72, 0.605, 1, "shared"),
    _spot("l1_shared_north",   0.00,  2.72, 0.605, 1, "shared"),
    _spot("l2_nw",            -1.25,  1.25, 0.903, 2, "shared"),
    _spot("l2_ne",             1.25,  1.25, 0.903, 2, "shared"),
    _spot("l2_sw",            -1.25, -1.25, 0.903, 2, "shared"),
    _spot("l2_se",             1.25, -1.25, 0.903, 2, "shared"),
])

TRANSFER_AREA_RED = (-3.5, -1.3)      # centre of transfer_area_red (SDF); 1 m x 1 m, top z 0.6
CENTRAL_PILLAR = (0.0, 0.0)           # SDF central_pillar (Level 2)
MUSTIKA_PILLAR = (0.0, 4.25)          # SDF mustika_pillar (Ground Shared Area): where the Mustika starts

EARTH, SKY = "E", "S"
CARRY_LIMIT_BR = 2                    # 3.4.4 / 4.4.2
CARRY_LIMIT_TR = 3                    # 3.4.3
TOWER = (EARTH, EARTH, SKY)           # 3.5.2

# points per block (8.2): (L1, L2) for bottom Earth, middle Earth, Sky
POINTS = {0: (10, 20), 1: (20, 40), 2: (40, 80)}
MUSTIKA_POINTS = 250                  # 8.5.1
TRANSFER_POINTS = 5                   # 8.1, per block delivered by TR


@dataclass
class State:
    team: str = "red"
    transfer_earth: int = 0                  # loose Earth blocks in the Transfer Area
    transfer_pairs: int = 0                  # pre-stacked Earth pairs in the Transfer Area
    transfer_sky: int = 0
    carried: List[str] = field(default_factory=list)   # blocks BR holds, e.g. ['E', 'E']
    carried_stack: bool = False              # the two carried Earth blocks are a pre-stacked pair
    towers: Dict[str, Tuple[str, ...]] = field(default_factory=dict)   # spot -> ('E','E','S') bottom to top
    br_level: int = 1                        # 1 = on L1 (incl. Transfer Area), 2 = on L2
    mustika: str = "mustika_pillar"          # mustika_pillar | br | central_pillar
    mandate_done: bool = False               # Sanctuary Mandate, once reached it is permanent (3.6.2)
    delivered: int = 0                       # blocks TR has delivered (for 8.1)

    def copy(self) -> "State":
        return copy.deepcopy(self)


@dataclass(frozen=True)
class Action:
    kind: str                       # TR_DELIVER PICK PLACE CLIMB_L2 DESCEND_L1 RECEIVE_MUSTIKA ENSHRINE
    what: str = ""                  # PICK: earth_pair|earth|sky   PLACE: earth|sky|stack
    spot: str = ""                  # PLACE: a name in SPOTS
    n: int = 1                      # PICK: number of units
    items: Tuple[Tuple[str, int], ...] = ()   # TR_DELIVER: (('earth_pair', 2), ('sky', 1)) ...

    def __str__(self):
        if self.kind == "TR_DELIVER":
            return "TR_DELIVER " + "+".join(f"{n}x{w}" for w, n in self.items)
        if self.kind == "PICK":
            return f"PICK {self.n}x{self.what}"
        if self.kind == "PLACE":
            return f"PLACE {self.what} -> {self.spot or 'floor'}"
        return self.kind


@dataclass(frozen=True)
class Violation:
    code: str
    rule: str          # rulebook reference
    message: str

    def __str__(self):
        return f"[{self.code}] {self.message} (rule {self.rule})"


class IllegalAction(Exception):
    def __init__(self, action, violations):
        self.action, self.violations = action, violations
        super().__init__(f"{action}: " + "; ".join(str(v) for v in violations))


def TR_DELIVER(*items) -> Action:
    return Action("TR_DELIVER", items=tuple(items))


def PICK(what, n=1) -> Action:
    return Action("PICK", what=what, n=n)


def PLACE(what, spot) -> Action:
    return Action("PLACE", what=what, spot=spot)


CLIMB_L2 = Action("CLIMB_L2")
DESCEND_L1 = Action("DESCEND_L1")
RECEIVE_MUSTIKA = Action("RECEIVE_MUSTIKA")
ENSHRINE = Action("ENSHRINE")

_UNIT_BLOCKS = {"earth_pair": 2, "earth": 1, "sky": 1}


def complete_towers(state: State) -> List[str]:
    """Spots holding a Complete Tower: Earth, Earth, Sky in that order (3.5.2). Own Sky colour is assumed."""
    return [s for s, t in state.towers.items() if tuple(t) == TOWER]


def mandate_satisfied(state: State) -> bool:
    """Sanctuary Mandate (3.6.1): >= 2 Complete Towers at once, >= 1 in a Shared Area. Permanent once reached (3.6.2)."""
    if state.mandate_done:
        return True
    done = complete_towers(state)
    return len(done) >= 2 and any(SPOTS[s].shared for s in done)


def distance_from_transfer(spot: str) -> float:
    s = SPOTS[spot]
    return math.hypot(s.x - TRANSFER_AREA_RED[0], s.y - TRANSFER_AREA_RED[1])


def usable_spots(state: State) -> List[str]:
    """Spots the BR may build on: own side + shared (6.1.2 forbids the opponent's team area)."""
    return [n for n, s in SPOTS.items() if s.owner in (state.team, "shared")]


def score(state: State) -> Dict[str, int]:
    """Points per rulebook section 8 for what is currently standing (all towers assumed to carry our Sky colour)."""
    blocks = 0
    for spot, tower in state.towers.items():
        col = 0 if SPOTS[spot].level == 1 else 1
        for i, _ in enumerate(tower):
            blocks += POINTS[i][col]
    must = MUSTIKA_POINTS if state.mustika == "central_pillar" else 0
    return {"transfer": TRANSFER_POINTS * state.delivered, "blocks": blocks, "mustika": must,
            "total": TRANSFER_POINTS * state.delivered + blocks + must}


def check(state: State, action: Action) -> List[Violation]:
    """Every rule the action would break in `state`. An empty list means legal."""
    v: List[Violation] = []
    k = action.kind

    def bad(code, rule, msg):
        v.append(Violation(code, rule, msg))

    if k == "TR_DELIVER":
        total = 0
        for what, n in action.items:
            if what not in _UNIT_BLOCKS or n < 1:
                bad("BAD_ACTION", "-", f"unknown delivery item {what!r} x{n}")
            else:
                total += _UNIT_BLOCKS[what] * n
        if total > CARRY_LIMIT_TR:
            bad("TR_CARRY_LIMIT", "3.4.3", f"TR carries at most {CARRY_LIMIT_TR} blocks, this delivery has {total}")

    elif k == "PICK":
        n_blocks = _UNIT_BLOCKS.get(action.what, 0) * action.n
        if action.what not in _UNIT_BLOCKS or action.n < 1:
            bad("BAD_ACTION", "-", f"unknown pick {action.what!r} x{action.n}")
        if state.mustika == "br":
            bad("MUSTIKA_NO_BLOCKS", "3.4.6/3.6.7/4.4.2", "BR carries the Mustika, so it cannot take a block")
        if state.br_level != 1:
            bad("WRONG_LEVEL", "4.3.2", "the Transfer Area is on L1: BR must descend from L2 first")
        if len(state.carried) + n_blocks > CARRY_LIMIT_BR:
            bad("CARRY_LIMIT", "3.4.4/4.4.2/6.4",
                f"BR would carry {len(state.carried) + n_blocks} blocks (max {CARRY_LIMIT_BR})")
        have = {"earth_pair": state.transfer_pairs, "earth": state.transfer_earth, "sky": state.transfer_sky}
        if action.what in have and have[action.what] < action.n:
            bad("NOT_AVAILABLE", "4.4.3",
                f"only {have[action.what]} {action.what} in the Transfer Area, {action.n} asked")

    elif k == "PLACE":
        if action.what not in ("earth", "sky", "stack"):
            bad("BAD_ACTION", "-", f"unknown block {action.what!r}")
        if state.mustika == "br":
            bad("MUSTIKA_NO_BLOCKS", "3.4.6/3.6.7", "BR carries the Mustika, so it carries no block to place")
        elif action.what == "sky" and SKY not in state.carried:
            bad("NOT_CARRYING", "-", "no Sky block carried")
        elif action.what == "earth" and EARTH not in state.carried:
            bad("NOT_CARRYING", "-", "no Earth block carried")
        elif action.what == "stack" and not state.carried_stack:
            bad("NOT_CARRYING", "-", "no pre-stacked Earth pair carried")
        if action.what == "earth" and state.carried_stack:
            bad("PAIR_NOT_SEPARABLE", "model", "a carried pre-stacked pair is placed as a stack, not split")
        spot = SPOTS.get(action.spot)
        if spot is None:
            bad("FLOOR", "2 Failure / 3.5.3 / 4.4.1 / 8.6.2",
                f"{action.spot or 'floor'!r} is not a Building Spot: a block may only rest in Storage, Transfer Area or a spot")
        else:
            if spot.owner not in (state.team, "shared"):
                bad("OPPONENT_AREA", "6.1.2", f"{spot.name} is in the opponent's team area")
            if action.what == "sky" and spot.level == 2 and state.br_level != 2:
                bad("SKY_NEEDS_L2", "3.5.4", "a Sky block on an L2 tower needs BR physically on L2")
            elif spot.level != state.br_level:
                bad("WRONG_LEVEL", "4.3.2", f"{spot.name} is on L{spot.level} but BR is on L{state.br_level}")
            tower = tuple(state.towers.get(spot.name, ()))
            if action.what == "earth" and not (len(tower) < 2 and SKY not in tower):
                bad("TOWER_ORDER", "3.5.2/8.6.2", f"cannot add Earth to {spot.name} holding {tower}: needs E, E, S")
            elif action.what == "stack" and tower:
                bad("TOWER_ORDER", "3.5.2/8.6.2", f"a pre-stacked pair needs an empty spot, {spot.name} holds {tower}")
            elif action.what == "sky" and tower != (EARTH, EARTH):
                bad("TOWER_ORDER", "3.5.2/8.6.2", f"Sky only on exactly 2 Earth, {spot.name} holds {tower}")

    elif k == "CLIMB_L2":
        if state.br_level != 1:
            bad("WRONG_LEVEL", "4.3.2", "BR is already on L2")

    elif k == "DESCEND_L1":
        if state.br_level != 2:
            bad("WRONG_LEVEL", "4.3.2", "BR is already on L1")

    elif k == "RECEIVE_MUSTIKA":
        if not mandate_satisfied(state):
            bad("MANDATE_REQUIRED", "3.6.1/3.6.7/4.5.1", "Sanctuary Mandate not met (2 Complete Towers, 1 in a Shared Area)")
        if state.carried:
            bad("MUSTIKA_NO_BLOCKS", "3.4.6/3.6.7", "BR still carries blocks, it cannot take the Mustika")
        if state.mustika == "br":
            bad("MUSTIKA_STATE", "3.6.7", "BR already holds the Mustika (one at a time)")
        elif state.mustika == "central_pillar":
            bad("MUSTIKA_STATE", "3.6.8", "a Mustika is already enshrined, any other one is invalid")
        if state.br_level != 1:
            bad("WRONG_LEVEL", "3.6.3/4.5.2", "the handover is at the Transfer Area on L1")

    elif k == "ENSHRINE":
        if state.mustika != "br":
            bad("MUSTIKA_STATE", "3.6.4", "BR does not hold the Mustika")
        if not mandate_satisfied(state):
            bad("MANDATE_REQUIRED", "3.6.7/8.5.3", "Sanctuary Mandate not met")
        if state.br_level != 2:
            bad("WRONG_LEVEL", "3.6.4", "the Central Pillar is on L2: BR must climb first")

    else:
        bad("BAD_ACTION", "-", f"unknown action kind {k!r}")
    return v


def apply(state: State, action: Action) -> State:
    """Return the new state, or raise IllegalAction listing the violations. `state` is not modified."""
    viol = check(state, action)
    if viol:
        raise IllegalAction(action, viol)
    s = state.copy()
    k = action.kind
    if k == "TR_DELIVER":
        for what, n in action.items:
            if what == "earth_pair":
                s.transfer_pairs += n
            elif what == "earth":
                s.transfer_earth += n
            else:
                s.transfer_sky += n
            s.delivered += _UNIT_BLOCKS[what] * n
    elif k == "PICK":
        if action.what == "earth_pair":
            s.transfer_pairs -= action.n
            s.carried += [EARTH, EARTH] * action.n
            s.carried_stack = True
        elif action.what == "earth":
            s.transfer_earth -= action.n
            s.carried += [EARTH] * action.n
        else:
            s.transfer_sky -= action.n
            s.carried += [SKY] * action.n
    elif k == "PLACE":
        tower = list(s.towers.get(action.spot, ()))
        if action.what == "stack":
            tower += [EARTH, EARTH]
            s.carried.remove(EARTH)
            s.carried.remove(EARTH)
            s.carried_stack = False
        elif action.what == "earth":
            tower.append(EARTH)
            s.carried.remove(EARTH)
        else:
            tower.append(SKY)
            s.carried.remove(SKY)
        s.towers[action.spot] = tuple(tower)
    elif k == "CLIMB_L2":
        s.br_level = 2
    elif k == "DESCEND_L1":
        s.br_level = 1
    elif k == "RECEIVE_MUSTIKA":
        s.mustika = "br"
    elif k == "ENSHRINE":
        s.mustika = "central_pillar"
    if mandate_satisfied(s):
        s.mandate_done = True
    return s


def run(actions, state: Optional[State] = None):
    """Apply a whole plan. Returns (final_state, [(index, action, violations)]) and stops at the first illegal step."""
    s = state or State()
    report = []
    for i, a in enumerate(actions):
        viol = check(s, a)
        report.append((i, a, viol))
        if viol:
            break
        s = apply(s, a)
    return s, report


def nearest_spot(state: State, shared_only=False, level: Optional[int] = None,
                 exclude: Tuple[str, ...] = ()) -> str:
    cand = [n for n in usable_spots(state)
            if n not in exclude and n not in state.towers
            and (not shared_only or SPOTS[n].shared) and (level is None or SPOTS[n].level == level)]
    return min(cand, key=distance_from_transfer)


def opening_plan(state: Optional[State] = None, second_spot_on_l2: bool = True) -> List[Action]:
    """The team's opening match strategy."""
    s = state or State()
    first = nearest_spot(s)
    second = nearest_spot(s, shared_only=True, level=2 if second_spot_on_l2 else 1, exclude=(first,))
    plan: List[Action] = [
        TR_DELIVER(("earth_pair", 1)),
        TR_DELIVER(("earth_pair", 1)),
        TR_DELIVER(("sky", 2)),
        PICK("earth_pair"), PLACE("stack", first),
        PICK("earth_pair"),
    ]
    if SPOTS[second].level == 2:
        plan += [CLIMB_L2, PLACE("stack", second), DESCEND_L1]
    else:
        plan += [PLACE("stack", second)]
    plan += [PICK("sky", 2), PLACE("sky", first)]
    if SPOTS[second].level == 2:
        plan += [CLIMB_L2, PLACE("sky", second), DESCEND_L1]
    else:
        plan += [PLACE("sky", second)]
    plan += [RECEIVE_MUSTIKA, CLIMB_L2, ENSHRINE]
    return plan


def later_plan(state: Optional[State] = None, n_towers: int = 2) -> List[Action]:
    """3-block deliveries (Earth, Earth, Sky per tower), Level 2 spots first, then L1 (own side, then shared)."""
    s = state or run(opening_plan())[0]
    free = [n for n in usable_spots(s) if n not in s.towers]
    free.sort(key=lambda n: (SPOTS[n].level != 2, distance_from_transfer(n)))
    targets = free[:n_towers]
    stream = [(b, sp) for sp in targets for b in (EARTH, EARTH, SKY)]
    plan: List[Action] = []

    def do(a: Action):
        nonlocal s
        s = apply(s, a)
        plan.append(a)

    for i in range(0, len(stream), CARRY_LIMIT_BR):
        chunk = stream[i:i + CARRY_LIMIT_BR]
        need_e = sum(1 for b, _ in chunk if b == EARTH)
        need_s = len(chunk) - need_e
        while s.transfer_earth < need_e or s.transfer_sky < need_s:
            do(TR_DELIVER(("earth", 2), ("sky", 1)))       # 3 blocks at once (3.4.3)
        if s.br_level == 2:
            do(DESCEND_L1)
        if need_e:
            do(PICK("earth", need_e))
        if need_s:
            do(PICK("sky", need_s))
        for b, sp in chunk:
            lvl = SPOTS[sp].level
            if lvl == 2 and s.br_level == 1:
                do(CLIMB_L2)
            elif lvl == 1 and s.br_level == 2:
                do(DESCEND_L1)
            do(PLACE("earth" if b == EARTH else "sky", sp))
    return plan


def describe(plan, state: Optional[State] = None) -> str:
    """One line per step with BR level, carried blocks and points."""
    s = state or State()
    out = []
    for i, a in enumerate(plan):
        s = apply(s, a)
        out.append(f"{i + 1:2d}. {str(a):38s} L{s.br_level} carry={''.join(s.carried) or '-':3s} "
                   f"mandate={'Y' if s.mandate_done else '-'} pts={score(s)['total']}")
    return "\n".join(out)


if __name__ == "__main__":
    op = opening_plan()
    print("OPENING\n" + describe(op))
    st = run(op)[0]
    lp = later_plan(st)
    print("\nLATER\n" + describe(lp, st))
