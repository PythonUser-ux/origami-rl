"""The Objectives expansion ("Gli obiettivi"): 10 cards, each a goal for your collections.

Rules (from the expansion's rule card):
- At setup, (players + 1) Objectives are drawn at random and laid face up; the others
  are not used.
- As soon as your collections meet an Objective, you may take it, or give it up to aim
  for another one. Each player takes at most ONE Objective per game; once taken, nobody
  else can take it. A taken Objective is kept to the end and scores its points.

How the engine asks (rules.py, _offer_objectives): when the steps of a turn are all
done, every player who has no Objective yet and meets one still on the table is asked
"take it or pass", starting with the player whose turn it is. Passing on an Objective
means you are not asked about it again until you stop meeting it and meet it anew.

"Origami" = cards with a family (Rice Paper and Characters are not origami).
"Every family" = every family used by this game's deck.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from origami_rl.engine.cards import build_deck


@dataclass(frozen=True)
class Objective:
    key: str      # short name, also the i18n key "objective_<key>"
    points: int


# The order is fixed: the action menu and the observation use these positions.
OBJECTIVES = [
    Objective("every_family_both", 6),   # 1 origami of every family in BOTH collections
    Objective("origami_4", 2),           # 4 origami in your collections
    Objective("every_family_one", 3),    # 1 origami of every family in one collection
    Objective("identical_3", 5),         # 3 identical origami in one collection
    Objective("family_4", 5),            # 4 origami of the same family in one collection
    Objective("family_3", 3),            # 3 origami of the same family in one collection
    Objective("origami_6", 3),           # 6 origami in your collections
    Objective("family_5", 7),            # 5 origami of the same family in one collection
    Objective("identical_tops", 4),      # the two top cards are the same origami
    Objective("origami_8", 4),           # 8 origami in your collections
]
NUM_OBJECTIVES = len(OBJECTIVES)


@lru_cache(maxsize=64)
def _families(variant: str) -> frozenset:
    return frozenset(card.family for card in build_deck(variant) if card.family >= 0)


def met(index: int, collections, variant: str) -> bool:
    """Do these two collections meet Objective number `index`?"""
    cols = [[c for c in col if c.family >= 0] for col in collections]   # origami only
    total = len(cols[0]) + len(cols[1])
    key = OBJECTIVES[index].key
    if key.startswith("origami_"):
        return total >= int(key[-1])
    if key.startswith("family_"):
        n = int(key[-1])
        return any(v >= n for col in cols for v in Counter(c.family for c in col).values())
    if key == "identical_3":
        return any(v >= 3 for col in cols for v in Counter(c.name for c in col).values())
    if key == "identical_tops":
        tops = [col[-1] for col in collections if col]
        return len(tops) == 2 and tops[0].family >= 0 and tops[0].name == tops[1].name
    families = _families(variant)
    has_all = [families <= {c.family for c in col} for col in cols]
    if key == "every_family_one":
        return any(has_all)
    return all(has_all)   # every_family_both
