"""Card definitions and nothing else.

No game rules live here (no hands, turns or scoring). Other engine modules
import these definitions.
"""

import re

from dataclasses import dataclass
from enum import Enum

class EffectType(Enum):
    INSTANT = "instant"                # optional, once, when the card is played
    SCORING = "scoring"                # only applies at final scoring
    SPECIAL_ACTION = "special_action"  # a turn action, from the next turn, while on top
    ONGOING = "ongoing"                # (Legends) works all the time while on top
    RICE_PAPER = "rice_paper"          # (Legends) not an origami: 1 fold, only to pay
    CHARACTER = "character"            # (Legends) goes to the middle, changes the rules for all


@dataclass(frozen=True)
class Card:
    """One card type, as printed. Frozen: printed values never change in a game.

    Because the dataclass compares by value, two copies of the same card are
    equal. That is intended: identical cards are interchangeable.
    """

    name: str
    family: int
    cost: int
    folds: int
    points: int
    effect_type: EffectType
    effect: str  # short ID the engine will use to find the effect's code

    def __hash__(self) -> int:
        # Names are unique, so hashing the name alone is enough (and much faster than
        # hashing all seven fields). Dictionaries and sets use this.
        return hash(self.name)


# --- The card table (RULES.md §8 and §10) --------------------------------------------
# Family numbers. The first five are the base game, the next three come from Legends.
SEA, FARM, SKY, SAVANNAH, LAWN, DINOSAURS, EXOTIC, LEGENDARY, POLAR = range(9)
FAMILY_KEYS = ["sea", "farm", "sky", "savannah", "lawn", "dinosaurs", "exotic", "legendary",
               "polar"]
NO_FAMILY = -1  # Rice Paper belongs to no family
CHARACTER = -2  # Characters are not a family either (and not origami)

I, S, X, O = (EffectType.INSTANT, EffectType.SCORING, EffectType.SPECIAL_ACTION,
              EffectType.ONGOING)


def _card(name, family, cost, folds, points, effect_type, effect=None) -> Card:
    """A shorter way to write a Card. The effect ID defaults to the name in lowercase."""
    return Card(name, family, cost=cost, folds=folds, points=points, effect_type=effect_type,
                effect=effect or name.lower().replace(" ", "_"))


# Sea (§8, confirmed by the user).
PESCIOLINO = _card("Pesciolino", SEA, 2, 1, 3, I)
CONCHIGLIA = _card("Conchiglia", SEA, 3, 2, 4, I)
SQUALO = _card("Squalo", SEA, 4, 2, 4, X)
GRANCHIO = _card("Granchio", SEA, 6, 3, 5, I)
DELFINO = _card("Delfino", SEA, 6, 3, 5, X)
BALENA = _card("Balena", SEA, 8, 4, 4, S)
RAZZA = _card("Razza", SEA, 8, 4, 5, X)
CALAMARO = _card("Calamaro", SEA, 8, 4, 7, I)

# One Sea family, as in the box: (card, copies). 4 + 7 x 2 = 18 cards.
SEA_FAMILY = [
    (PESCIOLINO, 4),
    (CONCHIGLIA, 2),
    (SQUALO, 2),
    (GRANCHIO, 2),
    (DELFINO, 2),
    (BALENA, 2),
    (RAZZA, 2),
    (CALAMARO, 2),
]

# The other families (RULES.md §10): (card, copies in one family). Folds follow the
# rulebook's pattern (cost 2 -> 1 fold, 3-4 -> 2, 5-6 -> 3, 8-9 -> 4).
FARM_FAMILY = [
    (_card("Gatto", FARM, 2, 1, 3, I), 4),
    (_card("Procione", FARM, 4, 2, 3, X), 2),
    (_card("Pecora", FARM, 4, 2, 4, I), 4),
    (_card("Maiale", FARM, 6, 3, 4, I), 2),
    (_card("Cane", FARM, 6, 3, 4, I), 2),
    (_card("Coniglio", FARM, 8, 4, 5, S), 2),
    (_card("Volpe", FARM, 8, 4, 6, X), 2),
]
SKY_FAMILY = [
    (_card("Pulcino", SKY, 2, 1, 3, I), 4),
    (_card("Pappagallo", SKY, 3, 2, 4, I), 2),
    (_card("Gufo", SKY, 4, 2, 4, I), 2),
    (_card("Colomba", SKY, 6, 3, 4, I), 2),
    (_card("Gallina", SKY, 6, 3, 3, S), 2),
    (_card("Gazza", SKY, 8, 4, 6, I), 2),
    (_card("Aquila", SKY, 8, 4, 6, I), 2),
    (_card("Avvoltoio", SKY, 8, 4, 6, X), 2),
]
SAVANNAH_FAMILY = [
    (_card("Scimmia", SAVANNAH, 2, 1, 2, I), 4),
    (_card("Elefante", SAVANNAH, 4, 2, 2, I), 2),
    (_card("Rinoceronte", SAVANNAH, 4, 2, 3, I), 2),
    (_card("Ghepardo", SAVANNAH, 5, 3, 4, I), 2),
    (_card("Serpente", SAVANNAH, 6, 3, 5, I), 2),
    (_card("Zebra", SAVANNAH, 6, 3, 5, I), 2),
    (_card("Gorilla", SAVANNAH, 8, 4, 6, I), 2),
    (_card("Leone", SAVANNAH, 8, 4, 3, I), 2),
]
LAWN_FAMILY = [
    (_card("Mosca", LAWN, 2, 1, 4, I), 3),
    (_card("Bruco", LAWN, 3, 2, 3, X), 2),
    (_card("Formica", LAWN, 4, 2, 3, S), 5),
    (_card("Grillo", LAWN, 6, 3, 4, X), 2),
    (_card("Ragno", LAWN, 6, 3, 4, X), 2),
    (_card("Ape", LAWN, 8, 4, 3, S), 2),
    (_card("Farfalla", LAWN, 9, 4, 9, I), 2),
]
DINOSAURS_FAMILY = [
    (_card("Stegosauro", DINOSAURS, 2, 1, 3, O), 4),
    (_card("Velociraptor", DINOSAURS, 3, 2, 3, O), 4),
    (_card("Brontosauro", DINOSAURS, 4, 2, 4, O), 2),
    (_card("Mesosauro", DINOSAURS, 6, 3, 4, O), 2),
    (_card("Triceratopo", DINOSAURS, 6, 3, 3, S), 2),
    (_card("Pterodattilo", DINOSAURS, 8, 4, 6, I), 2),
    (_card("Tirannosauro", DINOSAURS, 8, 4, 3, S), 2),
]
EXOTIC_FAMILY = [
    (_card("Piranha", EXOTIC, 2, 1, 2, I), 4),
    (_card("Ara", EXOTIC, 3, 2, 2, S), 4),
    (_card("Bradipo", EXOTIC, 4, 2, 4, I), 2),
    (_card("Caimano", EXOTIC, 6, 3, 3, O), 2),
    (_card("Anaconda", EXOTIC, 6, 3, 4, S), 2),
    (_card("Formichiere", EXOTIC, 8, 4, 5, I), 2),
    (_card("Rana dorata", EXOTIC, 8, 4, 6, I), 2),
]
LEGENDARY_FAMILY = [
    (_card("Fenice", LEGENDARY, 2, 1, 4, I), 3),
    (_card("Leprecauno", LEGENDARY, 2, 1, 3, I), 2),
    (_card("Volpe a nove code", LEGENDARY, 3, 2, 4, I), 2),
    (_card("Unicorno", LEGENDARY, 4, 2, 5, I), 3),
    (_card("Kappa", LEGENDARY, 4, 2, 5, S), 2),
    (_card("Drago", LEGENDARY, 6, 3, 5, I), 2),
    (_card("Oni", LEGENDARY, 6, 3, 5, I), 2),
    (_card("Spettro", LEGENDARY, 8, 4, 7, O), 2),
]

POLAR_FAMILY = [
    (_card("Lepre artica", POLAR, 2, 1, 3, I), 3),
    (_card("Volpe artica", POLAR, 4, 2, 3, I), 2),
    (_card("Foca", POLAR, 4, 2, 3, I), 3),
    (_card("Pinguino", POLAR, 5, 3, 4, I), 2),
    (_card("Orso polare", POLAR, 6, 3, 5, S), 2),
    (_card("Lupo bianco", POLAR, 6, 3, 4, O), 2),
    (_card("Renna", POLAR, 8, 4, 8, I), 2),
    (_card("Tricheco", POLAR, 8, 4, 6, I), 2),
]

# Rice Paper (Legends, §11): a separate deck of 18, used only when the Polar family is
# in the game. Worth 1 fold, can only pay costs, never goes to the discard pile.
RICE_PAPER = Card("Carta di riso", NO_FAMILY, cost=0, folds=1, points=0,
                  effect_type=EffectType.RICE_PAPER, effect="rice_paper")
RICE_DECK_SIZE = 18

# Characters (Legends, RULES.md §10.3): 10 pairs, a yellow and a red version of each.
# They cost 4 (2 folds), have no points, and go to the middle of the table.
CHARACTER_NAMES = ["Ninja", "Attore", "Geisha", "Monaco", "Lottatore di sumo", "Nobile",
                   "Musicista", "Pescatore", "Samurai", "Mercante"]


def _character(name: str, colour: str) -> Card:
    effect = f"{name.lower().replace(' ', '_')}_{colour}"
    return Card(f"{name} {colour}", CHARACTER, cost=4, folds=2, points=0,
                effect_type=EffectType.CHARACTER, effect=effect)


CHARACTER_PAIRS = {name: (_character(name, "giallo"), _character(name, "rosso"))
                   for name in CHARACTER_NAMES}


def is_character(name: str) -> bool:
    """Is this card name a Character ("Musicista rosso")?"""
    base, _, colour = name.rpartition(" ")
    return colour in ("giallo", "rosso") and base in CHARACTER_NAMES


def other_version(card: Card) -> Card:
    """The other colour of the same Character."""
    yellow, red = CHARACTER_PAIRS[card.name.rsplit(" ", 1)[0]]
    return red if card == yellow else yellow


# Every family by key, in a fixed order.
FAMILIES = {
    "sea": SEA_FAMILY, "farm": FARM_FAMILY, "sky": SKY_FAMILY, "savannah": SAVANNAH_FAMILY,
    "lawn": LAWN_FAMILY, "dinosaurs": DINOSAURS_FAMILY, "exotic": EXOTIC_FAMILY,
    "legendary": LEGENDARY_FAMILY, "polar": POLAR_FAMILY,
}
ALL_CARDS = {card.name: card for family in FAMILIES.values() for card, _ in family}
ALL_CARDS |= {card.name: card for pair in CHARACTER_PAIRS.values() for card in pair}
PRINTED_COPIES = {card.name: n for family in FAMILIES.values() for card, n in family}
PRINTED_COPIES |= {card.name: 1 for pair in CHARACTER_PAIRS.values() for card in pair}

# Points were read from the photos: the red marks on each card's left strip (one mark =
# one point). These strips were partly hidden in the photo, so they are less certain.
UNSURE_POINTS = {"Aquila", "Pterodattilo", "Velociraptor", "Oni"}

# The decks we can play with. Each is a list of (card, number of copies).
DECKS = {
    "razza_only": [(RAZZA, 36)],                                # the variant used so far
    "sea_x3": [(card, copies * 3) for card, copies in SEA_FAMILY],  # 3 whole Sea families
}

# The deck the engine uses unless told otherwise.
CARD_TYPES = DECKS["razza_only"]

DECK_HELP = ("a deck name: sea_xN = N copies of the whole Sea family (18 cards each), "
             "razza_N = N Razza cards, razza_only (= razza_36), "
             "families:sea=2,farm=1,... (copies of whole families), or "
             "custom:Pesciolino=4,Gatto=6,... (any number of each card)")


# The Objectives expansion ("Gli obiettivi") is switched on by this ending of the deck
# name: "sea_x3+obj", "families:sea=1,sky=1+chars:Ninja+obj". It adds no cards to the
# deck, but an AI trained with it only plays games with it, so it belongs to the name.
OBJECTIVES_SUFFIX = "+obj"


# "+obj" = all the Objectives may come out; "+obj:0,3,7" = only these (their numbers in
# objectives.OBJECTIVES). A number right after "obj" is how many a game deals ("+obj2",
# "+obj2:0,3,7"); without it, players + 1. Always at the very end of the deck name.
_OBJECTIVES_END = re.compile(r"\+obj(\d+)?(?::([\d,]+))?$")


def has_objectives(variant: str) -> bool:
    return _OBJECTIVES_END.search(variant) is not None


def without_objectives(variant: str) -> str:
    match = _OBJECTIVES_END.search(variant)
    return variant[:match.start()] if match else variant


def chosen_objectives(variant: str) -> list[int] | None:
    """The Objectives a deck name allows: None = all of them (or no Objectives at all:
    see has_objectives), else their numbers, in order."""
    match = _OBJECTIVES_END.search(variant)
    if match is None or match.group(2) is None:
        return None
    return sorted({int(n) for n in match.group(2).split(",") if n})


def objectives_count(variant: str) -> int | None:
    """How many Objectives a game with this deck name deals: None = players + 1."""
    match = _OBJECTIVES_END.search(variant)
    return int(match.group(1)) if match and match.group(1) else None


def objectives_suffix(chosen, total: int = 10, count: int | None = None) -> str:
    """The end of a deck name for these Objectives: "+obj" for all, "+obj:1,4" for some,
    "" for none; with count, how many a game deals ("+obj2", "+obj2:1,4")."""
    chosen = sorted(set(chosen))
    if not chosen:
        return ""
    start = OBJECTIVES_SUFFIX + (str(count) if count else "")
    if len(chosen) >= total:
        return start
    return start + ":" + ",".join(map(str, chosen))


def custom_deck_name(copies: dict[str, int]) -> str:
    """{'Pesciolino': 4, 'Razza': 6} -> 'custom:Pesciolino=4,Razza=6' (any cards)."""
    return "custom:" + ",".join(f"{name}={n}" for name, n in copies.items())


def deck_families(variant: str) -> dict[str, int | None]:
    """The families in a deck, in the fixed family order, with how many copies of each:
    'families:sea=1,farm=2' -> {'sea': 1, 'farm': 2}. A family whose single cards were
    changed one by one has no whole number of copies: None. A deck that cannot be read
    (an old test deck) -> {}."""
    base = variant.split("+chars:")[0]
    try:
        contents = deck_contents(base) if base else []
    except (ValueError, KeyError):
        return {}
    result = {}
    for key, cards in FAMILIES.items():
        counts = {card.name: 0 for card, _ in cards}
        for card, n in contents:
            if card.name in counts:
                counts[card.name] += n
        if not any(counts.values()):
            continue
        ratios = {counts[card.name] / printed for card, printed in cards}
        n = ratios.pop() if len(ratios) == 1 else None
        result[key] = int(n) if n is not None and n == int(n) else None
    return result


def deck_contents(variant: str) -> list[tuple[Card, int]]:
    """Turn a deck name into (card, copies) pairs. Any number of copies works:

        "sea_x3"     -> 3 x the Sea family = 54 cards (Pesciolino 12, others 6)
        "sea_x1"     -> 1 x the Sea family = 18 cards
        "razza_40"   -> 40 Razza
        "razza_only" -> 36 Razza (the original name)
        "...+obj"    -> the same deck (Objectives add no cards)
    """
    if has_objectives(variant):
        return deck_contents(without_objectives(variant))
    if "+chars:" in variant:
        # "<any deck>+chars:Ninja,Geisha" -> that deck plus both versions of each Character
        base, _, names = variant.partition("+chars:")
        pairs = [n.strip() for n in names.split(",") if n.strip()]
        unknown = set(pairs) - set(CHARACTER_PAIRS)
        if unknown:
            raise ValueError(f"unknown Characters {sorted(unknown)}: choose from {CHARACTER_NAMES}")
        extra = [(card, 1) for name in pairs for card in CHARACTER_PAIRS[name]]
        return (deck_contents(base) if base else []) + extra
    if variant in DECKS:
        return DECKS[variant]
    sea = re.fullmatch(r"sea_x(\d+)", variant)
    if sea and int(sea.group(1)) > 0:
        return [(card, copies * int(sea.group(1))) for card, copies in SEA_FAMILY]
    if variant.startswith("families:"):
        # "families:sea=2,farm=1" -> 2 x Sea + 1 x Farm
        result = []
        for part in variant[len("families:"):].split(","):
            key, _, number = part.partition("=")
            if key.strip() not in FAMILIES:
                raise ValueError(f"unknown family {key!r}: choose from {list(FAMILIES)}")
            result += [(card, copies * int(number)) for card, copies in FAMILIES[key.strip()]]
        return result
    if variant.startswith("custom:"):
        # Any number of each card. Every card of a family that appears stays in the list
        # (maybe with 0 copies), so the action menu has the same size as with whole families.
        wanted = {}
        for part in variant[len("custom:"):].split(","):
            name, _, number = part.partition("=")
            wanted[name.strip()] = int(number)
        unknown = set(wanted) - set(ALL_CARDS)
        if unknown:
            raise ValueError(f"unknown cards in {variant!r}: {sorted(unknown)}")
        families = {ALL_CARDS[name].family for name in wanted}
        return [(card, wanted.get(card.name, 0)) for key, family in FAMILIES.items()
                for card, _ in family if FAMILY_KEYS.index(key) in families]
    razza = re.fullmatch(r"razza_(\d+)", variant)
    if razza and int(razza.group(1)) > 0:
        return [(RAZZA, int(razza.group(1)))]
    raise ValueError(f"unknown deck {variant!r}: use {DECK_HELP}")


def build_deck(variant: str = "razza_only") -> list[Card]:
    """Return every card of a deck, one entry per physical card, unshuffled.

    Shuffling happens at setup, with a seeded random generator, so that a game
    can be replayed exactly.
    """
    deck = []
    for card, copies in deck_contents(variant):
        deck.extend([card] * copies)
    return deck
