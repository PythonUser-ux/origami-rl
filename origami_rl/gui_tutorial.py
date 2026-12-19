"""The interactive tutorial: a real game, explained while you play it.

The start screen's Tutorial button starts a game against the Random opponent with a
fixed deal (DECK, SEED: you start, with cards you can already play). The first time
something happens (your first turn, your first draw, your first payment, a card's
effect, the deck running out...) a box explains it, and a gold outline shows where to
look on the table. While the box is open the game waits; "Got it" closes it, "Skip
tutorial" closes it for good (the game goes on as a normal game).

Nothing here changes the rules: the tutorial only watches the game (`update`) and
draws its box on top of the table (`draw`).
"""

import pygame

from origami_rl.engine.rules import UseSpecial
from origami_rl.engine.state import DRAW, HAND_LIMIT, MAIN, OBJECTIVE, PAY, PLACE
from origami_rl.i18n import get_language

DECK = "families:sea=1,farm=1"   # 2 families: the smallest real game
SEED = 2                         # you start; Pesciolino, Delfino and Pecora are playable
OPPONENT = "random"

GLOW = (255, 214, 0)
WHITE = (245, 245, 240)
BOX = (20, 24, 34)
BUTTON = (40, 60, 90)
BUTTON_HOVER = (70, 100, 150)

# Each lesson: where on the table it points (a zone: gui.tutorial_zones), where its box
# goes ("top": over the opponent; "bottom": over your hand), then its title and text
# in each language. Paragraphs are separated by "\n".
LESSONS = {
    "welcome": ("none", "top", {
        "en": ("Welcome to Origami",
               "This is a real game against a simple opponent, explained step by step. "
               "Each time something new happens, a box like this one tells you what it means."
               "\nThe goal: fold origami. Every card you play goes into one of your two "
               "collections and is worth points. When the deck has run out twice the game "
               "ends, and whoever has the most points wins."),
        "it": ("Benvenuto in Origami",
               "Questa è una vera partita contro un avversario semplice, spiegata passo per "
               "passo. Ogni volta che succede qualcosa di nuovo, un riquadro come questo ti "
               "spiega che cosa significa."
               "\nLo scopo: piegare origami. Ogni carta che giochi va in una delle tue due "
               "collezioni e vale punti. Quando il mazzo si è esaurito per la seconda volta "
               "la partita finisce, e vince chi ha più punti."),
    }),
    "cards": ("hand", "top", {
        "en": ("Your cards",
               "At the bottom is your hand. Every card has three numbers:"
               "\n• COST: how many folds you must pay to play it."
               "\n• FOLDS: what the card is worth when you use it to pay, or when you take it "
               "from the Draw Line."
               "\n• POINTS: what it is worth at the end, once it is in a collection."
               "\nMove the mouse over any card to see it large on the right, with its numbers."),
        "it": ("Le tue carte",
               "In basso c'è la tua mano. Ogni carta ha tre numeri:"
               "\n• COSTO: quante pieghe devi pagare per giocarla."
               "\n• PIEGHE: quanto vale la carta quando la usi per pagare, o quando la prendi "
               "dalla fila."
               "\n• PUNTI: quanto vale alla fine, una volta in una collezione."
               "\nPassa il mouse su una carta per vederla in grande a destra, con i suoi numeri."),
    }),
    "table": ("line", "top", {
        "en": ("The table",
               "In the middle: the deck, the discard pile and the Draw Line, the 4 face-up "
               "cards that anyone can take."
               "\nAt the top is your opponent with their collections. Their hand is secret: "
               "you only see how many cards they hold. Every move, yours and theirs, is "
               "written in the list at the bottom right."),
        "it": ("Il tavolo",
               "Al centro: il mazzo, gli scarti e la fila, le 4 carte scoperte che chiunque "
               "può prendere."
               "\nIn alto c'è l'avversario con le sue collezioni. La sua mano è segreta: vedi "
               "solo quante carte ha. Ogni mossa, tua e sua, è scritta nell'elenco in basso a "
               "destra."),
    }),
    "your_turn": ("none", "top", {
        "en": ("Your turn: one action",
               "On your turn you do ONE of these things:"
               "\n1. DRAW: take cards from the Draw Line worth 4 folds at most in total. Click "
               "a card of the line: it comes into your hand, then you may take more."
               "\n2. PLAY an origami from your hand: you pay its cost by discarding OTHER cards "
               "from your hand whose folds add up to exactly that cost. Click the card in your hand."
               "\n3. Use a SPECIAL ACTION of a card on top of one of your collections (you have "
               "none yet)."
               "\nWhat you can click glows yellow. A good start: play Pesciolino (cost 2), "
               "paying with a card worth 2 folds."),
        "it": ("Il tuo turno: una sola azione",
               "Nel tuo turno fai UNA di queste cose:"
               "\n1. PESCARE: prendi dalla fila carte per 4 pieghe al massimo in tutto. Clicca "
               "una carta della fila: ti va in mano, poi puoi prenderne altre."
               "\n2. GIOCARE un origami dalla mano: ne paghi il costo scartando ALTRE carte "
               "della mano le cui pieghe danno esattamente quel costo. Clicca la carta nella mano."
               "\n3. Usare l'AZIONE SPECIALE di una carta in cima a una tua collezione (per ora "
               "non ne hai)."
               "\nCiò che puoi cliccare è illuminato in giallo. Un buon inizio: gioca il "
               "Pesciolino (costo 2), pagando con una carta da 2 pieghe."),
    }),
    "draw": ("line", "top", {
        "en": ("Drawing",
               "Take cards from the Draw Line one at a time, as long as their folds add up to "
               "4 at most: the folds you still have are written next to your hand."
               "\nPress \"End turn\" when you are done. Folds you do not use are lost, "
               "and the line is filled up again from the deck."),
        "it": ("Pescare",
               "Prendi le carte dalla fila una alla volta, finché le loro pieghe non superano "
               "4 in tutto: le pieghe che ti restano sono scritte accanto alla mano."
               "\nPremi \"Concludi turno\" quando hai finito. Le pieghe non usate vanno "
               "perse, e la fila viene riempita di nuovo dal mazzo."),
    }),
    "pay": ("hand", "top", {
        "en": ("Paying",
               "Now pay: click the cards of your hand you want to discard, one at a time. "
               "Their folds must add up to EXACTLY the cost: paying more is not allowed."
               "\nThe question next to your hand says how much you have paid so far. When "
               "there is only one way to pay, the game pays for you."),
        "it": ("Pagare",
               "Ora paga: clicca le carte della mano che vuoi scartare, una alla volta. Le "
               "loro pieghe devono dare ESATTAMENTE il costo: non si può pagare di più."
               "\nLa domanda accanto alla mano dice quanto hai pagato finora. Quando c'è un "
               "solo modo di pagare, il gioco paga per te."),
    }),
    "place": ("collections", "top", {
        "en": ("Your collections",
               "Choose which of your two collections gets the new origami: click a glowing "
               "slot. The two collections may never differ by more than 1 card."
               "\nOnly the card on TOP of a collection is active: its effect works. Covered "
               "cards still count their points. Your score is written next to YOU."),
        "it": ("Le tue collezioni",
               "Scegli in quale delle tue due collezioni mettere il nuovo origami: clicca uno "
               "spazio illuminato. Le due collezioni non possono mai differire di più di 1 carta."
               "\nÈ attiva solo la carta in CIMA a una collezione: il suo effetto funziona. Le "
               "carte coperte contano comunque i loro punti. Il tuo punteggio è scritto "
               "accanto a TU."),
    }),
    "effect": ("hand", "top", {
        "en": ("Card effects",
               "Many origami do something when they are played: an Instant effect, written "
               "on the card. Effects are always optional."
               "\nThe question is written next to your hand, with its buttons; the cards you "
               "can choose glow yellow. Hover a card to read its text."),
        "it": ("Gli effetti delle carte",
               "Molti origami fanno qualcosa quando vengono giocati: un effetto Istantaneo, "
               "scritto sulla carta. Gli effetti sono sempre facoltativi."
               "\nLa domanda è scritta accanto alla mano, con i suoi pulsanti; le carte che "
               "puoi scegliere sono illuminate in giallo. Passa il mouse su una carta per "
               "leggerne il testo."),
    }),
    "special": ("collections", "top", {
        "en": ("Special Actions",
               "A card on top of one of your collections has a Special Action. From now on, "
               "instead of drawing or playing, you may use it as your action, once per turn, "
               "as long as the card stays on top."
               "\nTo use it, click that card in your collection: it glows yellow."),
        "it": ("Le Azioni speciali",
               "Una carta in cima a una tua collezione ha un'Azione speciale. Da ora, invece "
               "di pescare o giocare, puoi usarla come tua azione, una volta per turno, finché "
               "la carta resta in cima."
               "\nPer usarla, clicca quella carta nella tua collezione: è illuminata in giallo."),
    }),
    "hand_limit": ("hand", "top", {
        "en": ("Too many cards",
               "At the end of your turn you may hold 8 cards at most (some cards change this "
               "limit). Click the cards you want to discard until you are within the limit."),
        "it": ("Troppe carte",
               "Alla fine del tuo turno puoi tenere al massimo 8 carte (alcune carte cambiano "
               "questo limite). Clicca le carte da scartare finché non rientri nel limite."),
    }),
    "runout": ("deck", "top", {
        "en": ("The deck ran out",
               "The discard pile has been shuffled to make a new deck, and the game goes on."
               "\nThe SECOND time the deck runs out, the end begins: the round is finished, "
               "then every player has one last turn."),
        "it": ("Il mazzo è finito",
               "Gli scarti sono stati mescolati per formare un nuovo mazzo, e la partita "
               "continua."
               "\nLa SECONDA volta che il mazzo finisce comincia la fine: si completa il giro, "
               "poi ogni giocatore ha un ultimo turno."),
    }),
    "last_turns": ("deck", "top", {
        "en": ("The last turns",
               "The deck has run out for the second time: only a few turns are left, as the "
               "box under the deck says. Make them count: what matters now is the points in "
               "your collections."),
        "it": ("Gli ultimi turni",
               "Il mazzo è finito per la seconda volta: restano pochi turni, come dice il "
               "riquadro sotto il mazzo. Sfruttali: ora contano i punti nelle tue collezioni."),
    }),
    "game_over": ("none", "bottom", {
        "en": ("The final score",
               "Each player scores the points of every card in their collections, covered or "
               "not, plus the bonuses of Scoring cards. Most points wins; on a tie, whoever "
               "has more cards in hand."
               "\nThat is the whole game. Press N to play again, or Esc to go back to the "
               "start screen: there you can choose the families, the number of players and "
               "your opponents."),
        "it": ("Il punteggio finale",
               "Ogni giocatore somma i punti di tutte le carte nelle sue collezioni, coperte o "
               "no, più i bonus delle carte Punteggio. Vince chi ha più punti; in caso di "
               "parità, chi ha più carte in mano."
               "\nQuesta è tutta la partita. Premi N per giocare ancora, o Esc per tornare "
               "alla schermata iniziale: lì puoi scegliere le famiglie, il numero di giocatori "
               "e gli avversari."),
    }),
}

BUTTONS = {"en": ("Got it", "Skip tutorial", "Tutorial {n}/{total}"),
           "it": ("Ho capito", "Salta il tutorial", "Tutorial {n}/{total}")}


class Tutorial:
    """Watches one game and explains it, one lesson at a time."""

    def __init__(self):
        self.queue: list[str] = []   # lessons waiting to be shown (the first is on screen)
        self.seen: set[str] = set()  # lessons already queued: each is shown only once
        self.off = False             # "Skip tutorial" pressed

    # --- What to explain now --------------------------------------------------------

    def update(self, game) -> None:
        """Queue the lessons that the game's situation calls for (each one only once)."""
        if self.off:
            return
        for key in due(game):
            if key not in self.seen:
                self.seen.add(key)
                self.queue.append(key)

    def blocking(self) -> bool:
        """A lesson is on screen: the game waits (no moves, no clicks on the table)."""
        return bool(self.queue) and not self.off

    def next(self) -> None:
        if self.queue:
            self.queue.pop(0)

    def skip(self) -> None:
        self.off = True
        self.queue.clear()

    # --- Drawing --------------------------------------------------------------------

    def draw(self, screen, hover, target, zones: dict) -> None:
        """The lesson box (and the outline of its zone) on top of the table. `target`:
        the window's Target class, to make the box's buttons clickable; `zones`: the
        rectangles of "hand", "line", "deck" and "collections" (gui.tutorial_zones)."""
        if not self.blocking():
            return
        key = self.queue[0]
        zone, where, texts = LESSONS[key]
        language = get_language() if get_language() in texts else "en"
        title, body = texts[language]
        ok, skip, counter = BUTTONS[language]

        area = zones.get(zone)
        if area is not None:   # a pulsing gold outline around what the lesson is about
            pulse = (pygame.time.get_ticks() // 400) % 2
            screen.images.ring(screen.surface, GLOW, area, 4 if pulse else 2, 10)

        # Clicks anywhere else do nothing while the box is open
        screen.targets.append(target(pygame.Rect(0, 0, screen.width, 900), None, None,
                                     on_click=lambda: None))
        # The box: as wide as the table, the text on the left, the buttons on the right,
        # so that it stays short (over the opponent's area, clear of the Draw Line)
        width = min(1100, screen.panel_x - 32)
        text_w = width - 24 - 24 - 200
        lines = []                                     # (text, gap before it)
        for n, paragraph in enumerate(body.split("\n")):
            for i, line in enumerate(screen.wrap(paragraph, text_w, screen.font)):
                lines.append((line, 6 if n and i == 0 else 0))
        height = max(130, 14 + 30 + 6 + sum(23 + gap for _, gap in lines) + 14)
        top = 8 if where == "top" else 900 - height - 8
        box = pygame.Rect(16, top, width, height)
        screen.images.cover(box)
        pygame.draw.rect(screen.surface, BOX, box, border_radius=14)
        pygame.draw.rect(screen.surface, GLOW, box, width=3, border_radius=14)

        screen.text(title, (box.x + 24, box.y + 14), screen.title, GLOW)
        y = box.y + 14 + 30 + 6
        for line, gap in lines:
            y += gap
            screen.text(line, (box.x + 24, y), screen.font, WHITE)
            y += 23

        right = box.right - 24 - 180                   # the buttons' column
        number = list(LESSONS).index(key) + 1
        img = screen.small.render(counter.format(n=number, total=len(LESSONS)), True,
                                  (170, 180, 190))
        screen.surface.blit(img, (box.right - 24 - img.get_width(), box.y + 16))
        got_it = pygame.Rect(right, box.bottom - 14 - 36 - 10 - 40, 180, 40)
        pygame.draw.rect(screen.surface, (255, 228, 90) if got_it.collidepoint(hover) else GLOW,
                         got_it, border_radius=8)
        img = screen.font.render(ok, True, (40, 30, 0))
        screen.surface.blit(img, img.get_rect(center=got_it.center))
        screen.targets.append(target(got_it, None, None, on_click=self.next))

        leave = pygame.Rect(right, box.bottom - 14 - 36, 180, 36)
        pygame.draw.rect(screen.surface, BUTTON_HOVER if leave.collidepoint(hover) else BUTTON,
                         leave, border_radius=8)
        img = screen.small.render(skip, True, WHITE)
        screen.surface.blit(img, img.get_rect(center=leave.center))
        screen.targets.append(target(leave, None, None, on_click=self.skip))


def due(game) -> list[str]:
    """The lessons this moment of the game calls for, in the order to show them."""
    s = game.state
    if game.over:
        return ["game_over"]
    keys = ["welcome", "cards", "table"]
    if s.deck_runouts >= 1:
        keys.append("runout")
    if s.turns_left is not None:
        keys.append("last_turns")
    if game.waiting_for_you():
        kind = s.pending[-1].kind
        if kind == MAIN:
            keys.append("your_turn")
            if any(isinstance(a, UseSpecial) for a in game.legal()):
                keys.append("special")
        elif kind in (DRAW, PAY, PLACE):
            keys.append({DRAW: "draw", PAY: "pay", PLACE: "place"}[kind])
        elif kind == HAND_LIMIT:
            keys.append("hand_limit")
        elif kind != OBJECTIVE:
            keys.append("effect")
    return keys
