// The words on the screen, in English and Italian. The game's questions (ask_*) and
// family names come from the Python game (game-texts.json, copied from i18n.py), so
// both versions say the same thing. t("key", {n: 3}) fills "{n}" in the text.

import gameTexts from "./game-texts.json";

type Texts = Record<string, string>;

const EN: Texts = {
  objectives_how_many: "How many in a game",
  ask_draw_exact: "Spider: take cards from the row worth EXACTLY {budget} more folds.",
  last_turns: "Last turns: {n} left", last_turn: "Last turn of the game!", your_last_turn: "This is your last turn: make it count!",
  last_turns_why: "The deck ran out for the 2nd time: this round ends, then one more round.",
  confirm_discard: "Discard {card}? It cannot be undone.", cancel: "Cancel",
  sound: "Sound on/off",
  final_ranking: "Ranking", rank_detail: "{o} origami · {h} cards in hand",
  wait_admin_next: "An admin can start a new game.",
  retry: "Try again", leave: "Leave", unlock_other: "Other sections of the site (pattern lock)", layout_desk: "Table view (computer, tablet)", layout_phone: "Phone view", color: "Colour", your_profile: "Your nickname and colour",
  join_playing: "A game is on: you can watch it. If you were playing, use the same nickname to get your seat back.",
  away: "away", people_here: "In the room ({n})", wait_admin: "Waiting for an admin to start the game…",
  setup: "Game set-up", computer_players: "Computer players", add_bot: "Add a computer player", remove: "Remove",
  start_game: "Start ({n} players)", players_limit: "A game has 2 to 6 players (people here + computer players).",
  no_seat_left: "No seat left for this AI with so many people here.",
  watching: "You are watching: you will play the next game.", back_to_lobby: "Back to the waiting room",
  end_game: "End the game", bot_for: "Let the computer play for {name}", tap_again: "Tap again to confirm",
  your_hand: "Your hand", error_name_taken: "Someone here already has this nickname.",
  error_admin_only: "Only an admin can do this.", error_not_joined: "Join first.", error_already_playing: "A game is already on.",
  error_bad_color: "Pick one of the colours.",
  need_link: "To join a game, open the invite link you received.",
  back_to_site: "Back", home: "Home", error: "Something went wrong",
  error_bad_key: "This invite link is not valid.", error_no_room: "This game does not exist (any more).",
  error_room_full: "Every seat is taken.", error_not_your_turn: "It is not your turn.",
  error_illegal: "That move is not allowed now.", error_bad_ai: "That AI was not trained for this deck and number of players.",
  error_bad_deck: "Choose at least one family.", error_bad_players: "From 2 to 6 players.",
  error_name_required: "Write your name.", error_busy: "Busy, try again.", error_not_allowed: "Not allowed.",
  admin_switch: "Admin", admin_draw: "Draw the Origami pattern", error_wrong_pattern: "Wrong pattern.",
  chat: "Chat", send: "Send", chat_placeholder: "Write a message", chat_muted: "An admin muted you",
  mute: "Mute", unmute: "Unmute", muted: "(muted)", delete: "Delete",
  error_slow_down: "Slow down: wait a moment.", error_repeated: "You just wrote that.",
  error_no_links: "Links are not allowed.", error_muted: "An admin muted you.", error_empty: "Write something first.",
  solo_starting: "Dealing the cards…", solo_you: "You", error_no_ai: "The AI is not available right now.",
  solo_loading: "Loading…", solo_choose_families: "Choose 2 families:",
  solo_choose_characters: "Characters (optional): none or 2.", solo_play: "Play",
  solo_locked: "Characters and the Objectives expansion are not available in this demo.", solo_back: "Back",
  rights_note: "Origami is a game by Christian Giove, published by dV Giochi: all rights to the game, its cards and its illustrations belong to them.",
  solo_pick_second_character: "Choose a second Character, or none.",
  solo_no_ai: "No AI has learned this combination yet.", error_no_ai_for_game: "No AI has learned this combination yet.",
  new_game: "New game", play_ai: "Play against a trained AI", ai_conditions: "Pick an AI: its deck and players are set",
  deck_not_here: "That AI's deck cannot be built here.",
  families: "Families (copies)", characters: "Characters", players: "Players",
  filter_families: "Families", n_players: "{n} players", show_all: "Show all", n_families: "Number of families", filter_with: "with", filter_without: "without",
  no_ai_fits: "No trained AI fits these filters.",
  you: "You", your_name: "Your name", name_optional: "Name (optional)",
  opp_human: "A friend (invite link)", opp_random: "Random", opp_greedy: "Greedy", opp_ai: "AI",
  create: "Create the game",
  join_title: "Origami", join: "Join", room_full: "Every seat is taken.",
  waiting: "Waiting for players", invite_help: "Send this link to who plays with you.",
  invite_text: "Play Origami with me", share: "Share", copied: "Link copied",
  start_now: "Start now", start_now_help: "Seats nobody took get a Random player.",
  rename: "New name", save: "Save", face_down: "Face-down card",
  deck: "Deck", discard: "Discards", rice: "Rice paper", set_aside: "Set aside", in_play: "Being played",
  left: "left", right: "right", pts: "pts", in_hand: "{n}/{max} cards",
  waiting_for: "{name} is choosing…",
  result: "{names} wins!", result_tie: "Tie: {names}",
  show_log: "What happened", close: "Close",
  look_choose: "Farfalla: whose hand do you look at?", look_hand: "{name}'s hand",
  l_look: "{who} looks at {target}'s hand", l_give_secret: "{who} passes a card",
  fx_colomba: "{name}'s Colomba took a random card from your hand; you drew one from the deck.",
  fx_leprecauno: "{name}'s Leprecauno: everyone drew a card from the deck, you too.",
  fx_renna: "{name}'s Renna: everyone took 2 Carta di riso, you too.",
  fx_volpe_artica: "{name}'s Volpe artica took a random card from your hand and gave you a Carta di riso.",
  undo: "↶ Undo", l_undo: "{who} takes back a move", error_cannot_undo: "This move can no longer be taken back.",
  l_UseSpecial: "{who} uses a special action", l_Pick: "{who} moves an origami", l_ChoosePlayer: "{who} chooses a player",
  deal_title: "Dealing the starting hands",
  deal_folds: "{n} / {goal} folds", deal_starts: "{name} starts: the fewest folds", deal_starts_tie: "{name} starts: tied for the fewest folds, drawn at random", deal_go: "Play", cause_yours: "(because of your {card})", cause_other: "(because of {name}'s {card})", cause_character: "(because the Character {card} came into play)", hand_limit_why: "(limit: {base} {changes} = {n})", hl_yours: "{d} your {card}", hl_other: "{d} {name}'s {card}", hl_middle: "{d} {card}", music: "Music", animations: "Animations", deal_skip: "Skip animation",
  a_draw: "Draw", a_pass: "Skip", a_stop: "End turn", a_done_paying: "Done paying",
  a_use_effect: "Use the effect", dont_use: "Don't use", a_play_discard: "Play from the discards", a_fish: "Pescatore: draw",
  a_take_top_discard: "Take the top discard", a_play: "Play {card}", a_take: "Take {card}",
  a_pay: "Pay with {card}", a_discard: "Discard {card}", a_give: "Pass {card}", a_copy: "Copy {card}",
  a_special: "Use {card}", here: "Here", a_place_left: "On the left collection", a_place_right: "On the right collection",
  a_under_left: "Under the left collection", a_under_right: "Under the right collection",
  a_move_on_left: "On top, left", a_move_on_right: "On top, right",
  a_move_under_left: "At the bottom, left", a_move_under_right: "At the bottom, right",
  a_pick: "{card} ({who}, {side})",
};

const IT: Texts = {
  objectives_how_many: "Quanti in una partita",
  ask_draw_exact: "Ragno: prendi dalla fila carte per ESATTAMENTE altre {budget} pieghe.",
  last_turns: "Ultimi turni: ne restano {n}", last_turn: "Ultimo turno della partita!", your_last_turn: "È il tuo ultimo turno: sfruttalo!",
  last_turns_why: "Il mazzo è finito per la 2ª volta: si chiude questo giro e se ne gioca un altro.",
  confirm_discard: "Scartare {card}? Non si può annullare.", cancel: "Annulla",
  sound: "Audio sì/no",
  final_ranking: "Classifica", rank_detail: "{o} origami · {h} carte in mano",
  wait_admin_next: "Un admin può iniziare una nuova partita.",
  retry: "Riprova", leave: "Esci", unlock_other: "Altre sezioni del sito (sblocco con sequenza)", layout_desk: "Vista tavolo (computer, tablet)", layout_phone: "Vista telefono", color: "Colore", your_profile: "Il tuo nome e colore",
  join_playing: "C'è una partita in corso: puoi guardarla. Se stavi giocando, usa lo stesso nome per riprendere il tuo posto.",
  away: "assente", people_here: "Nella stanza ({n})", wait_admin: "In attesa che un admin avvii la partita…",
  setup: "Impostazioni partita", computer_players: "Giocatori computer", add_bot: "Aggiungi un giocatore computer", remove: "Togli",
  start_game: "Inizia ({n} giocatori)", players_limit: "Una partita ha da 2 a 6 giocatori (persone qui + computer).",
  no_seat_left: "Con tante persone qui non resta un posto per questa IA.",
  watching: "Stai guardando: giocherai la prossima partita.", back_to_lobby: "Torna alla sala d'attesa",
  end_game: "Termina la partita", bot_for: "Fai giocare il computer per {name}", tap_again: "Tocca di nuovo per confermare",
  your_hand: "La tua mano", error_name_taken: "Qualcuno qui ha già questo nome.",
  error_admin_only: "Solo un admin può farlo.", error_not_joined: "Prima entra.", error_already_playing: "C'è già una partita in corso.",
  error_bad_color: "Scegli uno dei colori.",
  need_link: "Per entrare in una partita apri il link d'invito che hai ricevuto.",
  back_to_site: "Indietro", home: "Inizio", error: "Qualcosa è andato storto",
  error_bad_key: "Questo link d'invito non è valido.", error_no_room: "Questa partita non esiste (più).",
  error_room_full: "Tutti i posti sono occupati.", error_not_your_turn: "Non è il tuo turno.",
  error_illegal: "Questa mossa ora non è permessa.", error_bad_ai: "Questa IA non è allenata per questo mazzo e numero di giocatori.",
  error_bad_deck: "Scegli almeno una famiglia.", error_bad_players: "Da 2 a 6 giocatori.",
  error_name_required: "Scrivi il tuo nome.", error_busy: "Occupato, riprova.", error_not_allowed: "Non permesso.",
  admin_switch: "Admin", admin_draw: "Disegna la sequenza di Origami", error_wrong_pattern: "Sequenza sbagliata.",
  chat: "Chat", send: "Invia", chat_placeholder: "Scrivi un messaggio", chat_muted: "Un admin ti ha silenziato",
  mute: "Silenzia", unmute: "Riattiva", muted: "(silenziato)", delete: "Elimina",
  error_slow_down: "Piano: aspetta un momento.", error_repeated: "L'hai appena scritto.",
  error_no_links: "I link non sono permessi.", error_muted: "Un admin ti ha silenziato.", error_empty: "Scrivi qualcosa prima.",
  solo_starting: "Distribuisco le carte…", solo_you: "Tu", error_no_ai: "L'IA ora non è disponibile.",
  solo_loading: "Carico…", solo_choose_families: "Scegli 2 famiglie:",
  solo_choose_characters: "Personaggi (facoltativi): nessuno o 2.", solo_play: "Gioca",
  solo_locked: "Personaggi ed espansione Obiettivi non sono disponibili in questa demo.", solo_back: "Indietro",
  rights_note: "Origami è un gioco di Christian Giove, edito da dV Giochi: tutti i diritti sul gioco, sulle carte e sulle illustrazioni appartengono a loro.",
  solo_pick_second_character: "Scegli un secondo Personaggio, o nessuno.",
  solo_no_ai: "Nessuna IA ha ancora imparato questa combinazione.", error_no_ai_for_game: "Nessuna IA ha ancora imparato questa combinazione.",
  new_game: "Nuova partita", play_ai: "Gioca contro un'IA allenata", ai_conditions: "Scegli un'IA: imposta mazzo e giocatori",
  deck_not_here: "Il mazzo di questa IA non si può comporre qui.",
  families: "Famiglie (copie)", characters: "Personaggi", players: "Giocatori",
  filter_families: "Famiglie", n_players: "{n} giocatori", show_all: "Mostra tutte", n_families: "Numero di famiglie", filter_with: "con", filter_without: "senza",
  no_ai_fits: "Nessuna IA allenata corrisponde a questi filtri.",
  you: "Tu", your_name: "Il tuo nome", name_optional: "Nome (facoltativo)",
  opp_human: "Un amico (link d'invito)", opp_random: "Casuale", opp_greedy: "Avido", opp_ai: "IA",
  create: "Crea la partita",
  join_title: "Origami", join: "Entra", room_full: "Tutti i posti sono occupati.",
  waiting: "In attesa dei giocatori", invite_help: "Manda questo link a chi gioca con te.",
  invite_text: "Gioca a Origami con me", share: "Condividi", copied: "Link copiato",
  start_now: "Inizia ora", start_now_help: "Ai posti liberi siede un giocatore Casuale.",
  rename: "Nuovo nome", save: "Salva", face_down: "Carta coperta",
  deck: "Mazzo", discard: "Scarti", rice: "Carta di riso", set_aside: "Da parte", in_play: "In gioco",
  left: "sinistra", right: "destra", pts: "punti", in_hand: "{n}/{max} carte",
  waiting_for: "{name} sta scegliendo…",
  result: "Vince {names}!", result_tie: "Pareggio: {names}",
  show_log: "Cos'è successo", close: "Chiudi",
  look_choose: "Farfalla: di chi guardi la mano?", look_hand: "Mano di {name}",
  l_look: "{who} guarda la mano di {target}", l_give_secret: "{who} passa una carta",
  fx_colomba: "La Colomba di {name} ti ha preso una carta a caso dalla mano; ne hai pescata una dal mazzo.",
  fx_leprecauno: "Leprecauno di {name}: tutti hanno pescato una carta dal mazzo, anche tu.",
  fx_renna: "Renna di {name}: tutti hanno preso 2 Carta di riso, anche tu.",
  fx_volpe_artica: "La Volpe artica di {name} ti ha preso una carta a caso dalla mano e ti ha dato una Carta di riso.",
  undo: "↶ Annulla", l_undo: "{who} annulla una mossa", error_cannot_undo: "Questa mossa non si può più annullare.",
  l_UseSpecial: "{who} usa un'azione speciale", l_Pick: "{who} sposta un origami", l_ChoosePlayer: "{who} sceglie un giocatore",
  deal_title: "Si distribuiscono le carte",
  deal_folds: "{n} / {goal} pieghe", deal_starts: "Inizia {name}: ha meno pieghe", deal_starts_tie: "Inizia {name}: pari per meno pieghe, estratto a sorte", deal_go: "Gioca", cause_yours: "(per l'effetto della tua carta {card})", cause_other: "(per l'effetto di {card} di {name})", cause_character: "(perché è entrato in gioco il personaggio {card})", hand_limit_why: "(limite: {base} {changes} = {n})", hl_yours: "{d} tua carta {card}", hl_other: "{d} {card} di {name}", hl_middle: "{d} {card}", music: "Musica", animations: "Animazioni", deal_skip: "Salta animazione",
  a_draw: "Pesca", a_pass: "Salta", a_stop: "Concludi turno", a_done_paying: "Ho pagato",
  a_use_effect: "Usa l'effetto", dont_use: "Non usare", a_play_discard: "Gioca dagli scarti", a_fish: "Pescatore: pesca",
  a_take_top_discard: "Prendi l'ultimo scarto", a_play: "Gioca {card}", a_take: "Prendi {card}",
  a_pay: "Paga con {card}", a_discard: "Scarta {card}", a_give: "Passa {card}", a_copy: "Copia {card}",
  a_special: "Usa {card}", here: "Qui", a_place_left: "Sulla collezione di sinistra", a_place_right: "Sulla collezione di destra",
  a_under_left: "Sotto la collezione di sinistra", a_under_right: "Sotto la collezione di destra",
  a_move_on_left: "In cima, sinistra", a_move_on_right: "In cima, destra",
  a_move_under_left: "In fondo, sinistra", a_move_under_right: "In fondo, destra",
  a_pick: "{card} ({who}, {side})",
};

const TEXTS: Record<string, Texts> = {
  en: { ...(gameTexts as Record<string, Texts>).en, ...EN },
  it: { ...(gameTexts as Record<string, Texts>).it, ...IT },
};

// Italian unless the person chose English with the EN button (remembered on their device).
let current = localStorage.getItem("origami.lang") || "it";

export const lang = () => current;

export function setLang(l: string) {
  current = l;
  localStorage.setItem("origami.lang", l);
  document.documentElement.lang = l;
}

/** The text for `key` with {name} filled in; "" if there is no such text. */
export function t(key: string, values: Record<string, unknown> = {}): string {
  const text = TEXTS[current][key] ?? TEXTS.en[key] ?? "";
  return text.replace(/\{(\w+)\}/g, (_, k) => String(values[k] ?? ""));
}

export const familyName = (key: string) => t("family_" + key) || key;

document.documentElement.lang = current;
