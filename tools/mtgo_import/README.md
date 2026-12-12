# tools/mtgo_import — MTGO logs into per-game files

Reads the log the Magic Online client writes (`mtgo.log`) and splits it into one anonymized file
per game: the input of the reconstruction (`docs/roadmap.md` §5, item 2). Python 3, standard
library only; run with `python3`.

Raw logs hold real account names: they stay in the git-ignored `logs/mtgo/` (raw files under
`logs/mtgo/raw/`, game files under `logs/mtgo/games/`). Only anonymized game files are committed
(`tests/mtgo/`).

## Usage

```
python3 tools/mtgo_import/mtgo_log.py list  LOG                        # one line per game
python3 tools/mtgo_import/mtgo_log.py split LOG --out DIR [--game ID] [--name FILE]
python3 tools/mtgo_import/mtgo_log.py show  GAMEFILE [--messages] [--no-events]
python3 tools/mtgo_import/mtgo_log.py leaks LOG GAMEFILE...            # no account name or login id of LOG
python3 tools/mtgo_import/mtgo_log.py dat   LOG DATFILE...             # Match_GameLog .dat vs LOG's lines
python3 tools/mtgo_import/reconstruct.py GAMEFILE... [--out SETUP.json] [--report] [--engine STEM]
python3 tools/mtgo_import/intents.py GAMEFILE [--setup SETUP.json]   # the game's intents
python3 tools/mtgo_import/drive.py GAMEFILE [--setup SETUP.json] [--out GAME.rmlog] [--report R.json]
        [--verbose] [--narrative FILE] [--binary PATH] [--stem STEM] [--no-replay]
python3 tools/mtgo_import/check.py                                     # checks; no raw log needed
```

- `list`: per game its id, match id, number in the match, the players (pseudonyms, the local user
  starred), who played first, turns, snapshots, text lines, the result and the cards not in the
  vocab (`src/card_vocab.h`): those seen in play (a text line or a snapshot outside the sideboard),
  then the deck's others.
- `split` writes `mtgo_<game>_m<match>_g<n>.jsonl` per game (or `--name` for a single `--game`)
  and runs the leak check on each file it writes; it exits 1 on a leak.
- `show` prints the header, the deck, and the records in order: each text line with its parsed
  kind, each snapshot as its changes from the previous one (`+` a card id appears, `-` it goes,
  `~` it changes zone, catalog or controller; `Name#catalog`, `o`wner, `c`ontroller), the events
  and the user's outgoing messages (`--no-events` leaves them out, `--messages` lists the raw
  messages).
- `leaks` collects every account name the log mentions (the snapshots' players, the deck lines'
  users, the JSON user fields of standings, leaderboards and pairings, trade participants, the
  player-list messages) and the players' login ids, and checks that none of them occurs,
  case-insensitively, in any string of the game file or in any raw message's decoded bytes (login
  ids also as u32 LE). Hits are reported by pseudonym, never by the real name.
- `dat` compares a `Match_GameLog_<match token>.dat` with the log's opcode `0x1103` lines of the
  same match.
- `reconstruct.py` computes a game's setup file (below) and runs the simulator on it: one summary
  line per game (convertible, shuffles per seat, the opponent's known and invented cards, the
  windows it could not explain, conflicts, the simulator's result), `--report` the whole account,
  `--out` writes the setup (one game), `--engine STEM` its engine inputs (one game; below, "The
  engine's inputs") and prints the engine's command line. It exits 1 when the simulator finds a
  mismatch.
- `drive.py` plays a game in the engine in lockstep with its record (below, "The lockstep
  driver") and writes its decision log; `intents.py` prints the intents it drives by.

Card names: a catalog id is named from the log's own text lines (`name_source: "log"`), else from
Scryfall's `/cards/mtgo/<id>` (`"scryfall"`; the request carries only the id, a generic
User-Agent, at least 150 ms apart; answers cached in `.cache/mtgo/scryfall_mtgo.json`), else
from the card ids that link a snapshot's catalog id to a text line's card (`"log_card_id"`). With
`--offline`, or without a network, only the cache and the log are used; an unknown id keeps a
null name.

Files: `logfile.py` (records, games, raw messages, account names, the `.dat` reader),
`textline.py` (the text-line parser), `anonymize.py` (pseudonyms, the leak check), `cards.py`
(names, the vocab), `gamefile.py` (the game file: build, read, render), `mtgo_log.py` (the CLI),
`reconstruct.py` (the reconstruction and its simulator), `forge_script.py` (what a card script
says an ability does to a library), `statemsg.py` (the state messages' decoder), `intents.py`
(the game's intents), `drive.py` (the lockstep driver), `check.py` (the checks; they also
reconstruct the committed game and compare the result with
`tests/mtgo/first_target_game.setup.json`, unit-check the intent builder and the menu matcher,
and, with `bin/debug/robomage` built, convert the committed game again against
`tests/mtgo/first_target_game.rmlog`).

## The source

`mtgo.log` is a sequence of records `HH:MM:SS [LVL] (Category|Subject) body`, each followed by its
continuation lines (stack traces, multi-line details) up to the next record. The ones a game is
made of:

| Record | Content |
|---|---|
| `(Twitch Info\|Game Play Status Update for Game ID: G, Match ID: M, Event ID: E) {json}` | a snapshot: `Players` [{Id, Name, LibraryCount, HandCount, Life}], `Cards` [{Id, CatalogID, Zone, ActualZone, Owner, Controller}] |
| `(Game Management\|Processing Registered Handler for GsMessageMessage in …) … Message: {"MatchToken","MatchID","GameID","MetaMessage":[bytes]}` | a raw server game message: u32 LE total length, u16 LE opcode, … |
| `(Twitch Info\|Username: <name> Deck Used in Game ID: G) [{CatalogId, Quantity, Annotation, InSideboard}]` | the user's deck for the game |
| `(DEFAULT\|) Send Class: <class>` | a message the user's client sent (type only) |
| `Game State Changed for <match token>:<game>`, `Match State Changed for <match token>`, `HandleFlsLeagueMatchStarted`, `FlsMatchDeckGetRespMessage`, `Initialize/Dispose DuelScene for Game: G` | the game's and match's state changes, the match deck between games |

Opcodes seen: `0x122c` (the game state, one per snapshot; undecoded), `0x1103` (a game-log text
line: u32 length at offset 20, then UTF-8), `0x1104` (the player list: u16 count at offset 18,
then from offset 22 per player u32 login id, u32 name length, the name, 3 bytes), `0x121b`,
`0x1252`, `0x1218`, `0x1185` (once per game or so; undecoded), `0x1109` (only in an error record
after a match closed).

A record belongs to a game when it names the game's id; one that names only the match (by id or
token), and the user's game-related sends (`GsMessageMessage`, `GsConnectMessage`,
`GsCloseMatchMessage`, `FlsGameSubmitSideboardMessage`, `FlsMatchDeckGetReqMessage`), go to the
game in whose stretch of the match they fall: from just after the previous game's last record to
this game's last record (the last game's stretch runs to the match's last record). The
sideboarding before a game is in that game's file. `UpdateBFCardDefault` client lines are left
out.

## The game file

JSON lines, UTF-8. Line 1 is the header; every other line is one record, in log order.

**Header** (`"kind": "header"`, `"format": "robomage-mtgo-game"`, `"version": 1`):

| Key | |
|---|---|
| `source` | `{log, first_line, last_line}`: the source file's base name and the line span of the records |
| `game_id`, `match_id`, `match_token`, `event_id`, `game_number` | MTGO's ids; the game's number within its match (1-based, log order) |
| `players` | `[{seat, name, local}]`: `seat` is MTGO's player id (0 / 1, the snapshots' `Id` and `Owner`), `name` the pseudonym, `local` the log's user |
| `local_seat` | the user's seat |
| `play_first` | `{seat, chosen_by, choice}` from "X chooses to play first." and the first "Turn 1:" line |
| `turns` | the number of "Turn N: X" lines (each player's turns are numbered separately: both have a turn 1) |
| `result` | `{winner, loser, ended_by}`: `"concession"`, `"left"`, else from the last snapshot `"life"` (loser at 0 or less), `"library"` (loser's library empty) or `"unstated"` |
| `deck` | `{main, sideboard}`: `[{catalog_id, quantity, name, annotation}]` from the deck record |
| `anonymized` | what was replaced (below) |
| `counts` | records per kind (`message 0x….` per opcode) |
| `snapshot_card_columns` | `["id", "catalog_id", "zone", "actual_zone", "owner", "controller"]` |
| `cards` | `{catalog id: {name, name_source, vocab, seen_in}}`: every catalog id of the game's text lines, snapshots and deck; `vocab` is `"card"`, `"token"`, `"missing"` or null (no name); `seen_in` ⊆ text, snapshot, sideboard (a snapshot's Sideboard zone), deck |

**Records** — every one has `kind`, `line` (its first line in the source log) and `t` (the log's
time, `HH:MM:SS`):

| kind | Fields |
|---|---|
| `snapshot` | `players` [{seat, name, library, hand, life}], `cards` [[id, catalog_id, zone, actual_zone, owner, controller]] in the snapshot's order |
| `text` | an opcode `0x1103` message: `op`, `length`, `text` (as logged), `parsed` (below), `raw` |
| `message` | any other raw message: `op` (`"0x122c"` …), `opname` when known, `length`, `raw` (base64 of the whole message, anonymized in place), `game_id` when it names another game of the match |
| `deck` | `user` (pseudonym), `entries` (the deck line's JSON as logged) |
| `send` | `class`: a message the user's client sent |
| `event` | `level`, `role` (`"game"`: names the game; `"match"`: names only the match), `category`, `subject`, `body` (the record's text without stack traces) |

**`parsed`** (from `textline.py`): `kind`; `actor` (the seat acting, or null); `cards`, every card
reference in order, each `{name, catalog_id, text_id, card_id}`; `targets` (after "targeting":
`{card}`, `{player: seat}` or `{text}`); `ability_text` (the parenthesised text: a trigger's or
activation's rules text, a cast's "X is 2."; a cast's "(with 2 colors) targeting Y.(X is 1.)" gives
"with 2 colors; X is 1."); and the kind's own fields (`card`, `objects`,
`source`, `count`, `number`, `counter`, `cost`, `how`, `token`, `revealed`, `hand_size`,
`defender`, `player`, …). Kinds: turn, roll, joined, left, play_first, opening_hand, mulligan,
mulligan_bottom, skip_draw, draw, play_land, cast, activate, trigger, library_top,
to_graveyard, attacked, block, stop_blocking, counter_add, counter_remove, use_ability, mill,
exile_self, exile, replacement, counter_spell, reveal, bounce, token, investigate, draw_more,
fizzle, prepare, transform, shuffle, discard, concede, win, chat (a line without the `@P`
prefix), unknown. Over the ten games of the sample log every line has a known kind.

**Anonymization.** Every account name is replaced by a pseudonym of the same UTF-8 byte length:
the local user `User0…`, the game's opponents `Opp<k>…`, any other account `Anon<k>…`, padded
with `x`. It is applied to every string of the file (keys included) and, byte for byte, inside
the raw messages, so their length fields stay valid (a checksum a message may carry no longer
matches). The players' login ids are replaced by numbers of the same digit count, in strings and
as u32 LE inside the raw messages. The pseudonyms depend only on the log; the mapping is never
written.

## What the records show

Read from the first target game (`tests/mtgo/first_target_game.jsonl`: game 1 of the third match;
the opponent, seat 0, plays first; the user, seat 1, mulligans to six and concedes on their fifth
turn) and, where that game has no example, the other nine games of the sample. Card ids below are
that game's. "Verified" points were checked over all ten games; the rest is marked as inference.

**Catalog ids.** A text line writes `@[Name@:N,id:@]` where N is twice the catalog id that the
snapshots and the deck use (verified for every reference whose card id a snapshot shows with
the base catalog: Wasteland 111748 in lines, 55874 in snapshots and the deck). The parse keeps N
as `text_id` and N/2 as `catalog_id`. A snapshot can show a card under base+1 (Badgermole Cub
289636/2 = 144818 in lines, 144819 in the user's snapshots and deck; Gaea's Cradle 11867 / 11868),
while the same card's triggered abilities on the stack show the base id 144818: inferred to be the
premium printing's id. A card id also changes catalog when the object changes face or copies
another (Ajani 125781 → 125783 on transforming; a Mockingbird showing the catalog of the creature
it copies).

**Card ids and zones.** A card id is an object: a card gets a new id each time it changes zones,
except a permanent spell resolving (stack → battlefield keeps the id: Phelia 466, Quantum Riddler
479). Ids are issued in increasing order through the game. At the start seat 0's library holds ids
259–318 and its sideboard 319–333, seat 1's library 334–393 and sideboard 394–408, in decklist
order (verified: the user's first full library view lists 334–335 Wooded Foothills, 336–339
Windswept Heath, … in the deck's order), so these ids say nothing about library order. A library
card keeps its id through shuffles until it leaves the library (verified across consecutive
library views); a card put into the library gets a new id (the cards returned by the mulligan,
the cards Once Upon a Time puts on the bottom). Which id a text line writes depends on the event:
the new id for a land play (Karakas 462, the battlefield id), a cast (Once Upon a Time 454, the
stack id) and a bounce (Phelia 468, the hand id it gets); the library id for a card revealed or
surveilled away from the library (Karakas 365 revealed, the opponent's Force of Will 291 put into
the graveyard, which the snapshot shows as 448).

**Events in the snapshots:**

- *Draw*: "X draws a card." (no card reference), then a snapshot with the library count −1, the
  hand count +1 and, for the user, one new Hand id with its catalog (439 Swords to Plowshares).
  The opponent's draw changes only the counts.
- *Land play*: the line names the battlefield id; the snapshot drops the hand id (436 Lush
  Portico) and adds the battlefield id (440). The opponent's hand id is never shown: only the
  battlefield id appears.
- *Cast*: the hand id goes, a stack id comes (432 → 454 Once Upon a Time); an instant or sorcery
  then goes to the graveyard under another new id (460); a permanent stays under its stack id.
  Triggered and activated abilities are their own objects on the stack (a new id with the
  source's catalog: 442 for Lush Portico's trigger), and pending triggers show first in the
  `LocalTriggers` / `OpponentTriggers` zone.
- *Search (fetch land)*: activating moves the land to a stack object and a graveyard id (the life
  paid shows). For the user, the next snapshot lists the whole library (zone `Library`, each card
  with its library id and catalog); the chosen land then appears on the battlefield under a new
  id and the library disappears from view. For the opponent only the land appearing on the
  battlefield and the library count show (Meticulous Archive 445, library 53 → 52). Neither has
  a text line for the search's choice or for the shuffle; "then shuffle" is only in the ability
  text.
- *Shuffle*: "X shuffles their library." appears only for an explicit choice (both in the sample are
  Ponder's). The
  snapshots show nothing; library ids survive it.
- *Surveil*: the user's looked-at card appears in `Library` with its library id (353 Scryb
  Ranger); "puts 1 card on top of their library" and it leaves the view (still 353, it is the
  top card later revealed by Once Upon a Time). The opponent's card is not shown; to the
  graveyard the line names it by its library id and it appears in the graveyard under a new id.
- *Mulligan*: after "chooses to play first" the user's 7 hand ids appear (416–422, hand 0 → 7,
  library 60 → 53). "mulligans to six cards." is followed by a snapshot where those 7 ids are
  gone and 7 new ones are in hand (430–436); the returned cards are in the library under new ids
  423–429 (417 Dryad Arbor → 428 and 419 Prismatic Ending → 426, both seen later in Once Upon a
  Time's look: consistent with the reverse of the hand ids' order, inferred for the other five). The card put on the bottom (434 Collector Ouphe)
  leaves the hand list one snapshot before the "puts a card on the bottom …" line, and the counts
  (hand 7 → 6, library 53 → 54) follow one snapshot after it.
- *Reveal*: Once Upon a Time lists the top five in `Library` (428, 426, 389, 365, 353) before the
  line; "reveals Karakas (365) with Once Upon a Time" names the library id; the card goes to hand
  as 455, the rest leave the view and get new library ids on the bottom (in another game the four
  bottomed cards came back as 436–439). A hand reveal (Thoughtseize, another game) is one line
  listing the hand ids: "reveals 5 cards with Thoughtseize: …".
- *Discard* (another game): "discards Badgermole Cub (415)" names the hand id; the snapshot moves
  it to the graveyard under a new id (453).
- *Bounce to hand*: Karakas's ability is a stack object (467); "returns Phelia (468) to its
  owner's hand" names the new hand id; the battlefield id 466 goes and the opponent's hand count
  rises. 468 never appears in a snapshot (the opponent's hand); the Phelia cast on the user's next
  turn is 476, and nothing ties 468 to 476.
- *Token* (other games): "X's Mole Man creates a Moloid." / "… creates an Orc Army Token." (the
  token name is plain text, not a card reference, and only some names carry " Token"); the next
  snapshot adds a battlefield id with the token's catalog id (Moloid 152767, Orc Army Token
  111892), and later lines refer to it as a card (`@[Moloid@:305534,493:@]`).
- *Exile under a permanent*: cards exiled by Keen-Eyed Curator show with zone `Battlefield`,
  actual zone `Exile`. `Effects` holds delayed effects (a warp's return), `Nowhere` placeholders
  (catalog 93372 at the start; a double-faced card's other face, inferred), `LocalExileCanBePlayed` an
  exiled card the user may play.

**Order.** The order of `Cards` in a snapshot does not carry library or hand order: library
cards are always listed by descending id (verified in the 44 snapshots that show any),
which is decklist order for the starting cards, and Once Upon a Time's five (428, 426, 389, 365,
353) were listed with the surveilled top card 353 last. The other zones are listed in no order
we could relate to the game (hand lists are by ascending, descending or neither id order).

**The opponent's hidden cards.** The opponent's hand and library are never in the snapshots, not
even as anonymous entries: only `HandCount` and `LibraryCount`. An opponent's card shows from the
moment it is public (stack, battlefield, graveyard, exile), under that zone's id. Text lines
reveal more: the library id of a card surveilled or milled away, the hand id a bounced card
gets.

**The user's opening hand and draws.** The opening hand is the user's Hand ids in the first
snapshot after "chooses to play first" (416–422 here); after each "mulligans to …" line the next
snapshot replaces them with the new seven (430–436); the kept hand is those minus the cards that
leave the Hand list before the "puts … on the bottom …" line. Each later draw is the Hand id that
the snapshot after a "draws …" line adds, with its catalog id: 439 Swords to Plowshares, 461
Knight of the Reliquary, 465 Badgermole Cub, 474 Ghost Quarter, 497 Noble Hierarch (turns 1–5).
Cards that reach the hand otherwise (Once Upon a Time's Karakas 455) come with their own line and
no library-count drop from a draw.

**Ambiguous or surprising.**

- The snapshots carry zone, owner and controller only: no tapped state, counters, damage, P/T,
  attackers or blockers. Counters, attacks and blocks are in the text lines; the rest is only in
  the undecoded `0x122c` messages.
- There is one snapshot per `0x122c` message; most change nothing in the JSON (the state change
  they carry is outside it), and a snapshot and the text line describing the same event come in
  either order (the mulligan's bottomed card leaves the hand before its line; draws show after
  theirs).
- The search's choice, a fetch's shuffle and the order the user gives cards put on the bottom
  have no line; the order of the new library ids may follow the order the cards were placed
  (inference).
- Turn lines number each player's turns separately ("Turn 5: X" is the game's ninth or tenth
  turn).
- A line starts with `@P`; players are written by bare account name ("Turn 1: X", "targeting X",
  "the number of cards drawn by X"); a few lines start with a card (blocks, prepares) or a
  possessive ("X's Wasteland is removed from the stack …"). Lines without `@P` are chat ("gg").
- The game's end: a concession is a line; a loss to damage is only "X wins the game." with the
  loser at 0 life in the last snapshot.
- The `.dat` files are per match (`Match_GameLog_<match token>.dat`), not per game. Over the two
  in the sample, every line of the `.dat` equals the log's `0x1103` line at the same position,
  except: the match-standing lines ("X leads the match 1-0", "Match Tied 1-1", "X wins the match
  2-1") are only in the `.dat`, and chat lines ("gg") and one "X has left the game." are only in
  `mtgo.log`. `mtgo.log` alone has every game event the `.dat` has.

## The reconstruction

`reconstruct.py` turns one game file into a **setup file**: everything the engine must be set up
with so that, played with the recorded decisions, it reproduces the game (`docs/roadmap.md` §5,
item 2). A game is converted alone, as a best-of-one.

### How it reads a game

The game is read as a sequence of **windows**: from one snapshot to the first later one at which
every change of both players' hand and library counts, and of the user's hand, is explained by
the text lines and by the card ids that changed zones. Most windows are one snapshot; a window
spans several when a count changes a snapshot before or after the line that explains it (the
mulligan's bottom card leaves the hand list a snapshot before its line and the counts a snapshot
after). A window that no span of up to 8 snapshots explains is closed after one snapshot and
listed under `uninterpreted`.

In a window:

- **Physical cards.** A snapshot's physical cards are those in a hand, a library (the user's
  library views) or a public zone (a spell on the stack, the battlefield, a graveyard, exile —
  the actual zone, so cards exiled under a permanent count); abilities on the stack (stack ids no
  cast line names), tokens (the card table's `token` status), the prepared copies of catalog 0,
  `Nowhere` placeholders and trigger / effect zones are not. A card id that goes and a new id
  that comes with the same name and owner are **linked**: the same card changing zones (hand →
  public first, stack → battlefield / graveyard / exile, battlefield → graveyard / exile / hand,
  then library → elsewhere; hand → hand and library → library never link). A card is named by
  the card it entered as, so a copy (Mockingbird) or a card back from exile under its other face
  (Tamiyo, Ajani: a "transforms into" line maps the face to the card) still links.
- **The user** (every card visible): a new hand id that no link explains came from the library,
  and there must be as many as the window's draw lines count (plus the deal's seven, plus seven
  per mulligan); a hand id gone unlinked went into the library, and there must be as many as the
  mulligans (seven each), the mulligan-bottom lines and the resolving put-back effects say. A
  library card that becomes public (linked from a library view id, or a public id no link
  explains) is the top card when a mill or surveil-to-graveyard line names it, otherwise the
  find of a resolving search. A public card that goes unlinked went into the library (a Green
  Sun's Zenith, an Endurance's graveyard). The library count must agree.
- **The opponent** (only counts and public cards): a public card no link explains came out of
  the hand or the library. A graveyard card a mill or surveil line names is the library's top
  card; of the rest, `x = draws + bounced back − put into the library from the hand − Δhand`
  came out of the hand and the others are searches' finds (a play or cast line naming the id
  keeps a card a hand card; finds prefer the battlefield). A bounce line takes a public card back
  to the hand. Both count equations must hold with a non-negative split.
- **Causes.** A cast, activation or trigger line whose card script (`forge_script.py`, from
  `bin/resources/cardsfolder/`) says it searches a library, shuffles one, puts its own card or a
  graveyard into one, puts hand cards on top, or digs (looks at the top N and puts the rest on
  the bottom) opens a cause: a cast's script ability is its first `SP$`, an activation's or a
  trigger's the `AB$` / `T:` line whose description shares the most words with the line's rules
  text. Its stack object is the cast's id, else the first new stack object with the source's
  name and the actor as controller (the lowest id when several appear together: objects get
  increasing ids in the order of their lines). The cause resolves in the window where that
  object leaves the stack, and then its steps happen in script order: a search (by the actor;
  a "may search" by the player whose "chooses to use X's ability" line accepts, none on
  "declines" or no line) finds the card the window explains or fails, then shuffles (a search
  that finds nothing shuffles too, as in the engine; `ShuffleNonMandatory$` without `Optional$`
  only when it finds); the spell's own card into its library and a shuffle (`Shuffle$`); hand
  cards put back; a graveyard put on the bottom in a random order (Endurance); a dig's
  unchosen cards to the bottom. A "counters X" or "is removed from the stack" line cancels the
  latest pending cause of that source (a Stifled fetch neither searches nor shuffles). A
  "shuffles their library" line is a shuffle (Ponder's).
- **Library views** (the user's): a view of the whole library (a search) is only checked; a view
  of fewer cards is the top k (surveil, Once Upon a Time): those become the next k known cards
  of the library, cards already known matched by library id or name, the others named in the
  snapshot's listing order (the snapshot lists a library by id, not by position).

The events of a window are ordered by the record they come from (a line, or the snapshot where
an id first shows), then lines' events before link events before resolutions.

### The model and the per-shuffle tops

Each physical card is a **slot**: `<seat>:<e>.<i>` is the i-th card taken from the top of that
seat's library after its e-th shuffle (e = 0: the opening order), `<seat>:deep<n>` a card a search
took from below the cards the game had reached, `<seat>:public<n>` a card first met outside a
library or hand (none in the sample). A library is the known cards from the top, the shuffled
middle (a count) and the cards put on the bottom since the last shuffle. Taking a card from the
top (draw, mill, surveil to the graveyard, a dig's look) takes the next known card or a new slot
out of the middle; the slots taken out of the middle after shuffle e, in order, are that
shuffle's **tops**. Cards put on top (surveil kept, put back) are known cards, not tops. A shuffle
puts everything back into the middle.

The user's slots are named from the hand ids and library views. The opponent's are named when a
card comes out of the hand (the hand's known card of that name, else its **earliest** unnamed
card: an opening-hand card before a drawn one), the library's top (mill, surveil) or a search.
The opponent's cards that left the hand unseen (a mulligan's bottom, a Brainstorm's put-back)
are taken to be its latest unnamed ones. Every opponent card never named is invented.

### The setup file

JSON, `"kind": "setup"`, `"format": "robomage-mtgo-setup"`, `"version": 2`. Card names are MTGO's
(the engine's for every card in the vocab); `lines` are the game file's `line` numbers (the
source log's), `snapshot` 1-based snapshot numbers as `mtgo_log.py show` counts them.

| Key | |
|---|---|
| `game` | `game_id`, `match_id`, `game_number`, `turns`, `result`, `source` (the game file's name) |
| `seats` | `{A, B}`: `mtgo_seat`, `name` (pseudonym), `user`, `plays_first`. The player who played first is seat A |
| `user_seat` | `"A"` or `"B"` |
| `convertible`, `reasons` | false when a card seen in a line or a snapshot (outside the sideboard) is not in the vocab (`src/card_vocab.h` as it is now, not the game file's `vocab` flags), when a line's card has no name, when the user's main deck does not have the game's library size, or when there is no deck record |
| `decks` | per seat `main`, `sideboard` (`[{name, count}]`). The user's: the deck record is the registered list even after sideboarding, so when the first snapshot shows the user's `Sideboard` zone the main deck is the registered 75 minus those cards; `substitutions` `[{name, catalog_id, count, part, seen, stand_in}]` lists each deck card not in the vocab: never seen, it is replaced by `Wastes` (an entry with `stands_in_for`); seen, it stays under its own name (`not_in_vocab`) and the game is not convertible. The opponent's: its known cards plus `Wastes` (`invented: true`) to the game's library size; `known`, `invented`, `known_cards`, `padding_card` |
| `initial_order` | per seat the whole library in draw order before its first shuffle (`--no-shuffle` / `--library-*` style): the opening order's slots (`{name, slot, invented}`), then the deck's other cards with `slot: null` (the user's in decklist order, the opponent's known ones alphabetically, then the padding) |
| `opening_hands` | per seat the first seven of `initial_order` |
| `shuffles` | every shuffle in the engine's order: `index`, `seat`, `seat_index` (that seat's n-th), `cause` (`mulligan`, `<card> (search)`, `<card> (into its library)`, `shuffle line`, a card), `lines`, `snapshot`, `tops`: the slots, in order, the game took from the top before that library's next shuffle |
| `random_outcomes` | what the engine will take from its generator, in its order: `{kind: "shuffle", seat, shuffle, top: [names]}` and `{kind: "random_order", seat, cause, cards, order: null}` (a random order the record does not show: Once Upon a Time's rest, Endurance's graveyard) |
| `shuffle_counts` | shuffles per seat |
| `timeline` | the library and hand events, in order: `seq`, `kind`, `seat`, `snapshot` (the window's last snapshot), `card`/`slot` or `cards`/`slots`, `invented`, `cause`, `to`, `position`, `k`, `lines`, `ids` (MTGO card ids). Kinds: `draw` (cause `deal`, `mulligan`, `draw`, `draw with X`), `mulligan_return` (the hand into the library), `shuffle` (`epoch`, `shuffle`: its index), `bottom` (a mulligan's bottom card), `put_back`, `look` (the top `k`, in order as reconstructed), `take_from_top` (a card out of the top `k` to the hand: a dig's choice), `take_top` (mill, surveil to the graveyard), `search` / `search_fail`, `top_to_bottom` (a dig's rest, `random`), `hand_out` (to a public zone: play, cast, discard, exile), `hand_in` (bounced or returned), `public_to_library` |
| `checks` | `windows`; `unsettled_snapshots` (inside multi-snapshot windows: states in transition, not checked); `simulator`: `checked`, `skipped`, `mismatches` |
| `engine` | the engine's inputs (below): `decks` per seat the deck file's text, `random_script` the random script's lines |
| `assumptions`, `unknowns`, `uninterpreted`, `conflicts` | what was assumed (each opponent assignment rule, each order the record does not give), what the record leaves open (random orders, causes that never resolved), windows no explanation fits, contradictions between the model and the record |

**The engine's order.** Pregame (`src/game_driver.cpp`): `Orderer::draw_hands` deals A's seven
then B's; the keep / mulligan decisions go by rounds, the first seat (A) first, a seat that kept
deciding no more (`pregame_mull_decide`); a mulligan puts the hand on top of the library, shuffles
it and draws seven; a keep after n mulligans asks the n bottom cards one at a time right away
(`pregame_mull_bottom`). The pregame shuffles in `shuffles` follow those rounds; the game's
follow the record. The engine shuffles a searched library after the choice and before the found
card moves (`effects/effect_change_zone.cpp`), so a Green Sun's Zenith is two shuffles (the
search's, then the spell's own into its library, `systems/stack_manager.cpp`), the first with no
tops. A random order (`RestRandomOrder$`, `RandomOrder$`) is drawn from the generator
(`stable_shuffle`), not a library shuffle.

### The engine's inputs

`reconstruct.py GAMEFILE --engine STEM` writes the setup's `engine` inputs under the git-ignored
`bin/resources/decks/temp/` and prints the command line that starts the game from them (run from
`bin/`; `--play` or the lockstep driver then answers its decisions):

```
cd bin && ./debug/robomage --deck-a temp/STEM_a --deck-b temp/STEM_b --no-shuffle \
  --random-script resources/decks/temp/STEM.random
```

- **The decks** (`STEM_a.dk`, `STEM_b.dk`): each seat's `initial_order` one card per line (`1
  <name>`), then `SIDEBOARD:` and its sideboard. Under `--no-shuffle` the deck file's order is the
  library's (the first seven the opening hand); `--no-shuffle` skips only the opening shuffle,
  every later one (a mulligan's, a search's) still happens. Names are the vocab's spelling (a
  double-faced card's `A // B` is its front face, as `src/card_vocab.h` lists it); commas and
  apostrophes stay. The RMLOG header embeds both files.
- **The random script** (`STEM.random`, the engine's `--random-script`, `docs/game_running.md`):
  `strict`, then one line per `random_outcomes` entry in its order: `shuffle <seat> top "<card>"
  …` (the shuffle's tops) and `order <seat> unrecorded` (a random order the record does not show;
  `order <seat> "<card>" …` when it does). The reconstruction orders the outcomes globally, in the
  engine's order (the pregame's mulligan rounds, then the game's record order), and the engine takes
  them one after another in the order the game asks for them, checking each against the event's
  kind and seat: the two agree as long as the game follows the record, and the first event that
  does not is fatal and names the outcome. A random order of fewer than two cards is no random event
  to the engine and is left out. `strict` makes a shuffle past the last line fatal too, since the
  reconstruction lists every shuffle of the game.

### The simulator

`simulate` takes only the setup's `initial_order`, `shuffles` and `timeline` and plays them
forward: a draw takes the top card and must be the event's card; a shuffle puts its tops, which
must all be in the library, over the rest; a look's top k must be its cards; a search takes the
named card (the deepest copy); a card out of the hand must be in the simulated hand; a take from
the top must be the top card. At every snapshot outside a multi-snapshot window it compares both
players' library and hand counts, the user's hand by name, and the user's library view (the
whole library as a multiset, or the top k). Every mismatch names its snapshot and event.

Over the ten games of the sample all snapshots so checked agree; `check.py` reconstructs the
committed game, checks its facts and that the simulator catches a corrupted setup (two tops
swapped, a wrong opening hand), runs the substitution path under a vocab without two of the
user's deck cards, and compares the committed setup file with a fresh one (rewrite it with
`reconstruct.py tests/mtgo/first_target_game.jsonl --out tests/mtgo/first_target_game.setup.json`
after an intended change, or when the vocab changes).

## The lockstep driver

`drive.py GAMEFILE` starts the engine on the setup's inputs (the setup is reconstructed afresh, or
read with `--setup`) with `--machine --narrative --seed 1 --no-shuffle --closed-decklist
--random-script …` (and `--decision-log GAME.rmlog` with `--out`), from `bin/`, its inputs under
`bin/resources/decks/temp/<stem>` (default `mtgo_<game id>`; the deck names, and so the stem, are
in the decision log's header). Auto-mana is on, as for every engine consumer: costs are paid by
the engine, so the record's choice of lands is not replayed (the comparison below reads tapped
state as soft). It answers every decision of both seats: a decision an intent answers takes the
matching row, a priority decision with nothing to do passes, a mandatory choice no intent answers
takes a documented default or stops the run. The game ends with the record's concession (`-2`) or
by the rules (the record's last attack); the driver then checks the engine's `GAME_RESULT` against
the record's winner and, with `--out`, replays the log (`--replay … --narrative`) and requires the
same narrative and result lines.

### Intents

`intents.py` reads the game file into intents, in record order. Each has a seat, a kind, its
record line, its moment (the game turn from the turn lines, the step from the latest state
message whose turn element is that turn's, `PHASE_STEP`), and for a priority action the stack at
it (the latest snapshot's stack objects: a spell by its name, an ability, an id no cast line names,
by its source's name and `ABILITY`). Optional intents are sub-choices the engine may not ask (a
one-row decision is taken unasked); they are dropped when their parent action is done.

| Kind | From | Answers |
|---|---|---|
| `keep`, `mulligan`, `bottom` | the opening hand and mulligan lines; the setup timeline's `bottom` events | the mulligan decisions, the cards put on the bottom |
| `play_land`, `cast`, `activate` | the line; `how` (warp, free, evoke, flashback; `alt` for a cost the line spells out) picks the cast row; `origin` (exile, graveyard: one fewer of the card there in the snapshot after) picks the row whose card is in that zone | a priority decision at the moment and stack |
| `target` | a cast's or activation's targets | `SELECT_TARGET` / `DIVIDE_DAMAGE`: a card (by name), a player, a spell or ability on the stack (its source's name) |
| `x` | "X is N" in the line | `CHOOSE_X` "X = N" |
| `delve`, `pay_exile` | the caster's cards new in exile in the snapshot after a cast: from the graveyard (delve), from the hand (a pitch cost); a pitch's "exiles … with with" line | the delve count and cards, a `PAYING_COSTS` exile |
| `sacrifice`, `return_cost` | the actor's permanents gone to the graveyard across an action (other than its source); "returns P … with with S" before S's activation | `SACRIFICE_PERMANENT`, `RETURN_PERMANENT` |
| `enter_as` | a cast card whose snapshot name differs from its cast name within `ENTERED_AS_SNAPSHOTS` (a clone) | `CHOOSE_CARD` "Enter as a copy of …" |
| `trigger_target` | a trigger line's targets; a trigger line with none chose none (an "up to one") | the trigger's target |
| `number` | energy paid ("removes N energy counters from <player>") | a resolving spell's `CHOOSE_X` N |
| `attack` | "is being attacked by" lines in a row: each attacker and what it attacks (the player, or the planeswalker or battle) | `SELECT_ATTACKER` per creature, `ATTACK_TARGET`, the confirm |
| `block` | block lines in a row (a "stops blocking" removes that blocker's pair); the attacker's MTGO id | `SELECT_BLOCKER`, `BLOCK_TARGET`, the confirm |
| `surveil` | "on top" / "into the graveyard" lines (the card from the setup's seat-filtered latest one-card look) | a surveil's or put-back's rows |
| `search`, `dig` | the setup timeline's `search` (at its snapshot) and `take_from_top` events | the search, the dig pick |
| `discard`, `shuffle`, `optional` | discard, shuffle, "chooses to / declines to use" lines | the discard, `SHUFFLE` / `DONT_SHUFFLE`, `OPTIONAL_YESNO` (a declining row: one beginning `NEGATIVE_WORDS`) |
| `concede` | the concession line | `-2` at the conceding seat's first decision at or after its moment |

### Matching and passing

Rows are matched by meaning (category, card name folded, a token's " Token" off, variants, the
source object's zone), never by index. At a priority decision the driver looks at the first
required intent: one of the other seat, or not yet at its moment (turn, step, stack: the recorded
stack's names each one of an engine stack object's names, `View.stack_fits`; an ability is also
known by its source as a copy and a delayed trigger by the card that created it), is a pass; a
sub-choice waits for its action. An intent whose moment the engine has passed stops the run
("went past the moment"), naming the menu it had at the moment, or the stack it had there. A
mandatory choice takes the first matching intent of its seat, skipping optional ones and, counted
as `reordered`, the other seat's. MTGO's one combat damage phase is the first-strike damage step in
a turn whose combat had one. Of several same-named rows a block's attacker is the one with the
power and toughness of the record's MTGO object (its latest state message).

### Defaults

A mandatory choice no intent answers takes one of these, each listed in the report:

- **no attackers / no blockers**: the confirm, when the record declares none;
- **the defending player**: an attack target the record does not name;
- **trigger order** (`ORDER_TRIGGERS`): the order of the record's trigger lines (the first put on
  the stack first);
- **the top of a library** (`TOP_LIBRARY`): cards put back from the hand (Brainstorm) are the
  setup's `put_back` event's (for the opponent, the setup's assumption), the one the game draws
  last deepest; a rearrangement puts each card at the depth the setup's library model
  (`intents.library_top_order`: the order the game then took cards from the top) gives it, a card
  the model does not list deepest;
- **a clone entering as itself**: `Enter as <itself>` when the record's catalog never changed;
- **convoke among same-named creatures**: the first (the record does not say which);
- **damage assignment** (`ASSIGN_DAMAGE`): lethal damage to the blockers the record shows going to
  a graveyard in that combat, then done.

Any other unanswered mandatory choice stops the run with the menu and the next intent.

### Comparison

At every decision outside a cast, activation, trigger placement or resolution in progress the
engine's state is compared with the record's snapshots between the last matched intent's line and
the next required one's, of the same turn and step, outside a multi-snapshot window and not taken
mid-action (a state message with a prompt and no turn element), whose stack fits the engine's. One
equal snapshot is enough. **Hard** (the run stops at the first difference, with the snapshot, the
intents around it and the two states side by side): both players' life, hand and library counts,
the battlefield per controller, graveyards and exile per owner by name, and the user's hand by
name. **Soft** (listed, never a stop): tapped state and power / toughness of the battlefield from
the state message (a 0/0, a noncreature's, left out). A step whose last snapshot shows another
stack (MTGO took none after the stack emptied) is not compared against an earlier snapshot.

### The report

Printed (and with `--report` written as JSON): decisions, intents, matched, passes, each default
with its decision and reason, the dropped optional intents (`dropped (not asked)`), the reordered
ones, the comparisons (decisions that agreed with a snapshot, those with none comparable, the
turns compared, every soft difference), the result lines, the replay's verdict, and where and why
it stopped. `converted` is true when the game ended with no required intent left, the result is
the record's and the replay reproduces the run. `--verbose` prints one line per decision: the
choice and why.

`check.py` converts the committed game again from the committed setup and requires the bytes of
`tests/mtgo/first_target_game.rmlog`, its replay, the recorded result, one default and no soft
difference (rewrite the log with `drive.py tests/mtgo/first_target_game.jsonl --setup
tests/mtgo/first_target_game.setup.json --out tests/mtgo/first_target_game.rmlog` after an
intended change).
