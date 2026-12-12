# MTGO game-server messages in `mtgo.log`

What the Magic Online client's log (`mtgo.log`) records of the game server's binary messages, as
read from one sample session (ten league games, 3,020 state messages). The format is undocumented;
everything here was worked out from the bytes. Each statement is marked by how it is known:

- **verified**: checked mechanically over all ten games (`tools/mtgo_import/check_statemsg.py`),
  against the JSON snapshots the client logs beside each state message, or against a size or count
  the message itself declares;
- **read**: evident from readable text in the decoded bytes;
- **inferred**: from how a value moves through the games, not checked against anything.

The decoder is `tools/mtgo_import/statemsg.py` (stdlib only); it works on a game file's `message`
records and needs no raw log. What the import does with the log is in `docs/roadmap.md` §5.

## 1. Framing

The log prints each message as a decimal byte array (`"MetaMessage":[…]`). All integers are
little-endian.

| Offset | Field |
|---|---|
| 0 | `u32` total length, the array's length (verified) |
| 4 | `u16` opcode |
| 6 | `u16` a constant per opcode, probably a signature of the message type (inferred) |
| 8 | the opcode's body |

| Opcode | Constant | Content |
|---|---|---|
| `0x1103` | `ba 81` | a game-log line: `u32` game id, `u32` `0x67`, `u32` 0, `u32` text length, UTF-8 text (verified) |
| `0x1104` | `51 27` | the player list: `u32` game id, `u32` `0x67`, `u8` 0, `u32` count, then per player `u32` login id, `u32` name length, the name, 3 bytes (verified) |
| `0x122c` | `67 c5` | the game state, §2 |
| `0x1252` | `b5 d0` | 620 bytes, once at a game's start; not decoded |
| `0x121b` | `5c 4e` | 16 bytes; not decoded |
| `0x1218` | `45 f8` | 8 bytes, the header alone |
| `0x1185` | `27 0d` | 31 bytes with the game id, at a game's end; not decoded |

The client's outgoing messages are logged by class name only (`Send Class: …`), so the user's
replies are not in the log.

## 2. The state message (`0x122c`)

`header (8)` · `u32 N` · `N` bytes, the buffer · a 70-byte trailer.

The trailer, by offset from its start:

| Offset | Field |
|---|---|
| 0, 4 | `u32` each player's clock in 1/60-second ticks, starting at 96,000 and running down while that player is to act (inferred; which is whose follows the seat number) |
| 32 | `u32` 0, 1 or `0xff`: looks like the prompted player, `0xff` at the game's end (inferred) |
| 36 | `u32` game id (verified) |
| 40 | `u32` `N` again (verified) |
| 44 | `u32` the decoded state's size in bytes (verified) |
| 48 | `u32` the decoded state's element count (verified) |
| 52 | `u32` stream, 0 or 1 (verified, §2.1) |
| 56, 60 | two `u32` that change rarely and together; unknown |
| 65 | `u8` flags: `0x06` a full state, `0x07` a delta (verified) |
| 66 | `u32` sequence number |

### 2.1 Streams

A game carries two independent states, stream 0 and stream 1, their messages interleaved. A delta
applies to the previous state **of its own stream**, never to the other's (verified: with one
running state per stream every delta of the sample decodes; with a single one most do not). Each
game of the sample has one full state per stream and deltas otherwise.

Stream 1's messages are mostly those sent while the local player is being asked something; stream
0's the others (inferred). The two states differ in the prompt and in the actions offered on the
cards.

### 2.2 The delta

A delta is a program read front to back, writing the new state. It keeps a cursor into the
previous state, starting at 0. A copy first moves the cursor by a signed distance, then copies and
advances it; a literal leaves it alone.

| Bytes | Operation |
|---|---|
| `01`–`7f` | literal: that many bytes follow |
| `81`–`ff`, `i8 skip` | copy `byte & 0x7f` bytes |
| `80`, `u8 len` (not 0), `i16 skip` | copy `len` bytes |
| `00`, `u16 len`, `i16 skip` | copy `len` bytes |
| `80 00`, `u16 len`, `00` | literal: `len` bytes follow |

All verified: every one of the 3,000 deltas of the sample yields a state of exactly the size and
element count its trailer declares, which parses as §3 describes.

## 3. The decoded state

A chain of elements covering the state exactly: `u32` length (the 8-byte header included), `u32`
type, body.

| Type | Count per state | Body |
|---|---|---|
| 4 | 2 | `u32` 0 and `u32` 1: probably the seats |
| 2 | 1 | the players, §3.1 |
| 11 | 1 | `u32` 0; unknown |
| 12 | 1 | 21 bytes, constant through a game; unknown |
| 9 | 0 or 1 | the prompt, §3.2 (before the first turn, and at questions) |
| 3 | 0 or 1 | the turn, §3.3 |
| 7 | rare | 48 bytes of `u32`s with thing ids; unknown |
| 5 | many | a thing: a card, an ability on the stack, a player; §3.4 |

### 3.1 Players (type 2)

`u16` values per seat in slots 32 bytes apart: life at 0, hand count at 32, library count at 64
(verified against the snapshots); the slot at 96 looks like the graveyard count (inferred). Text
strings of hex digits follow from 132 (unknown).

### 3.2 Prompt (type 9)

Three `u32` (1, `0x0d`, a number that changes), 3 bytes, the prompt text ending in a zero byte,
then `u8` option count and per option: `u32` length (of the option, itself included), `u8` 1, `u32`
option id, 2 bytes, the label ending in a zero byte (read). The mulligan question's options are
"Mulligan" (id 12) and "Keep" (id 13); "Done" and "Cancel" appear on the choice of a card to
bottom. Text uses the client's markup (`@i(…)@i` italics).

### 3.3 Turn (type 3)

`u32` turn number, `u32` phase, `u32` a counter that only rises, then flags and, last, a
zero-terminated text ("Waiting for …", "…'s declare attackers step. …"). Phase numbers by the texts
beside them (inferred): 1 untap, 3 first main, 5 declare attackers, 10 end step; the others are
not yet named.

### 3.4 Things (type 5)

`u32` head, then properties up to a zero key. The head is `0x0f8866` for a player and
`0xffffffff` or a zone-like value for anything else.

A property is a 4-byte key and a value; the key's fourth byte is the value's type:

| Type byte | Value |
|---|---|
| `0x20`, `0x24` | `u8` |
| `0x28` | `u32` |
| `0x2c` | `u32`, in every case seen another thing's id |
| `0x40`, `0x44` | string: `u16` length, UTF-8 bytes. A length of `0xffff` is followed by a `u32` instead: a reference into a string table the client holds, so that text is not in the log |
| `0x08`, `0x0c` | a nested property list, ended by its own zero key |

Keys (the first three bytes, read as a little-endian number):

| Key | Meaning | Known how |
|---|---|---|
| `0f5e01` | the thing's id, the snapshots' card id and the text lines' second number | verified |
| `0f550c` | twice the catalog id (the text lines' first number) | verified; about 1% of cards carry another number (another face or rendering, not examined) |
| `0f6004` | zone, below | verified |
| `0f550f` | card-type bits: 4 a land, 16 a creature | inferred |
| `12310c` | tapped | inferred: set as lands are used, cleared at the untap step |
| `12461e` | attacking | inferred: set in the declare-attackers step |
| `120f19`, `123905` | power, toughness | inferred |
| `0f580b` | the rules text of an ability on the stack or a trigger | read |
| `11ae13` | a card name (often a string reference) | read |
| `0f4e00` + i | the i-th action the local player is offered on this thing: a nested list | read |
| `119a19` (in an action) | the action's label: "Cast", "Play", "{T}: Add {G}.", an ability's text | read |
| `162a01` (in an action) | the "…and always …" auto-yield variant's label | read |
| `11a300` (in an action) | its targeting: a prompt string (`0fff00`) and what may be targeted (`123200`: a zone and flags) | read |
| `12ba00` (in an action) | a list of thing ids, `0f5000` + i: the candidates (targets, blockers) | inferred |

About a hundred other keys appear and are not named; `statemsg.py` keeps every property, named or
not.

Zone values name the zone in their upper bytes; for the zones a player has, the low byte is the
player (verified against the snapshots' `ActualZone`):

| Value | Zone |
|---|---|
| `0f43pp` | graveyard |
| `0f44pp` | hand |
| `0f45pp` | library |
| `0f4601` | battlefield (`106077` for a single message, on a few cards) |
| `0f47pp` | pending triggers |
| `0f48pp` | sideboard |
| `0f4900` | stack |
| `0f6f11` | exile |
| `1390pp` | effects |

## 4. What the state messages add to the snapshots

The JSON snapshots carry each visible card's id, catalog id, zone, owner and controller, and the
players' life and counts. The state messages add, at every one of the same points: tapped and
attacking, power and toughness, the turn and phase, the stack's objects with their text, the
prompt the local player was shown with its options, and the actions offered on each card.

They do not add the opponent's hidden cards (their things carry no catalog number) or what the
local player answered.
