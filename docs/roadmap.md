# Roadmap: what is not built

Everything that is documented but not built, open, deferred or a known gap to close is described
here and nowhere else; other documents only refer to this one. Each item says what is missing and
where it would go. Sizes: S, M, L. The current behaviour is in the reference document an item cites.

## 1. Engine

### 1.1 Rules correctness

- **Counters can go negative.** `add_counters` (`src/queries/counters.cpp`) has no floor at 0, so
  removing more counters than an object has stores a negative count (CR 306.8, 609.3):
  `damage_planeswalker` (`src/queries/damage.h`) leaves a Teferi bolted twice at loyalty −2. The
  0-loyalty SBA still destroys it; an effect reading the count sees the negative value.
- **A graveyard land permission reads only the filter's `Land` head.** `parse.cpp` sets
  `may_play_from_graveyard` for any `MayPlay$` graveyard static headed `Land`, and
  `graveyard_land_static` (`src/queries/permissions.cpp`) reads that flag alone. Latent: every vocab
  static is `Land.YouOwn`; wrong for a narrower filter (`Land.Basic+YouOwn`).
- **An Aura on a player (CR 704.5m).** `aura_attached_illegally` (`src/systems/state_manager.cpp`)
  buries an Aura whose `Permanent::equipped_to` names no battlefield permanent, so an "Enchant
  player" Aura dies on resolving. Needs the enchanted player recorded as the attach target and the
  SBA to accept it. Precondition for adding any Curse to the vocab.
- **Decisionless loops (CR 104.4b).** A mandatory trigger / SBA / replacement cycle whose menus all
  have one row asks nothing, so the per-game cap (`cap_current_game`) never counts it and the game
  hangs, or dies at `MAX_ENTITIES` when it creates entities. Needs repetition detection (or a
  per-turn cap on auto-taken decisions and resolutions) ending the game as a draw with a diagnostic.
- **CR 613.8 dependency** beyond land-type setters: `resolve_dependencies`
  (`src/systems/state_manager_layers.cpp`) is a no-op (`docs/rules_deviations.md` §2.3).
- **Script fingerprints to replace by general handlers** (`docs/rules_deviations.md` §2.7):
  Sylvan Library (`ChooseCard` over `DrawnThisTurn`, `RepeatEach` over `Card.ChosenCard`, a
  `ChangeZone` with `UnlessCost$ PayLife`: build the three forms, delete
  `effect_sylvan_library.cpp`); Green Sun's Zenith (read `Defined$ Parent` on a `ChangeZone` from the
  stack and its shuffle as a resolution step through `Spell::resolves_to`, drop
  `CardData::shuffle_into_library`).
- **`ImmediateTrigger`'s `TriggerAmount$`** is unread (Ajani, Nacatl Pariah; right for him;
  `docs/rules_deviations.md` §2.8).

### 1.2 Rules gaps and unimplemented mechanics

No vocab card needs these; a candidate deck's needs are listed by the onboarding pipeline
(`bin/resources/decks/candidates/REPORT.md`). The edges that exist are in `docs/rules_deviations.md` §3.

- **Toxic** (CR 702.164, 120.3g); **Battles** as more than a card type (CR 310, 120.3h: damage,
  attack, defeat); **infect / wither** tested (CR 702.90, 702.80; `src/components/damage.cpp`).
- **Regeneration** (CR 701.19), `NoRegen$` with it.
- **Face-down beyond Morph and Cloak** (CR 708): manifest, disguise, megamorph; a cloaked instant
  or sorcery (CR 701.58g); non-mana and X morph costs (CR 702.37f); "when turned face up" (CR
  708.11); showing the cost (CR 702.37e); a face-down token.
- **Modal forms** (CR 700.2e–i): a mode chosen by another player, per-mode additional costs,
  pawprint modes, a chained `DB$ Charm` (`src/announce.cpp`, `src/effects/effect_charm.cpp`).
- **Handlers general over their params:** `gain_life`'s `LifeAmount$` expressions,
  `multiply_counter`'s `CounterType$`.
- **No machinery at all:** mutate, banding, splice, entwine, cumulative upkeep, dungeons / initiative.

### 1.3 Observation, state format and snapshots

- **A cast's actual cost is not in the frame.** A `menu` row (`src/state_format/schema.cpp`) has no
  cost, so increases, reductions and alternative costs are unseen where the cast is chosen (the
  workbench shows the printed cost, `priority_costs`). Would be the cost `can_pay` computes as menu
  columns (`rem_*` pips, life, energy, discard; 13 free numeric slots) or a `menu_cost` child table:
  a registry append (`rmtrain retable`, `make regen`). Before training on it, zero the new slots'
  `num_proj` columns (and the critic's) on load, beside `INHERIT_PARAMS` (`learn/rmlearn/model.py`):
  reserved columns hold their random initialisation. The rule holds for any column appended to an
  existing token type.
- **Other values no frame carries:** how many picks a resolution will ask (Doomsday's five), the
  card a pick put back, the mana available, a divided-damage spell's total, the maximum hand size,
  how many more modes a spell may take.
- **Search agents' hidden worlds** (`docs/state_format.md` §11 register 22): an engine command
  installing a world sampled from the actor's beliefs. Needs the blocking prompts made suspendable
  (replacement choice, the Mox Diamond discard, an Aura's enchant pick within a zone move;
  `docs/rules_deviations.md` §1.7), which are no snapshot points.
- **The `reorder` event has no engine site** (`docs/state_format.md` §5, `docs/knowledge_store.md`
  §5): rearrangements are library → library `zone_move`s.
- **Face-down permanents entering together** would leak their entity order through battlefield
  timestamps (`apply_permanent_components`; `docs/state_format.md` §6): a card that puts two face
  down at once must order them without the entity id.
- **Ability keys built during play** (`granted_trigger:<script>`, `enchant:<filter>`,
  `return_from_exile:<n>`) have no ability-table row and resolve to −1 (`docs/featurizer.md` §4.3).

## 2. Training and the plan input

The plan input as built: `docs/featurizer.md` §3.8, `docs/rmtrain.md` §1.3; its runs:
`docs/weight_map.md` §9.

- **An exact `reserve_margin` and candidate rule.** Both count mana value against untapped sources
  (`src/featurize/plan.h`), ignoring colour, tax, reductions, alternative and additional costs and
  whether the card has a target. Exact needs an engine-filled cost column (§1.3's first item).
- **Several plans at once** (Brainstorm and a counterspell): the plan state and the plan step's menu.
- **Re-planning later in the turn:** a plan is made only at the first main-phase priority decision.
- **A reserved card cast and returned to hand keeps its plan** (the handle's old → new links) and is
  counted `dropped`, not `cast_*`; unmeasured.
- **Weight map** (`learn/weight_map.py`): the pointer units' categories "plan step" and "under a
  plan"; a probe for "a plan is in force".
- **`rmtrain` metrics:** the share of eligible turns with a plan; the mean `reserve_margin` of
  chosen mana-spending rows under a plan (`rmlearn/plans.py`).
- **Plan-step evaluation overhead** is unmeasured (one more evaluation per own turn; `bench` tier).
- **A reserving teacher** labelling plan steps (`python/teacher.py`; BC skips plan steps).
- **The control run:** the opened network without the rules (`runs/plan-input/control.pt`) was
  never trained, so a seeded run's gain is not separated from more training. No plan ablation was
  run on `plan-reserve-12h-2`.
- **`model.id_dropout` at 0.2–0.25,** judged on the held-out decks (`docs/rmtrain.md` §3).
- **`learn/open_vocab_acceptance.py full`** over the cards added since the open-vocabulary fixtures.
- **The exploiter's PPO is untuned** (`rmlearn/exploiter.py`, `docs/rmtrain.md` §7).
- **Weight edits never benchmarked** (`docs/weight_map.md` §9): `hold-release`; `src-p1`, `src-p2`,
  `src-m1`.
- **Sideboard guides not reviewed** (`docs/sideboard_guides.md`): the death_and_taxes, lands_top8,
  ur_tempo and maverick sections and uw_control's row against maverick.

## 3. Workbench

What is built: `docs/workbench.md`. Each tool below is one dockable tool of `tools/rmwork/`.

**Analysis tools.**

| Tool | Shows | Built on | Size |
|---|---|---|---|
| Knowledge | what the viewing seat knows or deduced: hand candidates, known library positions, cards seen | `k_*` tables | S |
| Teacher Disagreement | where the teacher's label differs from the model's choice, both π; a list that jumps into Replay | episode `teacher` labels, or `teacher.py` on a replay | S |
| Branch Explorer | another menu row played out K times by chosen agents; per-row win rate beside π | the log's prefix as `--actions`, agents | M |
| Blunder Finder | queries over many games (π(chosen) < 0.2 and \|ΔV\| > 0.3, …); results open in Replay | episodes, evaluations | M |
| Episode Browser: runs | the Episodes window (`docs/workbench.md` §5) across runs: a Run combo defaulting to the newest run, then "All runs"; a column and filter for the actor and the purpose (`selfplay`, `eval`, …) of a run's matches; a run's `bench/` and `metrics.jsonl` views; a sortable deck table and a deck-pair breakdown in its statistics; a persistent index for directories of several hundred thousand episodes; a key for the next / previous match | `runs/<run>` | S |
| Bench Matrix | win-rate heatmap per deck pair with intervals; a cell lists its games | `runs/<run>/bench` | S |
| Calibration | V against the result: reliability diagram by turn, deck, seat | episodes, evaluations | S |
| Training Curves | loss, entropy, value error, throughput over steps, checkpoints marked | `metrics.jsonl`, `evals.jsonl` | S |
| Confidence Timeline | H(π), max π and the μ / π gap as Value Graph series | evaluations | S |
| Card Statistics | per card: drawn, cast when castable, mean ΔV after casting, win rate when drawn | episodes, frames | M |
| Mulligan & Sideboard | keep rates by hand, results after a mulligan; swaps (`sb_explore` too) and later results | bo3 episodes | M |
| Raw Frame | the frame's RMSTATE tables with SCHEMA names and tags | decoder | S |
| Tokens: relation graph | the decision's relations drawn | `tokens_view` | S |
| Bookmarks & Notes | decisions marked with notes beside the game; list, jump, Markdown export | sidecar file | S |
| Game Compare | two games side by side, synchronised by turn | two loaded games | M |
| Belief Spread | V over hidden worlds consistent with the seat's knowledge (research) | the solver's worlds, §1.3's hidden worlds | L |

**Attribution.** Gradient methods with the in-network card ablations (identity alone, properties
alone): an export `attribute` method, a TorchScript export, an RMIP request kind (M–L; wanted only
if occlusion's cost is a problem). Pinning a unit across the game on the Value Graph. UI for the
second pass's group count and Shapley's k and M (constants in `attribution.h`). The State Tree's Impact column has no node for a
slot the tree does not show (a ledger slot, a delta row's `removed`).

**Evaluation.** A served policy's spec is read from the tables beside its export (`model_spec`), not
asked of the server: an export with no tables is taken as plain and a plan-spec one is then refused at
the handshake.

**Policy Compare.** The policy label lacks the model's file (two finals of one step share a label).
A `runs/latest/latest.json` with `hashes` instead of `manifest` is refused (`read_model_manifest`).
A policy's colour pinned across sessions.

**The plan input.** A re-plan toggle (a decision re-evaluated under another plan than the recorded
one). A count of turns, not plan steps, where the compared policies' plans differ. The outline of the
mana sources a plan needs.

**Simulate.** A per-game decision cap (a game that never ends holds its job). Per-game rows of a
bo3 match, Elo across simulations, a deck matrix. A paired interval for alternating seats.

**Smaller.** A double-faced card flipped on hover. New Game's knowledge level and scripted tier.
The result screen's big swings. Settings' engine flags and UI scale. The start page's newest five
runs with "All runs". The menu stubs (`App::not_built`): Edit → Copy Board, Copy Decision, Find in
Log…; Analysis → Batch Over Episodes…; Help → About Robomage….

## 4. An LLM seat over MCP

An LLM plays one seat against a learned policy through an MCP server, seeing what the human seat
sees (`src/cli/`: about 150–400 tokens a decision; `card`, `zone`, `know`, `log`, `board`; `z`
auto-pass), for interactive games and fixed-seed benchmarks. Nothing is started.

1. **A prompt sentinel** (`--human-sentinel`; `src/cli/human.cpp`, `src/cli_args.cpp`,
   `cli_print_help`): after each prompt `@@DECISION rows=0-4 kind=priority game=1 turn=3`, at the
   end `@@END result=B match=1-2`; a `cli` tier golden.
2. **The server** `tools/mcp_play/server.py`, stdlib only (newline-delimited JSON-RPC on stdio), one
   engine subprocess per game read up to the next sentinel. A result is the CLI text plus the menu
   as `[{row, text}]`, game, turn, lives, game over, the log's path; a re-prompt is a tool error.
   Opponents: the in-process agents (`nn:` needs `robomage_nn`), not the scripted agent.

   | Tool | Does |
   |---|---|
   | `new_game(deck, opp_deck, opponent, format, seed)` | starts the engine, returns the first decision |
   | `choose(row)` | answers; returns everything up to the next decision or the result |
   | `pass_turn(mine=false)` | `z` / `z mine` |
   | `look(what)` | `board`, `zone hand opp`, `card <name>`, `know`, `log 20`; no advance |
   | `concede(match=false)` | concedes the game or the match |
3. **Conciseness** (`--cli-compact`, measured on a real game first: 30–80k input tokens a game):
   shorter opponent rows, graveyards as a count and last cards, the full board every few decisions.
   The tool descriptions name the engine's deviations (the name-a-card set).
4. **A check:** a stdlib client against `explore`, bo1 and bo3, each log replaying to the same
   result (`cli` or `smoke` tier); an `nn:` case in the `actor` tier.
5. **Use:** `claude mcp add robomage -- python3 tools/mcp_play/server.py`; a benchmark scored like
   `rmtrain bench`; an API harness for many games (100–200 tool calls a game).

Open choices: who plays first (interactive, or an API harness for a benchmark); bo1 first, or bo3
with sideboarding from the start.

## 5. MTGO games in the workbench

A game the user played on Magic Online, read from the files the client writes and opened in Replay
like an engine game (re-evaluation, Attribution, the seat's knowledge). Nothing is built. The MTGO
process is never touched: no tool attaches to it or runs beside it.

**The source.** `mtgo.log` (under `%LOCALAPPDATA%\Apps\2.0\`, found by searching that tree) holds,
per game, in the order the client received them:

- **State snapshots** (`Game Play Status Update for Game ID: …`, JSON): per card its id, catalog id,
  zone, owner and controller; per player life, hand count and library count. The user's hand cards
  carry their catalog ids, the opponent's hand is a count.
- **The game log's lines** (the `GsMessageMessage` records of opcode `0x1103`; the same text as the
  `Match_GameLog_*.dat` files): both players' plays, casts with their targets and alternative costs,
  activations, triggers with their targets, attackers and blockers, reveals, discards, draws,
  mulligans, who plays first, the result. A card is written `@[Name@:<catalog id>,<card id>:@]`, the
  card id being the snapshots'.
- **The server's state messages** (opcode `0x122c`, one per snapshot, raw bytes): what the client
  renders from, decoded by `tools/mtgo_import/statemsg.py` (`docs/mtgo_log_format.md`): two streams
  of full states and deltas per game, each state the players' counts, the turn and phase, the prompt
  with its options, and per card its zone, tapped and attacking state, power and toughness and the
  actions offered on it.
- **The deck used** in each game (`Deck Used in Game ID: …`: catalog ids and quantities, main and
  sideboard).

The user's own messages to the server are logged by type only. In a sample session of ten league
games, eight have every card seen, and the user's whole list, in the vocab.

**The obstacle** is on this side: a replay is a decision log the engine re-executes
(`docs/workbench.md` §5), so an MTGO game opens only if the engine reproduces it.

**First target:** one short game of the sample, every card in the vocab: ten turns, 61 log lines,
127 snapshots. It has a mulligan to six with a card put on the bottom, a surveil from each player,
a fetch land's search and shuffle, Once Upon a Time cast free with its reveal, Wasteland twice,
Karakas returning a creature, a warp cast and its return trigger, an attack with an attack trigger,
and a concession. The items below are what reproducing it needs, in order.

1. **The log reader** (S): `tools/mtgo_import/` (Python, stdlib). `mtgo.log` split into one file
   per game: the snapshots, the log lines, the raw state messages (item 8), the deck used,
   the match the game belongs to and its number in it. Player names are replaced in every game
   file, by names of the same length so the raw messages keep their layout. Raw logs stay in the
   git-ignored `logs/mtgo/`; only anonymized game files a test reads are committed. Card names come from the log lines; a deck
   card never seen in a line needs catalog id → name (Scryfall's `mtgo_id`, cached beside
   `tools/scryfall/`). A check that every name is in the vocab (`src/card_vocab.h`), listing the
   rest: the coverage count over a directory of logs.
2. **The reconstruction** (M): from a whole game, what the engine must be set up with.
   - Seats: the player who played first is seat A (a game is converted alone, as a bo1).
   - The user's deck: the deck used. Its library order: each card id's first appearance in the
     user's hand, in snapshot order, is a draw; the opening seven, the mulligan's seven, the card
     put on the bottom and every later draw follow from the snapshots.
   - The opponent's deck: every card seen, each assigned to a draw no later than its first
     appearance, the rest of the sixty padded with vocab cards. The omniscient view of an imported
     game is therefore partly invented and is marked so in the log's header and in Replay.
   - Each shuffle's top cards (item 3): what that library gave up before its next shuffle. A
     search's choice and a surveil's or a scry's are in the snapshots when the user's (the card id
     moves), and in the log lines when the opponent's card becomes visible.
3. **Scripted randomness** (M): the engine's stacked libraries (`--library-a/-b`, `--no-shuffle`)
   fix the opening order only. A list of outcomes in the RMLOG header, each the next of its kind in
   the order the game asks for them, taken in place of the generator's result; no seed is searched
   for (a library has far more orders than there are seeds).
   - **A shuffle** names the cards it leaves on top, e.g. `shuffle B top "Brainstorm" "Thoughtseize"
     "Force of Will"`. `Orderer::shuffle_library` permutes with the game generator as it does now
     (later unscripted draws stay aligned, and the cards the line does not name keep that order),
     then moves a copy of each named card to positions 0, 1, 2, … and emits the same `obs_shuffle`.
     A mulligan's shuffle is one of these.
   - **A random pick** (a coin flip, a random discard) names its result.
   - The order is set at the shuffle, not between decisions: a shuffle and a draw can share one
     resolution, and a shuffle is the one moment a reorder breaks no seat's known positions
     (`--selfcheck-knowledge`). A revealed hand sets nothing: its cards are placed at the draws
     that brought them (item 2).
   - The next line's index is game state (in the snapshot); `--replay` reads the list back from the
     header. A named card absent from the library is fatal, naming the shuffle.
4. **The lockstep driver** (L): the engine run over `--machine` under `--closed-decklist` with
   item 2's setup, each decision answered from the recorded game, the RMLOG written as it goes.
   - A log line is an intent matched against the live menu, as a `--play` spec is
     (`src/agents/play_spec.h`): `casts X targeting Y` is the cast row and then the target row;
     `plays`, `activates an ability of` (the ability picked by its quoted text), `is being attacked
     by`, `blocks`, `mulligans`, `chooses to use`, `discards`, `has conceded`.
   - A priority decision no line answers is a pass: the user was not shown the window (MTGO's
     stops and yields) or passed.
   - A choice no line narrates is read from the next snapshots: the card a search took, the card
     put on the bottom, a surveil's or a scry's destination (card ids changing zone).
   - Where MTGO and the engine ask in a different order, or one asks what the other does not
     (auto-mana against MTGO's payment, a one-row decision the engine never asks, trigger order),
     the driver answers the engine's question from the same lines.
   - After each decision the engine's public state (life, zone counts, each zone's cards by name)
     is compared with the snapshot that follows the matched line; the first difference stops the
     run, naming the decision, the line and both states.
5. **Replay's mark** (S): an imported log's header says so (a `FLAGS` word), and Replay shows the
   omniscient and the opponent's views as partly invented.
6. **A check:** the first target's anonymized game file with its RMLOG under `tests/mtgo/`,
   a tier case converting it again to the same bytes and replaying it.
7. **Bo3 and sideboarding** (M): a match's games as one RMLOG: who plays first in games 2 and 3 as
   MTGO recorded it, each game's deck used as the sideboarding decisions' answer.
8. **The state messages in the driver** (M): the decoder exists (`docs/mtgo_log_format.md`); what
   is missing is its use: item 2's reconstruction reading tapped state, combat, the stack and the
   turn and phase from the states, item 4's driver matching the engine's menu against the actions
   MTGO offered at each prompt, and names for the property keys those need (about a hundred are
   unnamed; tapped, attacking and power / toughness are inferred, not verified).

Limits: a game converts only when all its seen cards are in the vocab and the engine's rules agree
with MTGO's through the whole game; every stop of item 4 is a difference to classify (an engine bug,
a `docs/rules_deviations.md` entry, or a driver gap). An ambiguity between the user's passing and
not being shown a window cannot be resolved from the log; both are a pass.

Rejected: attaching to the client ([MTGOSDK](https://github.com/videre-project/MTGOSDK) injects
code into the MTGO process; the client logs unrecognised assemblies as "possible bot code");
writing the seat's RMSTATE frames with no engine (a policy evaluates a decision's menu rows, which
only the engine produces); screenshots or video (the log holds more than the screen shows).

Open: how long MTGO keeps `mtgo.log` across sessions (unknown: copy it out after a session).
