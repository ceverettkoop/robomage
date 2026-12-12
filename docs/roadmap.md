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
like an engine game (re-evaluation, Attribution, the seat's knowledge). The importer
(`tools/mtgo_import/`, its README) converts a single game to an RMLOG the engine replays; what
follows is what it does not do yet. The MTGO process is never touched: no tool attaches to it or
runs beside it.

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

**Built:** the log reader and its anonymized game files, the reconstruction of a game's setup (both
decks in draw order, each shuffle's top cards), scripted random outcomes (`--random-script`,
`docs/game_running.md`), the state-message decoder and the lockstep driver
(`tools/mtgo_import/drive.py`: every engine decision answered from the record, the engine's public
state compared with MTGO's snapshots as it goes). The first target game (`tests/mtgo/`) converts and
replays, as do five more of the sample's eight convertible games. A replay is a decision log the
engine re-executes (`docs/workbench.md` §5), so a game opens only if the engine reproduces it.

1. **Mana payment from the record** (M, engine): the driver runs under auto-mana, whose choice of
   lands can differ from the player's (CR 601.2g–h) and leave a land the record then uses tapped
   (one sample game stops there). Imported games keep auto-mana, as every trained network's menus
   are auto-mana's (`--no-auto-mana` would add mana rows and payment decisions self-play never
   shows). So the auto-payer's sources are scripted as shuffles are: entries in the RMLOG header
   (`pay B "Underground Sea" "Swamp"`) it takes in place of its own choice when they can pay. The
   state messages say which lands are tapped after a payment, not which paid it.
2. **An optional mill asks** (S, engine): `DB$ Mill | Optional$ True` (a Moloid token's trigger)
   mills without asking; CR 603.5 has the player choose as it resolves. `effect_mill.cpp` does not
   read `optional_choice`, and `--parse-report` does not flag it. One sample game stops there.
3. **Deck names** (S): an imported log names its decks `temp/mtgo_<id>_a` / `_b`. (The mark,
   `--imported`, is built: `docs/game_running.md`, `docs/workbench.md` §5.)
4. **Bo3 and sideboarding** (M): a match's games as one RMLOG: who plays first in games 2 and 3 as
   MTGO recorded it, each game's deck used as the sideboarding decisions' answer.
5. **Random picks** (S): a third scripted outcome kind beside the shuffle and the random order, for a
   random discard or reveal (`effect_discard.cpp`, `effect_reveal.cpp`, `effect_choose_card.cpp`).
   No sample game needs it.
6. **An unrecorded bottom order** (S): the cards a dig puts on the bottom in a random order
   (Once Upon a Time) follow the generator; a game that draws them again diverges.
7. **One shuffle per search** (S, engine): a search that finds several cards shuffles after each
   one; CR 701.23 has one search and one shuffle. Unverified against a sample game.
8. **The gate** (S): `tools/mtgo_import/check.py` (the reader, the reconstruction, the driver on the
   fixture: same RMLOG bytes, replay, result) is run by hand; make it a tier case.
9. **Text lines the reader does not parse** (S): about 3% of a wider sample's lines (search and
   cycling reveals, scry, prevented damage, "couldn't put a triggered ability on the stack", a loss
   on the match clock, which the engine has no equal of).
10. **More of the state messages** (M): the driver reads the turn and phase, tapped state and power /
   toughness (inferred keys, compared as soft differences); about a hundred property keys are
   unnamed, among them the stack's order and damage assignment. The anonymizer alters a byte of
   some state strings' pseudonyms.
11. **Cards** (L): a match recorded only as a `Match_GameLog_*.dat` cannot be reconstructed (no
   snapshots, no deck); with its `mtgo.log`, two further sample matches need 35 cards the vocab
   lacks (Martyr of Sands, Psychic Frog, Ketramose, an Eldrazi list; `tools/onboard/`), and two
   sample games need Staff of the Storyteller.

**The opponent's hidden cards** are inferred (`tools/mtgo_import/README.md`): its seen cards pooled
over the match and placed in the hand slots the record allows (`certain` where one card fits,
`assigned` otherwise: timing rarely forces a slot, so a game has 0 to 2 certain ones), the unseen
slots filled from the local decklist that best matches the pooled cards (`list`), and the counts of
each kind in the opponent's hand written per decision beside the RMLOG (`<stem>.provenance.json`).
A game whose opponent matches no list above the threshold writes no RMLOG until the user names one
(`--opp-deck`). What remains:

12. **The user's frames depend on the fill** (M, engine): two fills of one game give the user's seat
    different frames beyond `header.decision` (which counts the opponent's extra priority
    decisions). Auto-mana picks the opponent's lands to tap from its hand's color demand, so
    `object.tapped` and `player.potential_*` differ; and a target menu's row order follows entity
    order, which follows the opponent's deck file. Scripted payment sources (item 1) remove the
    first; the second is a menu order to make canonical (training scores each row on its own, so
    neither changes a label).
13. **A revealed opponent hand** has no example in the sample: the rule pinning the hand's slots at
    a reveal is covered by synthetic tests only.
14. **Sideboard outs** come from the sideboard guide where the matchup has one; no sample matchup
    does, so what left for a sided-in card is the unseen card of its kind with the most copies.

Deferred, perhaps for good: a hand consistent with the play. A list card is placed without regard to
what the opponent did (a land in hand through a missed land drop, a free counterspell while a spell
resolved); excluding such hands, or sampling fills weighted by the policy's probability of the
recorded actions, is not planned.

Limits: a game converts only when all its seen cards are in the vocab and the engine's rules agree
with MTGO's through the whole game; every stop of item 4 is a difference to classify (an engine bug,
a `docs/rules_deviations.md` entry, or a driver gap). An ambiguity between the user's passing and
not being shown a window cannot be resolved from the log; both are a pass.

Rejected: attaching to the client ([MTGOSDK](https://github.com/videre-project/MTGOSDK) injects
code into the MTGO process; the client logs unrecognised assemblies as "possible bot code");
writing the seat's RMSTATE frames with no engine (a policy evaluates a decision's menu rows, which
only the engine produces); screenshots or video (the log holds more than the screen shows).

Open: how long MTGO keeps `mtgo.log` across sessions (unknown: copy it out after a session).
