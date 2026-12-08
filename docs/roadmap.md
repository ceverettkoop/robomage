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
| Episode Browser | a run's episodes (decks, seats, result, length, versions, actor), filters, statistics; a Run combo defaulting to the newest run, then "All runs"; a run's `bench/` and `metrics.jsonl` views | `runs/<run>` | M |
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
second pass's group count and Shapley's k and M (constants in `attribution.h`). The Tokens tool
shows nothing until one served evaluation has run. The State Tree's Impact column has no node for a
slot the tree does not show (a ledger slot, a delta row's `removed`). A seat's view at the other
seat's decision gets nothing.

**Evaluation.** A live Play game is re-evaluated only once opened in Replay. The evaluation cache's
key (`eval_cache`) omits the engine's identity. A re-evaluated series cannot be removed.

**Policy Compare.** The policy label lacks the model's file (two finals of one step share a label).
A `runs/latest/latest.json` with `hashes` instead of `manifest` is refused (`read_model_manifest`).
Removing a series; a policy's colour pinned across sessions.

**The plan input.** Re-evaluation with the recorded plan: the Replay evaluator featurizes without
plans, so Policy Compare, Attribution and Tokens refuse plan-spec policies; needs `featurize_seat`
with a `PlanState` per seat through `replay_evaluator`, its LRU and Attribution's perturbations.
Then: Policy Compare on plan steps, a count of turns where plans differ, a re-plan toggle. The
outline of the mana sources a plan needs. Model's Read's plan hint in Play.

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
