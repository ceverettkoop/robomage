# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Code Style

- Don't put new functions in main.cpp
- Don't edit my comments for spelling or punctuation. Only change them if something substantive changed.
- Do not include in comments explanations of how things were previously prior to a change. Document only how code currently behaves.
- Avoid inline logic for anything that will be repeated; write new functions that are reusable
- Declare local functions as private in the class, if the header contains a single class/struct, if header does not contain a class, write them as static functions in global namespace C-style.
- Iterate through mEntities when possible (working within a system class), rather than iterating through all entities
  Never scan entity ids. Free code with no system's set in reach (SVar evaluation, replacement
  dispatch, the observation serializer) walks `zoned_entities()` (`src/queries/zones.h`), the
  systems' shared `{Zone}` set; players are reached through `cur_game`'s player entities.
- Try to consolidate iterations through entities within a function, rather than iterating through many times
- Shared entity queries live in `src/queries/`, one header per concern (list under Key files);
  include the specific header you use.
- To find battlefield permanents, use the shared accessors in `src/queries/battlefield.h` — the
  `is_battlefield_permanent(entity, ctrl)` predicate as a loop guard / single-entity check,
  or `battlefield_permanents(mEntities, ctrl)` for the whole list — instead of open-coding
  the `Permanent` + `Zone` + `BATTLEFIELD` (+ controller) scan inline. These bake in the rule
  that a phased-out permanent is treated as though it doesn't exist (CR 702.26b), so do **not**
  add your own `is_phased_out` check at the call site. The only code that reads
  `Permanent::is_phased_out` directly is the phasing subsystem itself (the untap-step
  phase-in/skip in `classes/game.cpp`), the phase-out setter in `effects/effect_phases.cpp`,
  and the observation serializer — the state-format encoder `state_format/encode.cpp` — which
  deliberately includes phased-out permanents, flagged.
  Add similar shared accessors (in the `src/queries/` header for their concern) when a new
  entity-scan pattern starts repeating.
- Static (local) functions should be forward declared at top of source file for clarity
- C++17 with exceptions disabled (`-fno-exceptions`; only the libtorch actor TUs in `src/actor/` enable them)
- The kept Python (`python/`: the RMSTATE agent driver, the scripted agent, the decoder, the corpus
  recorder and their checks) is **stdlib only**; run it with `python3`, no venv. Flags use one
  vocabulary: `--format bo1|bo3` (driver), a seat's deck `--deck-a` / `--deck-b`, a seat's agent
  `--player-a` / `--player-b` (driver) or `--agent-a` / `--agent-b` (the engine's in-process
  agents).
- Uses clang-format configuration in `.clang-format`
- DO NOT MODIFY CARD SCRIPTS
- When given a long list of tasks or bugs to fix, do them one at a time (unless it is sensible to batch some)
  and use subagents for each one. Instruct the subagents to not spawn additional agents. 

## Project Overview

Robomage is a C++ implementation of a Magic: The Gathering game engine using an Entity Component System (ECS) architecture.

**Scope: two-player games only.** The engine simulates exactly one 1-v-1 matchup (Player A vs
Player B). Multiplayer rules (CR 800+: 3+ players, range of influence, "each opponent" over
several opponents, …) are out of scope — implement card effects for the two-player case and add
no multiplayer-only machinery.

Every game decision logged as an integer. Games can be replayed deterministically when provided with the correct seed.

Players and agents drive the engine through its in-process agents (`--agent-a/-b`, `--play`), its
C++ CLI (human seats: `--player A --agent-b explore`, or hotseat by default; it renders only the
seat's decoded frames, `src/cli/`), or the machine protocol (`--machine`): **RMSTATE**, an exhaustive
binary game state per viewer with hidden information withheld (`docs/state_format.md`), each
seat's frames carrying the C++ knowledge sidecar's tables (perfect recall and sound deduction,
`docs/knowledge_store.md`). The small Python side (`python/`) is the rule-based scripted agent
and its driver over that protocol, used for agent games and to record the replay corpus.

Learned policies are trained by `learn/rmtrain` (R-NaD, `docs/rmtrain.md`) on the featurizer
(`docs/featurizer.md`) and the continuous actor (`docs/actor.md`); open plans are the `docs/*_plan.md`
files. The earlier RL stack (PPO/AlphaZero training, the float state vector, the TUI/GUI) is archived on
branch `archive/rl-stack` (tip `cf7f97f`).

## Rules Reference (authoritative)

The official **MTG Comprehensive Rules** are checked in at
[`docs/mtg_comprehensive_rules.txt`](docs/mtg_comprehensive_rules.txt) (navigation guide:
[`docs/mtg_comprehensive_rules.md`](docs/mtg_comprehensive_rules.md)). **Consult them whenever you
implement or test a mechanic** — they define correct behavior independent of the engine's current
state. `grep` the numbered rule rather than reading the 9k-line file (e.g.
`grep -nE "^509\." docs/mtg_comprehensive_rules.txt`; 702 keywords, 704 SBAs, 613 layers).
Known deviations and gaps are listed in [`docs/rules_deviations.md`](docs/rules_deviations.md);
update it when you knowingly deviate or leave a rules gap.

## Build Commands

Card scripts are not tracked; `make` provisions them (`python3 tools/forge_fetch/provision_decks.py`,
network) whenever the stamp `bin/resources/.provisioned` is older than `src/card_vocab.h`, `FORGE_PIN`,
the script or a provisioned deck; `make NO_PROVISION=1` skips it (the SessionStart hook and CI run
the script themselves, which writes the stamp).

- `make` — debug build (`-ggdb`, warnings, `-D_GLIBCXX_ASSERTIONS`, no `-O2`) of the four
  binaries: `bin/debug/robomage` (the engine), `bin/debug/rmknow` (the knowledge sidecar over a
  recorded stream), `bin/debug/rmfeat` (the featurizer over a recorded stream: FEATURE_SPEC, the
  card tables, tensors, learner targets) and `bin/debug/robomage_check` (the test gate)
- `make BUILD=RELEASE` — the same into `bin/release/` (`-O2 -flto -march=native`; separate obj/bin
  trees per config, so switching `BUILD` never needs `make clean`)
- `make pgo` — `bin/pgo/robomage` alone: the release flags with a profile (`-fprofile-use`), from an
  instrumented build playing explore bo3 games with the featurizer on (~10–15% faster; `docs/ci.md`
  throughput reference)
- `make check` — build, then `bin/debug/robomage_check` (every tier; below and `docs/ci.md`)
- `make regen` — provision, build, then `python3 python/record_corpus.py`: re-record the replay
  corpus after an intentional behavior change
- `make refetch` — delete the local card/token scripts, re-provision them at the pinned Forge
  commit and run `make check` without re-recording (detects upstream script drift)
- `make rmembed` — `bin/<config>/rmembed`, the oracle-text table's generator (libtorch, C++20; found
  like `make actor`, `LIBTORCH_DIR=…`); not part of plain `make`
- `make text-table` — check `bin/resources/embeddings/oracle_text.rmtb` against the vocab and
  `tools/embed/MODEL_PIN` (`robomage --text-table-check`); when rows are stale, fetch the pinned
  model (`tools/embed/fetch_model.py`, network) and regenerate only those rows with `rmembed`
  (`docs/featurizer.md` §5). Part of `all`: a current committed table needs no network or libtorch
- `make registry` — append to the layout registry `src/featurize/registry.json` every entry the
  engine's schema and whole-vocab card tables need that it lacks (new enum values, columns, slots,
  token / relation types, ability keys; never moving one; past a capacity it fails: a layout bump),
  then rebuild (`docs/featurizer.md` §6.1), and rewrite the card digest `src/featurize/card_digest.json`
  (per card a hash of its table rows, §6.2). Run it after adding a mechanic, keyword, column or card,
  or after a change to how a known card parses (the `vocab` tier fails while either file is stale;
  the digest's diff names the cards whose inputs changed) and commit both
- `make actor` — `bin/<config>/robomage_nn`: the engine plus the libtorch TUs of `src/actor/`
  (exceptions on, C++20), which add the `nn:<model>` and `nn:remote:<socket>` agents
  (`docs/featurizer.md` §6), and `bin/<config>/rmserve`, the reference inference server
  (`docs/inference_protocol.md`). Needs a torch importable by `python3`, or `LIBTORCH_DIR=…`; not
  part of plain `make`
- `make workbench` — `bin/<config>/rmwork`, the workbench GUI (`docs/workbench_plan.md`): Dear ImGui
  and ImPlot (`third_party/`) on GLFW and OpenGL 3 (`pkg-config glfw3`), no engine TU; not part of
  plain `make`. `rmwork --selftest` and `--selftest-data` run headless; `--screenshot FILE.png` (under
  `xvfb-run -a -s "-screen 0 1600x1000x24"` without a display) renders and writes a PNG (with `--open
  LOG --decision N --view a|b|omni`, `--plan-step K` (the decision of the match's K-th plan step), `--episode`, `--run DIR`, `--open-picker`, `--game-combo`, `--tool
  NAME`, `--choices-hover N`, `--tree-expand`, `--open-zone SEAT:ZONE`, Attribution's `--explain`, `--attr-target
  v|tv|logp|margin`, `--attr-level state|tensors`, `--attr-expand TEXT|TEXT`, `--tokens-type NAME`, Policy Compare's
  `--compare-ref NAME`, `--compare-metric kl|tv`, `--compare-argmax-only`, `--compare-add MODEL|MODEL` (served, the replay
  re-evaluated with them), `--compare-picker` and `--compare-report` (the comparison printed when the window closes): once
  the game is loaded; Play:
  `--new-game "opp=explore,deck=league/burn,opp-deck=league/bug,seed=3"` with `--play-decisions N`,
  `--play-until stack|combat|attack|block|damage|sideboard|target|mana|pick|mulligan|bottom|mode|x|order|name|discard|`
  `sacrifice|return|legend|unless|choice|cost|priority|end` or `--game-over` (a seeded random row
  at each of your decisions), `--play-setup "--hand-a;Lightning Bolt;--battlefield-b;Grizzly Bears"` (a sculpted
  game, the engine's setup flags; `--agent-b;first` makes the opponent attack with everything and block the first
  attacker) with `--play-rows R,R,…` (your first decisions' rows), `--table-pick NAME` (a card's popup of rows),
  `--table-hover-card NAME` (a card hovered: what a click does),
  `--table-plan "Goblin Guide>Kaito,Swiftspear>?"` (a combat declaration planned on the Table; at the London
  mulligan's bottom pick or a discard of several cards the hand cards, `"Skewer,Mountain"`), `--picker-filter TEXT`
  (the card picker's and the choice panel's filter) and `--picker-list` (the card picker's list view), `--sideboard-plan guide|+CARD;-CARD`, and `--open-new-game`; Simulate (no human seat):
  `--simulate "a=model,model-a=runs/latest/policy.ts.pt,b=scripted,deck-a=league/burn,deck-b=league/bug,matches=8,alternate=on,jobs=4"`
  (also `server-a/-b=SOCKET`, `argmax-a/-b=on`, `temp-a/-b=T`, `format=bo1|bo3`, `seed=N`, `auto-mana=on|off`; a
  screenshot waits for the batch: one match opens in Replay, several in the Simulations window),
  `--open-simulate` (the dialog), `--open-simulation DIR` (a past batch); the start page shows when no flag opens or names something, `--start-page` forces it;
  set `$XDG_DATA_HOME` to keep a screenshot's games and simulations out of `~/.local/share`; card
  images: `--card-faces images|text`, `--printings-card NAME`; `python3 tools/scryfall/fetch_images.py`
  fills the image cache, without which cards are drawn as text)
- `make clean`

**Which binary the tooling runs is independent of which one you just built.** The gate
(`robomage_check`) runs the engine beside it (`bin/<config>/robomage`), so `make check` tests the
debug build and `bin/release/robomage_check` the release one; `python/rm_driver.py` and
`python/record_corpus.py` default to `bin/debug/robomage`; `ROBOMAGE_BUILD=release` moves the
driver onto `bin/release/robomage`, and `--binary <path>` overrides one invocation of any of them.

**There is no codegen.** The data files the engine reads (decks, card scripts, the text table) are
read directly at run time.

## Long-running commands (Claude)

When Claude runs a long command (build, gate, fuzz, bench) it must run it **in the
background** and make the live output inspectable by the user:

- Always state the task's output-file path in chat when launching it, so the user can
  `tail -f` it while it runs. (No symlinks or other indirection — just the path.)

## Testing guidelines

- **The standard gate is `make check`**: the build, then every tier of the C++ gate
  `bin/debug/robomage_check` (it runs engine subprocesses in parallel and links no engine TU). When
  working through a task's stages, Claude runs `make check` locally and has it green before each
  stage's commit (no training run may be active: the gate builds and runs the debug engine only, but
  it competes for the CPU). GitHub CI runs exactly the same gate on pushes to `main` and pull
  requests; it is the fallback only when the user says "commit and push" and `make check` has not
  been run locally for those changes — then push without running it and let CI check. Tiers, in
  order (`--tier a,b` runs a subset;
  details, runtimes and reproducing a CI failure in [`docs/ci.md`](docs/ci.md)):

  | Tier | Checks |
  |---|---|
  | `vocab` | `--check-decks`: every top-level / `league/` deck card loads and is in the vocab; the text tokenizer against `tests/embed/tokens_golden.jsonl` (when the model's vocab is cached); the layout registry `src/featurize/registry.json` current, compiled in and append-only against HEAD (`rmfeat --registry-check`); the card digest `src/featurize/card_digest.json` (every card's table rows as recorded, the table drift report: `rmfeat --digest-check`); the parse report over the vocab (`--parse-report @vocab`) against `tests/parse_report/vocab.json` (`--record` rewrites it); `tools/onboard/onboard.py check` over the candidate decks (a stale status file warns) |
  | `concede` | the `-2` / `-3` concession sentinels over RMSTATE sessions and at parked queries; results and `--replay` |
  | `scenarios` | every rules-regression scenario (`tests/scenarios/*.json`) |
  | `cli` | the human CLI's golden transcripts: each scripted stdin session (`tests/cli/<name>.json`), stdout byte-identical to `<name>.out` |
  | `replay` | each corpus decision log (`tests/corpus/<name>.rmlog`) replayed, output byte-identical to `<name>.replay` |
  | `state` | the state format's self-checks over the replayed corpus, explore fuzz games and the scenarios; re-encoding, decoder refusals, stream sessions vs dumps, name-a-card menus, include isolation |
  | `featurize` | the card tables and FEATURE_SPEC from `--cards-frame`, exported and read back; the corpus's and explore games' dumps featurized (deterministic, shapes and indices against the spec, row-order invariance, the actor entry point's refusal, learner targets); the layout registry's append-only property (a card and a keyword appended, an enum reordered: the same layout and tensors; capacities refused); `--selfcheck-featurize`; `rmfeat` vs in-process; the plan input (`--feature-plan`, `rmfeat --plan`: off byte-identical, the plan
token while a plan is in force, its ends, plan steps, candidates, reserve margins on sculpted games); `python/pycheck.py` on the files; the open-vocabulary fixtures' gate sources featurized to their recorded inputs (`tests/open_vocab/inputs.json`, `pycheck.py --part open_vocab`); Attribution's perturbations (`rmfeat --perturb --check` on an explore game's dump, every third frame of each seat: the empty change byte-identical, every change within the spec's shapes and indices, removed tokens' relations gone and the rest renumbered, every unit naming a row of the seat's frame; the `mean` and `resample` baselines over `--slot-stats`) |
  | `traj` | the trajectory writer (`--trajectory-out`, `docs/trajectory_format.md`): in-process runs (bo1 with the omniscient part, bo3, concessions, a capped seat-A-only run) and their `--replay`: identical episodes, the replies the decision log's, tensors those of the dump's frames featurized, μ a distribution with mass at the reply, one episode per game with the `GAME_RESULT` footers; `python/rmtraj.py` vs the C++ reader; a `rm_driver.py --rmlog-dir` scripted match re-featurized; the teacher channel (`--teacher-a/-b`, `python/teacher.py`): at `--teacher-mix 1` the decisions are `rm_driver.py` scripted:hard's and the teacher's stream is the `--machine` stream byte for byte, at mix 0 the decision log is unchanged, at mix 0.5 the coin, the μ mixture and the replay; the labels `teacher.py`'s on the recorded streams; broken teachers fatal; the plan input (`--feature-plan`): explore games writing version 4 episodes with no plan step, replayed identically and read by `rmtraj.py`, a log with a `PLAN` annotation added replaying as before and refused by a `--replay --feature-plan` |
  | `actorloop` | the continuous actor (`--actor`, `docs/actor.md`): six matches of a two-entry schedule (bo1 swapping sides, bo3 swapping decks), the status and results files against the episodes' footers, every match's decision log replayed alone to the same episodes, a rerun with the same run seed and actor id writing the same logs; the per-game cap (end reason `cap`, the actor goes on); a taught entry over three matches, labels a fresh `teacher.py`'s on each replay; a schedule rewritten mid-run picked up at the next match, then SIGTERM mid-match: exit 0, `QUIT` in the log, no partial episode; sideboard exploration (`sb_explore` for every agent at p 1): μ = `q` recomputed from replayed frames, the results lines' `sb`, swap counts covering 0–10, card weights moving the frequencies, replays and reruns identical, p 0 changing nothing, the schedule's refusals |
  | `actor` | the policy projection's (`thresh=` / `disc=`) unit checks; then opt-in (`bin/<config>/robomage_nn` and `$ROBOMAGE_TORCH_PYTHON`, else skipped): the reference policy (`tools/nn/`) built; the checkpoint migration's acceptance (`learn/open_vocab_acceptance.py gate`: S0's fixture checkpoints migrated, against S0's outputs; skipped without the originals under `runs/`); `nn:` vs explore bo3 matches (one under `temp=0.02:thresh=0.03:disc=16`, its behaviour distributions checked), `.pt2` and TorchScript playing the same argmax match, exact re-featurization of a `--replay`, the three exports' agreement, `nn:` trajectories against `dump=` / `evals=`; `nn:remote:` through `rmserve` (concurrent actors, batches across clients) and through `tools/nn/serve_check.py` playing the in-process games, evaluations within 1e-5, handshake refusals, a killed server failing the actor; `robomage_nn --actor` reloading a replaced `nn:<model>` between matches; a continuous `--actor` smoke run (the random-initialised reference policy on both seats, one taught at mix 0.5, bo3: μ, labels, status and results checked, every match replayed to the same episodes); `nn:` self-play with `sb_explore` at p 0.5 (exploring steps' μ = `q` with the evaluation kept, other steps' μ = π); the recent-event history case (`--feature-history 32`, the reference policy over `rmfeat --history` tables): an `nn:` self-play bo3 match, exact re-featurization of its `--replay` with history tokens, its episodes and a `--replay --trajectory-out` the same, `--selfcheck-featurize` clean over the replay, exports refused across the option (`spec_hash`); the plan input case (`--feature-plan`, the reference policy over `rmfeat --plan` tables): an `nn:` self-play bo3 making plans, its `PLAN` annotations, episodes' plan steps (μ, rows, `plan_card`), trace, narrative and `NN-STATS` counts agreeing, a rerun the same log, a plain `--replay` the same match, a `--replay --feature-plan` the same episodes, `rmfeat --plan-policy log:` re-featurizing it exactly, `rmtraj.py` reading the plan steps, `nn:remote:` through `rmserve` the same argmax match, exports refused across the option, `--actor --feature-plan` results counters summing to the plans, a plan ended at a game's end |
  | `workbench` | opt-in (`bin/<config>/rmwork`, `make workbench`, else skipped): `rmwork --selftest` (headless: every preset in both modes docked as the preset says, each mode keeping its layout, the settings file round trip, the key bindings, every UI font and the bars at 11 and 20 px, every colour theme and its contrast, named layouts, key rebinding, the later stages' settings, the card images on a synthetic cache); `rmwork --selftest-data --engine <engine>` (Replay's data on corpus logs and a bo3 match the engine replays: decision counts, every viewer's frames decoding, bo3 games and sideboarding, the narrative and each seat's own log, the replay cache, episodes joined, navigation, the error paths; the Table and the other tools against every frame in every view, nothing shown that the view cannot see; the evaluations' tools on the bo3 match's episodes with evaluations added; the match index cached beside the dump; Play: the engine's arguments per opponent, games against explore, random and the scripted agent played to their end through the session, only the human seat's frames kept, the stops, F2 and F6 (on recorded frames and live), targets and mana payment answered by clicks on the Table (sculpted games, and in Replay none), concessions, a bo3 sideboarded through the Sideboard tool (the guide's plan, a planned swap sent, a menu mismatch stopped), the decision log in Replay against the seat's frames, the engine's failures; the Table drawn with images from a synthetic cache); Attribution (`docs/workbench_plan.md` §2.8) with a stand-in RMIP server: units' evaluations, the cache, the Table layer, links, the State Tree's impact, the Tokens tool's heat, cancel, Shapley, a live Play decision explained and found again in Replay; Policy Compare (§2.10) with the stand-in server: no policy and one, three re-evaluated policies' KL, TV and argmax at every decision against the merged records, the agreement, the ranked list and its jump, a row's link, every view, two catalog checkpoints brought in (served, re-evaluated, the newest the reference); opt-in as `actor` (`robomage_nn`, `$ROBOMAGE_TORCH_PYTHON`), `rmwork --selftest-evals <reference policy>` (an `nn:` self-play bo3's real evaluations through the same tools: every decision evaluated, π a distribution; Attribution through rmserve, its cost printed; Policy Compare: the reference policy served twice agreeing everywhere, KL 0; Simulate's matches of the reference policy against itself and the scripted agent); Simulate (§2.9) in all three: the settings, arguments, judging, tally and summary units, the dialog and window, explore / random / scripted matches and an alternating batch whose results equal the engine's `--replay` of each log, a stand-in engine's failure and a cancel mid-batch, a match opened in Replay; `tools/scryfall/fetch_images.py --selftest` (the printing rule on canned Scryfall JSON, a token's printing from its maker's token set first) |
  | `knowledge` | `rmknow --selftest` / `--exactness`, soundness under `--selfcheck-knowledge`, isolation and truth |
  | `fuzz` | C++ explore vs explore over the playable decks' matchups (the pool `league/`) (bo1, plus bo3 `explore:patient` and bo1 `--no-auto-mana`); draws are findings; then each fixture deck (`decks/tests/mech_*.dk`) against itself under `--coverage`: a key of its `.expect` with no hits is an error (summed counts `ci_out/coverage/<stem>.txt`; `docs/ci.md`) |
  | `bench` | per-decision cost of a fixed explore workload by stage: engine alone, + frames, + knowledge, + featurizer, and (opt-in, as `actor`) evaluation in process and through `rmserve` (no threshold) |
  | `smoke` | scripted hard vs hard through `python/rm_driver.py`, and `python/pycheck.py` (incl. `python/rmtb.py` on C++-written RMTB samples, the sideboard guides and `scripted:hard+sb` bo3 matches at their targets) |

- Non fatal errors are not acceptable
- Draws are not acceptable, outside of exceedingly rare cases, and require review
  - Deck onboarding's stage 9 (`onboard.py checks`) fails on any draw in its fuzz campaign;
    `--reviewed-draw fuzz_<deck>__<opp>_g<i>` names one reviewed as the rules' outcome (CR 104.4a,
    both players losing at once), which the status file records under `draws_reviewed`.
    `ROBOMAGE_BUILD=release` runs the stage on `bin/release/robomage` and `bin/release/robomage_check`
    (its `make check` with `BUILD=RELEASE`).
- Do not attempt to test cards that are not already in `src/card_vocab.h`. Cards absent from the card vocab are considered unimplemented.
- **Agent games** (the quick check of a new build): `python3 python/rm_driver.py --player-a
  scripted --player-b explore --deck-a league/bug --deck-b league/burn --format bo1 --games N`
  (bo3 by default; game i uses seed `--seed`+i; `--verbose` per-decision narrative + menu, `--out
  FILE`, `--quiet`, `--max-decisions N`, `--timing`, `--rmlog-dir DIR` (keep every game's decision
  log); `--help` lists all). Agents: `scripted` (= the
  **hard** tier: smart mulligan, combat simulation, combo lines), `scripted:hard+sb` (hard,
  sideboarding per the league guides, `docs/sideboard_guides.md`), `scripted:easy` / `greedy` /
  `random`, `explore` / `explore:patient` (coverage fuzzer; big-mana mode), `first` (= `auto`),
  `actions:<ints>`. Choose `--deck-a/-b` that exercise what you changed (decks relative to
  `bin/resources/decks/`). Details: [`docs/game_running.md`](docs/game_running.md).
  - **Fuzz campaign** (any draw is a finding): `bin/debug/robomage_check --tier fuzz --matchups
    all --fuzz-games 100 [--mode explore:patient] [--seed N]` (the engine's C++ explore agents;
    transcripts and draw logs under `ci_out/`); one deck against every playable deck in every leg:
    `--matchups candidates/<stem>:*` (the onboarding campaign)
  - **Engine throughput:** `bin/release/robomage_check --tier bench`

### Testing card behavior: the engine's own harness

The engine itself sculpts and scripts a game. Run it from `bin/` (`cd bin && ./debug/robomage
…`) with `--narrative --trace-decisions` (the perfect-information game log, plus every decision's
board, pending decision, numbered menu and the choice made, as the CLI renders the deciding seat's
frame: `| ` lines),
the test-setup presets and `--play`; `--help` lists every flag (zone presets
`--battlefield/face-down/graveyard/exile/sideboard-a/-b`, `--life-a/-b`, `--game-seed`, `--max-decisions`,
`--decision-log`, …).

- **Format:** one game by default; `--bo3` plays a match with sideboarding. Cap the run with
  `--max-decisions N` (it stops before decision N+1 with a `MAX_DECISIONS:` line, exit 0).
- **Seed:** `--game-seed N` is the game the driver and the scenario files call seed N (the engine
  seed derived from it, and the in-process agents' generator seeded with N); `--seed` sets the
  raw engine seed instead.
- **Setting up cards:** `--hand-a/-b` + `--library-a/-b` build a stacked deck (hand first; padded
  to 15 cards with its last card). `--battlefield-a/-b` permanents start in play without summoning
  sickness. `--face-down-a/-b` cards start there the same way, face down (2/2 with no text, CR
  708.2a). Otherwise `--deck-a/-b <stem>` (relative to `bin/resources/decks/`; default `delver`).
- **Shuffling:** libraries shuffle with the seeded RNG unless `--no-shuffle` (deck-file order =
  draw order; first 7 = opening hand). Any `--hand-a/-b` implies `--no-shuffle` for both seats.
- **No commas in card names.** List flags (`--play`, `--hand-*`, `--library-*`, zone presets)
  split on commas; card lookup strips punctuation, so write `Thalia Guardian of Thraben` (in
  `--play`, a unique comma-free substring such as `cast:thalia`). Apostrophes are optional.
- **Who decides:** `--play` (semantic specs; preferred) or `--actions` (positional indices;
  fragile) is ONE global script for both seats. It makes every decision until it runs out; then
  each seat's `--agent-a/-b` agent decides (default `first` = action 0, so the game
  auto-advances; e.g. `explore`). Agent specs: `first` (`auto`), `random`, `explore`,
  `explore:patient`, `actions:<i,i,…>`, `play:<specs>` (`src/agents/agent.h`), and in
  `robomage_nn` only `nn:<model>[:temp=<t>][:thresh=<p>][:disc=<n>][:argmax]` (a learned policy, `src/actor/nn_agent.h`)
  and `nn:remote:<socket>[:…]` (the same, evaluated by an inference server such as `rmserve`).
  **Claude cannot play a seat interactively** (no TTY; a seat without `--play`, `--actions` or an
  agent reads the RMSTATE stream on stdin) — use `--play`. A `--play` run prints `resolved --actions: …` for exact
  replay (and `SCRIPT INCOMPLETE: …` when specs were left unapplied); keep `--game-seed` fixed while
  extending a line.

**`--play` grammar** (the C++ resolver `src/agents/play_spec.{h,cpp}`; full list in its header).
Each spec is resolved against *that* decision's live menu by intent, so it survives menu
reordering; an unmatched or ambiguous spec **fails loudly with the legal menu** (`FATAL: --play: …`).

| Spec | Meaning |
|---|---|
| `A:<spec>` / `B:<spec>` | seat key (see below) |
| `pass` | pass priority / take the first choice |
| `keep` / `mulligan` | opening mulligan decision |
| `cast:<card>` · `play:<card>` / `land:<card>` | cast a spell / play a land |
| `morph:<card>` | cast it face down |
| `activate:<card>[@own/opp]` | activate a permanent's ability |
| `target:<card>[@own/opp]` / `target:<text>` | choose a target (card, or player/mode by description) |
| `divide:<card>[@own/opp]` / `divide:<text>` | give that target one more point of the divided damage |
| `attack:<card>` / `attack:done` · `block:<card>` / `block:done` | declare / confirm attackers, blockers |
| `mana:<w/u/b/r/g/c>` / `tap:<land>` | tap for mana |
| `search:<card>` / `search:fail` · `top:` · `bottom:` · `dig:<card>` | library search / top / bottom / dig pick |
| `pay:<text>` · `choice:<text>` · `sb-in:` / `sb-out:<card>` / `sb-done` | optional cost · generic/modal choice · sideboarding |
| `convoke:<card>` / `convoke:done` · `waterbend:` · `crew:` | tap a permanent toward a cost / tap no more |
| `turn-up:<card>` | turn a face-down permanent face up (a cloaked morph card's first row of two; `desc:` names the other) |
| `sacrifice:` `return:` `x:` `discard:` `mode:` `color:` `name:` `exile:` `shuffle:` `companion:` … | the matching choice category, by text / card |
| `mode:done` | choose no further mode ("choose one or more", `CONFIRM_MODES`) |
| `concede` / `concede:game` / `concede:match` | the `-2` / `-3` sentinels |
| `desc:<text>` · `#<n>` or bare integer | any action by description substring · literal index |

Card names match case- and apostrophe-insensitively; an exact name wins, else a unique substring
(`cast:bolt`). Identical duplicate choices collapse to the first; genuinely distinct matches are
ambiguous — pin them with `@own`/`@opp`, `desc:`, or `#<n>`. Start a sculpted-hand line with one
`keep` per seat.

**Seat keys** (`A:`/`B:`, case-insensitive; independent of `@own`/`@opp`) let you write each
player's line without hand-sequencing priority passes. If the next spec is keyed to the seat
lacking priority, the priority holder auto-passes (its mandatory choices, e.g. cleanup discard, go
to its `--agent-a/-b` agent) until the keyed seat is on the clock. A keyed spec also passes its
own seat forward through priority windows until the action is legal (e.g. `A:attack:X` written in
main phase waits for declare-attackers); a typo'd/ambiguous spec, or one that hits a mandatory
choice it doesn't match, still fails loudly. Unkeyed specs apply to whoever has priority, with no
auto-advance. **The engine never asks a decision with one choice** (a lone pass, or any menu left
with one row: a single legal target, a confirm with nothing left to declare, a fail-only search; no
frame, not logged), so write `pass` only where that seat could do something else. A spec that names
such a one-row decision (not `pass`, `#n` or a concession) is consumed when the engine takes it, so
a script may name it or leave it out; `--trace-decisions` prints it as `| auto: Player X: <row>`,
and scenario `expect_menu` assertions see it.

```bash
cd bin
# Sculpted hands, script the opening, then the explore agents play on
./debug/robomage --narrative --trace-decisions --game-seed 1 --max-decisions 30 \
  --hand-a "Mountain,Lightning Bolt" \
  --library-a "Island,Island,Mountain,Mountain,Mountain,Mountain,Mountain,Mountain" \
  --hand-b "Forest,Grizzly Bears" --library-b "Forest,Forest,Forest,Forest,Forest,Forest,Forest,Forest" \
  --play "keep,keep" --agent-a explore --agent-b explore

# Bolt a bear already in play, seat-keyed (B has no response, so it gets no decision)
./debug/robomage --narrative --trace-decisions --game-seed 1 --max-decisions 10 \
  --hand-a "Lightning Bolt" --battlefield-a "Mountain" --battlefield-b "Grizzly Bears" \
  --play "A:keep,B:keep,A:cast:Lightning Bolt,A:target:Grizzly Bears@opp"
```

`--agent-a "play:<specs>"` drives one seat by specs against the other seat's agent (each list
drives only its seat, so leave specs unkeyed there).

**Rules-regression scenarios.** When you fix a rules bug, save the harness line that shows it as
`tests/scenarios/<cr-rule>_<what>.json` (a JSON scenario plus a `"why"` line citing
the CR rule and the commit, and assertions on the rules outcome: `expect` / `expect_not` /
`expect_order` regexes over the narrative, `expect_menu` / `expect_menu_not` over offered actions,
`expect_result`; every key in `tools/robomage_check/scenarios.h`). Keep `max_decisions` just past the
asserted event, check it passes (`bin/debug/robomage_check --tier scenarios --scenario <name>`,
`--show narrative` to see what the assertions match) and fails without the fix; the
`scenarios` tier of `make check` runs them all.

**JSON scenarios** (`tests/scenarios/*.json`, run by `robomage_check --tier scenarios --scenario
<glob>`) capture a reproducible setup: keys `name`, `hand_a/b`, `library_a/b`, `deck_a/b`,
`battlefield_a/b`, `face_down_a/b`, `graveyard_a/b`, `exile_a/b`, `sideboard_a/b`, `life_a/b`, `play` (spec list)
or `actions`, `seed` (the `--game-seed`, default 1), `max_decisions` (default 60), `format`,
`offer_cancel`, `engine_flags`, `variants`, plus the assertions (incl. `expect_count`,
`expect_unique`, `expect_same` and the knowledge-dump keys `expect_dump*`). Each runs as one engine
process with `--narrative --trace-decisions`; once its script runs out a seat takes action 0.
The `expect_dump*` regexes match the seats' knowledge lines (`tools/robomage_check/knowledge_lines.{h,cpp}`:
each seat STATE frame's facts, one per line, `<A|B> d=<decision> g<game> <t<turn>|sb> <fact>`), among
them `pt <owner> <zone> <card> <p>/<t>` (a card off the battlefield whose P/T is not 0/0),
`face_down …`, `reveal <window> <zone> pos=<n> card=<card>`, `permission <player> <kind> card=<card>`,
`speed <player> v=<n> triggered=<0|1>` (a player who has one) and `pending_cost <part> discard=<n>`
(a cost being paid).
```json
{"name": "bolt_kills_bear", "why": "CR 120.6: …", "hand_a": ["Mountain", "Lightning Bolt"],
 "battlefield_b": ["Grizzly Bears"],
 "play": ["keep", "keep", "play:Mountain", "cast:Lightning Bolt", "target:Grizzly Bears@opp"], "seed": 1,
 "expect": ["Grizzly Bears is destroyed"]}
```

**Decision logs and replay.** `--decision-log FILE` (or `--log-decisions`: `resources/logs/game_<seed>.log`)
writes the RMLOG v3 log (seed, setup flags, both decklists, every asked decision); `--replay FILE`
replays it deterministically (the header alone fixes the setup; output flags such as
`--narrative`, `--trace-decisions`, `--rmstate-dump`, `--selfcheck-*` still apply).

## Architecture

### ECS

Based on [Austin Morlan's ECS tutorial](https://austinmorlan.com/posts/entity_component_system/):
entities are `uint32_t` IDs capped at `MAX_ENTITIES` (`src/ecs/entity.h`), components are data
structs (`src/components/`), systems iterate their signature's `mEntities` (an `EntitySet`, a bitset
iterated in id order like the `std::set` it replaced: `src/ecs/entity_set.h`; `src/systems/`), all
reached through the `global_coordinator` singleton (`src/ecs/coordinator.h`). The registered
components and systems are listed in `init_ecs()` (`src/game_driver.cpp`).
Globals: `global_coordinator` and `cur_game` (the current `Game`; both declared in
`src/game_driver.h`), `card_db` (uid → loaded card entity, `src/card_db.h`), and `RESOURCE_DIR`
(`getcwd() + "/resources"`, so the engine runs with cwd `bin/`, as the driver and the gate do).
**Per-object state lives on components; `Game` holds only game-scoped state and cross-object
registries keyed by `ObjectRef`** (`ObjectSet` / `ObjectMap`, e.g. a permission granted to a card).
A **designation** (what a player, a permanent or the game is marked with: monarch, the city's
blessing, speed, day/night, monstrous, prepared, a chosen name/type/color, …) is a row of
`src/state_format/designations.def`, which declares its field (on `Player`, `Permanent` or `Game`),
its frame column and the encoder's cell together, so a new one is one row there.

**Components:** `CardData` (printed card: name, types, cost, P/T, ability definitions, statics,
replacements), `Zone` (location, owner, controller, `distance_from_top`), `Permanent` (on the
battlefield: controller, tapped, summoning sickness, abilities, statics, typed `counters`),
`Creature` (P/T, combat state), `Damage`, `Spell` (card entity on the stack), `Ability` (an
ability instance — see below; also a standalone stack entity for activated/triggered abilities,
`Orderer::push_ability_onto_stack`),
`Token`, `Player` (life, mana, per-turn counters), `EntryInfo` (what a cast or effect recorded
about a card's next battlefield entry — tapped, transformed, attacking, how it was cast, an Aura's
chosen object; consumed as its Permanent is built, dropped if it goes elsewhere); an object's color is read through
`effective_colors` (`src/queries/characteristics.h`). **Tokens have no `CardData`**
(Zone + Permanent + Creature + Damage + Token) — guard `CardData` reads on battlefield objects.
`Effect` is never instantiated; only its nested `Effect::Replacement` (parsed from `R:` lines into
`CardData::replacement_effects`) is live.

**Systems:** `Orderer` (zone moves, draw, shuffle, stack placement), `StateManager` (SBAs, turn-based
actions, triggers, statics, `determine_legal_actions`; split across `state_manager_*.cpp`),
`StackManager` (`resolve_top`). Non-System subsystems alongside them: the CR 613 layer engine
(`StateManager::apply_continuous_effects`, `state_manager_layers.cpp`, data model in
`continuous_effects.h`), replacement effects (`replacement::dispatch`, `replacement_effects.*`),
and rules-modifying prohibitions (`rules_mod::`, `rules_modifying.*`).

### Game flow

`Game` (`src/classes/game.h`; the `Step` enum UNTAP … CLEANUP) groups its state by concern:
`turn_state` (turn, step, active player, extra turns, cleanup progress), `priority` (holder, pass
flags), `combat`, `pending` (every suspended-decision state), `resolved_effects` (effects that
belong to no permanent, emblems), `rng`, `identity` (object stamps), plus the timestamp, delayed
triggers and last-known information; `reset_turn_counters` is the one turn-end reset of "this
turn" counts. `engine_main.cpp` parses flags and runs the no-game modes or the match; the loop is
`play_single_game` in `src/game_driver.cpp` (bo3 sequencing is `play_bo3_match`). Each
iteration: emit a parked `pending.query` → pregame stage
→ turn-based actions → mandatory choice (`proc_mandatory_choice`) → SBEs → `advance_step` (resolve
top of stack / next step once both players pass) → SBEs → `determine_legal_actions` (a lone pass is
auto-taken) → `InputLogger::get_input` (takes any other one-row menu itself, unasked) → `process_action`.

**Decisions must be suspendable.** With `-fno-exceptions` a mid-resolution prompt can't unwind, so
effect handlers ask through `FrameCtx` (`src/resolution_frame.h`): the query parks as a
`PendingQuery` (`src/pending_query.h`), `SUSPENDED` propagates to the loop, which re-emits it and
re-enters with the answer. All state lives in `cur_game`/ECS, never in statics, so a snapshot
(`src/snapshot.cpp`: the `--selfcheck-state` snapshot check, and search agents to come) covers it.

**Engine result lines:** `GAME_RESULT: N Player A|B wins` — or `GAME_RESULT: N draw`
when both players lose at once (CR 104.4a) — after every game, bo1 and bo3 (`print_game_result`);
`MATCH_RESULT: Player A|B wins X-Y` ends a bo3 match. A drawn bo3 game counts for neither player:
the match plays on until someone has won two games (fatal past `MAX_MATCH_GAMES`), and the player
who went first in the drawn game goes first again. Every game end goes through `Game::end_game`
(the per-game decision cap's, which is no rules outcome, through `Game::end_game_at_cap`).

### Ability resolution

**Definition vs instance** (`src/components/ability.h`). `AbilityDef` is what a script (or a
keyword / engine rule) says about an ability — category, costs, targeting spec, trigger
conditions, effect params (`params` variant, `ability_params.h`), `SubAbility$` / mode chains —
built by the parser and never changed afterwards. It lives in a process-wide append-only store
(`intern_ability_def` / `keyed_ability_def` / `derived_ability_def`), so a `const AbilityDef *`
stays valid across snapshot restores and per-game ECS resets; `CardData`/`Token` hold such
pointers, and card/token scripts and granted-ability bodies are parsed once per process. `Ability`
is one instance — `def` plus source, controller, targets, X, trigger-fire bindings, and instance
sub-ability/mode children mirroring `def`'s chains — so it is cheap to copy into a `LegalAction`,
`DelayedTrigger`, `FrameLevel` or trigger record. Never write through `def`: an engine-built
ability gets a keyed definition, a variant of an existing one a `derived_ability_def`, and
anything fixed per instance (target bounds, a mana ability's chosen color) is an instance field.
What a resolution remembers/chooses/names for its later instructions (remembered, imprinted,
chosen cards, named card, chosen number/type) is `cur_game.resolution.memory`; X and Converge
are read through `current_x_paid()` / `current_converge()` (`src/queries/spells.h`) — the cast or
activation in flight, else the resolving object's own values — never a global.

`resolve_ability()` (`src/resolution.cpp`) is a phased state machine that dispatches on the
definition's `EffectKind` (bound from its category string when the definition is interned) through
`effects::handler_for` (`effect_table.cpp`) to a per-effect handler in
`src/effects/effect_<name>.cpp`, then chains `SubAbility$`. Every category is one line in
`src/effects/effect_kinds.def`, which generates the enum, the category map, the handler
declarations and the dispatch table: a new category is that line plus its handler. The parser
warns on a script category with no entry (it would resolve as a no-op). Mana abilities
(`AddMana`) resolve at activation, off the stack.
Targets are chosen before costs are paid and re-checked at resolution.

**Object references (CR 608.2c).** `Defined$` / `DefinedPlayer$`, and a static's `AffectedDefined$`,
parse once into an `ObjectSpec` (`src/components/object_spec.h`) on the definition. One table in
`src/queries/affected.cpp` gives each name its kind, what it resolves to, object or player, and which
abilities read it; the parser, `--parse-report` and `resolve_objects` / `resolve_players` (over a
`ResolveCtx`) all read it, so a new name is one row. An effect takes its objects and players from
the resolvers (or `affected_objects` / `affected_player`), and compares `def->defined` only to pick
a form of its own behaviour.

**Last-known information (CR 400.7 / 608.2h).** An effect that reads a departed object's
characteristics AFTER the resolution that moved it (its own leaves/dies triggers, an ability whose
source it was resolving later) must use `departed_lki_for` (`src/queries/lki.h`), not
`effective_power`/`effective_*`: those read `lki_for`, whose snapshot is superseded when that
resolution ends and at the object's next zone change (tokens excepted, CR 111.7).

**Object identity (CR 400.7).** An entity id survives zone changes and is eventually reissued, so
any reference kept across a zone change, a resolution boundary or a turn is an `ObjectRef`
(`src/object_ref.h`: the entity plus its `Zone::obj_gen` stamp and the id's issue count, made with
`ObjectRef::of`), never a bare `Entity`; keyed state uses `ObjectSet` / `ObjectMap`. Read it with
`get()` and handle 0 (the object is gone or became a new object); `lki_entity()` is only for
last-known-information lookups, logging and link bookkeeping (0 once the id is issued to another
entity; last-known information is keyed the same way, `LastKnownInfo::issue`). Within one resolution the follow window keeps an object the
effect moved findable (CR 400.7j). Plain `Entity` is for values that live within one step.

**Name-a-card candidate set (deviation from CR 201.4; see `docs/rules_deviations.md`).** "Name a card" effects (Cabal Therapy,
Disruptor Flute, Petrified Hamlet) do **not** offer every card. `build_name_card_choices()`
(`src/name_card_choices.{h,cpp}`) returns a LIMITED set — the distinct vocab cards in the
relevant deck(s), filtered by `ValidCards$`. `NameCardScope` selects the source: `CHOOSER_ONLY`
(one player's whole deck) or `BOTH_PLAYERS` (either player's cards, de-duped — used for
land-naming), so a land-naming card can still name a land only in the opponent's deck.
Under `--closed-decklist` (register 11a) the set is instead every vocab card passing `ValidCards$`
(read from the parse cache, no entities), uncapped.

### Card scripts and parsing

Cards are Forge `.txt` scripts in `bin/resources/cardsfolder/<first letter>/<uid>.txt`, loaded on
demand by `load_card` (`src/card_db.cpp`) into the `card_db` map and parsed by
`parse_card_script` (`src/parse.cpp`): top-level `Name`/`ManaCost`/`Types`/`PT`/`Oracle`/
`Loyalty`, `K:` keywords, `A:` spell/activated abilities (`SP$`/`AB$ <category>`; `Mana` →
`AddMana`), `T:` triggers, `S:` statics, `R:` replacements, `SVar:` bodies (`DB$` sub-abilities
chained by `SubAbility$`). Per-ability `Key$ Value` params land in `apply_param_to_ability`
(fields on `AbilityDef` plus typed structs in `src/components/ability_params.h`). Every cost string
goes through `parse_cost` into `CostParts`, a `CostForm` saying what that path pays of it. `name_to_uid`
lowercases, maps space/`-`/`/` to `_`, drops other characters, collapses `__`. Basic land types
get their mana ability from `StateManager::apply_land_abilities`, not the script.
Decks (`.dk`, `bin/resources/decks/`) are `<quantity> <card name>` lines, then an optional
`SIDEBOARD:` line and sideboard entries.

**Double-faced cards live under ONE combined `<front>_<back>.txt` script — never author a
front-name-only duplicate.** `load_card` resolves exact `<uid>.txt` first, else scans for a
combined `<uid>_*.txt` (e.g. `tamiyo_inquisitive_student_tamiyo_seasoned_scholar.txt`), and
aliases both face names. A front-name `<uid>.txt` alongside a combined script adds the card twice
and shadows the combined one.

**Fetching missing scripts — `tools/forge_fetch/fetch_script.py`** (the single correct way to
provision a script) pulls from Card-Forge/forge, add-only (`--force` to overwrite), **pinned** to
`tools/forge_fetch/FORGE_PIN` so every clone gets byte-identical scripts (bumping can break tests;
the file header holds the bump recipe; `--ref master` previews live Forge).
- `fetch_script.py "Brainstorm" "Tamiyo, Inquisitive Student"` — DFC-aware: a front-name miss
  discovers and fetches the combined filename. Tokens: `--token b_0_0_orc_army`.
- Accented names aren't transliterated for the filename/uid (`name_to_uid` drops non-ASCII) —
  fetch those by ASCII stem by hand. Vocab matching IS accent-insensitive (`ascii_fold_card_name`).
- `tools/forge_fetch/provision_decks.py` (run by CI and by the SessionStart hook, remote sessions
  only) fetches every vocab card plus the top-level/`league/`/`candidates/` deck cards and their tokens,
  including engine-synthesized ones (Amass → `b_0_0_<subtype>_army`, Investigate →
  `c_a_clue_draw`, Mobilize → `r_1_1_warrior`, Empower of Jace → `u_empower_jace`,
  `src/effects/effect_empower.cpp`'s `kEmpowerTokens`). A card that synthesizes a NEW token kind needs its
  stem added to that script's `keyword_tokens`.

### Adding a New Card

A whole deck goes through the onboarding pipeline (`python3 tools/onboard/onboard.py`,
`tools/onboard/README.md`): scrape, diff, provision, parse report, capability, the engine work, the
vocab append below (its stage 7), text rows, checks and fuzz, designation (the deck `git mv`'d into the pool `league/`, its
designation written to the manifest), and the baseline (`rmtrain bench --decks`, the current policy's
zero-shot benchmark on it). A training deck joins a run with `rmtrain add-decks` (`docs/rmtrain.md` §1.1).

**Deck designation.** `bin/resources/decks/league/` is the pool of every playable deck (the directory
keeps its old name); which pool decks are held out (never trained on) is the manifest
`bin/resources/decks/designation.json` (`{"heldout": [stems]}`), every other pool deck being in the
training league. It is the single source of truth: `rmtrain` (`league.decks`' refusal, `bench --decks
league,heldout` and its groups; `learn/rmlearn/designation.py`) and `onboard.py` read it, nothing
infers a designation from a path, and a rotation is an edit of that file alone (`onboard.py designate
--deck <stem> --to league|heldout --force` records it in the status file too). No test names a
designation; `onboard.py check` (the `vocab` tier) checks every manifest stem is a pool deck.
`robomage --parse-report <card>` (`src/parse_report.h`) lists what the parser does not model in a
card's script; a new card should report clean before it enters the vocab.

1. Append `{"Card Name", N}` (next free index) to `card_vocab_entries` in `src/card_vocab.h`;
   `N_CARD_TYPES` (`src/card_vocab.h`) must exceed the highest index. Tokens are a separate band
   (`token_vocab_entries`, from index 900).
2. Provision the script, then `make`. `bin/debug/robomage_check --tier vocab` (the engine's
   `--check-decks`) lists any deck card that does not load or is missing from the vocab, and the
   layout registry's check names any entry the new card needs (a new keyword or effect category):
   `make registry` appends it (and records the card in the card digest). An appended card moves no
   existing card's, ability's or slot's position (`docs/featurizer.md` §6.1); a card with more than
   16 abilities is a layout bump. Checkpoints load across it (`docs/featurizer.md` §6.2); exports are
   rebuilt (a training run: `rmtrain retable`, `docs/rmtrain.md` §1.1).

**Parse script tags as intended — do not retag them.** When a card needs a mechanic the
engine lacks, implement the mechanic so the parser honors the script's actual tags
(`SP$`/`AB$`/`DB$` category, `Origin$`/`Destination$`/`ChangeType$`/`DefinedPlayer$`, etc.).
Do NOT rewrite one category into another or force a different Origin/Destination to shortcut
a single card's behavior — a retag that happens to satisfy one card silently corrupts every
other card that shares the tag. Add a real, general handler keyed on the tag's intended
meaning. In limited cases it is acceptable to *ignore* an irrelevant tag when the card's full
functionality is inferable from the others (a cosmetic `StackDescription$`/`TgtPrompt$`, or a
`ChangeNum$` count-SVar when the effect already moves all matching cards); repurposing a tag is not.

### Machine protocol, state format and knowledge sidecar

`--machine` (also spelled `--machine-format rmstate`) selects, for each seat with no in-process
agent that is not a human seat, the RMSTATE stream (`src/state_format/stream.h`,
`docs/state_format.md` §9); it changes I/O only, never which decisions are asked or what a menu
offers. Mana payment is the match-wide **auto-mana** option, on by default for every consumer
(ordinary mana abilities hidden at priority, costs auto-paid, hybrid pips auto-resolved);
`--no-auto-mana` (recorded in the RMLOG header) lists every mana ability and pays costs through the
interactive payment loop (`pay_mana_cost`, `src/mana_system.h`):

- stdout carries only `RMSTATE <nbytes>\n` + payload records; everything else (narrative under
  `--narrative`, `GAME_RESULT` / `MATCH_RESULT`, diagnostics) goes to stderr.
- The deciding seat gets, the first time it decides in the match, its `SCHEMA`, `CARDS` and
  `DECKLISTS` frames, then a `STATE` frame (snapshot tables, the events since its
  last frame, the menu, its `k_*` knowledge tables) at each of its decisions.
- The reply is one integer line: a menu row, `-1` (the last row: an attacker/blocker
  declaration's confirm), `-2` / `-3` (concede). End of input or an unparseable line reads as `-1`.
- At match end each seat, A then B, gets a terminal `STATE` frame (`header.terminal = 1`, no menu,
  no reply); the engine then exits. Under `--replay` the log supplies every decision and no stream
  is written.

Every menu goes through `InputLogger::get_input`, which leaves out a choice interchangeable with
an earlier one (two identical cards in the same graveyard, or in the same library when each seat
sees both or neither right now — `interchangeable_cards`, `src/queries/zones.cpp`); menu row *i*
is reply *i*. Before the menu and its frames, `get_input` brings the standing looks into line
(`sync_standing_looks`, `src/queries/visibility.h`): a `MayLookAt$` static's look at the top card
of a library (Mystic Forge, CR 401.5) is a window on whatever card is on top at that decision, so
within a resolution it lags (`docs/rules_deviations.md` §2.6a).

**Concession (CR 104.3a):** `-2` (`CONCEDE_GAME`) / `-3` (`CONCEDE_MATCH`) are accepted wherever a
decision is read (machine, `--replay`, in-process agents, CLI); the pending-decision seat loses via
the ordinary `Game::player_loses` path, and the sentinel is logged so it replays. `-3` also ends
the match (even from the sideboard phase, where `-2` is a no-op). Python constants in
`python/rm_driver.py` (`CONCEDE_GAME` / `CONCEDE_MATCH`); gate tier `concede`.

**Other frame writers:** `--rmstate-dump FILE` (every viewer's frames — A, B, omniscient — at each
decision, beside any protocol; `--state-dump json` adds `FILE.jsonl`), `--rmstate-read FILE`
(decode → re-encode byte check), `--cards-frame FILE` (the SCHEMA and whole-vocab CARDS frames,
the featurizer's card-table source; plays no game), the in-process agents' feed and
`--trace-decisions`. The format
is defined once in `src/state_format/schema.cpp`; decoders build themselves from the SCHEMA frame
(C++ `src/state_format/decode.h`, Python `python/rmstate.py`), so no constant is copied.

**Knowledge sidecar** (`src/knowledge/`, `docs/knowledge_store.md`): one instance per frame writer
and seat, fed only that seat's frames, appends the `k_*` tables to each of the seat's STATE
frames; `--knowledge-a/-b off|expert` (default `expert`) changes those tables only, never play. Self-checks: `--selfcheck-state` (the
format: roundtrip, leak scramble, complete, permutation, snapshot) and `--selfcheck-knowledge`
(every `k_*` fact against the true world); both print `ERROR:` lines and a summary on stderr and
change no other output. `bin/<config>/rmknow` runs the sidecar over a recorded stream.

### Key files

A where-is-X index. Module docstrings / header comments hold the detail; files described in the
sections above are not repeated here.

**Engine (`src/`)**
- `src/main.cpp` — `engine_main` alone; `src/engine_main.{h,cpp}` — the process entry (flags, the
  no-game modes, the match), shared with `robomage_nn`'s main; `src/game_driver.cpp` — the
  per-game decision loop (`play_single_game`, `play_bo3_match`), ECS init, test-setup presets,
  concession
- `src/action_processor.cpp` — executes a chosen action (`process_action`), cast/activation/targeting
  flows, `proc_mandatory_choice`
- `src/cast_options.{h,cpp}` — how a card may be cast: `kCastSections`, a section per zone and the
  `Permission` it needs (the hand, a graveyard, exile, the top of a library under
  `Permission::LIBRARY`), each a table of rows (a way of casting, its `CastCost`, what offers it), and a
  resolution's casts; `src/components/cast_option.h` (`CastOption`, the face, cost and overlay a
  menu row casts by), `src/components/chosen_cost.h` (`ChosenCost`, what a cast committed to and
  paid: on `PendingCast`, then on the `Spell`)
- `src/cost_payment.{h,cpp}` — every cost is paid by `run_cost_parts`: a payment path is a table of
  steps, its progress a `CostRun` on `Game`, so a payment parked mid-way is in a snapshot
- `src/components/activation_rule.h` — an ability's activation restrictions (CR 602.5), `ActivationRule`
  rows on its definition, every one checked by `activation_source_ready` (`src/queries/activation.h`)
- `src/target_gate.{h,cpp}` — the constraints across a spell's or ability's targets, a row each,
  narrowing every target pick (`apply_target_gate`)
- `src/trigger_modes.{h,cpp}` — the trigger-mode table: per `Mode$` its event, binder, the params it
  reads, its match and capture; the parser, the trigger scan and `--parse-report` read the same row
- `src/resolution_memory.{h,cpp}` — the resolution-memory table: an effect reports what it did
  (`report_object`, `src/components/memory_ops.h`) and the rows its definition's params chose write
  `cur_game.resolution.memory`
- `src/components/effect_object.h` — `EffectObject`: what a resolved spell or ability leaves that
  belongs to no permanent, or an emblem (CR 611.2, 114), on `Game::resolved_effects`
- `src/components/mana_unit.h` — mana with provenance: `ManaUnit` (one mana's color, source,
  restriction and rider), `ManaPool`, `ManaPaid` (what a cost spent)
- `src/components/face_down_card.h` — `FaceDownCard`, the card under a face-down permanent or spell
  (read through `face_down_card`, `src/queries/face_down.h`)
- `src/systems/state_manager*.cpp` — SBAs + `determine_legal_actions`, split by concern (`_actions`,
  `_combat`, `_layers` = CR 613 layer driver, `_statics`, `_triggers` = APNAP placement)
- `src/systems/replacement_effects.{h,cpp}` — CR 614/616 dispatcher; `rules_modifying.{h,cpp}` —
  cast/activate/land-play prohibitions
- `src/effects/` — one TU per resolution effect; `effect_table.cpp` dispatches `resolve_ability()` to them
- `src/resolution.cpp` — the resolution state machine; `src/targeting.cpp` — target legality and
  candidate lists; `src/zone_search.cpp` — library/graveyard/exile searches; `src/unless_payment.cpp`
  — unless-cost payment; `src/svar_eval.cpp` — the one SVar (`Count$` …) evaluator and comparator, its expressions, sets, properties and suffixes one table each
  (an amount SVar is kept for run time when that table reads it, `svar_expr_recognized`);
  `src/mana_system.cpp` — mana pools, payment and auto-pay
- `src/queries/` — shared entity queries, a header (+ `.cpp`) per concern: `battlefield` (live-permanent
  accessors, phasing rule), `characteristics` (face up, colors, mana value, `effective_*`, `entity_name`,
  `source_vocab_idx`), `types`, `keywords`, `counters`, `filters` (`MatchCtx`, the one filter matcher: its qualifier table, and specs compiled once into the
  `FilterSpec` a definition holds, `src/components/filter_spec.h`), `players` (seats,
  controller), `affected` (the `Defined$` table, `ResolveCtx`, `resolve_objects` / `resolve_players`,
  and the objects / player an effect acts on: targets or `Defined$`), `player_resources` (life, energy), `player_effects`, `combat`, `damage`,
  `attachments` (equip), `activation`, `spells`, `zones` (graveyard/exile, `library_top` /
  `is_library_top`, linked exile, `interchangeable_cards`), `permissions` (the play-permission rows:
  which `Permission` lets a player play a card from the zone it is in, `play_permissions`,
  `play_routes`), `copies` (copiable values, CR 707), `face_down` (CR 708: `is_face_down`,
  `face_down_card`, turning over), `overlays` (`SpellOverlay` rows: what a cast changes on the
  spell, the face-down face, turn-up costs), `static_conditions` (a static's `Condition$`, one row
  each), `speed` (CR 702.179), `prepared` (CR 722.3: the prepared copies in exile), `lki` (object identity stamp, last-known info), `entry`
  (`EntryInfo`), `delayed_triggers`, `visibility` (what a viewer sees: `identity_visible`, reveal
  windows, `individually_identifiable`, `canonical_object_order`, and `visible_card_id` /
  `card_identity`, the state format's one identity read), `costs` (`can_pay`, the one affordability
  check over `CostParts`, `src/components/cost_part.h`), `pending_cost` (the cost being paid at a
  decision, `CostPaymentScope`), `tokens` (the token scripts a card's abilities and keywords make)
- `src/resolution_frame.h`, `src/pending_query.h` — suspension protocol that parks mid-resolution
  decisions (makes every prompt a loop-safe snapshot point)
- `src/classes/match_context.h`, `deck_state.h` — the bo3 state kept across the per-game ECS reset
- `src/coverage.{h,cpp}` — `--coverage FILE`: hit counts of effects, triggers, replacements, decisions by
  category, filter and SVar table rows (`row`), cost parts, cast modes and the cast table's offered
  and cast rows, written at exit (`docs/game_running.md`); kept out of `Game` and
  the ECS so a snapshot restore cannot rewind them
- `src/file_util.{h,cpp}` — `make_dirs` (mkdir -p) and `write_file_atomic` (a temporary file renamed
  into place)
- `src/stable_rng.h` — every gameplay random draw (platform-portable; never `std::shuffle` /
  `std::uniform_int_distribution` / `rand()` on the game RNG)
- `src/state_format/handles.{h,cpp}` — per-viewer opaque handle tables (A, B, omniscient) on
  `Game`: issue, old → new links at zone changes, retirement; `--trace-handles`
- `src/state_format/schema.{h,cpp}` — the RMSTATE format's single definition (std-only): table/column
  definitions, the format's enums, the frame writer (debug-checked rows), SCHEMA frame and hash
- `src/state_format/designations.def` — the designations, a row each: the field, its `SCHEMA` column
  and the encoder's cell (the ECS notes above)
- `src/state_format/enum_names.{h,cpp}` — the engine's enums as SCHEMA string tables, type-mask and
  keyword indices
- `src/state_format/encode.{h,cpp}` — engine → SCHEMA / CARDS / DECKLISTS / STATE frames per viewer
- `src/state_format/dump.{h,cpp}` — `--rmstate-dump FILE`: every viewer's frames at each decision
  (and `--state-dump json`'s `FILE.jsonl`)
- `src/state_format/stream.{h,cpp}` — the `--machine` RMSTATE stream (the deciding seat's frames on
  stdout) and the per-decision / match-end bookkeeping both frame writers share
- `src/state_format/decode.{h,cpp}` — RMSTATE bytes → plain structs (std + `schema.h` only): schema
  from the SCHEMA frame, generic table decode, re-encode, stream record reader
- `src/state_format/json.{h,cpp}` — `--state-dump json`: a decoded frame as one JSON line;
  `recode.{h,cpp}` — `--rmstate-read FILE` (decode → re-encode byte check, JSON to stdout)
- `src/state_format/events.{h,cpp}` — observation events: the `obs_*` hooks at the zone-move, draw,
  shuffle, reveal-window and game-boundary choke points, per-viewer projected queues on `Game`
  (match-long `seq`), drained into each STATE frame; `--trace-events`
- `src/state_format/knowledge_feed.{h,cpp}` — the knowledge sidecar in the engine: one `Knowledge`
  per frame writer (dump, stream, self-check, agent feed) and seat, fed that writer's frames,
  appending `k_*` to each seat STATE frame; `--knowledge-a/-b`; snapshot sidecar hooks
  (`snapshot_set_sidecar_hooks`)
- `src/state_format/agent_feed.{h,cpp}` — the in-process frame writer: for each seat an in-process
  agent decides (or both under `--trace-decisions`) the bytes the RMSTATE stream would send it,
  `k_*` included, handed over in memory
- `src/state_format/selfcheck.{h,cpp}` — `--selfcheck-state`: per-decision roundtrip, scramble
  (frames and events rebuilt with hidden identities rotated), complete and, sampled, permutation
  (hidden zones physically permuted) and snapshot (save → K decisions → exact restore) checks;
  `ERROR:` lines, `SELFCHECK-STATE:` summary; `selfcheck_knowledge.{h,cpp}` — `--selfcheck-knowledge`
  (implies `--selfcheck-state`): every `k_*` fact of both seats against the true world built from
  the engine state, and the knowledge state across the snapshot check's restore;
  `SELFCHECK-KNOWLEDGE:` summary
- `src/snapshot.{h,cpp}` — in-process state snapshot/restore and the loop-safe decision marker
- `src/cli_output.cpp` — `game_log` (the narrative) and `cli_print_help`
- `src/cli/` — the C++ CLI: `board.h` renders one seat's decoded frames as text (board, pending
  decision and cost, menu, knowledge panel, zones, card details, events; also `--trace-decisions`),
  `human.h` the human seat (an in-process agent reading stdin: menu rows and the `board` / `zone` /
  `card` / `know` / `log` / `z` (auto-pass) / `concede` / `help` commands); std + the agents' frame
  reader only
- `src/cli_args.{h,cpp}` — the engine's flag table (parsing, bad-flag warnings, removed-flag
  errors, replay-header flags, which seats are human); keep `cli_print_help` in
  `src/cli_output.cpp` in sync
- `src/input_logger.cpp` — decision input (machine stream, `--replay`, the in-process provider of
  the agents and human seats), the interchangeable-choice collapse, RMLOG, concede sentinels,
  `--max-decisions`
- `src/card_vocab.h` — card name → vocab index (the implemented-card registry; the card id of the
  state format's `card` columns), `N_CARD_TYPES`, the token band
- `src/name_card_choices.{h,cpp}` — the name-a-card candidate set
- `src/text_table.{h,cpp}` — `--text-table-check` / `--text-table-inputs`: the oracle-text table's
  entries (per face vocab id, from the parse cache) and its staleness
- `src/featurize/` — std only (include-isolated like `src/knowledge/`): `json` (the shared JSON
  reader), `rmtb` (RMTB named-array files, `docs/featurizer.md` §4.4), `oracle_text` (text
  normalisation, text / vocab hashes, the model pin, staleness, the inputs file), `wordpiece`
  (the BERT WordPiece tokenizer); the featurizer (`docs/featurizer.md`): `columns` (the tag rules),
  `registry` (+ the committed `registry.json`, compiled in with the assembler's `.incbin`: the layout registry, every
  slot's, column's, enum value's, type's, relation's and key's permanent position and capacity,
  `layout_hash`; `docs/featurizer.md` §6.1), `compat` (the model manifest — spec, vocab, layout
  hashes, the tables' digest, text model, the vocab manifest of `[id, name]` — and `check_compatible`, the one rule with
  `learn/rmlearn/spec.py`'s: a checkpoint runs on a grown vocab, an export only on its own tables;
  §6.2), `drift` (per card its table rows' digest, the committed `card_digest.json`, and the exact
  drift between two tables; §6.2), `card_tables` (the card, ability and part tables from a
  whole-vocab CARDS frame at the registry's positions, their RMTB files and the ability index: card
  `c`'s ability `i` at row `c × abilities_per_card + i`, then the key band), `feature_spec`
  (FEATURE_SPEC: token types, slots, relations, per-table column plans at the registry's positions,
  `spec_json` / `spec_hash`), `featurizer` (`featurize_seat`, the actor
  entry point, refusing a non-seat frame; `featurize_plan_step`; `featurize_viewer`, learner-side; the
  tensors file), `plan` (the plan input's `PlanState`: a seat's reserve plan across its frames, plan
  points, candidates, the reserve margins; `docs/featurizer.md` §3.8),
  `targets` (learner targets from the omniscient frame), `frame_stream` (a recorded stream frame by
  frame), `setup` (`Featurization`: the cards file and text table loaded, the tables exported with
  their `manifest.json` and `registry.json`, `manifest()`),
  `batch` (the padding batcher: decisions → the network contract's `[B, …]` arrays), `episode`
  (the trajectory episode format: `EpisodeWriter`, `read_episode`; `docs/trajectory_format.md`), `perturb`
  (Attribution's occlusion units, `docs/workbench_plan.md` §2.8: a decision's units from its token sources and
  the spec, each with its frame row, handle, player and labels: tokens, zone groups, cards, slots, cells,
  relation types; their changes to the tensors applied at once, removed tokens renumbered; the baselines
  `none` / `mean` / `resample` and the slot statistics file; `tensor_problems`, the shape and index checks,
  and `check_perturbations`, the gate's)
- `src/state_format/cards_file.{h,cpp}` — `--cards-frame FILE`: the SCHEMA and whole-vocab CARDS
  frames for the card tables; plays no game. `load_engine_featurization`: the same
  records and the text table as the featurizer's inputs in process (`nn:`, `--featurize-seats`)
- `src/state_format/selfcheck_featurize.{h,cpp}` — `--selfcheck-featurize`: each seat's tensors
  from the actor entry point equal under the scramble and permutation checks' frames, the
  omniscient frame refused; `SELFCHECK-FEATURIZE:` summary
- `src/deck_check.{h,cpp}` — `--check-decks` (`--check-decks-dir`, a directory or one `.dk`): every
  top-level / `league/` deck card loads and is in the vocab; plays no game
- `src/parse_report.{h,cpp}` — `--parse-report <card|@vocab|@file>`: each card's script parsed afresh
  with the parser's findings (`ParseFinding`, `parse_card_findings` in `src/parse.h`: unhandled
  categories, unread params, unbound trigger modes, unapplied statics and replacements, unknown
  keywords and cost tokens, missing SVars and token scripts) plus the filter qualifiers
  (`filter_unknown_qualifiers`, `queries/filters.h`) and SVar expressions (`svar_expr_recognized`,
  `svar_eval.h`) nothing reads; one JSON line per card; plays no game
- `src/knowledge/` — the knowledge sidecar (`Knowledge`: one seat's recall and deduction from its RMSTATE
  frames, `k_*` rows; exact solver `solver.h`, compaction `compact.h`; the shared soundness check
  `truth.h`; std + `state_format/decode.h`/`schema.h` only; `docs/knowledge_store.md` §9)
- `src/agents/` — in-process agents on the decision hook, reading only the seat's decoded frames
  (`agent.h`: the interface, specs `first`/`random`/`actions:`/`play:`/`explore`/`explore:patient`;
  `seat_frames.h`, `decision_view.h`: the decoded stream and decision; `py_random.h`: Python's
  `random.Random` bit for bit; `game_seed.h`: the driver's engine seed of a game seed;
  `explore.h`: `python/explore_agent.py` ported, same games; `policy_projection.h`: DeepNash's
  play-time thresholding and discretisation, the `nn:` agent's `thresh=` / `disc=`; `play_spec.h`: the `--play` resolver
  and its global script; `trace.h`: `--trace-decisions`; `register_agent_kind`: a kind a binary
  adds, `nn:` in `robomage_nn`). `driver.h` is the engine side:
  `--agent-a/-b`, `--play`, `--actions` (imply `--machine`), the human seats, the provider, the trace,
  under `--feature-plan` the seats' plan steps (checked, logged as `PLAN` annotations, replayed;
  `docs/game_running.md`);
  `trajectory.h` too: the trajectory writer (`--trajectory-out DIR`, `--trajectory-seats`,
  `--trajectory-omniscient`), one episode file per game from the recorded seats' decoded frames, the
  deciding agent's `last_behaviour` (μ, versions, evaluations) and the game boundaries;
  `teacher.h`: the teacher channel (`--teacher-a/-b <command>`, `--teacher-mix p`,
  `--teacher-timeout s`): a seat's `--machine` stream to a subprocess whose replies are the
  trajectory's `teacher` labels, played with probability p on the teacher's own seeded coin;
  `actor.h`: the continuous actor (`--actor`, `--actor-schedule`, `--actor-out`, `--actor-id`,
  `--actor-seed`, `--actor-start`, `--actor-matches`; `docs/actor.md`): match after match drawn
  from a schedule (`actor_schedule.h`: entries, weights, seat swaps, purposes, outputs,
  `sb_explore`; `sb_explore.h`: an exploring sideboarding phase's proposal `q`, played by the
  driver's decision hook), the
  match-scoped resets, per-match seeds from (run seed, actor, match), the status and results files,
  SIGTERM / SIGHUP; the per-game cap `--max-game-decisions` (`cap_current_game`, game_driver.h)

**The actor (`src/actor/`, `make actor`; libtorch, exceptions on)** — `evaluator.{h,cpp}` (the
`Evaluator` interface: a batch of featurized decisions → per decision each policy's logits, `log π`,
value and version; the in-process one loads TorchScript or an AOTInductor `.pt2`, checks the
export's model manifest against the featurizer's tables, exactly: `featurize::check_compatible`), `remote_evaluator.{h,cpp}` (torch-free: the inference
protocol's client behind `nn:remote:`), `nn_agent.{h,cpp}` (the `nn:` agent: options, sampling
on the shared generator, the behaviour distribution, `dump=` / `evals=` / `stats`, the remote
options), `robomage_nn.cpp` (the binary's main: registers `nn:`, then `engine_main`).
`src/inference/protocol.{h,cpp}` (std + POSIX, not an engine TU; linked by `robomage_nn`, `rmserve`
and the gate) — the inference protocol's wire code (`docs/inference_protocol.md`): framing,
handshake JSON, the shared region, request / response layouts.

**Tools (`tools/`)**
- `tools/robomage_check/` — `bin/<config>/robomage_check` (part of `make`; `make check` runs it):
  the gate, engine subprocesses only (links the std-only decoder and frame reader, no engine TU);
  one `tier_*.cpp` per tier group, `proc.*` (engine subprocesses, started with `posix_spawn`, and the
  job pool), `scenarios.{h,cpp}` (the scenario keys and runner), `knowledge_lines.*` (the
  `expect_dump*` lines), `corpus.*`,
  `traj.*` (episode reading and comparisons, the `traj`, `actorloop` and `actor` tiers), `traj_plan.cpp` /
  `tier_actor_plan.cpp` (the plan input's `traj` and `actor` cases),
  `featurize_layout.*` (the layout registry's append-only property, `featurize` tier),
  `featurize_plan.*` (the plan input's checks, `featurize` tier),
  `registry_check.*` (the registry's and the card digest's checks, `vocab` tier), `coverage_check.*` (the
  fixture decks' `.expect` keys against their summed `--coverage` counts, `fuzz` tier), `scan.cpp` (error/warning classification); flags `--tier`, `-j`, `--seed`, `--binary`,
  `--out-dir` (default `ci_out/`), `--fuzz-games`, `--smoke-games`, `--matchups`, `--mode`,
  `--scenario GLOB --show output|narrative|dump`, `--record`
- `tools/rmknow/` — `bin/<config>/rmknow` (part of `make`): the sidecar over a recorded stream
  (`--viewer A|B`, `--level`, `--text`, `--truth` vs the omniscient frames, `--isolation` vs the
  engine's appended `k_*`, `--stats`, `--selftest`, `--exactness N` vs an independent world
  enumerator)
- `tools/rmfeat/` — `bin/<config>/rmfeat` (part of `make`; std + the decoder + `src/featurize/`, no
  engine TU): `--spec --cards CARDS`, `--export-tables CARDS OUTDIR`, `--featurize DUMP --viewer
  A|B|omniscient --out FILE`, `--targets DUMP --seat A|B --out FILE`, `--stats` (token counts,
  timing); `--registry-update FILE` (`make registry`) and `--registry-check FILE [--base FILE]` (the
  `vocab` tier); `--digest-update` / `--digest-check FILE` (the card digest), `--table-drift OLD NEW`
  (two tables directories, `rmtrain retable`), `--compat MODEL NOW [--exact]` (two manifests); `--perturb
  DUMP --viewer A|B [--check [--every N]] [--decision N --out FILE] [--baseline B --reference FILE]` (a
  decision's Attribution units and their changes; `--check`: the `featurize` tier's perturbation checks),
  `--slot-stats DUMP… --out FILE` (the slot statistics, keyed by `spec_hash`); `--tables DIR`, `--text-table
  FILE`, `--registry FILE`, `--history N`, `--plan` (the plan input) with `--plan-policy none|first`
- `tools/rmembed/` — `bin/<config>/rmembed` (`make rmembed`, libtorch): the BERT encoder in the
  libtorch C++ API and its safetensors reader; writes the oracle-text table
- `tools/embed/` — `MODEL_PIN` (the text model's repo, commit, pooling, prefix), `fetch_model.py`
  (stdlib download into `.cache/embed/`), `make_goldens.py` (needs torch + transformers, never run
  by `make`: the tokenizer golden, the encoder and table checks against transformers)
- `tools/nn/make_reference_policy.py` — needs torch (+ onnx, onnxscript, onnxruntime), never run by
  `make`: `build` the network contract's reference policy from the exported tables (seeded) as
  TorchScript, `.pt2` and ONNX with the tables' manifest (`--formats`); `check` the three exports agree on a
  tensors file
- `tools/rmserve/` — `bin/<config>/rmserve` (`make actor`, libtorch): the reference inference server
  (`--socket PATH --policy ID=MODEL … [--version ID=N] [--max-batch N] [--deadline-us N]
  [--threads N]`): many clients, batches across them, the in-process evaluator per policy,
  `RMSERVE-STATS:` on SIGTERM; `tools/nn/serve_check.py` — a minimal Python server of the same
  protocol (torch + numpy, never run by `make`; the `actor` tier plays a game against it)
- `tools/rmwork/` — `bin/<config>/rmwork` (`make workbench`): the workbench GUI
  (`docs/workbench_plan.md` §2.1–2.3, §2.5–2.9): `app` (menu bar, toolbar, the mode's dockspace and tools, status
  bar, keys, health, opening Replay's data, Play's game; `session()`: the tools' source, Replay's match or Play's
  live one), Play: `play_session` (a live game: the engine on `--machine` with the human's seat on the stream and the
  opponent an in-process agent or the teacher channel, `--decision-log` into `$XDG_DATA_HOME/robomage/workbench/games`;
  the reader thread, the live match, replies, concessions, the engine's failures, `kill_engine`; `agent_arguments`,
  the seats' `--agent-*` / `--teacher-*` arguments Simulate shares), Simulate (plan §2.9): `simulation` (ImGui-free:
  a batch of matches between two entrants with no human seat, headless engines at most `jobs` at once in their own
  process groups, each judged from its output (a FATAL, a nonzero exit or no result line fails that match alone),
  `simulation.json` and the logs under `$XDG_DATA_HOME/robomage/workbench/simulations/<time>-<desc>/`, cancel, past
  batches read back), `simulate_dialog` (File → Simulate Match…: per seat agent, model options and deck; format,
  matches, first seed, alternate seats, auto-mana, jobs; kept as `simulate` in `settings.json`), `simulation_view`
  (the floating Simulations window: progress, the summary with a Wilson interval, a row per match opening it in
  Replay), `selftest_simulation` (its checks in all three self-tests), `autopass` (F2, F6
  and the stops: a pure function of a decision's `PassFacts`), `model_read` (Model's Read: the human seat's
  decisions evaluated through rmserve, on a thread), `eval_connection` (what an evaluation through the server needs:
  the featurizer's inputs from the engine's `--cards-frame` and the text table, the torch-free remote evaluator's
  connection, no socket told apart; Model's Read, the Replay evaluator and the Models tool share it), Replay's
  re-evaluation (plan §2.7): `replay_evaluator` (the Replay evaluator, ImGui-free: one thread taking jobs by priority,
  each a match's frames copied out of the Match, served policies and (decision, seat) items with an optional change to
  the tensors; each seat's own frame featurized, an LRU of featurized decisions, requests within the server's
  `max_batch` and request area, results streamed, cancel; Attribution's client too), `eval_cache` (the re-evaluations'
  cache `$XDG_CACHE_HOME/robomage/workbench/evaluations/<log hash>-<model hash>-<a|b>.rmev`: the model's file identity,
  the server's version, fitting the match, tmp + rename, a trailing hash, pruning), `reevaluation` (the served
  policies' evaluations merged into a match's episode steps as series of their own, `re p0`: the cache first, a
  handshake to check its versions, a job per seat, written and merged once whole), `reevaluate_dialog` (Analysis →
  Re-evaluate…: the served policies and seats), `selftest_reevaluation` (its checks: the stand-in RMIP server of
  `selftest_fake_server`, its values a function of each decision's tensors, in `--selftest-data`, rmserve with the
  reference policy in `--selftest-evals`), Attribution (plan §2.8): `attribution` (ImGui-free: a decision's units
  evaluated through the Replay evaluator at priority 10, staged (coarse units, the top groups' tokens and every slot
  and relation type, children on expand, Shapley's coalitions), the metrics against the unchanged evaluation,
  focus and rival, cancel, the cache `$XDG_CACHE_HOME/robomage/workbench/attribution/<log hash or live-…>/…bin`,
  the tints the views read, the omniscient frame's handles mapped, the slot statistics built from the corpus),
  `attribution_view` (the tool), `tokens_view` (the Tokens tool: a token type by its slots, the cells' heat),
  the Table layer (`table_view`) and the State Tree's Impact column (`state_tree_view`), `selftest_attribution`
  (their checks in all three self-tests; `ATTRIBUTION-COST` lines in `--selftest-evals`), Policy Compare (plan
  §2.10): `policy_compare` (ImGui-free: the policies a viewer can compare, per decision each one's π, V, argmax and KL /
  TV against a reference, the agreement overall, per seat and per turn, the ranked disagreements), `policy_compare_view`
  (the tool: π side by side at the decision, the divergence and value plots, the agreement, the ranked list jumping the
  cursor; its catalog popup bringing checkpoints in: served through `App::serve_model`, the replay re-evaluated with
  them, `App::compare_bring_in`), `selftest_policy_compare` (its checks in all three self-tests), the plan input (§2.11): `plans` (ImGui-free: a match's plan steps from the log's `PLAN` lines and the episodes, each seat's plan in force, the reserved card's handle per view, the menu rows' `reserve_margin` and how each plan ended, from `featurize::PlanState` over the seat frames; what a view may see of them; the Table's badges, the Game Log's lines), `plan_view` (the Inspector's and Choices' plan step, plan in force and Margin column), `model_spec` (an export's spec from the tables it was built on: Play and Simulate add `--feature-plan`), `selftest_plans` (its checks in `--selftest` and `--selftest-data`), `new_game_dialog`
  (decks, opponents, models, the choices kept as `new_game` in `settings.json`), `policy_catalog` (the runs directory's policies newest first, ImGui-free: a row per run's `final`, fixed point and other named checkpoint with its export formats, dated by `metrics.jsonl` else the files' times, `runs/latest` pinned first, periodic checkpoints, the seed and the live export hidden, old layouts' copies never; then the zipped exports; New Game's models and the Add row's suggestions; `selftest_policy_catalog` its checks), the Models tool (§4.1 item 4): `model_manager` (ImGui-free: the policy rows' filter, run and
  sort with `latest` first, each row's compatibility, its model manifest against the engine's tables' from `--cards-frame`, on
  `CompatChecker`'s thread), `model_manager_view` (the tool: the server strip, the table, Play against, Serve, Copy path),
  `selftest_model_manager` (its checks), `inference_server` (Settings → Models → Start the server: `rmserve` run for the session with the configured socket and policies, stopped with SIGTERM; a server already listening is used as it is; `selftest_inference_server` its checks with stand-in servers), `model_zip` (model exports read straight from the zip archives in `<repo>/models/` (git-ignored but for its README): `<archive>.zip!<member>` references, extracted for the engine into the workbench cache; zlib; `selftest_model_zip` its checks), `play_dialogs` (the concession's
  confirmation, the match result screen), `selftest_play` (Play's `--selftest-data` checks); the start page (plan §4.1 item 1): `start_data` (Play's recent games from the games directory with their `<stem>.game.json` sidecars and stderr result lines, recent replays with the replay cache's results, recent runs from `status.json`, the status blocks; never a replay), `start_page` (the page in place of the dockspace, its scan thread, the actions, lists and status), `selftest_start` (its checks in both self-tests); the Sideboard tool (plan §4.3 item 14): `sideboard_plan` (a seat's 75 and sideboarding facts from a frame, the plan's locks and balance, the next reply toward the planned deck by category and source card, `python/sideboard_guides.json`'s guides and a matchup's plan), `sideboard_view` (the tool: the 75 as cards, the plan, its sending through the play session, the guide's and the model's plans, Replay read-only), `selftest_sideboard` (its `--selftest-data` checks); Replay's data: `loader` (a decision log opened on a thread:
  the cached replay or the engine's `--replay --rmstate-dump --narrative`, the index, the episodes;
  progress, cancel), `subprocess` (`posix_spawn`, output into files, or Play's pipes in a process group), `replay_cache`
  (`$XDG_CACHE_HOME/robomage/workbench/replays/<log hash>-<engine hash>`), `rmlog` (the RMLOG v3
  header and replies), `match` (the index: per decision every viewer's frame offsets and its key,
  decider, turn, step; frames decoded on demand through an LRU; the games and sideboarding phases, the
  result; each seat's own log from its frames' event tables, the omniscient narrative cut at the replay's
  decision markers; Play's live match appended record by record from one seat's stream), `match_index`
  (the index kept as `index.bin` beside a cached dump: versioned, checked against the dump's size and
  modification time and the log's hash, rebuilt when stale or unreadable), `selftest_index` (its
  `--selftest-data` checks), `episodes` (trajectory episodes ↔ decision logs by name and `rmlog`, the join by
  decision key), `replay_session` (cursor, viewer, autoplay, the status bar's fields), `game_log` (the
  Game Log tool), `file_picker` (the modal file browser; its save mode), `run_browser` (a run directory's logs),
  `panels` (the tools' contents), `selftest_data` (`--selftest-data`, and `--selftest-evals`: the evaluations'
  tools on an `nn:` match's real evaluations); the Table: `table_model` (one
  viewer's frame as rows of piles: lands, other permanents, attachments with their host, identical
  permanents grouped; the hand, the players, the stack and its targets, blocks, menu links), `table_layout`
  (the fit; on a board too wide for legible cards, groups stacked and rows wrapped; every card's, strip's,
  step-bar cell's and stack object's rectangle, ImGui-free), `table_view` (the tool: drawing, state
  badges, combat lines, the middle strip, the step bar's stop toggles in Play, hover and selection, the
  magnifier, the decision's highlights, prompt line and buttons, clicks answering it in Play, combat
  planning: clicks and drags, attack labels, planned block arrows),
  `table_decision` (what a click on the Table answers: every decision but sideboarding — a priority (cast,
  play, activate, mana, pass), targeting, payment, combat, mulligan, card-picker, mode, number, trigger-order,
  name, unless or other row-only decision — its rows by the object or player they name, the buttons, the choice
  panel's rows, the cost still to pay and which cost it is, a number's values and the pips one leaves
  (`number_pips`), a discard plan's cards owed, the targets chosen so far, a damage assignment's lethal damage, the
  opening hand's facts, the row chosen in Replay), `priority_costs` (what each way of a priority decision costs,
  ImGui-free: a cast's mana cost, a keyword's or an alternative cost from the oracle text, an activated ability's
  from its script cost, `way_label`: "Cast Lightning Bolt {R}"), `table_combat` (`CombatPlan`: an attacker or blocker declaration planned on
  the Table and sent one reply per decision, `next_plan_step`; the engine cannot take a declared creature back),
  `card_plan` (`CardPlan`: cards planned on the hand and sent one reply per decision, `next_planned_row`: the
  London mulligan's bottom picks and a discard of several cards), `mulligan_plan` (`london_bottom_menu`,
  `next_bottom_row`), `card_picker` (the card picker's model, ImGui-free: a search's, dig's, scry's, surveil's,
  Ponder's, Doomsday's, delve's, Thoughtseize's … rows naming cards off the Table, grouped by zone with identical
  cards counted, the pile being built in its final order from the earlier picks of the same resolution, the
  filter; a discard's, sacrifice's, return's or legend's rows on the Table are its picks), `card_picker_view`
  (`CardPickerView`: the picker as a window inside the Table over the opponent's half, growing over the middle
  strip for a whole-zone pick; cards or a list, the filter, the pile, placement and Fail to find buttons,
  read-only in Replay), `choice_panel` (the choice panel's model, ImGui-free: a modal spell's modes with those
  chosen earlier in the cast, the triggers to order, a name-a-card decision's candidates grouped by decklist, a
  decision's buttons beyond the prompt line's six), `choice_panel_view` (`ChoicePanelView`: that panel as a
  window where the picker goes, rows or a searchable list, the named card magnified on hover, read-only in
  Replay); `selftest_live` (the live-game helpers the checks share), `selftest_decisions`, `selftest_choices` and
  `selftest_priority` check them on sculpted live games),
  `card_book` (a viewer's CARDS faces), `card_renderer` (`CardRenderer`, the text-face renderer, the
  rotate-and-fade pass), card images: `card_images` (the Scryfall cache's manifest, the printing
  overrides `printings.json`, which image a face shows, the cache's status), `image_textures` (the
  decode thread, halved levels, GPU textures in a bounded LRU), `image_renderer` (`ImageCardRenderer`,
  falling back to the text renderer), `printings_tab` (Settings → Card Printings), `selftest_images`
  (their checks in both self-tests), `table_backdrop` (the background: colour, the five generated textures, an image),
  `links` (the tools' shared hover and selection over handles and menu rows), `selftest_table` (the
  Table's checks in both self-tests); the other tools: `replay_tools` (Players, Choices, Decision
  Inspector, State Tree, Swings, Value Graph, Model's Read and the zone windows; the links' menu and stack
  targets each frame, next swing, the status bar's V), `tool_data` (the decision in the viewer's frame,
  once per cursor or viewer change; the match's evaluations; the Inspector's policy and value scale),
  `decision_frame` (what a viewer sees of a decision: frame, menu, the decider's episode step),
  `zone_model` (hand, library, graveyard, exile as a viewer knows them, `k_*` included), `state_tree`
  (the frame as a lazy tree generic over the SCHEMA), `evaluations` (series per seat and policy, swings,
  disagreements, turn bands), the views `players_view` (and the zone windows and zone tools), `choices_view`,
  `inspector_view`, `state_tree_view`, `value_views` (Value Graph, Swings, Model's Read), `magnifier`
  (shared with the Table), `tool_widgets` (grids, seat chips, zone icons, bars, swatches, sparkline),
  `selftest_tools` (their checks in both self-tests); the shell: `layout` (modes,
  tools, layouts as trees built with DockBuilder: the presets and the user's named layouts, read back
  from the dockspace), `settings` (`~/.config/robomage/settings.json`: layouts, engine, models, stops,
  image cache, keys, recent files …), `paths` (the repository from the binary's own
  path, the default engine binary and directories), `keys` (the action → key table, conflicts,
  capture), `settings_dialog` (Settings' tabs, key rebinding), `layout_dialogs` (Save Layout As…,
  Manage Layouts…), `dialogs` (the error dialog), `modal` (what the dialogs share), `theme` (the colour themes: eight palettes of the mock-up's tokens, the only source of colour,
  chosen in Settings → Appearance; `--theme`), `fonts` (the eight embedded UI font families,
  each regular and heavier, chosen in Settings → Appearance; `--font` / `--font-weight` /
  `--font-size`), `selftest`, `platform` (GLFW, screenshots)
- `third_party/` — vendored, unmodified: Dear ImGui (docking), ImPlot, stb, the UI fonts
  (`fonts/<family>/`); pins and licences in its README; only `make workbench` compiles them
- `tools/scryfall/fetch_images.py` — the workbench's card-image cache from the Scryfall API (stdlib only,
  its README): per vocab card and token script every paper printing, the oldest non-promo paper one's
  images downloaded (a token's from the token set of a card that makes it first), `manifest.json`; `--cards`, `--printing NAME=SET:NUMBER`, `--dry-run`, `--selftest`
- `tools/forge_fetch/` — pinned Forge script provisioning (above); `tools/meta_scraper/` — MTGTop8 →
  `.dk` scraper (stdlib only, its own README; `--manifest` records the scrape)
- `tools/onboard/` — the deck onboarding pipeline (its README):
  `onboard.py <stage|all|report|check>` over `bin/resources/decks/candidates/` (scraped decks, every
  deck's committed `<stem>.status.json`, the generated capability report `REPORT.md`), the pool
  `league/` and the designation manifest `designation.json` (training or held out); `mechanic_sizes.json` (findings grouped into mechanics,
  with size estimates)

**Learner (`learn/`, torch, its own venv; `learn/README.md`)**
- `learn/rmtrain` — the training program (`rmlearn/rmtrain.py`, `rmlearn/orchestrator/`): `start` /
  `status` / `tail` / `pause` / `resume` / `stop` / `set` / `eval` / `phase` / `bench` (`--decks
  league,heldout`: held-out decks too, playing and facing them paired) / `retable` (a stopped run onto
  the engine's tables after a vocab expansion, `orchestrator/retable.py`) / `add-decks` (a deck into a
  run's league, live or for its next start, `orchestrator/league.py`; the expansion procedure is
  `docs/rmtrain.md` §1.1) over a run directory
  (`runs/<name>`), the phases B0–B5, one GPU process (learner + inference server) and the actors
  ([`docs/rmtrain.md`](docs/rmtrain.md)); checks `learn/check_rmtrain.py` (`--smoke`: a tiny run)
- `learn/rmlearn/migrate.py` — checkpoints of an earlier layout onto the current one, by name (`--run`: a
  run's `ckpt/`, the originals kept in `ckpt.v1/`; `docs/rmtrain.md` §1.2); `learn/open_vocab_acceptance.py`
  — its acceptance against S0's fixtures (`full`, the gate's `gate`, `inputs`). `--plan-input`: a network
  without the plan input widened to it (`model.widen_plan_input`, bit for bit the same at every engine
  decision) and exported on the plan spec (`docs/rmtrain.md` §1.3; a run's `model.plan_input` widens a
  `run.start_from` checkpoint itself); `learn/plan_input_acceptance.py` — its acceptance on recorded matches
- `learn/rmlearn/plans.py` — the plan input's tallies: the training actors' recent plans (`rmtrain status`)
  and a benchmark's plans per policy, deck and card (results lines and the logs' `PLAN` lines)
- `learn/ablate.py` (`rmlearn/ablation.py`, `rmlearn/ablation_plot.py`) — ablations of a network's card
  inputs over a seeded sample of a run's recorded decisions: `identity` (a card's id row replaced by the
  unknown-card vector), `properties` (groups of card / text / ability / part table columns replaced),
  `report` and `plot` over a result directory (`<run>/ablation/<kind>-<checkpoint>`); the GPU's only
  process while it runs (`learn/README.md`)
- `learn/weight_map.py` — the weight map of a network snapshot, `docs/weight_map.md`: every tensor and
  what indexes it, the reserved and unfed input positions, each hidden unit's status (live, faint, off),
  the attention heads and relation biases, the pointer head's units by action category, linear probes,
  the change since `--previous`; per-position detail in `<run>/weight_map/<checkpoint>.json`. Run it
  after every new snapshot (a run's final network) and commit the document; its §9, the editing notes
  (the direct weight edits tried and their results), is kept by hand and carried over
- `learn/weight_edits/` — direct weight edits, run from the repository root with the learner's venv:
  the toolset `wedit/` (selectors by card, category and scenario, states on recorded decisions, linear
  reads, locating, installing and checking an edit; `docs/weight_map.md` §9 "The toolset") and its
  command `locate.py` (the weights associated with a card, category or scenario); `lab.py` (the
  snapshot, its tables and labels, recorded decisions, saving an edited network; the run, output
  directory and edit file from `WEDIT_RUN` / `WEDIT_OUT` / `WEDIT_EDIT`); the `hold2` edit's task scripts
  and `hold2.json` (the timing rules being written into the weights: the card class, hold, release, the
  link exemptions, the pass limits of each task); the plan input's seed edit `reserve.json` and its
  stages (`reserve_games.py` the self-play sets, `reserve_open.py` the opened control, `reserve_units.py`
  the rules' pointer-head units, the release unit's refit and the keep rule (installed in the pointer head's
  direct block, `model.install_keep`), `reserve_check.py` the exact,
  plan-step, learner and game checks, `reserve_diagnose.py` each plan followed to its end, `reserve_keep.py`
  the keep rule's flips, the release unit at end steps and the report; `reserve_common.py` shared; outputs
  under `runs/plan-input/`); the second seed, `reserve_direct.py` with `reserve_direct.json` (hold, release
  and respond written into the direct block of `plan-reserve-12h-2`'s final network, `model.install_rule`:
  the grid's networks, the chosen one as `seeded2.pt`, the exact check and the report; outputs under
  `runs/plan-input/seed2/`); datasets, fitted units and edited
  networks stay under `runs/weight-edits/` (git-ignored); results go into `docs/weight_map.md` §9

**Python (`python/`, stdlib only)**
- `scripted_core.py` — the rule-based scripted agent's decisions (`ScriptedCore`, all `scripted:*`
  tiers) over an abstract view of a decision (card names, engine enum names)
- `rm_agent.py` — the agent on RMSTATE: one seat's decoded frames and `k_*` tables as the core's
  view (`SeatFrames`, `FrameView`), card knowledge from `CARDS`' structured columns (`FrameCards`)
- `explore_agent.py` — the `explore` / `explore:patient` coverage fuzzer's decision rule
  (`explore_choice`, called by `ScriptedCore`; ported to C++ as `src/agents/explore.h`)
- `rm_driver.py` — the agent-game driver on `--machine`: engine subprocess, frame read, reply
  write; scripted tiers, explore, `first`, `actions:`; `run_games` / `play_game`; its own CLI
  (`CLI_FLAGS`); runs the `smoke` tier's games and the corpus recording
- `rmtb.py` — RMTB reader (`docs/featurizer.md` §4.4), stdlib `struct`
- `teacher.py` — the scripted agent (`--tier`, default hard) as a labeller on the machine protocol
  (stdin frames, stdout replies; the engine's `--teacher-a/-b`); reseeds `random` with `--seed` and
  resets at each match of the stream, `--record FILE` keeps the bytes read
- `rmtraj.py` — trajectory episode reader (`docs/trajectory_format.md`): each step's tensors
  expanded to the featurizer's layout
- `rmstate.py` — RMSTATE decoder built from the SCHEMA frame (stream reader, row dicts, the
  `--state-dump json` renderer); `rmstate.py dump FILE` prints JSON lines
- `record_corpus.py` — re-records the replay corpus with the live scripted agent, plus explore
  `--no-auto-mana` games (`make regen`)
- `sideboard_guides.py` + `sideboard_guides.json` — the league sideboard guides
  (`docs/sideboard_guides.md`'s machine-readable copy, with the held-out matchups) and the
  `scripted:hard+sb` tier's sideboarding over them
- `pycheck.py` — the kept Python's checks (Python decoder vs the engine's JSON, refusals, the
  self-lethal guard, the driver's seeds and imports, the sideboard guides against their doc and
  the decks, `scripted:hard+sb` bo3 matches at the guides' targets), run by the `smoke` tier (its `featurize` /
  `traj` parts by those tiers)

**Tests (`tests/`)**
- `tests/scenarios/*.json` — the rules-regression and state-format / knowledge sharpness scenarios
- `tests/cli/<name>.json` + `<name>.out` — the `cli` tier's sessions (engine flags and stdin lines)
  and their golden stdout (`robomage_check --tier cli --record` rewrites them)
- `tests/embed/tokens_golden.jsonl` — the text tokenizer's golden ids (`make_goldens.py tokens`)
- `tests/parse_report/vocab.json` — the vocab cards' known parse-report findings (`docs/rules_deviations.md`
  §2.8; `robomage_check --tier vocab --record` rewrites it)
- `tests/corpus/<name>.rmlog` + `<name>.replay` — the replay corpus (decision log and its replay
  baseline; `docs/ci.md`)
- `tests/open_vocab/` — the open-vocabulary refactor's fixtures: the
  decision sources, every pre-refactor network's outputs on them (`learn/open_vocab_baseline.py`), and
  `inputs.json`, the decisions' recorded inputs (`learn/open_vocab_acceptance.py inputs`)

**Docs (`docs/`)** — `ci.md` (the gate), `game_running.md` (running games), `state_format.md`
(RMSTATE), `knowledge_store.md` (the sidecar), `featurizer.md` (the featurizer and the network
contract), `trajectory_format.md` (trajectory episodes), `actor.md` (the continuous actor, its
schedule, status and results files), `inference_protocol.md` (remote evaluation),
`rules_deviations.md`, `sideboard_guides.md` (the league sideboard guides; `python/pycheck.py` parses its
tables), `rmtrain.md` (the training program), `weight_map.md` (the current snapshot's weights: layout, unused
positions, known relationships, the edits tried; generated by `learn/weight_map.py`),
`mtg_comprehensive_rules.md` (the rules reference); plans:
`league48h_plan.md` (the next training run), `league26_24h_plan.md` (the same run in 24 hours),
`workbench_plan.md` (the analysis-and-play GUI), `plan_input_plan.md` (a plan input for reserving mana: built, seeded by weight edits twice and trained three times; results in its §8), `llm_play_plan.md` (deferred).
