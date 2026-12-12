# The workbench: a GUI for analysis and play (`rmwork`)

## 1. Overview and build

The workbench is a desktop application. It replays recorded games as each viewer saw them, plays live games against an agent, runs
batches of agent-against-agent matches, and shows what a policy thinks of a decision and why. Code:
`tools/rmwork/` (§13). Tested by the gate's opt-in `workbench` tier (§12).

```bash
make workbench                 # bin/debug/rmwork (BUILD=RELEASE: bin/release/); not part of plain make
bin/debug/rmwork --open tests/corpus/<name>.rmlog --view omni
```

| | |
|---|---|
| Built on | Dear ImGui (docking), ImPlot, stb (`third_party/`), GLFW 3 (`pkg-config glfw3`), OpenGL 3, zlib |
| Links | the std-only RMSTATE decoder, the agents' frame reader, the CLI's board renderer, `src/featurize/`, the torch-free remote evaluator, `src/inference/`. No engine TU, no libtorch |
| The engine | always a subprocess: Settings → Engine's binary (default `bin/<config>/robomage`) in its working directory (`bin/`); `--engine PATH` for one run |
| `robomage_nn` (`make actor`) | beside the engine, for a model or served-policy agent (`nn:…`) in Play and Simulate. A replay runs the plain `robomage` |
| `rmserve` (`make actor`) | for every evaluation the workbench asks for itself: Model's Read, re-evaluation, Attribution, Policy Compare's added checkpoints |

**A view shows nothing its viewer cannot see.** Every tool reads the current viewer's own STATE and
CARDS frames (seat A, seat B or omniscient) and nothing else; Play keeps only the human seat's frames.
Of a decision, the deciding seat and the omniscient viewer see the menu and the decider's
evaluations; the other seat sees only whose decision it is. Of a match's evaluations a seat view sees
its own seat's, Omni both. Hidden cards are never named.

Tools that are planned but not built, and known gaps, are in `docs/roadmap.md` ("Workbench").

## 2. Modes, layouts and the start page

**Modes.** *Replay* shows a recorded game, *Play* a live one. Each has its own dockspace and copy of
every tool, so each keeps its layout (the toolbar's switch; View → Play / Replay).

**Layouts.** Tools are dockable tabs, closed and reopened from View. Four presets (View → Reset
Layout applies the mode's own):

| Preset | Tab groups |
|---|---|
| Replay (ImHex) | Table + Sideboard · Inspector + Players · State Tree + Swings · Game Log + Choices + Model's Read · Value Graph |
| Play | Players · Model's Read · Table + Sideboard · Game Log + State Tree · Choices |
| Analysis | Inspector · Attribution · Choices + Game Log · Swings + State Tree + Tokens · Value Graph + Policy Compare · Model's Read + Players |
| Table only | Table + Sideboard · Choices + Game Log |

View → Save Layout As… keeps the current arrangement under a name, per mode (Manage Layouts… renames
and deletes). The Models tool and the zone tools are in no preset.

**The start page** takes the work area when nothing is open: at start (unless a flag opens or names
something; setting `start_page`; `--start-page` forces it), from File → Start Page and after File →
Close. It holds the actions (New Game, the Opens, Open Episodes, Simulate Match), Play's recent games, recent
replays and recent runs (double-click opens), and the status of the engine, card images, the
inference server and the files.

**Shell.** Settings → Appearance chooses among eight colour themes and eight embedded fonts. The
status bar shows the decision `n / N`, game, turn, step, deciding seat, V, and the engine's and the
inference server's health. A failure (the engine exits, a frame does not decode, the server is lost)
opens an error dialog with the command and the output tail.

## 3. Menus and keys

| Menu | Entries |
|---|---|
| File | Start Page; Open Replay (.rmlog)…, Open Trajectory Episode…, Open Run Directory…, Open Episode Directory…, Episodes; Simulate Match…, Simulations, Open Simulation…, Recent Simulations; Open Recent; Save Decision Log…; Close Game / Replay; Exit |
| Edit | Settings… (tabs: Table, Card Printings, Keys, Appearance, Engine, Models, Stops) |
| View | each tool, Zones, the presets and saved layouts, Save Layout As…, Manage Layouts…, Reset Layout, Play / Replay |
| Game | New Game vs Model…, Sideboard…, Concede Game, Concede Match |
| Analysis | Re-evaluate…, Explain Decision (Attribution), Tokens, Compare Policies…, Biggest Swings, Models |

Keys are rebound in Settings → Keys (a chord another action answers to in the same scope is
refused). Defaults (`keys.cpp`; the settings key in brackets):

| Action | Default | Scope |
|---|---|---|
| First / previous / next / last decision (`replay.first`, `.prev`, `.next`, `.last`) | Home / ← / → / End | Replay |
| Re-evaluate the replay (`analysis.reevaluate`) | Ctrl+E | Replay |
| To end of turn (`play.to_end_of_turn`) / Skip turn (`play.skip_turn`) | F2 / F6 | Play |
| Pass priority (`play.pass`) | Space | Play |
| Magnify the card under the pointer, held (`magnify`) | Q | any |
| Open Replay (`file.open_replay`) / Open Run Directory (`file.open_run`) | Ctrl+O / Ctrl+Shift+O | any |
| Save Decision Log (`file.save_decision_log`) | Ctrl+S | any |
| Start Page (`file.start_page`) / Close (`file.close`) | Alt+Home / Ctrl+W | any |
| New Game vs Model (`game.new`) / Simulate Match (`game.simulate`) | Ctrl+N / Ctrl+Shift+N | any |
| Explain the decision (`analysis.explain`) | Ctrl+Shift+E | any |
| Settings (`edit.settings`) | Ctrl+, | any |

In Choices ↑ / ↓ move the highlight and Enter submits.

## 4. Tools

Every tool follows the cursor's decision and the viewer. Hover and selection are shared: an object,
player or menu row hovered in one tool is outlined in the others.

**Table.** The board, MTGO-style: the opponent's lands and other permanents on top; the middle strip
(turn, step, deciding seat, the twelve-step bar, and the stack when not empty: each object with its
controller, X, modes and targets); the viewer's permanents, lands and hand below; a chip per player
(life, counts, counters, designations, floating mana, effects, emblems). The opponent's hand is a
count. Attachments peek above their host. Cards size themselves to fill the panel; on a board too
wide for 69 px cards, interchangeable permanents stack into a pile with `×n`, then rows wrap. Cards
show their state (tapped, post-layer P/T, damage, counters, designations …); attackers stand forward,
an arrow runs from each blocker to its attacker, and hovering a stack object lights its targets. The magnifier (hold Q, or right-click) shows a card large with its
state, both faces of a double-faced card. At the viewer's decision what a row acts with glows and a
prompt line says what is decided (§6.2). The background is a colour, one of five textures or an image
(Settings → Table).

**Players and zone windows.** A box per player (agent, deck, life, counters, designations, zone icons
with counts). A zone icon opens a floating zone window (also zone tools, View → Zones): graveyard and
exile newest first; a library only at the positions the viewer knows; the opponent's hand only the
cards revealed or known, the rest a counted card back.

**Choices.** The menu rows, ► on the row chosen (Replay), π bars of the shown policy with π and μ. In
Play a click selects; Enter or a double-click submits.

**Decision Inspector.** A Name / Value grid: the decision, turn, step, deciding seat and agent, the
pending query and cost; V per policy (a radio: the deciding seat's scale or Player A's), H(π),
log π(chosen), μ's support, policy version, the teacher's label; then the menu with π per policy. Its radio chooses the *shown policy* the other tools use.

**State Tree.** The frame as a tree generic over the SCHEMA: game, players with their zones and
objects, the stack, then every table, row and column (schema name, storage, semantic tag, value).
When another tool's hover changes, the tree scrolls to that object's row.

**Game Log.** A seat view shows that seat's own log, built from its frames' event tables; Omni the
engine's narrative. A click on a line goes to its decision.

**Value Graph.** V per seat and policy on Player A's scale over the match, with turn bands, game
boundaries, each game's result, a life strip and the cursor; click or drag scrubs; the legend toggles
series.

**Swings.** The largest |ΔV| between a seat's consecutive decisions and to the game's result; in Omni
also the seats' disagreement (A's V against −V of B at adjacent decisions). A click goes to the
decision.

**Model's Read.** The deciding seat's (a seat view: its own) V, the shown policy's preferred row with
its π, the model, and a sparkline of the seat's values so far.

**Sideboard.** One seat's 75 as cards (deck by type, sideboard, counts). It comes to the front at the
human's sideboarding phase (§6.4); in Replay it follows the cursor, read-only.

**Models.** The policy catalog of the runs directory, newest first: each run's `final`, fixed points
and other named checkpoints with their export formats; `runs/latest` pinned first; then the zipped
exports (periodic checkpoints, the seed and the live export under Show all). Each row's model
manifest is checked against the engine's tables (`featurize::check_compatible`: exact for an export,
the checkpoint rule for a checkpoint-only row; an incompatible row names `rmtrain retable <run>`). A strip shows the inference server with Start / Restart / Stop. Actions: Play against, Serve
(the row added to Settings → Models' policies), Copy path.

**Attribution, Tokens, Policy Compare:** §8. **The Simulations window:** §7.

**Card images.** Cards are drawn from the Scryfall image cache (`tools/scryfall/fetch_images.py`, its
README; the workbench never touches the network), else by the text renderer (name, cost, type line,
oracle text, P/T). Settings → Card Printings: images or text, the cache's directory and status, and
per card its paper printings; choosing one overrides the default (the oldest non-promo paper
printing), and one not downloaded has a Fetch button that runs the script.

## 5. Replay

**Opening.** File → Open Replay (`--open LOG`) replays a decision log on a thread, `<engine> --replay
LOG --rmstate-dump DUMP --narrative`. The dump (every
viewer's frames at each decision), the narrative and the decision index are cached (§10) under the
log's and the engine's hashes, so a rebuilt engine replays again; frames are decoded on demand. A log
that stopped without a result opens to the decision it stopped at.

**Episodes and runs.** File → Open Trajectory Episode (`--episode FILE`) opens the episode's decision
log with it; each step joins the decision of its key, giving μ, policy versions, evaluations and
teacher labels. A log's own episodes (beside it, in `<run>/episodes/<purpose>/`, or an actor's
`traj/`) join whenever it is opened. File → Open Run Directory (`--run DIR`) lists a run's logs by
purpose, with a filter and "with episodes only".

**The Episodes window.** File → Open Episode Directory… (`--episodes DIR`; the start page's Open
Episodes) indexes a directory of recorded matches: every `*.rmtraj` under it at any depth, grouped
into matches with their decision logs (beside the episodes, `<run>/rmlog/<purpose>/` for
`<run>/episodes/<purpose>/`, an actor's `rmlog/` for its `traj/`, else the episodes' `rmlog`
attribute). So it opens an unzipped set of matches (a directory per match holding `match.rmlog` and
`match.g<n>.rmtraj`), a `--trajectory-out` directory, or a whole run. A log with no episode is not
listed. Everything shown comes from the files, never from their names: the episodes' attributes
(`docs/trajectory_format.md` §3.1) and the log's header and replies. Only the start of each episode
is read (the RMTB meta, and the `plan_step` array of a version 4 episode), on a few threads with
progress and Cancel in the window, so a run's 30,000 episodes (17 GB) index in seconds and nothing is
cached between sessions. A file that is no episode or log, is cut short, or belongs to another match
than its log is left out and counted ("N files left out": a click lists them).

The window floats over either mode and stays open while a match from it is looked at. File →
Episodes shows it again (indexing the last directory, setting `episodes_dir`, when it holds no
index).

- **Matches** (left): name (the log's path under the directory), seat A's and seat B's deck (the
  match winner's in green), the seats' agents (paths reduced to file names), result (`A 2-1`,
  `cap 1-0`, `draw 0-0`, `quit`, `unfinished`), games (a letter each: `A`, `B`, `=` draw, `c` cap,
  `q` quit, `-` never started), the match's decisions, the seats' policy versions, the seed. A click
  on a header sorts by it, again for the other direction. A row's tooltip has the log, the seeds and
  each game's winner, end, decisions, steps and plan steps.
- **Filter**: words, each found in the name, a deck, an agent, the result or the format (case
  ignored); Draws, Capped and Plans keep the matches with a drawn game, a capped game, a plan step.
- **Opening**: a double click, or Enter on the selected row (up / down move the selection), opens the
  match's log in Replay, where its episodes join; the open match's row is in the accent colour. The
  two arrow buttons open the match before / after it in the list as filtered and sorted. A match
  whose log was not found cannot be opened.
- **Statistics** (right), over the rows shown: matches, games, episodes; decisions per game (mean,
  longest); capped and drawn games; games and matches won by seat; plan steps; per deck the games
  played with it and the share won, overall and as seat A and B (a mirror game counts twice; a click
  on a deck filters by it).

**Navigation.** The toolbar: first, previous, play / pause, next, last, next swing; the viewer toggle
A / B / Omni; in a best of three the list of games and sideboarding phases.

**Imported games.** A log whose `FLAGS` has `imported=A|B` (a recorded human game,
`docs/game_running.md`) is marked beside the viewer toggle: "IMPORTED · seat X's hidden cards are
inferred" (secondary text), and on the views that show those cards, the omniscient one and the
inferred seat's own, "IMPORTED · this view is partly invented" in the error colour; the toggle's
tooltips and the status bar's mode field ("imported, seat X inferred") say so too
(`Match::inferred_seat`, `Match::view_inferred`).

**Re-evaluation.** Analysis → Re-evaluate… chooses served policies (Settings → Models' numeric ids)
and seats. Each policy evaluates each seat's decisions in that seat's own frame (`featurize_seat`,
never the omniscient frame) through `rmserve`, on the Replay evaluator's thread. The results join the
match's evaluations as series of their own (`re p0 v12` beside a recorded `p0 v12`); a second run
replaces them. Settings → Models' "Re-evaluate a replay when it opens" (on by default) does this for
every served policy and both seats, silently with no server.

- **The spec.** A policy is evaluated on the spec its export was built on, read from its tables
  (`model_spec`: the plan input's or the plain one; an export with no tables found is taken as plain).
  A connection to the server carries one spec, so the policies are evaluated in a job per seat and
  spec, the evaluator connecting again between them; both specs' featurizer inputs are loaded from the
  same engine. A served policy the workbench featurized for on the wrong spec (or one on the
  recent-event history, which is deprecated and not supported: `docs/featurizer.md` §3.7) is refused at the handshake, the error naming the spec it was featurized on.
- **The plan input** (§9). A plan-spec policy sees each decision as the engine's `nn:` agent saw it:
  the seat's frames are walked in order with the featurizer's plan state (observed at the seat's own
  decisions, skipped at its other frames) and the plan the match recorded is set at each plan step (the
  log's `PLAN` lines, the episodes' plan steps), so a decision under a plan carries its plan token. The
  plan step at every plan point of the seat is evaluated too: π over its plan rows and V, kept beside
  the decision's. A match that recorded no plan (an explore game, a plain policy's) is evaluated with
  no plan in force, its plan points' plan steps evaluated all the same: what the policy would plan
  there. A plain policy on a log with `PLAN` lines is evaluated as on any other log.
- **The cache.** Per (log, model file, engine, featurization, seat), with the server's version, the
  recorded plans' hash and the plan points' evaluations; a stale entry is evaluated again, and a cached
  replay needs no server. A rebuilt engine re-evaluates.
- **Removing a series.** The dialog lists the replay's re-evaluated series, each with Remove: the
  series leaves the match's evaluations (its plan steps' too) and its cache entries are deleted; a
  running re-evaluation is cancelled first.
- **`--reeval-report`** prints, when the window closes, how each re-evaluated series compares with each
  recorded one: the decisions and plan steps both evaluated per seat and the largest difference of V and
  log π (`REEVAL-MAX` last). The model that played, served again, reproduces its episodes to float
  noise.


## 6. Play

### 6.1 New Game and the engine

Game → New Game vs Model chooses your deck and seat, the opponent and its deck, best of one or three,
the seed, auto-mana and Model's Read (kept as `new_game`). The engine runs as

```
<engine> --machine --game-seed N --deck-a … --deck-b … [--bo3] [--no-auto-mana] [--feature-plan]
         --decision-log <games>/<time>-<seed>.rmlog --agent-<opponent's seat> <spec>
```

with the human's seat on the RMSTATE stream (`docs/state_format.md` §9).

| Opponent | Engine | Agent |
|---|---|---|
| a model export (default `runs/latest`) | `robomage_nn` | `nn:<export>` |
| an inference server's socket | `robomage_nn` | `nn:remote:<socket>` |
| explore, random | `robomage` | `explore`, `random` |
| the scripted agent | `robomage` | `first`, taught by `python3 python/teacher.py --tier hard` at `--teacher-mix 1` |

The tools show the newest decision; earlier ones are browsable read-only (the toolbar's Latest
returns). A game stopped without a result gets `QUIT` appended
to its log, so Replay opens it. File → Save Decision Log copies the log.

**Model's Read**, when asked for, evaluates each of your decisions through `rmserve` (Settings →
Models' socket and policies); the values and π join the decisions for every evaluation tool. No
server is a note, not an error.

### 6.2 Answering decisions

Every decision can be answered in Choices. On the Table, at your pending decision (elsewhere the same
highlights show read-only, the chosen row marked): what a row names glows, the prompt line holds the
rows naming nothing as buttons, and an object several rows name opens a popup of them.

| Decision | On the Table |
|---|---|
| Priority | playable cards and activatable permanents outlined; a click casts, plays, activates or taps for mana; a card with several ways opens a popup naming each with its cost; rows naming a card off the Table (flashback, escape, companion) are buttons; Pass or Space passes |
| Opening hand | Keep and Mulligan buttons; the London bottom picks planned on the hand, sent by "Put N on the bottom" |
| Targets, divided damage | legal targets and player chips lit, the rest dimmed; earlier targets numbered; one click per point of divided damage |
| Mana payment (`--no-auto-mana`), costs paid with a card | the cost left as pips; a click taps a lit source; a Phyrexian pip's two buttons; an alternative cost's exile and convoke's taps are picks; Cancel casting |
| Attackers, blockers | planned, since the engine cannot take a declared creature back: a click plans or unplans an attacker (a click on a planeswalker retargets it); a blocker then an attacker, or a drag, plans a block; the confirm ("Attack with N", "Block with N") sends the plan one reply per decision and stops where the engine refuses it |
| Combat damage among blockers | blockers lit with "lethal N"; a click assigns it; Done |
| Search, dig, scry, surveil, top / bottom, delve's cards, a revealed hand | the card picker, a window inside the Table: the rows' cards by zone, a filter, the pile being built in its final order, buttons for rows naming no card |
| Discard, sacrifice, return, legend rule | cards on the Table are picks; a discard of several is planned on the hand, sent by "Discard N" |
| Modes, trigger order | the choice panel, a window where the picker goes: a row per mode (those chosen earlier ticked) or trigger |
| X, delve's count | a stepper on the prompt line, bounded by the rows, with the cost the value leaves |
| Name a card | the choice panel's searchable list, grouped by decklist |
| Yes / no, unless costs, other row-only choices | prompt-line buttons; more than six go to the choice panel |

### 6.3 Passing: F2, F6 and stops

Auto-pass is client-side (`autopass`). A plain priority pass with an empty stack is answered by itself in a step without a stop. Stops are per
step, for your turn and the opponent's: Settings → Stops, or a click on a step of the Table's step
bar. **F2** passes until a later turn, a decision that is not a plain priority pass, or a new object
on the stack. **F6** takes the first row at every decision until a later turn.

### 6.4 Sideboarding

The engine's phase is one swap at a time (a card in, then a card out; Done only at a balanced deck).
In the Sideboard tool clicks plan the whole exchange; Confirm, once balanced, sends it one reply per
decision and stops with the reason if a menu lacks the planned row. The tool offers the league guide's plan for the matchup (`python/sideboard_guides.json`) and shows the model's π over the current decision's rows when Model's Read ran.

### 6.5 Concession and the result screen

Game → Concede Game / Match asks first and sends `-2` / `-3`. The match's end opens the result screen: the winner, the bo3 score and each game's winner,
your values' curve when Model's Read ran, and Open in Replay, New Game, Close.

## 7. Simulate

File → Simulate Match… runs matches between two entrants with no human seat, headless. Per seat: the
agent (a model export, a served policy, the scripted agent, explore, random), a model's options
(Argmax or a Temperature) and the deck. Then: best of one or three, the number of matches, the first
seed (match *i* plays `--game-seed` seed + *i*), Alternate seats (odd matches swap the entrants),
auto-mana, and the parallel jobs (0: a quarter of the hardware threads).

A match is judged from its engine's exit and output: a `FATAL` line, a nonzero exit or no result line
fails that match alone. Each batch is a directory (§10) of `m<NNN>.rmlog`, `m<NNN>.stderr` and
`simulation.json` (configuration, tally, and per match its seed, seats, state, result, games,
decisions, time). Cancel kills the running engines and keeps the finished logs.

One match opens in Replay when it ends. Several open the floating Simulations window: past
simulations, progress, the summary (per entrant matches and games won; draws, failures, cancels; with
alternating seats entrant 1's score and its 95% Wilson interval, a draw counting half, else the wins
by seat), and a row per match that opens it in Replay, or a failed one's error.

## 8. Attribution and Policy Compare

### 8.1 Attribution

Which inputs move a policy's value and policy at a decision, by occlusion: the deciding seat's frame
is featurized, then evaluated through `rmserve` unchanged and with one *unit* of input changed. The
tensors are changed, never the frame (`src/featurize/perturb.h`; `rmfeat --perturb`).

| Metric | Meaning |
|---|---|
| `dv` | ΔV on the deciding seat's scale (or Player A's, the Inspector's radio) |
| `tv`, `kl` | total variation and KL(π ‖ π′) between the two policies over the menu |
| `dlogp` | Δ log π of the focus row |
| `dmargin` | Δ(log π(focus) − log π(rival)) |
| `flip` | the changed argmax is a row the unchanged policy ranked below its own |

The focus row is the chosen row in Replay and the shown policy's argmax in Play, or a Choices row
clicked; the rival is the next-highest π, or a row Shift+clicked. The tool's target is V, TV,
log π(focus) or focus vs rival.

| Unit | Change |
|---|---|
| Token | removed with its relations, the rest renumbered; never a menu token (nor a plan step's plan row); the plan token ("plan: reserve Brainstorm") is a unit of its own |
| Zone group | every token of a player's zone (`A:hand`, `B:battlefield:lands`, the stack, a player's knowledge rows, …) |
| Card | every card slot holding it set to none, its abilities' slots cleared: read as a face-down card, every copy at once |
| Slot | one FEATURE_SPEC slot of one token type, in every token of the type, set to its baseline |
| Cell | one slot of one token |
| Relation type | every relation of one registry type removed |

**Baselines** for a slot or cell: `none` (the featurizer's encoding of absence), `mean` (numeric
slots at their mean, categorical at their most frequent value) and `resample` (4 draws, the metrics
averaged). The last two read the slot statistics, built on first use from six corpus logs (§10);
until then the tool uses `none` and says so.

**Staging.** (1) The coarse units: zone groups, players, the stack, single-row tokens, cards. (2) Every token of the three groups that moved the target most, and every slot and
relation type present. (3) Expanding a row asks for its children (a token's cells). The `shapley`
method samples 8 permutations over the top 12 units. Jobs run on the Replay evaluator above
re-evaluation's priority; a cursor move (Replay) or the next decision (Play) cancels. Results are
cached as raw evaluations, so changing the target, focus or rival evaluates nothing.

**Where.** Replay attributes the cursor's decision while the Attribution or Tokens tool is open, or
on Analysis → Explain Decision: in the viewer's seat frame, in Omni the decider's. Play attributes on
Explain or with Auto ticked, after Model's Read's evaluation. A seat view at the other seat's
decision gets nothing. The policy is the tool's choice among the served ones; one on the plan input's
spec has the decision featurized with the seat's plan state (as re-evaluation, §5), and at a plan point
the tool's **Plan step** tick (`--attr-plan-step`) attributes the plan step in place of the decision:
the targets are then V and π over the plan rows, the focus the plan made.

**Views.** The tool: a ranked list with signed bars and the metrics, labelled at the *state* level
("Player A · life", "Counterspell ×2") or the *tensors* level (the spec's token types and slots). The Table layer tints each card, player chip and stack object by its unit's
value. The State Tree gets an Impact column. The **Tokens** tool shows the decision's tokens one type
at a time by their slots, the evaluated cells as heat. It needs no server: the featurizer's inputs
are loaded from the engine when no evaluation has loaded them. With no served policy to tell the spec
it reads a match that has plan steps or `PLAN` lines on the plan input's spec (the `plan` token type,
and with Plan step ticked the `plan_option` rows), any other match on the plain one.

### 8.2 Policy Compare

Compares two or more of a match's evaluation series (recorded and re-evaluated) that the viewer sees
against one of them, the reference (by default the last in id order: the policy served last). Play
compares the decisions Model's Read evaluated.

- **At the decision**: per menu row each policy's π as a bar, its argmax marked, the chosen row ►;
  per policy V, KL and TV against the reference.
- **Across the game**: KL or TV per policy and V over the decisions, scrubbable; per policy the
  argmax agreement overall, per seat and per turn, mean KL and TV; a ranked list of the decisions
  that diverge most (optionally "argmax differs only"), each jumping the cursor.
- **Plan steps** (§9): at a decision whose plan step the compared policies evaluated, a second table
  above the menu's: per plan row ("no plan", "reserve <card>") each policy's π, the plan made ►, V, KL
  and TV against the reference. A plan point with no recorded plan step (§5) is compared the same way.
  The plan steps are never counted among the decisions: the agreement table's "plans differ" column
  counts, of the plan steps both evaluated, those where the policy's argmax plan is not the
  reference's; the ranked list holds them among the decisions, marked "plan"; `--compare-report` prints
  both.
- **Metrics**: π = exp(log π) over the menu rows; KL(ref‖p) = Σ π_ref (log π_ref − log π_p), in
  nats; TV = ½ Σ |π_ref − π_p|; argmax is the first row within 1e-5 (absolute plus relative, on log π) of the largest π, the `nn:` agent's argmax rule, so rows a policy weighs the same are one preference; agreement counts the
  decisions both evaluated.
- **Add checkpoints…** (Replay) lists the policy catalog; the ticked rows are served (a server the
  workbench runs is restarted) and the match re-evaluated with them. An external server is not
  changed: the tool names the `rmserve --policy ID=MODEL` line it needs.

## 9. The plan input

A policy on the plan input's spec (`docs/featurizer.md` §3.8) takes plan steps: it reserves an
instant-speed card in hand or makes no plan. A log with `PLAN` lines is replayed with
`--feature-plan`; the plans are then derived per decision from each seat's frames
(`featurize::PlanState`) and checked against the log and the episodes.

| Where | What is shown | Who sees it |
|---|---|---|
| Table | a "Reserved" badge on the reserved card while its plan is in force; "Breaks plan" on a card whose menu row has a negative reserve margin | a view that sees that hand |
| Inspector, Choices | the plan step's rows (► chosen, π, μ), "Plan step" and "Plan · A/B" fields, a Margin column ("—" for a row that spends no mana) | the step and margins: the deciding seat and Omni; the plan in force: its own seat and Omni |
| Game Log | a line for each plan made and ended (cast, left the hand, dropped) | a seat's log: its own plans |
| Value Graph, Swings | plan steps as triangles, coloured by seat, filled for a reserve | as the series |

A plan step is a sub-step of the decision it came before, not a cursor stop (`--plan-step K` opens
the K-th's decision). Play and Simulate add `--feature-plan` when a model agent is on the plan spec,
read from the tables its export was built on (`model_spec`); Simulate refuses a plan-spec model
against a plain one and counts each entrant's plans.

**Evaluating with the plan input.** Re-evaluation, Attribution, the Tokens tool and Policy Compare
work on plan-spec policies (§5, §8). A plan step's rows in the Inspector and Choices carry every
evaluation over them, a re-evaluation's after the episode's; a plan point that was evaluated but has
no recorded plan step is shown as "Plan point · A/B" with no row chosen.

**Model's Read in Play.** With a served policy on the plan input's spec, the human seat's decisions
are featurized on that spec with the seat's own plan state; the human makes no plan, so none is ever
in force. At each of the seat's plan points the plan step is evaluated as well, and Model's Read
shows the policy's plan as a hint: "Would plan · Reserve Brainstorm (0.62)" or "No plan (0.91)", with
the plan rows' π in the Inspector and Choices. Only the human seat's own frames are read. In Replay
the same line reads the plan step's evaluations ("— planned" when it is the plan the seat made).

## 10. Files and directories

`$XDG_CONFIG_HOME` defaults to `~/.config`, `$XDG_CACHE_HOME` to `~/.cache`, `$XDG_DATA_HOME` to
`~/.local/share`; `--config-dir DIR` replaces `$XDG_CONFIG_HOME/robomage`. Caches are written under a
temporary name, renamed, and pruned oldest first past their limit.

| Path | Contents | Limit |
|---|---|---|
| `$XDG_CONFIG_HOME/robomage/settings.json` | `theme`, `font`, `table_background`, `images`, `engine` (binary, workdir), `models` (socket, policies, run_dir, start_server, reevaluate_on_open), `stops`, `keys`, `layouts`, `tools`, `recent`, `episodes_dir`, `new_game`, `simulate`, `start_page` | |
| `…/robomage/workbench/imgui.ini` | both modes' dock layouts | |
| `…/robomage/printings.json` | per-card printing overrides | |
| `$XDG_CACHE_HOME/robomage/workbench/replays/<log hash>-<engine hash>/` | a replay's dump, narrative and `index.bin` | 4 GB |
| `…/workbench/evaluations/<log hash>-<model hash>-<engine hash>-<plain\|plan>-<a\|b>.rmev` | re-evaluations (the engine binary's path, size and modification time; the featurization) | 512 MB |
| `…/workbench/attribution/<log hash or live-…>/` | attributions per decision, seat, model, method | 256 MB |
| `…/workbench/slot_stats/<spec hash>.rmtb` | Attribution's slot statistics | |
| `$XDG_CACHE_HOME/robomage/scryfall/` | the fetch script's `manifest.json` and `images/` | |
| `$XDG_DATA_HOME/robomage/workbench/games/` | Play's games: `<time>-<seed>.rmlog`, `.stderr`, `.seat-<a\|b>.rmstate`, `.game.json` | |
| `$XDG_DATA_HOME/robomage/workbench/simulations/<time>-<desc>/` | a batch (§7) | |
| `<repo>/models/*.zip` | zipped model exports, named `<archive>.zip!<member>`, extracted into the cache for the engine | |

## 11. Command line

`rmwork --help` lists every flag. The most useful:

| Flag | Meaning |
|---|---|
| `--open LOG`, `--episode FILE`, `--run DIR` | open a decision log, an episode with its log, a run's logs |
| `--episodes DIR` | index a directory of recorded matches in the Episodes window (§5) |
| `--episodes-filter TEXT`, `--episodes-sort COLUMN[:desc]`, `--episodes-only draws,capped,plans` | its filter and order (`name`, `deck_a`, `deck_b`, `agents`, `result`, `games`, `decisions`, `versions`, `seed`) |
| `--episodes-select N`, `--episodes-open N`, `--episodes-report` | select row N; open row N in Replay once indexed; print the statistics of the rows shown when the window closes |
| `--decision N`, `--view a\|b\|omni` | the cursor and the viewer |
| `--preset NAME`, `--tool NAME` | the starting layout and tools |
| `--new-game SPEC` | start a Play game (`opp=explore,deck=league/burn,opp-deck=league/bug,seed=3`) |
| `--play-until COND`, `--game-over` | answer your decisions by a seeded random row |
| `--simulate SPEC`, `--open-simulation DIR` | run a batch, open a past one |
| `--reeval-report`, `--compare-report` | when the window closes: the re-evaluated series against the recorded ones (§5); Policy Compare's comparison (§8.2) |
| `--attr-plan-step` | Attribution and Tokens on the decision's plan step (§8.1) |
| `--screenshot FILE.png` | render, write the PNG and exit (after the game, decisions or batch asked for); writes no settings |

Without a display, and keeping a screenshot's games out of `~/.local/share`:

```bash
XDG_DATA_HOME=/tmp/rmwork-data xvfb-run -a -s "-screen 0 1600x1000x24" \
    bin/debug/rmwork --open tests/corpus/<name>.rmlog --decision 40 --view a --screenshot /tmp/replay.png
```

## 12. Self-tests

Headless, each printing its check and failure counts; the gate's opt-in `workbench` tier runs them
(`docs/ci.md` lists what each covers).

- `rmwork --selftest`: no engine. The shell, card images and every tool's units on synthetic data
  (the episode index on a made-up set in every layout, with damaged files).
- `rmwork --selftest-data [--engine PATH]`: Replay's data on corpus logs and a bo3, every tool against
  every frame in every view, the episode index against the episodes read whole and each row opened in
  Replay, live Play games, Simulate, and the evaluation tools against a stand-in inference server (on both
  specs: a match with recorded plans re-evaluated, compared, attributed, a series removed; Model's
  Read's plan hint in a live game).
- `rmwork --selftest-evals MODEL [--plan-model MODEL]`: with `robomage_nn` and `rmserve`, the
  evaluation tools on an `nn:` self-play match's real evaluations; with `--plan-model` (a policy on the
  plan input's spec) an `nn:` match under `--feature-plan` re-evaluated, every decision and plan step
  against its episodes.

## 13. Module map

`tools/rmwork/`, a `.h` / `.cpp` pair each; every header's comment holds the detail.

| Concern | Modules |
|---|---|
| Shell | `main`, `cli` (flags), `app` (menus, toolbar, dockspaces, status bar, the session the tools read), `platform` (GLFW, screenshots), `layout` + `layout_dialogs`, `settings` + `settings_dialog`, `keys`, `theme`, `fonts`, `paths`, `files`, `subprocess`, `dialogs` (errors), `modal`, `widgets`, `file_picker`, `start_data` + `start_page` |
| Replay data | `loader` (the replay, on a thread), `replay_cache`, `rmlog`, `match` (decision index, frames on demand, games, logs), `match_index`, `episodes`, `replay_session` (cursor, viewer, autoplay), `run_browser`, `episode_index` (a directory's matches from the episodes' attributes, filter, sort, statistics, the scan thread), `episode_browser` (the Episodes window), `game_log` |
| Play | `play_session` (the engine, the stream, replies, `agent_arguments`), `autopass`, `model_read`, `new_game_dialog`, `play_dialogs` (concession, result), `sideboard_plan` + `sideboard_view` |
| Table | `table_model` (a frame as piles), `table_layout` (the fit), `table_view`, `table_backdrop`, `card_book` (CARDS faces), `card_renderer` (text faces), `magnifier`, `links` |
| Decisions on the Table | `table_decision` (what a click answers, per decision kind), `priority_costs`, `table_combat`, `card_plan`, `mulligan_plan`, `card_picker` + `_view`, `choice_panel` + `_view` |
| Other tools | `replay_tools` + `panels`, `tool_data`, `decision_frame` (what a viewer sees of a decision), `zone_model`, `state_tree` + `_view`, `players_view`, `choices_view`, `inspector_view`, `value_views` (Value Graph, Swings, Model's Read), `evaluations` (series, swings), `tool_widgets` |
| Evaluation | `eval_connection` (featurizer inputs, the server connection), `replay_evaluator` (the job thread), `eval_cache`, `reevaluation`, `reevaluate_dialog` |
| Attribution | `attribution` (units, staging, metrics, cache), `attribution_view`, `tokens_view` |
| Policy Compare | `policy_compare` (candidates, metrics, ranking), `policy_compare_view` |
| Simulate | `simulation` (the runner, `simulation.json`), `simulate_dialog`, `simulation_view` |
| Plan input | `plans` (plan steps, plans in force, margins, ends, the plan steps' evaluations), `plan_track` (a seat's plan state at a decision, as the recorded plans leave it: the evaluator's and the tools' one walk), `plan_view`, `model_spec` |
| Models | `policy_catalog`, `model_manager` + `_view` (the Models tool), `inference_server` (running `rmserve`), `model_zip` |
| Card images | `card_images` (manifest, overrides), `image_textures`, `image_renderer`, `printings_tab` |
| Self-tests | `selftest` (`--selftest`), `selftest_data` (`--selftest-data`, `--selftest-evals`), a `selftest_<concern>` per concern, `selftest_fake_server` (the stand-in server), `selftest_live` |
