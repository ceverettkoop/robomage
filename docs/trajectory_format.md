# Trajectory episodes (`--trajectory-out`)

The actor-side record of what was played, for the learner: one **episode** file per game, holding
every decision of the recorded seats with the deciding seat's featurized tensors (exactly as the
actor's featurizer produced them), the behaviour distribution μ it was sampled from, the reply,
the policies' evaluations and the game's result.
The engine side is `src/agents/trajectory.{h,cpp}`; the format, its writer and its C++ reader are
`src/featurize/episode.{h,cpp}` (standard library only); `python/rmtraj.py` is the stdlib Python
reader. The gate's `traj` tier (`docs/ci.md`) and the `actor` tier's trajectory checks test it.

## 1. Producing episodes

```bash
cd bin
# live: in-process agents (or a stream seat), every game's episode into DIR
./release/robomage_nn --agent-a nn:remote:/tmp/s.sock:policies=0,1,2 --agent-b nn:remote:/tmp/s.sock \
    --deck-a league/burn --deck-b league/bug --bo3 --game-seed 7 --trajectory-out DIR
# the same games re-featurized from their decision log (μ absent)
./release/robomage --replay DIR/s<seed>.rmlog --trajectory-out DIR2
# a behaviour-cloning corpus: scripted games through the Python driver, logs kept
python3 python/rm_driver.py --player-a scripted --player-b scripted --deck-a league/bug \
    --deck-b league/burn --format bo3 --games 100 --quiet --rmlog-dir LOGS
for f in LOGS/*.rmlog; do ./release/robomage --replay "$f" --trajectory-out EPISODES; done
```

| Flag | Meaning |
|---|---|
| `--trajectory-out DIR` | write every game's episode into DIR (created). Play is unchanged |
| `--trajectory-seats A\|B\|AB` | the seats whose decisions are recorded (default `AB`) |
| `--trajectory-omniscient` | each decision also carries the omniscient frame's featurization and the learner targets (§3.4); refused for an imported game (below) |

The options are output only: not recorded in the decision log, honored under `--replay`.

- **Imported games.** A game marked `--imported A|B` (a recorded human game whose other seat's
  hidden cards were inferred, `docs/game_running.md`), live or the `--replay` of its log, refuses
  `--trajectory-omniscient` before any episode is written (fatal: the omniscient frame and the
  learner targets would hold invented cards). Its episodes record both seats as asked, marked
  `imported` 1 with the inferred seat in `inferred_seats` (§3.1).

- **The decision log is always kept.** Outside `--replay`, `--trajectory-out` turns decision
  logging on: `--decision-log FILE` when given, else `DIR/s<engine seed>.rmlog`. Under bo3 one log
  covers the match; each episode records which game it is. Under `--replay` the replayed log is the
  episodes' log.
- **Names.** `DIR/<stem>.g<n>.rmtraj` for game `n` (1-based, the `GAME_RESULT` number) of the
  match, `<stem>` the decision log's file name without its extension. A live run and a `--replay`
  of its log write the same names; a corpus of logs replayed into one directory keeps one name per
  log (`rm_driver.py --rmlog-dir` names each `<deck a>-<deck b>.<bo1|bo3>.seed<seed>.rmlog`).
- **Atomic.** Each file is written whole when its game ends (or the run stops at
  `--max-decisions`, or a human seat quits), to `<name>.tmp` and renamed into place, so a reader
  polling DIR for `*.rmtraj` never sees part of one. An actor stopped by a signal writes none for
  its unfinished game.
- **Re-featurization.** The frames are a function of the decision log, so `--replay LOG
  --trajectory-out` writes byte-identical tensors (and every other array but `has_mu`, `mu`,
  `policy_version`, `eval_*`, and `teacher` unless the replay has the same teachers): old games
  re-featurize after a feature-spec change, a scripted corpus becomes tensors. The knowledge level
  (`--knowledge-a/-b`) shapes the `k_*` tokens and is not logged, so a replay must be given the live
  run's levels (each episode records them).
- **The decision log carries no μ.** It holds one integer per decision, so μ, the policy versions
  and the evaluations exist only in the live run's episodes; a replay's have μ absent (for
  behaviour cloning the reply is the label). Under `--feature-plan` it also holds each plan step's
  row as a `PLAN` annotation (`docs/game_running.md`), so a `--replay --feature-plan` writes the
  same plan steps (§1.2).

**Which decisions.** Every decision the engine asks of a recorded seat, in order: a decision the
engine takes itself (a menu with one row: a lone pass, a single legal target, …;
`docs/state_format.md` §9) is never asked and never appears, so the seat sequence is
irregular and every record carries its seat. Concession unwinding (CR 104.3a) asks nothing.

**What the recorded seat's decider gives.**

| Decider | μ | policy version, evaluations |
|---|---|---|
| `nn:<model>` | the distribution sampled from (after temperature, `thresh=`, `disc=`; one-hot under `argmax`) | the model's version; its one policy (id 0): value, `log π` |
| `nn:remote:<socket>:policies=a,b,…` | the same, from the first policy | the first policy's version; every requested policy's value, `log π`, version |
| `random` | uniform, `1/n` | version 0, none |
| `explore`, `first`, `actions:`, `play:`, a human seat, a stream seat (`--machine`, e.g. the Python scripted agent), every decision of `--replay` | absent | -1, none |
| `--play` / `--actions` script | absent on the script's own replies; the seat agent's once the script hands over | as the seat agent |
| an exploring sideboarding phase (the actor's `sb_explore`, `docs/actor.md` §2) | the proposal `q` the row was drawn from, over every menu row | the agent's (`nn:`: its version and evaluation of the decision, made as always; an agent with none: version 0, none) |

### 1.1 Teacher labels (`--teacher-a / --teacher-b`)

| Flag | Meaning |
|---|---|
| `--teacher-a <command>` / `--teacher-b <command>` | run `<command>` (`/bin/sh -c`, working directory `bin/`) as that seat's teacher: it gets the seat's frames, exactly the `--machine` protocol's bytes (`docs/state_format.md` §9: `SCHEMA`, `CARDS`, `DECKLISTS` the first time the seat decides in the match, a `STATE` frame at each of its decisions, sideboarding included, and its terminal frame at the match's end) on its stdin, and answers each decision frame with one integer line on its stdout. Its reply is the step's `teacher` label |
| `--teacher-mix <p>` | play the teacher's label with probability p (default 0: labels only; 1: the teacher plays the seat) |
| `--teacher-timeout <s>` | the wait for a teacher to read its frames or reply (default 60 s) |

`python/teacher.py` is the scripted agent as a teacher: `python3 ../python/teacher.py [--tier hard]
[--seed N] [--record FILE]`. It seeds Python's `random` with `--seed` (the hard tier breaks ties of
uncategorised choices with it) and resets its per-game state at each match of its stream, so its
labels are a function of the stream; with `--seed` equal to `--game-seed` they are the decisions
`rm_driver.py` would take with `scripted:<tier>` on that seat. One teacher process serves the whole
run; under `--actor` (`docs/actor.md` §6) it serves a seat's matches as long as they name the same
command, and its labels in each are what a fresh `teacher.py` with the same `--seed` gives on that
match's stream.

- **Labels.** `teacher` is the reply as a menu row; `-1` (the last row) is recorded as that row. A
  concession sentinel (`-2` / `-3`) is recorded as −1 (no label) and never played. Every decision of
  a taught seat is labelled, whoever decides it: an in-process agent, a script, a human seat, the
  RMSTATE stream, or `--replay` (which re-labels a logged game: its frames are the live run's).
- **Mixing.** At each decision of a taught seat an in-process agent (or script) decides, the agent
  decides first, as without a teacher; then one coin `u = random()` is drawn from the teacher
  channel's own generator, Python's `random.Random(s + 2**32)` with `s` the game seed (`--game-seed`,
  else the engine seed), one draw per such decision in decision order over the match. When `u < p`
  and the label is a menu row the label is played, else the agent's reply. No other generator is
  drawn from, and at p = 0 play is unchanged (the decision log is byte for byte the run's without a
  teacher). `--teacher-mix > 0` needs every taught seat decided in process (not a human seat, the
  stream or `--replay`).
- **μ under mixing.** The reply was drawn from the mixture, so the step's μ is
  `p·onehot(teacher) + (1 − p)·μ_agent` when the agent gave μ_agent (its policy version and
  evaluations kept), `onehot(teacher)` at p = 1 when it gave none (policy version 0), μ_agent itself
  when the label is −1 or p = 0, and absent otherwise. In an exploring sideboarding phase μ_agent is
  the proposal `q`.
- **Replay.** The decision log records the reply played, so `--replay` needs no teacher; a replay's
  episodes carry the labels only when a teacher is attached to it.
- **Failures.** A teacher that exits or closes its output, does not read its frames or reply within
  the timeout, replies anything but a menu row, −1, −2 or −3, or exits with a status other than 0
  when its input ends at the end of the run, ends the run with a fatal error naming the seat. There
  is no default label.

### 1.2 Plan steps (`--feature-plan`)

Under `--feature-plan` (the plan input, `docs/featurizer.md` §3.8) the spec has the plan types and
every episode is **version 4** (§3.1); without it the file is version 3, byte for byte as before.
A seat decided by an `nn:` agent (in process or `nn:remote:`, with no `--play` / `--actions`
script) takes a **plan step** at each of its plan points: before the decision, the plan step's
tensors (`featurize_plan_step`: the seat's frame with `plan_option` tokens in place of the menu,
row 0 "no plan", row k the k-th candidate) are evaluated by the same policy and a row drawn with the
agent's options (temperature, `thresh=`, `disc=`, `argmax`) on its generator; a reserve row puts
that plan in force for the seat's later decisions. The plan step is recorded as **a step of its
own, just before its decision's**, with the same seat and decision key and `plan_step` 1:
`chosen` is its row, `mu`, `policy_version` and `eval_*` the agent's over its rows, `teacher` −1,
its tensors the plan step's (`act_tok` the `plan_option` tokens, §3.3) and, under
`--trajectory-omniscient`, its omniscient part and targets those of its decision (the omniscient
frame has no plan). Every step's `plan_card` is the token index of the reserved card's object when
a plan is in force in its tensors (the `plan` token's `plan.card` relation), −1 otherwise (a plan
step's is always −1: the plan it chooses is not yet in force). Other agents make no plan; their
steps are version 4 steps with `plan_step` 0. Plan steps are not engine decisions: `game_decisions`
does not count them, `decisions` does.

## 2. Episodes

An episode is **one game with the sideboarding phase before it.** A sideboarding frame's `game` is
already the upcoming game, so in a bo3 match the sideboarding decisions after game 1 open game 2's
episode, are credited with game 2's result, and come before game 2's own decisions. Game 1's
episode has none. A bo3 match writes one episode per game played.

How an episode ends (`end_reason`, results per seat +1 / −1 / 0):

| End | `end_reason` | Results |
|---|---|---|
| a player won (CR 104.2) | `win` | the `GAME_RESULT` line's |
| a player conceded the game, or the match during the game (CR 104.3a) | `concession` | the `GAME_RESULT` line's (a concession is a loss) |
| a drawn game (CR 104.4a) | `draw` | 0 / 0 |
| a match conceded (`-3`) in the sideboarding phase before game `n` | `concession` | the conceder −1; game `n` was never played: no `GAME_RESULT`, `first` empty, `game_engine_seed` −1 |
| the run stopped at `--max-decisions` (the cap, recorded in the decision log's setup flags, applies to a replay too) | `cap` | 0 / 0 |
| the game stopped at `--max-game-decisions` (the per-game cap, also recorded, `docs/actor.md` §5): the match stops with it | `cap` | 0 / 0 |
| a human seat quit, or `--replay` reached a log's `QUIT` | `quit` | 0 / 0 |

A `-2` read in the sideboarding phase is ignored by the engine (nothing to concede) and is
recorded as the reply it was.

## 3. The file

An RMTB file (`docs/featurizer.md` §4.4) of kind `episode`. Meta: `kind` `"episode"`,
`vocab_hash`, `spec_hash` (the featurizer's: FEATURE_SPEC's hash), `model` (the text table's
encoder, `<repo>@<commit>`: the `text_model` a policy is checked against), `attrs`, `arrays`.

### 3.1 Attrs (header and footer)

In this order; integers unless marked as strings.

| Attr | Meaning |
|---|---|
| `episode_version` | 3; 4 under `--feature-plan` (§1.2) |
| `layout_hash` (string) | the spec's `layout_hash` (16 hex digits, `docs/featurizer.md` §6.1): the layout the tensors are in, the same whatever cards or entries were appended to it |
| `F`, `C`, `K`, `Q` | the spec's widths of `tok_num`, `tok_cat`, `tok_card`, `tok_ability` (the layout registry's) |
| `menu_type` | the spec's token type of `menu` rows (`act_tok` is rebuilt from it, §3.3) |
| `omniscient` | 1 when the omniscient arrays are present |
| `plan_option_type` | version 4 only: the spec's token type of `plan_option` rows (a plan step's `act_tok`) |
| `format` (string) | `bo1` or `bo3` |
| `game` | the game's index in the match, 0-based (the state format's `header.game`; every step's `game`) |
| `wins_a`, `wins_b` | the match score at the game's start |
| `first` (string) | `A` or `B`: who plays first; empty when the game never started |
| `deck_a`, `deck_b` (string) | the deck stems (`league/burn`; `stacked_a` for a sculpted deck); the decklists themselves are in the decision log's header |
| `engine_seed` | the match's engine seed (the decision log's `SEED`) |
| `game_engine_seed` | this game's engine seed (bo3: `engine_seed` + game index); −1 when it never started |
| `game_seed` | `--game-seed` (the driver's seed: the agents' generator), −1 when not given (always under `--replay`) |
| `agent_a`, `agent_b` (string) | each seat's decider: its agent spec, `play+<agent>` / `actions+<agent>` under a script, `human`, `stream` (the RMSTATE stream: an external agent), `replay` |
| `knowledge_a`, `knowledge_b` (string) | each seat's knowledge level (`off`, `expert`) |
| `seats` (string) | the recorded seats: `A`, `B` or `AB` |
| `closed_decklist` | 1 when the game was played under `--closed-decklist` (each seat's frames carry only its own decklist), else 0 |
| `imported` | 1 for an `--imported` game (a recorded human game), else 0 |
| `inferred_seats` (string) | the seat whose hidden information was inferred (`A` or `B`, the one `--imported` does not name); empty when not imported |
| `policy_versions_a`, `policy_versions_b` (string) | the distinct policy versions of the seat's steps with μ, ascending, comma-separated |
| `rmlog` (string) | the decision log, as the engine was given it (relative to its working directory, `bin/`, unless absolute) |
| `result_a`, `result_b` | +1 / −1 / 0 (§2) |
| `end_reason` (string) | `win`, `concession`, `draw`, `cap`, `quit` |
| `decisions` | the steps in this file |
| `game_decisions` | every decision read in the episode (both seats, recorded or not) |

### 3.2 Arrays

`D` = steps, `ΣA` = menu rows over all steps, `ΣN` / `ΣR` = tokens / relations over all steps,
`T` = token types. All offsets arrays are `i64` with `D + 1` entries from 0 (step `d` is
`values[off[d]:off[d+1]]`).

| Array | dtype | Shape | Contents |
|---|---|---|---|
| `type_widths` | i32 | `[T, 4]` | per token type id (`T` = the highest id the spec uses + 1) its numeric block's capacity and the categorical, card and ability columns its slots use (the highest + 1; 0 for an id the spec does not use) (columns `num`, `cat`, `card`, `ability`) |
| `seat` | u8 | `[D]` | the deciding seat: 0 = A, 1 = B (the state format's viewer) |
| `game` | i32 | `[D]` | `header.game` (0-based; a sideboarding step's is the upcoming game) |
| `decision` | i32 | `[D]` | `header.decision`: within the game from 1, or within the sideboarding phase from 1 |
| `sideboarding` | u8 | `[D]` | `header.sideboarding`; (game, sideboarding, decision) is the state format's decision key |
| `chosen` | i32 | `[D]` | the reply as the decision log holds it: a menu row, or −2 / −3 (a concession) |
| `has_mu` | u8 | `[D]` | 1 when the decider gave a behaviour distribution |
| `policy_version` | i64 | `[D]` | the version of the policy μ came from; −1 without μ (0 for an unversioned model and the random agent) |
| `teacher` | i32 | `[D]` | the teacher's label (a menu row, §1.1); −1 none |
| `plan_step` | u8 | `[D]` | version 4 only: 1 for a plan step (§1.2) |
| `plan_card` | i32 | `[D]` | version 4 only: the token index (within the step) of the reserved card's object when a plan is in force, −1 none |
| `menu_offsets` | i64 | `[D + 1]` | menu rows per step (`A` = the step's `act_tok` length) |
| `tok_offsets`, `rel_offsets` | i64 | `[D + 1]` | tokens and relations per step |
| `tok_type` | u8 | `[ΣN]` | each token's type |
| `tok_num_offsets` | i64 | `[D + 1]` | nonzero numeric values per step |
| `tok_num_index` | u16 or i32 | `[nnz]` | each nonzero value's position in its step's row-major `[N, F]` `tok_num` |
| `tok_num_value` | f16 | `[nnz]` | the value (the featurizer's f32 rounded to nearest-even binary16; every f16 other than +0 is stored, −0 included) |
| `tok_cat` | u16 or i32 | `[Σ cat widths]` | each token's first `type_widths[t].cat` categorical ids, tokens in order |
| `tok_card` | i16 or i32 | `[Σ card widths]` | likewise its card slots (vocab ids, −1 none) |
| `tok_ability` | i16 or i32 | `[Σ ability widths]` | likewise its ability slots (ability-table rows, −1 none: stable addresses, card id × abilities_per_card + index or a key-band row, `docs/featurizer.md` §4.3, so a stored episode names the same abilities after cards are appended) |
| `rel` | u16 or i32 | `[ΣR, 3]` | `(src token, dst token, relation type)`, token indices within the step |
| `mu` | f32 | `[ΣA]` | μ over each step's menu rows (0s when `has_mu` is 0) |
| `eval_policy` | i64 | `[D, P]` | per step each evaluated policy's id (−1 pad); present when some step has evaluations |
| `eval_version` | i64 | `[D, P]` | its version |
| `eval_value` | f32 | `[D, P]` | its value (the deciding seat's view) |
| `eval_log_pi` | f32 | `[ΣA, P]` | its `log π` over the menu rows (log-softmax of its logits, before temperature) |
| `omni_*` | | | the omniscient frame's featurization of the same decision, the same eight arrays as the seat's (`omni_tok_offsets` … `omni_rel`), present with `omniscient` |
| `opp_hand`, `own_library`, `opp_library` | i16 or i32 | ragged | the learner targets (`docs/featurizer.md` §3.5): card ids, each with `<name>_offsets` |

The integer widths follow the spec and the file: categorical ids u16 unless the spec's
categorical size passes 65536 (then i32); card ids i16 unless the card table passes 32768 rows;
ability rows i16 unless the ability table passes 32768 rows; `rel` and `tok_num_index` u16 unless a
value in the file passes 65535. A reader takes the dtype from the meta.

### 3.3 Expanding a step to the featurizer's tensors

The tensors of `docs/featurizer.md` §3 for step `d`, exactly (the gate checks equality with
`featurize_seat` on the decision's frame, `tok_num` rounded to f16):

1. `tok_type = tok_type[tok_offsets[d]:tok_offsets[d+1]]`, `N` its length.
2. `tok_num = zeros(N * F)`; for each `k` in `tok_num_offsets[d] … tok_num_offsets[d+1]`:
   `tok_num[tok_num_index[k]] = tok_num_value[k]`; reshape `[N, F]`.
3. `tok_cat = zeros(N, C)`, `tok_card = full((N, K), -1)`, `tok_ability = full((N, Q), -1)`; walk the
   episode's tokens in order with one cursor per array: token `i` of type `t` takes the next
   `type_widths[t].cat` values into `tok_cat[i, :w]`, likewise card and ability. (Vectorised: the
   per-token widths `type_widths[tok_type]` and their cumulative sums give every value's row and
   column.)
4. `rel = rel[rel_offsets[d]:rel_offsets[d+1]]`.
5. `act_tok` = the indices `i` with `tok_type[i] == menu_type` (in a version 4 file: or
   `plan_option_type`; a step holds tokens of one of the two), in order (menu row `a` is the `a`-th);
   its length is the step's menu size. `tok_mask` and `act_mask` are all ones.

A numpy reader: `np.frombuffer(buf, dtype, count, offset=12 + meta_length + array_offset)` per
array (`rmtb.py`'s docstring), then the steps above on whole episodes at once.

### 3.4 The omniscient part

With `--trajectory-omniscient`, each step also carries the omniscient viewer's frame of the same
decision featurized with the same spec (`featurize_viewer`; every object identified, no `k_*`
tokens, seat-relative columns as the omniscient frame defines them: self = A) and the seat's
learner targets (`decision_targets`). Learner-side data: the frame is built by the trajectory writer
itself (encoded and decoded once per recorded decision) and no agent receives it (the isolation
rule of `docs/featurizer.md` §3.5).

## 4. Readers

Every reader accepts versions 3 and 4 (a version 3 step reads as `plan_step` 0, `plan_card` −1).
The attrs are read by name, so an episode without `closed_decklist`, `imported` or
`inferred_seats` (written before they were) reads as 0, 0 and empty.

- C++: `featurize::read_episode` (`src/featurize/episode.h`) expands every step into
  `featurize::Tensors` (and the omniscient tensors and `Targets`).
- Python (stdlib): `python/rmtraj.py`, `rmtraj.read(path)` → `Episode` (`attrs`, `steps`: seat,
  key, `chosen`, `mu` or None, `policies`, `tensors` dicts of flat lists, `omniscient`, `targets`).
  `python/pycheck.py --part traj` checks it against the C++ reader.
- The learner (numpy): `learn/rmlearn/episodes.py`, `read_episode(path)` keeps the file's bytes
  with every array a view of them and `expand(steps)` builds a batch's padded inputs from steps of
  many episodes at once (§3.3 vectorised; equal to `batch.pad`); `learn/rmlearn/replay.py` is the
  replay window over trajectory directories. `learn/check.py` checks it against `rmtraj.py`.
