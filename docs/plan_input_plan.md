# Plan: a plan input, so a policy can reserve mana for an instant-speed card

Goal: let the network commit, once a turn, to reserving mana for one instant-speed card in its hand, and read
that commitment at every later decision of the turn cycle. The three habits the `hold2` weight edit could not
get to hold together (`docs/weight_map.md` §9: don't cast the card now, don't spend its mana on something
else, cast it at the opponent's end step) then hang off one signal, which training can try and credit as one
choice and which a weight edit can key on directly.

Status: written 2026-12-05 as a design; stages 1–4 and 6–8 are done, and a 12-hour run trained from the seed (§8).
The premise was checked on the edited network's
4,800 benched matches (`runs/weight-edits/hold2/t7mana/report_tables.md`): at 91% of the opponent's end steps
it reached with a class card in hand, no held class card was affordable; of those cases 51% had the mana
earlier in the turn cycle and spent it on its own turn (skipping the cheapest such play would have sufficed
in 82%), 3% spent it in the opponent's turn and 46% never had it (early turns, one or two lands). So a
reserve addresses about half of the cases, and a plan must not be offered when the mana will not exist
(§2's candidates). §9 lists what is open. The existing checkpoints carry over (§5) and the first network with the
plan input is seeded by a weight edit, not left at zero (§6).

## 1. What changes, in one paragraph

A seat's first priority decision of its own precombat main phase with an empty stack becomes two steps for a
`nn:` agent whose model has the plan input: first a **plan step**, whose menu is "no plan" plus one row per
candidate card in hand, then the engine's decision as now. The agent remembers the choice (the **plan in
force**) until the reserved card leaves the hand or the seat's next precombat main phase begins. While a plan
is in force the featurizer adds to every decision of that seat one `plan` token related to the reserved
card's object, and per menu row a `reserve_margin`. The engine asks nothing new and the decision log is
unchanged in what it asks; the plan is the agent's, like the event history.

## 2. The model's side

- **Option.** `ModelConfig.plan_input` (a run's `model.plan_input`, fixed when the run is created, as
  `model.pointer_links` and `run.feature_history` are: `orchestrator/config.py` `FIXED`).
- **Reading the plan.** Two inputs, both through existing paths:
  - a synthetic token type `plan` (kind `plan`, after the folds' and the history's synthetic types), one
    token while a plan is in force: numeric `age` (decisions since it was made, `log1p`), `own_turn`,
    categorical `kind` (`reserve`; room for later kinds), and a relation `plan.card` to the reserved card's
    object token. The encoder attends to it like any token; the pointer head reaches it through attention
    and through the relation bias of the new relation type;
  - a numeric slot `reserve_margin` on the `menu` token type, for a row that would spend mana: the seat's
    untapped mana sources after paying that row, minus the reserved card's mana value, clipped to [−3, 3];
    0 without a plan. It makes "this cast breaks the plan" one number the pointer head can read from the
    row. It is derived, where the featurizer's principle is the schema's columns by tag (`docs/featurizer.md`
    §1), so it is listed among the spec's overrides (§3.4). It ignores colour and cost changes; the exact
    alternative is a frame column the engine fills with `can_pay` (`src/queries/costs.h`), a state-format
    change, left for later (§9).
- **The direct block** (`PointerHead.direct_fc1` / `direct_fc2`, with `plan_input`). A small MLP in the
  pointer head, `Linear(24, 16)` → ReLU → `Linear(16, 1)`, whose output is added to each menu row's logit.
  It reads only **raw inputs** (`model.DIRECT_FEATURES`, `PointerHead.direct_inputs`): numbers read from
  the featurized tensors by fixed index code, before any learned weight, so encoder drift cannot silence a
  rule written into it, while every weight of it trains like any other (the R-NaD optimizer, the target
  and regularisation networks, checkpoints and exports). Per row: its mana shortfall and surplus under the
  plan in force in margin points (`expm1(relu(∓reserve_margin))`, the menu slot's `signed_log1p` undone);
  whether a plan is in force, the plan token's `own_turn` and `age`; whether the row acts with the reserved
  card (its `menu.source` is the `plan.card` object) and whether it is a pass (`menu.category`); the turn's
  step one-hot (`turn.step`), whether it is the seat's turn (`turn.active_rel`), whether the stack is empty,
  its size (`log1p` of the stack tokens) and whether its top object (`stack.pos` 0) is the opponent's
  (`stack.controller_rel`). Every plan feature is exactly 0 with no plan in force. The slots, enum values
  and relations are found by name in the spec (`model.direct_slots`). Fresh (`model.direct_fresh`: `direct_fc1`
  drawn from a fixed seed, `direct_fc2` zero) it adds exactly 0 at every row, so `widen_plan_input`'s
  output computes its source's logits bit for bit.
- **Keeping the plan** (the keep rule, added with the stage 7 seed's diagnosis: most dropped plans were the
  plan's mana spent on the seat's own turn). `model.install_keep` writes it into the direct block's unit 0:
  relu(shortfall − 8·(1 − plan_own_turn) − 8·casts_reserved) at output weight `w`, so a row's logit gains
  `w ×` its shortfall on the seat's own turn, 0 at the reserved card's own rows (their margin counts the
  card's mana twice, and the seed's hold rule already weighs casting it) and exactly 0 with no plan in force.
  Training may reshape or erase it like any unit. A plan-input checkpoint holding a keep strength
  `pointer.keep_weight` (one scalar) loads with the rule installed at it and the block's other units fresh
  (a learner state also with zero Adam moments for the block); one holding neither loads with the block
  fresh.
- **Hold, release and respond** (the second seed, §6 and §8). `model.install_rule` writes each into a unit of
  the direct block as an exact conjunction of 0/1 raw inputs (`model.DIRECT_CONJUNCTIONS`: +1 on each input
  that must be 1, −1 on each that must be 0, bias 1 − their count): unit 1 hold, `plan_own_turn ∧
  casts_reserved ∧ stack_empty`; unit 2 release, `casts_reserved ∧ step:END_STEP ∧ ¬own_turn`; unit 3
  respond, `casts_reserved ∧ stack_top_opp`. A unit is 1 where its condition holds and exactly 0 elsewhere;
  every condition includes `casts_reserved`, so each is exactly 0 with no plan in force. Their weights train
  like keep's.
- **Writing the plan.** No new head. The plan step is a decision like any other: its menu rows are synthetic
  `plan_option` tokens (one "none", one per candidate, each related to its card's object by
  `plan_option.card`), `act_tok` names them, and the existing pointer head scores them and the value head
  values the state. A candidate is a card in the seat's hand that is an Instant or has Flash and that the seat's
  mana sources, with this turn's land drop when a land is in hand, could pay for (the same approximate count
  as `reserve_margin`): without that a plan would hold a card that cannot be cast at the end step either,
  which was 46% of the edited network's uncast holds. (Not the `hold2` class list: which of them are worth
  reserving for is what training decides.)
- **Contract.** The network contract's ten inputs are unchanged; only the spec's token types, slots and
  relation types grow.

## 3. Featurizer, registry and spec

- Layout registry (`src/featurize/registry.json`, `make registry`): token types `plan` and `plan_option`,
  their slots, relation types `plan.card` and `plan_option.card`, the `menu` slot `reserve_margin`: all
  appended, no position moved, so `layout_hash` names the grown layout the way a new card does (§6.1).
- A feature option beside the history's: `FeatureOptions::plan` (`rmfeat --plan`, the engine's
  `--feature-plan` for the trajectory writer, `nn:`, `--featurize-seats` and `--selfcheck-featurize`). Off,
  every output is byte-identical to today's. On, the spec gains the types and a `plan` key and `spec_hash`
  differs (§3.7's rule: a checkpoint loads either way, an export only on its own spec).
- **Plan state** (`featurize::PlanState`, `src/featurize/plan.h`, std only): per seat and match, kept by
  whoever featurizes, as `EventHistory` is. It holds the reserved card's handle and the decision key it was
  made at, follows the handle through old → new links, and ends the plan when the card leaves the hand, at
  the seat's next precombat main phase, and at a game boundary. It also builds the plan step's tensors: the
  following decision's tokens with the `plan_option` tokens as the menu.
- `featurize_seat` refuses a plan spec without the seat's plan state, as it does for history.

## 4. Actor, episodes and the decision log

- **`nn:` agent** (`src/actor/nn_agent.cpp`): at a decision the plan state marks as a plan point it
  evaluates the plan step first, samples a row with the same generator and options (`temp`, `thresh`,
  `disc`, `argmax`) as an action, records it, then featurizes and evaluates the engine's decision with the
  plan in force. One more evaluation per own turn, about 2–4% more evaluations in all (to be measured).
- **Episodes** (`docs/trajectory_format.md`, format version bumped): a plan step is a step of its own, before
  the decision it precedes, with the same decision key and a new array `plan_step` u8 `[D]` = 1; its
  `chosen`, `mu`, `policy_version` and evaluations are the plan's. Every step also carries `plan_card` i32
  `[D]` (the token of the reserved card in that step's tensors, −1 none) so a reader need not replay the
  plan state. A file with no plan step is byte-identical to today's.
- **Decision log** (RMLOG): the engine's decisions are unchanged, but an episode can no longer be rebuilt
  from the log alone, because the plan in force changes the tensors. The log gains an agent annotation
  record per plan step (seat, decision key, the chosen candidate by hand position), ignored by the engine's
  replay of the game and fed to the plan state by `--replay --trajectory-out`, so "replayed logs give the
  same episodes" (the `traj`, `actorloop` and `actor` tiers) still holds. Whether RMLOG v3 can carry such a
  record without a version bump is not checked (§9).
- **Remote evaluation** (`docs/inference_protocol.md`): unchanged; a plan step is one more decision in a
  batch.
- **Other agents.** Scripted, explore and human seats make no plan; their steps carry `plan_card` −1. A
  teacher that reserves (a later option) would label plan steps like any step.

## 5. Learner, and carrying the checkpoints over

- **Learner.** A plan step is a step of the trajectory: v-trace, NeuRD and the value loss apply to it
  unchanged (`rnad.py`, `rnad_learner.py`), with reward 0 and the next step's value as its bootstrap. The
  regularisation policy covers it. Per-step metrics are reported for plan steps separately (§7). BC ignores
  plan steps (no teacher label).
- **Checkpoints.** A model without the plan input becomes one with it by name, as `widen_pointer_links`
  and `migrate.py` do for earlier growth: every existing tensor is copied; the type embeddings of `plan`
  and `plan_option`, the new relation types' attention biases and the `reserve_margin` column of the
  numeric projection are zero. With them at zero the network's policy and value at every engine decision
  are those of the old network, plan or no plan: the gate checks this bit for bit on the open-vocabulary
  fixture decisions (`learn/open_vocab_acceptance.py`), and a 4,800-match bench of the widened network
  against its source must be a mirror.
- **Exports** are rebuilt from the checkpoint (`rmtrain retable`'s path), since `spec_hash` differs.
- **Replay windows** start empty: episodes of the old spec are not accepted
  (`spec.Tables.accepted_spec_hashes`).

## 6. Seeding: the first network is edited, not left at zero

**The base network** is `hold2-12h`'s final network (decided 2026-12-05: the strongest, 0.676 against
scripted:hard and 0.515 against `pointer-links-12h-2` final), saved as a model checkpoint from its learner
state and widened (§5). It carries what is left of the `hold2` edit after training
(`docs/weight_map.md` §9): it passes at the opponent's end step when a class card's cast is offered (2 casts
in 1,470), casts class cards 29% less often than `pointer-links-12h-2` final and sideboards less. The seed's
"release" rule works against the first of these, so its size is fitted on this network's rows and not taken
from `hold2`; and every comparison of §6 and of the runs is against this network widened, not against
`pointer-links-12h-2` final.

At zero the plan step's rows are near-uniform and the plan changes nothing, so self-play would have to
discover the whole pattern from noise. The first training run starts instead from a weight edit of the
widened network, made with `learn/weight_edits/wedit` and recorded in `docs/weight_map.md` §9. Five rules,
each keyed on the new inputs (rule file `learn/weight_edits/reserve.json`):

| rule | at | change | reads |
|---|---|---|---|
| choose | the plan step | raise "reserve X" over "none" for the candidates listed in the rule file, when the seat has more untapped sources than X costs | `plan_option.card` → the card's class direction (`hold2` task 3's read) |
| hold | own turn, a plan in force, X's own cast row | −3 | the row's source is the `plan.card` object |
| keep | own turn, a plan in force, another row that spends mana | −3 per point of shortfall when `reserve_margin` < 0, nothing otherwise (the keep rule in the pointer head's direct block, §2, which reads the inputs directly) | `reserve_margin`, the plan token's `own_turn` |
| release | opponent's end step, empty stack, X's cast row | +4 | the `plan` token, the turn token |
| respond | opponent's turn, a stack object of the opponent's, X's cast row | +2 | the `plan` token, the stack tokens (`hold2`'s stack dial) |

- The rules are far simpler to write than `hold2`'s: each reads one new input that is zero in the widened
  network, so a unit installed on it cannot fire on any decision without a plan. The side effect that sank
  `hold2` (units lifting land plays, discards and sideboarding rows; 2,919 of 4,742 first divergences on
  rows no rule names) is excluded by construction, and the check is exact: with no plan in force the edited
  network equals the widened one bit for bit.
- The new inputs' embeddings are set, not learned: the `plan` type embedding and the `reserve_margin`
  projection column get fixed directions orthogonal to the residual stream's used subspace
  (`wedit/locate.py` gives the free directions), and the pointer head's spare units read them.
- **Strength of the seed.** The "choose" rule sets how often a plan is made. It is set so a plan is made at
  about half of the plan steps that offer a candidate (the best candidate's logit near the "none" row's, so
  the choice is close to even and sampled play makes both), uniformly over contexts. The ratio is a starting
  point, not a target: training is meant to move it and make it depend on the position (the hand, the
  opponent's deck, what else the mana could cast), which the metrics of §7 report per deck and per
  candidate. A seed that always reserved would cost strength the way `hold2` did (−0.018 against
  scripted:hard) and training would spend its first hours undoing it.
- **Checks before training** (limits in `reserve.json`): a mirror bench with the plan forced to "none"; the
  log measurement of `runs/weight-edits/hold2/t7logs/scripts` on a 4,800-match bench with plans on: reserved
  cards cast at the opponent's end step or in response in at least half of plans, casts per game of the
  reserved cards within 10% of the base network's, stranded (game, card) pairs under twice its, win rate
  against the base network no worse than −0.01.
- **The control network.** Widening closes the plan types' attention keys (`encoder.plan_key_bias` at the
  padding value, §8 stage 3), and a closed key passes no gradient: a run from the widened network could
  learn the plan step and the `reserve_margin` column but never the plan token's effect on other tokens. So
  the control is not the bare widened network. The seed is made in two parts: **opened** (the plan types'
  keys opened and their embeddings set, the same in both networks, its distance from the widened network
  measured and kept small) and **rules** (the five rules' units). The seeded network has both, the control
  only the first, so the two start with the same capacity to read a plan and differ in the rules alone.
- **Then** a 12-hour run from the seeded network, benched and measured against the base widened. The
  12-hour run from the control was cancelled (the user, 2026-12-05): the control network is still built,
  since the seeded network is the control plus the rules and the seed's checks compare the two, but it is
  not trained. So a gain of the trained network over the base cannot be told from twelve more hours of
  training; whether it still reserves, and where, is read from its plans.
- **The second seed** (2026-12-07, stage 8). Both runs from the first seed kept the keep term and lost the other
  rules to encoder drift (§8). The second seed writes hold, release and respond into the pointer head's direct
  block (§2: exact conjunctions of raw inputs, trainable, unreachable by encoder drift) of `plan-reserve-12h-2`'s
  final network, keep left at its trained −2.48: hold −6, release +6, respond +3, chosen from a grid on sampled
  self-play (`learn/weight_edits/reserve_direct.py`, `reserve_direct.json`; `runs/plan-input/seeded2.pt`). No
  plan-step logit is changed. Record: `docs/weight_map.md` §9, "`reserve`: the rules in the direct block". The
  12-hour run from it, `plan-reserve-12h-3`, kept the rules' form and halved hold and respond (§8, §9).
- **Benches are played afresh.** `bin/release` was rebuilt on 2026-12-05; the binary that played every
  earlier run and bench was built on 2026-11-21 before 937ba530 (the "may search" effects ask first), so
  its logs do not all replay on today's engine (38 of 240 diverged) and its matches are not today's. Every
  arm of a comparison (the base, the control, the seeded network, the two trained networks) is benched
  again on today's engine, each widened to the plan spec, which one engine process needs (§8 stage 3).

## 7. Logging and inspection

Everything the plan adds is a choice the network made, so it is recorded wherever choices are.

- **Engine, command line.**
  - `--trace-decisions` prints a plan step as its own block before the decision (`| plan: reserve Brainstorm
    (π 0.62) | none 0.31 | reserve Consider 0.07`) and, at each decision with a plan in force, a line `| plan
    in force: Brainstorm, since t5 main 1` with each mana-spending row's `reserve_margin`.
  - `--narrative`: one line per plan made and per plan ended, with how it ended (`cast at the opponent's end
    step`, `cast in response`, `cast on own turn`, `dropped at the next main phase`, `card left the hand`).
  - `nn:` option `stats`: plans made, by outcome.
  - Actor results lines (`a<k>.results.jsonl`, `docs/actor.md` §4): per game `plans`, `plans_cast_end_step`,
    `plans_cast_response`, `plans_dropped` for each `nn:` seat.
- **`rmtrain`.** `status` and `metrics.jsonl`: a `plan` block with plans per game, the share of eligible
  turns with a plan, outcomes, the plan step's entropy and its NeuRD loss, and the mean `reserve_margin` of
  chosen mana-spending rows under a plan. `rmtrain bench` summaries gain the same per policy, so a bench
  answers "does it still reserve" without replaying logs.
- **`rmfeat`.** `--featurize` and `--perturb` take the plan annotations from the log; `--stats` counts plan
  tokens. Attribution's units gain the `plan` token (occluding it answers "what would it have done without
  the plan").
- **Weight map** (`learn/weight_map.py`, `docs/weight_map.md`): the new type embeddings, relation biases and
  the `reserve_margin` column listed with the inputs; the pointer head's units by action category gain
  "plan step" and "under a plan"; a probe for "a plan is in force". The seed's rules and results go in §9.
- **Workbench** (`tools/rmwork`, `docs/workbench_plan.md`):
  - Replay's match index reads plan steps from the episodes (joined by decision key and `plan_step`) and
    the log's annotations; the cursor stops on a plan step as a decision of its own.
  - Table: the reserved card in hand carries a badge while its plan is in force; the mana sources it would
    need are outlined; a menu row with negative `reserve_margin` is marked.
  - Decision Inspector and Choices: at a plan step, the candidates with π, as rows; at other decisions a
    "plan in force" line and a `margin` column.
  - Game Log: the narrative's plan lines. Value Graph and Swings: plan steps marked on the axis.
  - Policy Compare: plan steps compared like decisions (KL, argmax), and a count of turns where two
    policies' plans differ. Re-evaluation feeds each served policy the recorded plan, not its own, so the
    comparison is of the same inputs; a toggle re-plans with the compared policy.
  - Attribution and Tokens: the `plan` and `plan_option` types appear through the spec with no code of
    their own beyond labels.
  - Play: Model's Read shows the model's plan for the human's seat as a hint; a human seat makes no plan.
  - Simulate's summary: plans per game and outcomes per entrant.

## 8. Stages

Each stage ends with `make check` green and a commit. Estimates are rough.

1. ~~Featurizer option, registry entries, `PlanState`, spec (`featurize` tier cases: off is byte-identical,
   shapes, the plan state across zone changes and game boundaries). 2–3 days.~~ Done: `src/featurize/plan.h`,
   `--feature-plan` / `rmfeat --plan`, `tools/robomage_check/featurize_plan.h` (`docs/featurizer.md` §3.8).
2. ~~`nn:` agent, episodes, the log annotation, replay (`traj`, `actorloop`, `actor` tier cases). 3–4 days.~~
   Done: `nn:` plan steps under `--feature-plan`, version 4 episodes (`plan_step`, `plan_card`,
   `docs/trajectory_format.md` §1.2), `PLAN` annotation lines in RMLOG v3 (`docs/game_running.md`; no corpus
   re-record), `rmfeat --plan-policy log:`, actor results' `plans_<outcome>_<x>` (`docs/actor.md` §4),
   `tools/robomage_check/{traj_plan,tier_actor_plan}.cpp`. §7's engine command-line items (trace, narrative,
   `stats`, results lines) are done here, so stage 5 is the weight map. Deviations: the trace block's format
   is `| plan step: …` with one row a line; the results counters are per seat (`plans_a`, `plans_cast_end_step_a`,
   …) and add `plans_cast_own_turn` and `plans_left_hand`; the actor-loop cases are in the `actor` tier (they
   need `robomage_nn`), not `actorloop`.
3. ~~Model option, checkpoint widening, export; the bit-for-bit acceptance and the mirror bench. 1–2 days.~~
   Done: `ModelConfig.plan_input` / `model.plan_input` (fixed at creation; `--plan` for the tables,
   `--feature-plan` for every engine, the start check, `rmtrain bench`, `rmlearn.evaluate` / `sprt` / `corpus`),
   `model.widen_plan_input` (wired into `run.start_from`, `RNaDLearner.from_bc_checkpoint` and
   `python -m rmlearn.migrate --plan-input`), `learn/plan_input_acceptance.py`, `check.py` / `check_rnad.py`
   cases (`docs/rmtrain.md` §1.3). Deviation from §5: zero embeddings alone are not invisible (LayerNorm of a
   zero vector is its bias, so a zero token still has a key and a value and joins the mean and attention
   pools), so the option adds a key bias per plan type, layer and head (`encoder.plan_key_bias`, [2, layers,
   heads], 0 in a fresh network) and keeps the plan types out of the summary; widening sets the key bias to
   −30000 (the padding's mask). The result is exact, not close: on 202 of the first 240 logs of
   `runs/hold2-12h/bench/end-vs-final.ts.pt/final` (81,497 seat decisions; 27,041 with a plan in force under
   `--plan-policy first`), the widened network's logits and value equal the source's bit for bit with no plan and
   with plans forced, and at the benched seat's 33,669 decisions the argmax is the logged reply for the source and
   under both. The other 38 logs fail `--replay` ("replay diverged") with the engine from before stage 1 as
   well: not this work's. A closed key gets no gradient, so training does not open it (the plan token's
   influence is the seed edit's, stage 7); the plan options' rows and the margin column do train. One engine
   process holds one spec, so a mirror bench of an old export against a plan-input policy uses the old one's
   widened export, the same policy at every engine decision. Saved: `runs/hold2-12h/final-model.pt` (the
   learner's network at step 5251), `runs/plan-input/base-widened.{pt,ts.pt,pt2}`, `runs/plan-input/tables/`.
4. ~~Learner metrics, `rmtrain` status and bench columns, `check_rmtrain.py --smoke` with the option on. 1–2 days.~~
   Done: plan steps go through v-trace, NeuRD, the value loss, the regularisation policies and their smoothing,
   and the fine-tuning projection as decisions do (reward 0, the same seat next); BC labels skip them; the
   learner's `decisions` count them (the results lines' `decisions` do not). `rnad_step`'s `plan` block (steps,
   reserve share, entropy, NeuRD loss), `status.json`'s `plans` (the training actors' last 400 seat-games:
   plans per game, outcome shares), the benchmark's Plans section (per policy, per deck, per card from the logs'
   `PLAN` lines; `rmlearn/plans.py`), `check_rmtrain.py --smoke --plan-input`. The existing checks needed no
   change for the fine-tuning defaults.
5. Command-line logging (§7's engine items), weight map. 1 day.
6. ~~Workbench: index, Table, Inspector, Game Log first; Policy Compare, Simulate, Play after. 3–5 days.~~
   Done in part (`docs/workbench_plan.md` §2.11): `tools/rmwork/plans.{h,cpp}` (the match's plans:
   steps, plans made, the plan in force and each seat's margins per decision, how each plan ended),
   `plan_view.{h,cpp}`, `model_spec.{h,cpp}`, `selftest_plans.{h,cpp}`. A log with `PLAN` lines is replayed
   with `--feature-plan`, and those arguments are part of the replay cache key (a log with no plans keeps
   its key). The Table puts a "Reserved" badge on the reserved card in the views that see that hand, and a
   "Breaks plan" badge on a card whose row has a negative margin. The Inspector and Choices show the plan
   step (rows, π per episode policy, μ), the plan in force and a Margin column. The Game Log has plan-made
   and plan-ended lines. The Value Graph marks plan steps on its axis. `rmwork --plan-step K` opens at the
   decision of the match's K-th plan step. Play and Simulate start their engines with `--feature-plan` when
   a model is on the plan input's spec. A model's spec is read from the tables it was built on, because an
   export's own metadata needs torch. Simulate refuses a plan-input model against a plain one and names
   `python -m rmlearn.migrate SRC --plan-input`, and its summary counts plans per game for each entrant.
   The Models tool calls a plan-spec export "compatible (--feature-plan)".

   Deviations:
   - The cursor does not stop on a plan step. A plan step is shown as a sub-step of its decision: a
     section of the Inspector and Choices at the decision it came before.
   - Plans are derived by feeding `PlanState` every seat frame of the dump, as the featurizer's contract
     says. The engine's driver feeds a seat only at its own decisions. The two agree on the logs tested,
     whose narrative ends equal the derived ends.
   - The omniscient Game Log uses the engine narrative's own plan lines. A seat's log gets derived lines
     for its own plans only.

   Left out:
   - The outline of the mana sources a plan needs. The featurizer's `reserve_margins` gives numbers, not
     sources.
   - Policy Compare on plan steps, and the re-plan toggle.
   - Re-evaluation with the recorded plan. The Replay evaluator featurizes without plans, so a served
     plan-spec policy is refused by its spec hash, and the error says why. Feeding the recorded plan needs
     `featurize_seat` with a `PlanState` per seat, threaded through `replay_evaluator`, its LRU and
     Attribution's perturbations.
   - Attribution and Tokens labels for `plan` / `plan_option`. These follow from the item above: without
     plan-spec tensors, no plan token reaches them.
   - Model's Read's plan hint.
7. ~~The seed edit and its checks (§6). 2–3 days.~~ Done, with two failures. Full record: `docs/weight_map.md`
   §9, "`reserve`: a plan-keyed seed". Scripts: `learn/weight_edits/reserve_*.py`, `reserve.json`. Outputs in
   `runs/plan-input/`.
   - Two networks:
     - `control.pt` / `.ts.pt`: the plan input opened (KL 1.1e-4, 0.49% flips at plan-in-force decisions);
     - `seeded.pt` / `.ts.pt`: the control plus pointer units 60, 79, 90, 94, 104 for hold, release, respond,
       choose and its class tilt.
   - Both are bit-identical to `base-widened` on 60,000 decisions without a plan.
   - Both pass the bench against the base: control +0.001 ± 0.001, seeded −0.004 ± 0.004.
   - The seeded network reserves at 0.52 of plan steps under sampled play and 0.29 at argmax.
   - Reserved cards are cast as often as by the base (ratio 0.996).
   - `start_from` keeps both networks, and gradient reaches the opened weights.

   The failures:
   - **Keep is not installed.** It cannot be held exactly at zero without a plan from the margin column alone.
   - **Only 17% of plans end in an end-step or response cast (limit 50%).** The release lifts the reserved
     card's cast row to the argmax at 59% of the opponent's end steps. But the seat reaches that moment with
     the card castable for about 1 plan in 75, probably because, without keep, the mana goes elsewhere.

   Release and respond also lift the reserved card's cast row at the opponent's other moments (6.7% of
   rule-free cast rows by more than 0.5).

   **Second build: keep as a model term.** The first build is kept in `runs/plan-input/seed/v2-nokeep/`.
   - The diagnosis: each plan followed to its end (`reserve_diagnose.py`). 59% of plans had their mana spent in
     the seat's own turn; at the end step the release unit did not fire.
   - Keep became a model term read from the inputs, today the keep unit of the pointer head's direct block (§2).
     It is installed at −3 per margin point.
   - The release unit was refitted with the end-step rows of games played at keep −3.
   - Results, the frontier and the counting: `docs/weight_map.md` §9, "The keep term and the release refit",
     and `runs/plan-input/seed/keep/report_tables.md`.
   - Against the base: −0.007 ± 0.006. Exact without a plan; casts within 2%; sampled reserve share 0.516.
   - End step or response: 36.9% of all plans, 48.3% of the plans that could have been cast (aim 50%, not
     met).
   - Keep −4 reaches 55.1% of the counted plans but costs −0.012, past the −0.010 limit.
8. ~~The two 12-hour runs, their benches and measurements. 2 days of machine time.~~ Done for the seeded run; the
   control run was cancelled (§6). Full record: `docs/weight_map.md` §9, "reserve: training from the seed
   (plan-reserve-12h)"; tables in `runs/plan-reserve-12h/analysis/report_tables.md`.
   - `plan-reserve-12h`: 5,250 learner steps of R-NaD from `seeded.pt`.
   - Against scripted:hard (4,800 matches, every arm on today's engine and the plan spec): base 0.677, seeded
     0.671, final 0.690, so final − base = +0.013 ± 0.007. Head to head against the base: final 0.507
     (+0.013 ± 0.008 over the mirror).
   - The trained network plans less: 0.28 plans per game at argmax (seed 0.82); reserve share 10% of plan steps
     (seed 27.5%).
   - Of its plans, 23% are cast in the opponent's turn and 0% at the end step. Counting only the plans that could
     have been cast: 35.0% (seed 46.7%).
   - The seed's rule units went dead early in the run (by step 1,750) because the encoder drifted under them;
     their own weights barely moved. The keep term still acts.
   - Disabling plan steps in the final network changes its win rate by +0.001 ± 0.004 (1,800 matches, paired).
     So the gain over the base comes from the training, not from the plans.
   - ~~`plan-reserve-12h-2`: 5,250 more learner steps from `plan-reserve-12h`'s final network.~~ Done. Record:
     `docs/weight_map.md` §9, "reserve: a second run from the first run's network (plan-reserve-12h-2)".
     - Against scripted:hard: final 0.711 (+0.034 ± 0.008 over the base, +0.021 over its start). Head to head
       against its start: 0.512 (+0.018 ± 0.008 over the mirror).
     - It plans less again: 0.18 plans per game at argmax, reserve share 6.7% of plan steps (start 0.28, 10.2%).
     - Hold, release and respond units are off; keep −2.65 → −2.48. No plan ablation was run; with the first
       run's (+0.001 ± 0.004) the gain is not attributed to the plan input.
   - ~~The second seed: hold, release and respond in the direct block of `plan-reserve-12h-2`'s final network
     (§2, §6).~~ Done. Record: `docs/weight_map.md` §9, "`reserve`: the rules in the direct block".
     - Units 1–3 of the direct block: hold −6, release +6, respond +3; keep left at −2.4825. Chosen from eleven arms
       of sampled self-play (290 matches each): the share of counted plans cast at the opponent's end step or in
       response rises with strength and levels off at about 36% from this arm.
     - Bit-identical to the unseeded network without a plan (60,000 decisions); against it +0.001 ± 0.001 (2,408
       matches, argmax, paired).
     - Counted plans cast at the end step or in response: sampled 16.7% → 36.2% (aim 50%, not met: 42% of plans lose
       their mana to own-turn spends keep does not stop); argmax 33.0% → 55.4%.
     - The plan step's reserve share at argmax stays 6.5%, so at argmax the rules act on 0.16 plans per game.
   - ~~`plan-reserve-12h-3`: 5,250 learner steps from `seeded2.pt`, the league rotated (bant_control, dragon_stompy,
     show_and_tell, storm trained; boros_aggro, doomsday, reanimator_top8, uwx_control held out).~~ Done. Record:
     `docs/weight_map.md` §9, "`reserve`: training from the direct-block seed (`plan-reserve-12h-3`)"; tables in
     `runs/plan-reserve-12h-3/analysis/`.
     - Against scripted:hard (4,800 matches, 30 decks, argmax, paired): base 0.680, unseeded (`plan-reserve-12h-2`
       final) 0.712, final 0.727: +0.047 ± 0.008 over the base, +0.016 ± 0.007 over the unseeded network. Head to
       head against its start (`seeded2`): 0.512, +0.020 ± 0.008 over the mirror.
     - It plans less again: 0.06 plans per game at argmax, reserve share 2.3% of plan steps (unseeded 0.19, 6.9%). On
       the same plan steps its mean p(reserve) is 0.372 (start 0.417); the argmax share is a threshold on it.
     - The direct-block rules kept their form (first-layer rows at cosine ≥ 0.995 to the installed patterns, unit 1
       still reads plan_own_turn ∧ casts_reserved ∧ stack_empty) and were weakened by training: the logit they add
       where their condition holds went hold −6 → −3.3, release +6 → +4.8, respond +3 → +1.5, keep −2.48 → −2.20 per
       shortfall point, mostly in the first 3,500 steps.
     - Counted plans cast at the end step or in response: argmax self-play 55.4% ± 5.2 (start) → 33.7% ± 7.1 (final;
       unseeded 33.0% ± 4.9); sampled 36.2% ± 3.2 → 21.8% ± 2.9 (unseeded 16.7% ± 2.5).
     - Disabling plan steps in the final network changes its win rate by +0.000 ± 0.001 (4,800 matches, paired; 94% of
       matches played identically). The gain is not the plan input's at play time.

Stages 1–5 and 7–8 answer the question; stage 6 can follow the first results.

## 9. Open points

- **What a reserve gives up.** The edited network's mana went to Ponder, Tamiyo, Quantum Riddler, Swords to
  Plowshares and Murktide Regent, not to filler. Whether an end-step Brainstorm is worth more than those is
  the judgement the plan step has to learn, and "usually not" is a possible answer.
- **Sorcery-speed deferral is out of scope.** Holding a board-dependent sorcery for a better turn is one
  decision read from the current board, and the networks already do it for mass removal, targeted removal
  and reanimation (`runs/weight-edits/hold2/t7defer/report_tables.md`); where they do not (hand disruption
  into an empty hand, Show and Tell with nothing to put in, Terminus) the cause is not a missing plan.
- **`reserve_margin` exactly or approximately.** The approximation ignores colour, cost reduction and
  alternative costs. If the seed's "keep" rule misfires because of it, move to an engine-filled column.
- ~~**RMLOG annotations.**~~ Settled in stage 2: no reader tolerated an unknown record, so the engine,
  `tools/rmwork/rmlog` and the gate's readers were taught the `PLAN` line; RMLOG stays v3 and the corpus is
  unchanged.
- **One plan or several.** One reserved card at a time. Reserving for two (Brainstorm and a counterspell) is
  the natural extension and changes only the plan state and the plan step's menu.
- **When the plan is made.** Only at the first main-phase priority decision. A hand that changes later in
  the turn (a card drawn) gets no new plan until the next turn.
- **It may still be dropped.** The seed gives self-play the whole pattern to evaluate; if reserving does not
  win games in this league, training will learn to choose "none", which is then the answer.
- **The candidate rule ignores colour, tax and targets.** A candidate is counted by mana value against
  `potential_total`, plus this turn's land drop. Not checked: colours, a cost tax, an additional cost, and
  whether the card has a legal target.
  - About 15% of the seed's plans were affected (stage 7's figure).
  - The diagnosis counts colours, but not taxes or targets. It left out of the counted share as "short at the
    plan step" (colours included) 8.4% of the seed's bench plans and 11.5% of the trained network's.
  - An exact candidate rule needs the engine-filled column of the `reserve_margin` point above.
- **A reserved card cast and bounced keeps its plan.** The plan follows the card's handle through old → new links.
  If the reserved card is cast and comes back to the hand before the seat's next own decision (bounced, or a
  spell returned), the plan stays in force on it. The plan then ends at the next main phase and is counted
  `dropped`, not `cast_*`. How often this happens is not measured.
- **Training reduced planning.** In `plan-reserve-12h` the argmax reserve share fell from 27.5% to 10% and
  plans per game from 0.82 to 0.28 (`docs/weight_map.md` §9). `plan-reserve-12h-2`, twelve more hours from there,
  took them to 6.7% and 0.18 while gaining +0.021 against scripted:hard and +0.018 head to head over its start.
  Under sampled play the training actors still reserve at 0.42 of plan steps.
  - The plan step's probability barely moved: its mean p(reserve) went 0.545 → 0.513 on the same states. It
    stayed near 0.5 in every context measured. The argmax share is a knife-edge function of that probability.
  - The seed's hold, release and respond units went dead in the first third of the run, as the encoder drifted
    under them. The keep rule (read from the raw inputs, not by an `fc1` unit) is the only rule still acting as
    written.
  - With the plan steps disabled, the trained network plays as well as it does with them. A plan input that
    training keeps would need either rules that survive trunk drift (rules on raw inputs like keep: the direct
    block, §2) or a league where
    an instant-speed reserve wins games.
  - The second seed (`seeded2.pt`, §8) puts hold, release and respond in the direct block, and `plan-reserve-12h-3`
    trained from it. The rules survived as rules: no encoder drift could reach them, and their first-layer rows kept
    the installed patterns. But training weakened every one of them, by about half for hold and respond, so the
    trained network's plans end as the unseeded network's did (counted end-step or response share 33.7% at argmax,
    21.8% sampled). The plan step's argmax share fell from 6.5% to 2.4%. With the plan steps disabled the final
    network plays as well as with them (§8). Every weight of the rules was within training's reach, and training
    moved them toward zero; the reading (not tested further) is that self-play in this league does not reward
    them.
