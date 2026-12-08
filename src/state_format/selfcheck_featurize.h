#ifndef STATE_FORMAT_SELFCHECK_FEATURIZE_H
#define STATE_FORMAT_SELFCHECK_FEATURIZE_H

#include <string>
#include <vector>

#include "../components/zone.h"

// ── --selfcheck-featurize: the featurizer under the state self-check (docs/featurizer.md §3.5) ─
//
// Implies --selfcheck-state. Each seat's featurizer inputs are built once per match from its own
// SCHEMA and CARDS frames (card tables of the match's cards, N_CARD_TYPES + 1 card rows;
// featurize/card_tables.h, feature_spec.h). Then:
//
//   scramble     at every decision the seat's frame, k_* tables included, featurized by the actor
//                entry point (featurize_seat) must give the same tensors as the frame re-encoded
//                with every hidden identity rotated (the scramble check's frame, with the same k_*
//                tables);
//   permutation  at the sampled decisions likewise for the frame encoded in the world with
//                everything hidden from the seat physically permuted;
//   isolation    the omniscient frame is refused by featurize_seat and featurized by
//                featurize_viewer.
//
// Under --feature-history N the seats' specs have the recent-event history types (docs/featurizer.md
// §3.7): each seat's frames are fed, once each and in order, to the seat's EventHistory
// (selfcheck_featurize_seat_frame), which gives both sides of every comparison their history tokens.
// Under --feature-plan the frames feed the seat's PlanState as the engine's own frames do (the seat's
// own decisions observed, its other frames skipped), and at each plan point the check reserves the
// first candidate (its own test policy: the engine plays on unchanged), so later comparisons carry
// the plan token and reserve margins; at a plan point the plan step's tensors are compared too.
//
// A failure is an ERROR: line of check `featurize` (selfcheck_state_mismatch); at match end one
// summary line on stderr: SELFCHECK-FEATURIZE: decisions=<n> compared=<n> refused=<n> errors=<n>
// (with history_tokens=<n> before errors=, the compared tensors' history tokens, under
// --feature-history; plan_steps=<n>, the plan points whose plan step was compared, under
// --feature-plan).

extern bool selfcheck_featurize;  // --selfcheck-featurize

// The seat's match frames (SCHEMA, CARDS, DECKLISTS), once per match; ignored for the
// omniscient viewer.
void selfcheck_featurize_match_frames(Zone::Ownership viewer, const std::vector<std::string> &payloads);

// A seat's STATE frame (with its k_* tables), each of the seat's frames once and in order: into the
// seat's event history under --feature-history and its plan state under --feature-plan (observed at
// `own_decision`, the seat's own decision, else skipped: PlanState::skip), before its comparisons.
void selfcheck_featurize_seat_frame(Zone::Ownership viewer, const std::string &frame, bool own_decision);

// `frame` (a seat's STATE frame with its k_* tables) against `other` (the same decision's frame as
// a `check` re-encoded it, without k_* tables): equal tensors.
void selfcheck_featurize_compare(
    const char *check, Zone::Ownership viewer, const std::string &frame, const std::string &other);

// The omniscient viewer's STATE frame: refused by the actor entry point.
void selfcheck_featurize_omniscient(const std::string &frame);

// The summary line; the inputs are dropped for the next match.
void selfcheck_featurize_match_over();

#endif /* STATE_FORMAT_SELFCHECK_FEATURIZE_H */
