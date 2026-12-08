#ifndef PARSE_H
#define PARSE_H

#include <cstdint>
#include <string>
#include <vector>
#include "ecs/entity.h"
#include "components/ability.h"
#include "components/token.h"

struct CardData;

std::string name_to_uid(std::string name);
// Parses the card script at `path` into a new entity; returns 0 when the file can't be opened.
Entity parse_card_script(std::string path);
// The card script at `path`, parsed once per process (parse_card_script's cache): no entity is
// created and no game state is read. nullptr when the file can't be opened.
const CardData *parsed_card_data(const std::string &path);
Token parse_token_script(const std::string &script_name);

// The names of the K: keywords the parser has a dedicated parse for, in its table order, each
// without a trailing ':' ("Cycling", "Ninjutsu"). The state format's keyword enum starts with them.
std::vector<std::string> parser_keyword_names();

// The process-wide store of S: and R: script lines a StaticAbility / Effect::Replacement was
// parsed from (they are copied as the game runs, so they hold an id rather than the text).
// intern_script_line returns the new line's id; script_line_text(0) is the empty string.
uint32_t intern_script_line(const std::string &line);
const std::string &script_line_text(uint32_t id);

// Parse a single activated/spell ability body line (e.g. "AB$ Mana | Cost$ T | Produced$ C")
// into an Ability. Used to materialize an AddAbility$ static's granted ability (Petrified
// Hamlet) at grant time, so the same Forge ability grammar (Cost$/Produced$/...) is honoured
// as for a printed A: ability. No SVar table is available here, so SVar-referencing params
// inside the body are left as their literal token (the granted bodies in use are self-contained).
// Each distinct body is parsed once per process; later calls return the same definition.
const AbilityDef *parse_ability_body(const std::string &body,
                                     AbilityDef::AbilityType type = AbilityDef::ACTIVATED);

// Parse a TRIGGERED ability granted by a Continuous static's AddTrigger$/AddSVar$ (The Tabernacle
// at Pendrell Vale). `trigger_line` is the resolved Mode$ ... trigger body; `svar_name`/`svar_body`
// are the Execute$ SVar it references (so the trigger's Execute can be reparsed at grant time).
// Returns a TRIGGERED Ability (trigger_on == 0 if unrecognised). The layer-6 grant pass attaches a
// per-recipient copy to each affected permanent's ability list. Parsed once per distinct input.
const AbilityDef *parse_granted_trigger(const std::string &trigger_line,
                                        const std::string &svar_name,
                                        const std::string &svar_body);

// Parse a Ward cost argument — the text after "Ward:" in a K: line or a granted keyword
// (CR 702.21), in its two supported shapes: "PayLife<N>" (Ward—Pay N life) and a plain numeric
// "N" ({N} generic mana). A missing or malformed arg degrades to a {1} mana ward. Shared by the
// printed-ward K: parse (parse.cpp) and the granted-ward keyword scan (collect_ward_costs in
// action_processor.cpp) so both paths enforce the same cost shapes.
CostParts parse_ward_cost(const std::string &arg);

// Records a finding against the script line in scope, while a findings parse runs.
void parse_finding(const char *kind, const std::string &name, const std::string &detail);

// Reads `value`, script text that must be a literal integer, into `out` (parse_int_literal,
// str_util.h). Any other text leaves `out` as it was, is recorded as a "number" finding naming
// `name` (the param or keyword it was given for), and returns false: no part of it is taken as a
// number, and no text aborts the parse.
bool script_int(const std::string &value, int &out, const std::string &name);

// ── Parser findings (--parse-report, parse_report.h) ─────────────────────────────────────────
//
// Something a script says that the parser met and does not model: an ability category with no
// effect handler, a param no branch reads, a trigger mode with no event binding, a static mode or
// replacement form the engine never applies, a plain keyword no rule reads, a cost token, an SVar
// a param names that the script lacks. Recorded only while parse_card_findings /
// parse_token_findings run; games parse through the caches above and record nothing.
struct ParseFinding {
    std::string kind;    // what was not modelled ("category", "ability_param", "trigger_mode", ...)
    std::string name;    // the mechanic it names: the category, key, mode, keyword or token
    std::string detail;  // the value or context it was met with
    std::string line;    // the script line it was met on ("A:...", "T:...", "K:..."); "" when none
};

// Parses the card script at `path` into `card` (not the cache: a fresh parse) and appends every
// finding to `findings`; false when the file can't be opened.
bool parse_card_findings(const std::string &path, CardData &card, std::vector<ParseFinding> &findings);
// The same for token script `script_name` (resources/tokenscripts/<script_name>.txt).
bool parse_token_findings(const std::string &script_name, Token &tok, std::vector<ParseFinding> &findings);

#endif /* PARSE_H */
