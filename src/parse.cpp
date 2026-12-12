#include "parse.h"
#include "trigger_modes.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iterator>
#include <map>
#include <unordered_map>
#include <string>
#include <vector>
#include <cassert>
#include <cstring>

#include "classes/colors.h"
#include "components/types.h"
#include "components/ability.h"
#include "components/carddata.h"
#include "components/effect.h"
#include "components/token.h"
#include "components/static_ability.h"
#include "effects/effects.h"
#include "ecs/coordinator.h"
#include "ecs/events.h"
#include "error.h"
#include "queries/activation.h"
#include "queries/affected.h"
#include "queries/filters.h"
#include "queries/overlays.h"
#include "queries/static_conditions.h"
#include "queries/types.h"
#include "resolution_memory.h"
#include "str_util.h"
#include "svar_eval.h"
#include "type_constants.h"

extern std::string RESOURCE_DIR;

const size_t SCRIPT_MAX_LEN = 10000;

// The findings of the parse_card_findings / parse_token_findings call in progress (nullptr while
// games parse), and the script line they are met on.
static std::vector<ParseFinding> *g_findings = nullptr;
static std::string g_finding_line;
// The script line findings are recorded against while it is in scope.
struct FindingLine {
    std::string saved;
    explicit FindingLine(const std::string &line) : saved(g_finding_line) { g_finding_line = line; }
    ~FindingLine() { g_finding_line = saved; }
};
// Where a cost string is written, which fixes what the engine pays of it (cost_form_pays).
enum class CostForm {
    ACTIVATED,          // an activated ability's Cost$, and a keyword that makes one
    SPELL,              // a spell's Cost$: its mana cost again, and its additional costs
    TRIGGERED,          // a triggered ability's Cost$, paid as it resolves
    IMMEDIATE_TRIGGER,  // the same on an ImmediateTrigger
    ALTERNATIVE,        // an alternative cost: S:Mode$ AlternativeCost, and a keyword that is one
    FLASHBACK,          // what the cast path pays of an ACTIVATED-form K:Flashback cost
    ESCAPE,             // K:Escape
    MANA_ONLY,          // a keyword the engine pays in mana alone
    ESCALATE,           // K:Escalate
    WARD,               // K:Ward and a granted Ward:
    UNLESS,             // UnlessCost$
    ADDITIONAL_CHOICE,  // one form of K:AlternateAdditionalCost
};
static bool is_mana_cost_token(const std::string &tok);
static bool is_plain_mana_token(const std::string &tok);
static std::string cost_finding_name(const std::string &tok);
static bool parse_hybrid_token(const std::string &tok, std::vector<HybridPip> *hybrid_out);
static std::vector<std::string> cost_tokens(const std::string &cost_str);
static bool cost_token_arg(const std::string &tok, const char *name, std::vector<std::string> &parts);
static bool read_cost_count(const std::string &text, int &count);
static CostParts parse_cost(const std::string &cost_str, CostForm form, const std::string &context);
static bool read_cost_token(const std::string &tok, CostPart &part);
static bool read_cost_filter_token(const std::string &tok, const char *name, CostPart::Kind kind, CostPart &part);
// Is `zone` one determine_legal_actions offers abilities from (offer_zone_activations)? An
// ActivationZone$ naming another stays unread, a finding. No script names one.
static bool activation_zone_offered(Zone::ZoneValue zone);
static bool read_loyalty_cost_token(const std::string &tok, CostPart &part);
static bool read_exile_from_grave_token(const std::string &tok, CostPart &part);
static bool cost_form_pays(CostForm form, const CostPart &part);
static CostForm ability_cost_form(const AbilityDef &ability);
static void read_ability_cost(const std::string &cost_str, AbilityDef &ability);
static CostParts keyword_mana_cost(const std::string &cost, const std::string &keyword);
static bool read_ward_cost(const std::string &arg, CostPart &part);
static void read_unless_cost(AbilityDef &ability, const std::string &value);
static bool unless_cost_read_by(const std::string &category);
static bool plain_keyword_modelled(const std::string &keyword);
static std::string keyword_finding_name(const std::string &keyword);
static bool alt_cost_param_assumed(const std::string &key, const std::string &value);
static bool static_mode_modelled(const std::string &mode);
static bool static_mode_reads(const std::string &mode, const std::string &key);
static bool static_param_assumed(const std::string &mode, const std::string &key, const std::string &value);
static void static_value_finding(const StaticAbility &sa, const std::string &key, const std::string &value);
static void read_static_pt_change(const StaticAbility &sa, const std::string &key, const std::string &value,
                                  const std::map<std::string, std::string> &svars, int &literal,
                                  std::string &expr);
static void static_form_findings(const StaticAbility &sa, const std::string &line,
                                 const std::map<std::string, std::string> &svars);
static void granted_keyword_findings(const std::string &spec);
static bool granted_keyword_modelled(const std::string &keyword);
static bool static_effect_zone_modelled(const StaticAbility &sa);
static bool trigger_param_assumed(const std::string &key, const std::string &value);
static bool read_by_trigger_branch(const std::string &key);
static bool trigger_value_read(const TriggerMode &mode, const TriggerLine &t, const std::string &key,
                               const std::string &value, bool floating);
static void trigger_form_findings(const std::string &line, const TriggerLine &t);

static std::string value_from_script(const std::string &script, const std::string &key);
static std::vector<std::string> multi_values_from_script(const std::string &script, const std::string &key);
static std::multiset<Colors> parse_mana_cost(std::string value, std::vector<Colors> *phyrexian_out = nullptr,
                                             std::vector<HybridPip> *hybrid_out = nullptr);
static void read_alternative_cost(const std::string &cost_str, AltCost &ac);
static const std::string *type_line_subtype(const std::vector<std::string> &tokens, size_t at, size_t &taken);
static std::set<Type> parse_types(const std::string &value);
static std::set<Colors> parse_colors_field(const std::string &colors_field);
static bool read_copy_overlay_param(AbilityDef &ability, const std::string &key, const std::string &value);
static void read_static_effect(AbilityDef &ability, const std::string &svar, const std::map<std::string, std::string> &svars);
static void resolve_clone_bound(AbilityDef &ability, const std::map<std::string, std::string> &svars);
// A color's script spellings: its mana-symbol letter and its name as a Colors: word or filter
// qualifier.
static const struct {
    char letter;
    const char *word;
    Colors color;
} kColorNames[] = {
    {'W', "White", WHITE}, {'U', "Blue", BLUE}, {'B', "Black", BLACK},
    {'R', "Red", RED},     {'G', "Green", GREEN}, {'C', "Colorless", COLORLESS},
};
static Colors mana_letter_color(char c);
static bool is_colored_mana_letter(char c);
static Colors color_word_color(const std::string &word);
static std::map<std::string, std::string> parse_svars(const std::string& script);
static std::string svar_or_literal(const std::map<std::string, std::string>& svars,
                                   const std::string& name);
static std::string expand_svar_head(const std::string& body, const std::map<std::string, std::string>& svars);
static void resolve_svar_ref(std::string& ref, const std::map<std::string, std::string>& svars);
static std::string normalize_category(std::string category, const std::string& card_name);
static void apply_param_to_ability(AbilityDef& ability, const std::string& key, const std::string& value,
                                   const std::string& card_name = "");
static std::vector<AbilityDef> parse_abilities(const std::vector<std::string>& lines,
                                               const std::map<std::string, std::string>& svars,
                                               const std::string& card_name);
static std::vector<AbilityDef> parse_triggered_abilities(const std::string& script,
                                                      const std::map<std::string, std::string>& svars,
                                                      const std::string& card_name = "");
static std::vector<StaticAbility> parse_static_abilities(const std::string& script, const std::map<std::string, std::string>& svars);
static StaticAbility parse_one_static_ability(const std::string& line, const std::map<std::string, std::string>& svars,
                                              const std::string& mode);
static void resolve_may_play_form(StaticAbility &sa, bool grants_no_zone_permission);
static bool reaches_a_library_top(const StaticAbility &sa);
static void resolve_may_look_form(StaticAbility &sa);
static std::vector<Effect::Replacement> parse_replacement_effects(const std::string& script,
                                                                   const std::map<std::string, std::string>& svars);
struct ReplacementLine;
// Where a replacement line sits: on a card (an R: line) or on an Effect (ReplacementEffects$).
enum class ReplacementHost { CARD, EFFECT };
static ReplacementLine read_replacement_line(const std::string &line,
                                             const std::map<std::string, std::string> &svars);
static size_t read_replacement_rows(const std::string &line, const std::map<std::string, std::string> &svars,
                                    ReplacementHost host, std::vector<Effect::Replacement> &out);
static bool row_enters_tapped(const ReplacementLine &l, Effect::Replacement &r);
static bool row_enters_tapped_conditional(const ReplacementLine &l, Effect::Replacement &r);
static bool row_discard_else_graveyard(const ReplacementLine &l, Effect::Replacement &r);
static bool row_cant_be_countered_self(const ReplacementLine &l, Effect::Replacement &r);
static bool row_cant_be_countered_battlefield(const ReplacementLine &l, Effect::Replacement &r);
static bool row_exile_instead_of_graveyard(const ReplacementLine &l, Effect::Replacement &r);
static bool row_exile_instead_of_etb(const ReplacementLine &l, Effect::Replacement &r);
static bool row_prevent_etb_from_zones(const ReplacementLine &l, Effect::Replacement &r);
static bool row_draw_empty_win(const ReplacementLine &l, Effect::Replacement &r);
static bool row_draw_by_opponent(const ReplacementLine &l, Effect::Replacement &r);
static bool row_draw_add(const ReplacementLine &l, Effect::Replacement &r);
static bool row_skip_untap_subtype(const ReplacementLine &l, Effect::Replacement &r);
static bool row_produce_mana(const ReplacementLine &l, Effect::Replacement &r);
static bool row_skip_untap_self(const ReplacementLine &l, Effect::Replacement &r);
static bool row_effect_cant_be_countered(const ReplacementLine &l, Effect::Replacement &r);
static bool row_effect_cant_counter_remembered(const ReplacementLine &l, Effect::Replacement &r);
static bool row_effect_exile_instead_of_graveyard(const ReplacementLine &l, Effect::Replacement &r);
static bool row_effect_prevent_combat_damage(const ReplacementLine &l, Effect::Replacement &r);
static bool take_direct_amount_expr(AbilityDef& ability);
static void warn_unresolved_amount_svar(const AbilityDef& ability, const std::string& card_name);
static uint32_t parse_power(std::string value);
static uint32_t parse_toughness(std::string value);
static AbilityDef parse_one_trigger(const std::string &line, const std::map<std::string, std::string> &svars,
                                 const std::string& card_name);
static void split_keywords(const std::string& kw_line, std::vector<std::string>& out);
static std::vector<std::string> split_keyword_list(const std::string& value);
static bool next_param(const std::string& line, size_t& pos, std::string& key, std::string& value);
static std::string param_value(const std::string& line, const std::string& want_key);
static std::string svar_key_param(const std::string& line, const std::string& want_key);
// A card face's ability definitions while it is being parsed (still editable); parse_card_face
// interns them into the CardData once the face is complete.
struct FaceAbilityDefs {
    std::vector<AbilityDef> abilities;
    std::vector<AbilityDef> gift_abilities;
    std::vector<AbilityDef> saga_chapters;
    std::vector<AbilityDef> enters_as_copy;  // K:ETBReplacement:Copy's effect: none or one
    std::vector<AbilityDef> opening_hand_abilities;
};
// The facts a trigger line (a T: line or trigger SVar) states that decide which event its
// ability fires on and how that event is filtered, read in one pass over its params.
static TriggerLine read_trigger_line(const std::string& line,
                                     const std::map<std::string, std::string>& svars,
                                     AbilityDef& ability);
static void read_svar_compare(const std::string &value, const std::map<std::string, std::string> &svars,
                              TriggerLine &t);
static int trigger_zone_filter(const std::string& value);
static void read_mana_spent_filter(const std::string& value, AbilityDef& ability);
static void read_trigger_valid_card(const std::string& value,
                                    const std::map<std::string, std::string>& svars, TriggerLine& t,
                                    AbilityDef& ability);
static bool bind_trigger_line(const TriggerLine& t, AbilityDef& ability);
// The face a K: keyword line is parsed into.
struct KeywordContext {
    CardData &card;
    FaceAbilityDefs &face_defs;
    const std::map<std::string, std::string> &svars;
};
// One K: keyword kKeywordTable handles: a line matching `name` (the whole line, its start, or
// anywhere in it) is parsed by `handler`.
struct KeywordEntry {
    enum Match { EXACT, PREFIX, CONTAINS };
    const char *name;
    Match match;
    void (*handler)(const std::string &kw_line, KeywordContext &ctx);
};
static void parse_keyword_line(const std::string& kw_line, KeywordContext& ctx);
static std::string expand_newline_escapes(std::string text);
static void mark_keyword_ability(AbilityDef& ab, const KeywordEntry& entry, const std::string& kw_line);
static std::string keyword_entry_name(const KeywordEntry& entry);
static std::vector<std::string>& script_line_store();
static std::string keyword_arg(const std::string& kw_line);
static void add_keyword_alt_cost(const std::string& kw_line, const char* name, bool AltCost::*flag,
                                 CardData& card);
static AbilityDef keyword_activated_ability(const std::string& category, Zone::ZoneValue zone,
                                            const std::string& cost);
static AbilityDef keyword_self_trigger(const std::string& category, EventId event);
static void kw_companion(const std::string& kw_line, KeywordContext& ctx);
static void kw_morph(const std::string& kw_line, KeywordContext& ctx);
static void kw_enchant(const std::string& kw_line, KeywordContext& ctx);
static void kw_ward(const std::string& kw_line, KeywordContext& ctx);
static void kw_affinity(const std::string& kw_line, KeywordContext& ctx);
static void kw_etb_replacement(const std::string& kw_line, KeywordContext& ctx);
static void kw_etb_counter(const std::string& kw_line, KeywordContext& ctx);
static void kw_equip(const std::string& kw_line, KeywordContext& ctx);
static void kw_reconfigure(const std::string& kw_line, KeywordContext& ctx);
static void kw_crew(const std::string& kw_line, KeywordContext& ctx);
static void kw_impending(const std::string& kw_line, KeywordContext& ctx);
static void kw_suspend(const std::string& kw_line, KeywordContext& ctx);
static void kw_overload(const std::string& kw_line, KeywordContext& ctx);
static void kw_chapter(const std::string& kw_line, KeywordContext& ctx);
static void kw_dredge(const std::string& kw_line, KeywordContext& ctx);
static void kw_landwalk(const std::string& kw_line, KeywordContext& ctx);
static void kw_cycling(const std::string& kw_line, KeywordContext& ctx);
static void kw_ninjutsu(const std::string& kw_line, KeywordContext& ctx);
static void kw_type_cycling(const std::string& kw_line, KeywordContext& ctx);
static void kw_flashback(const std::string& kw_line, KeywordContext& ctx);
static void kw_unearth(const std::string& kw_line, KeywordContext& ctx);
static void kw_alternate_additional_cost(const std::string& kw_line, KeywordContext& ctx);
static void kw_escape(const std::string& kw_line, KeywordContext& ctx);
static void kw_evoke(const std::string& kw_line, KeywordContext& ctx);
static void kw_offspring(const std::string& kw_line, KeywordContext& ctx);
static void kw_kicker(const std::string& kw_line, KeywordContext& ctx);
static void kw_replicate(const std::string& kw_line, KeywordContext& ctx);
static void kw_escalate(const std::string& kw_line, KeywordContext& ctx);
static void kw_devoid(const std::string& kw_line, KeywordContext& ctx);
static void kw_sunburst(const std::string& kw_line, KeywordContext& ctx);
static void kw_gift(const std::string& kw_line, KeywordContext& ctx);
static void kw_opening_hand(const std::string& kw_line, KeywordContext& ctx);
static void kw_storm(const std::string& kw_line, KeywordContext& ctx);
static void kw_annihilator(const std::string& kw_line, KeywordContext& ctx);
static void kw_protection(const std::string& kw_line, KeywordContext& ctx);
// The K: keywords with their own parse, tried in order (the first match handles the line).
static const KeywordEntry kKeywordTable[] = {
    {"Delve", KeywordEntry::PREFIX,
     [](const std::string &, KeywordContext &ctx) {
         ctx.card.has_delve = true;
         ctx.card.keywords.push_back("Delve");
     }},
    // K:Improvise — your artifacts can help cast this spell; each untapped artifact you
    // tap after activating mana abilities pays for {1} of the generic cost (CR 702.126).
    {"Improvise", KeywordEntry::PREFIX,
     [](const std::string &, KeywordContext &ctx) {
         ctx.card.tap_to_pay = TapToPay::IMPROVISE;
         ctx.card.keywords.push_back("Improvise");
     }},
    // K:Convoke (CR 702.51): each creature tapped pays for {1} or one mana of its color.
    {"Convoke", KeywordEntry::PREFIX,
     [](const std::string &, KeywordContext &ctx) {
         ctx.card.tap_to_pay = TapToPay::CONVOKE;
         ctx.card.keywords.push_back("Convoke");
     }},
    {"Bargain", KeywordEntry::PREFIX,
     [](const std::string &, KeywordContext &ctx) {
         CostPart sacrifice = CostPart::of(CostPart::SACRIFICE, 1);
         sacrifice.filter = FilterSpec("Artifact;Enchantment;Permanent.token");
         ctx.card.bargain_cost.add(sacrifice);
         ctx.card.has_bargain = true;
         ctx.card.keywords.push_back("Bargain");
     }},
    {"Companion:", KeywordEntry::PREFIX, kw_companion},
    {"Enchant:", KeywordEntry::PREFIX, kw_enchant},
    {"Ward", KeywordEntry::PREFIX, kw_ward},
    {"Affinity", KeywordEntry::PREFIX, kw_affinity},
    {"ETBReplacement", KeywordEntry::CONTAINS, kw_etb_replacement},
    {"etbCounter", KeywordEntry::PREFIX, kw_etb_counter},
    {"Equip", KeywordEntry::PREFIX, kw_equip},
    {"Reconfigure", KeywordEntry::PREFIX, kw_reconfigure},
    {"Crew", KeywordEntry::PREFIX, kw_crew},
    // K:Start your engines (CR 702.179a): the state-based action reads it off the keyword list.
    {"Start your engines", KeywordEntry::PREFIX,
     [](const std::string &, KeywordContext &ctx) { ctx.card.keywords.push_back("Start your engines"); }},
    {"Impending", KeywordEntry::PREFIX, kw_impending},
    {"Suspend", KeywordEntry::PREFIX, kw_suspend},
    // K:Spectacle:<cost> — Spectacle (CR 702.107). An alternative casting cost: the spell may
    // be cast for <cost> instead of its normal mana cost, but only if an opponent lost life
    // this turn (CR 702.107a). can_afford_alt gates the offering on the opponent's
    // life_lost_this_turn.
    {"Spectacle", KeywordEntry::PREFIX,
     [](const std::string &kw_line, KeywordContext &ctx) {
         add_keyword_alt_cost(kw_line, "Spectacle", &AltCost::is_spectacle, ctx.card);
     }},
    // K:Warp:<cost> — Warp (a 2025 keyword; not in the checked-in CR snapshot). An alternative
    // casting cost: the spell may be cast from hand for <cost> instead of its normal mana cost.
    // If cast this way the object is exiled at the beginning of the next end step and may then
    // be cast from exile later for its normal cost (see effect_warp.cpp / the cast-with-warp
    // markers). can_afford_alt gates it purely on affordability of the warp cost.
    {"Warp", KeywordEntry::PREFIX,
     [](const std::string &kw_line, KeywordContext &ctx) {
         add_keyword_alt_cost(kw_line, "Warp", &AltCost::is_warp, ctx.card);
     }},
    // K:Miracle:<cost> — Miracle (CR 702.94). An alternative casting cost: when this card is
    // drawn as the FIRST card its controller drew this turn, they may reveal it and cast it
    // for <cost> instead of its normal mana cost. The qualifying-draw gate lives in orderer.cpp
    // (arms Game::pending.miracle_reveal); miracle then runs as two mandatory-choice decisions —
    // a private reveal and an immediate cast/do-not-cast — rather than a priority-menu alt cost.
    {"Miracle", KeywordEntry::PREFIX,
     [](const std::string &kw_line, KeywordContext &ctx) {
         add_keyword_alt_cost(kw_line, "Miracle", &AltCost::is_miracle, ctx.card);
     }},
    {"Overload", KeywordEntry::PREFIX, kw_overload},
    // K:Bestow:<cost> — Bestow (CR 702.103). An alternative cost whose row makes the spell an Aura.
    {"Bestow", KeywordEntry::PREFIX,
     [](const std::string &kw_line, KeywordContext &ctx) {
         add_keyword_alt_cost(kw_line, "Bestow", &AltCost::is_bestow, ctx.card);
     }},
    // K:Fuse (CR 702.102): a split card's two halves may be cast together from the hand.
    {"Fuse", KeywordEntry::EXACT,
     [](const std::string &, KeywordContext &ctx) {
         ctx.card.has_fuse = true;
         ctx.card.keywords.push_back("Fuse");
     }},
    {"Chapter:", KeywordEntry::PREFIX, kw_chapter},
    // K:Prowess — keyword stored; triggered ability applied by apply_keyword_abilities
    {"Prowess", KeywordEntry::PREFIX,
     [](const std::string &, KeywordContext &ctx) { ctx.card.keywords.push_back("Prowess"); }},
    {"Dredge:", KeywordEntry::PREFIX, kw_dredge},
    {"Landwalk:", KeywordEntry::PREFIX, kw_landwalk},
    {"Cycling:", KeywordEntry::PREFIX, kw_cycling},
    {"Ninjutsu:", KeywordEntry::PREFIX, kw_ninjutsu},
    {"TypeCycling:", KeywordEntry::PREFIX, kw_type_cycling},
    {"Flashback:", KeywordEntry::PREFIX, kw_flashback},
    {"Unearth:", KeywordEntry::PREFIX, kw_unearth},
    {"Escape:", KeywordEntry::PREFIX, kw_escape},
    {"Evoke", KeywordEntry::PREFIX, kw_evoke},
    {"Offspring", KeywordEntry::PREFIX, kw_offspring},
    {"Kicker:", KeywordEntry::PREFIX, kw_kicker},
    {"AlternateAdditionalCost:", KeywordEntry::PREFIX, kw_alternate_additional_cost},
    {"Replicate:", KeywordEntry::PREFIX, kw_replicate},
    {"Devoid", KeywordEntry::EXACT, kw_devoid},
    {"Sunburst", KeywordEntry::EXACT, kw_sunburst},
    {"Gift", KeywordEntry::PREFIX, kw_gift},
    {"MayEffectFromOpeningHand", KeywordEntry::PREFIX, kw_opening_hand},
    {"Storm", KeywordEntry::EXACT, kw_storm},
    {"Annihilator", KeywordEntry::PREFIX, kw_annihilator},
    {"Protection:", KeywordEntry::PREFIX, kw_protection},
    {"Escalate:", KeywordEntry::PREFIX, kw_escalate},
    {"Morph:", KeywordEntry::PREFIX, kw_morph},
};
static void parse_card_face_body(const std::string& front_script, CardData& card,
                                 FaceAbilityDefs& face_defs);
static void parse_card_face(const std::string& front_script, CardData& card);
// Parses the card script at `path` into `card`; false when the file can't be opened.
static bool parse_card_file(const std::string &path, CardData &card);
// Parses token script `script_name` into `tok`; false when the file can't be opened.
static bool parse_token_file(const std::string &script_name, Token &tok);
static bool read_script_file(const std::string &path, std::string &text);
static AbilityDef equip_keyword_ability(const std::string &kw_line, const std::string &category,
                                     const std::string &label);
static AbilityDef parse_ability_text(const std::string& text, size_t category_pos,
                                     AbilityDef::AbilityType type,
                                     const std::map<std::string, std::string>& svars,
                                     const std::string& card_name);
static AbilityDef parse_svar_ability(const std::string& content, AbilityDef::AbilityType ability_type,
                                     const std::map<std::string, std::string>& svars,
                                     const std::string& card_name);
static bool apply_composite_param(AbilityDef& ability, const std::string& key, const std::string& value,
                                  const std::map<std::string, std::string>& svars,
                                  const std::string& card_name);
static void resolve_ability_svars(AbilityDef& ability, const std::string& text,
                                  const std::map<std::string, std::string>& svars,
                                  const std::string& card_name);
static void resolve_effect_static_svars(AbilityDef& ability, const std::string& text,
                                        const std::map<std::string, std::string>& svars);
static bool param_form_checked(const std::string &key);
static bool param_form_read(const AbilityDef &ability, const std::string &text, const std::string &key,
                            const std::string &value);
static bool duration_read(const AbilityDef &ability, const std::string &value);
static void ability_form_findings(const AbilityDef &ability, const std::string &text,
                                  const std::map<std::string, std::string> &svars);
static void effect_form_findings(const AbilityDef &ability, const std::map<std::string, std::string> &svars);
static bool reads_trigger_damage_amount(const AbilityDef &ability);
static void resolve_amount_svar(AbilityDef& ability, const std::map<std::string, std::string>& svars,
                                const std::string& card_name);
static bool resolve_conditional_amount(AbilityDef& ability, const std::string& sv,
                                       const std::map<std::string, std::string>& svars);
static std::string compare_expression(const std::string &sv, const std::map<std::string, std::string> &svars);
static std::string compare_of_svars(const std::string& sv, const std::map<std::string, std::string>& svars);
static void read_charm_num_expr(AbilityDef &ability, const std::string &value,
                                const std::map<std::string, std::string> &svars);
static size_t delirium_scale_pos(const std::string& sv);
static void resolve_condition_svars(AbilityDef& ability,
                                    const std::map<std::string, std::string>& svars);
static void resolve_xpaid_target_counts(AbilityDef& ability,
                                        const std::map<std::string, std::string>& svars,
                                        const std::string& line);
static void resolve_pump_exprs(AbilityDef& ability, const std::map<std::string, std::string>& svars);
static void resolve_destroyall_svars(AbilityDef& ability, const std::map<std::string, std::string>& svars);
static void resolve_additive_svar(const std::string& expr, const std::map<std::string, std::string>& svars,
                                  std::vector<std::string>& terms);
static bool find_cmc_bound(const FilterSpec& filter, const char* only_op, std::string& op,
                           std::string& bound);

// Split a comma-separated K: keyword list into trimmed keywords appended to out.
static void split_keywords(const std::string& kw_line, std::vector<std::string>& out) {
    for (const std::string &kw : split(kw_line, ',')) {
        std::string trimmed = trim(kw);
        if (!trimmed.empty()) out.push_back(trimmed);
    }
}

// Split an ability param's " & "-separated keyword list (Animate's Keywords$) into trimmed keywords.
static std::vector<std::string> split_keyword_list(const std::string& value) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= value.size()) {
        size_t amp = value.find(" & ", pos);
        if (amp == std::string::npos) amp = value.size();
        std::string kw = trim(value.substr(pos, amp - pos));
        if (!kw.empty()) out.push_back(kw);
        pos = amp + 3;
    }
    return out;
}

// Walk a '|'-delimited Forge parameter line ("Key$Value | Key$Value | ...").
// Starting at *pos*, find the next "Key$Value" chunk, split it on the first '$',
// trim surrounding spaces from key and value, and advance *pos* past the chunk.
// Chunks lacking a '$' are skipped. A leading '|' at *pos* is consumed, so the
// helper works whether the walk starts at the first param (pos == 0) or at a '|'
// separator following a prefix (e.g. an ability category). Returns false once
// the line is exhausted.
static bool next_param(const std::string& line, size_t& pos, std::string& key, std::string& value) {
    while (pos < line.size()) {
        if (line[pos] == '|') pos++;
        while (pos < line.size() && line[pos] == ' ') pos++;
        size_t end = line.find('|', pos);
        if (end == std::string::npos) end = line.size();
        std::string param = line.substr(pos, end - pos);
        pos = end;
        size_t dollar = param.find('$');
        if (dollar == std::string::npos) continue;
        key = trim(param.substr(0, dollar));
        value = trim(param.substr(dollar + 1));
        return true;
    }
    return false;
}

// Return the value of the first `want_key$` param in a `|`-delimited Forge line/SVar body,
// or "" if absent. A convenience over next_param for the one-off "just fetch this field"
// lookups (e.g. the ValidCard$ filter of a StaticAbilities$ SVar).
static std::string param_value(const std::string& line, const std::string& want_key) {
    size_t pos = 0;
    std::string key, value;
    while (next_param(line, pos, key, value))
        if (key == want_key) return value;
    return "";
}

// The value of `want_key` in an ability line when it names an SVar (a non-numeric token such as
// "X"); empty when the param is absent or a literal number.
static std::string svar_key_param(const std::string& line, const std::string& want_key) {
    std::string value = param_value(line, want_key);
    if (value.empty() || std::isdigit(static_cast<unsigned char>(value[0])) || value[0] == '-')
        return "";
    return value;
}

// A Ward cost is one token, PayLife<N> or N. See parse.h.
static bool read_ward_cost(const std::string &arg, CostPart &part) {
    return read_cost_token(arg, part) && cost_form_pays(CostForm::WARD, part);
}

// See parse.h.
CostParts parse_ward_cost(const std::string &arg) {
    CostParts cost;
    CostPart part;
    if (!read_ward_cost(arg, part)) {
        part = CostPart::of(CostPart::MANA);
        part.mana.insert(GENERIC);
    }
    cost.add(part);
    return cost;
}

// all to lowercase, spaces to underscores, other characters removed
std::string name_to_uid(std::string name) {
    std::vector<size_t> to_rm;

    for (size_t i = 0; i < name.size(); i++) {
        char value = name[i];
        if (std::isalpha(static_cast<unsigned char>(value))) {
            name[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(value)));
        } else if( ((value == '-') || (value == ' ') || (value == '/')) && (i != name.size() - 1) )   { // we will excise up to 1 trailing space, rest to underscores
                // '/' is a separator too (CR 709 split cards): a combined "Front/Back" reference
                // maps to Forge's underscore-joined filename (e.g. "Dead/Gone" -> "dead_gone" ->
                // cardsfolder/d/dead_gone.txt), matching how space/dash are already normalized.
                name[i] = '_';
        } else {
            to_rm.push_back(i);
        }
    }
    for (size_t i = 0; i < to_rm.size(); i++) {
        auto index_to_rm = to_rm[i] - i;
        name.erase(index_to_rm, 1);
    }

    // Collapse consecutive underscores to one. Removing a non-alphanumeric character that sat
    // between two separators (e.g. the "& " in "Raph & Mikey" — space->_, '&' excised, space->_)
    // leaves a doubled "__"; Forge's filenames join such names with a SINGLE underscore
    // (raph_mikey_troublemakers.txt). Collapsing here aligns name_to_uid with Forge's convention.
    // Safe: no shipped Forge script has a "__" in its filename, so this can't shadow another card.
    std::string collapsed;
    collapsed.reserve(name.size());
    for (char c : name) {
        if (c == '_' && !collapsed.empty() && collapsed.back() == '_') continue;
        collapsed.push_back(c);
    }

    return collapsed;
}

// An alternative cost's cost string (the value after Cost$ / after "Evoke:"). Condition fields
// (CheckSVar etc.) are parsed separately by the caller.
static void read_alternative_cost(const std::string &cost_str, AltCost &ac) {
    ac.has_alt_cost = true;
    ac.cost = parse_cost(cost_str, CostForm::ALTERNATIVE, "alternative cost " + cost_str);
}

// Parses a cost string (a Cost$ value, the argument of a cost-bearing keyword) into its parts, the
// one grammar for every cost: read_cost_token says what a token is, cost_form_pays whether `form`
// pays it. A token neither can place is a parse finding, with `context`, and adds nothing.
static CostParts parse_cost(const std::string &cost_str, CostForm form, const std::string &context) {
    CostParts cost;
    // Cost$ 0 means free
    if (form == CostForm::ALTERNATIVE && cost_str == "0") {
        cost.set_free();
        return cost;
    }
    size_t tap_pips = 0;  // the mana of a token that lets its payer tap toward it
    for (const std::string &tok : cost_tokens(cost_str)) {
        CostPart part;
        if (read_cost_token(tok, part) && cost_form_pays(form, part)) {
            cost.add(part);
            if (part.tap_to_pay != TapToPay::NONE) {
                cost.set_tap_to_pay(part.tap_to_pay);
                tap_pips = part.mana.size();
            }
        } else {
            parse_finding("cost", cost_finding_name(tok), context);
        }
    }
    // CR 701.67b: a tap pays only for the generic mana of the waterbend cost, and the payer doesn't
    // tell a pip of it from the rest of the total.
    if (tap_pips != 0 && (cost.mana().size() != tap_pips || !cost.hybrid().empty() || cost.x_pips() != 0))
        parse_finding("cost", "Waterbend", context + ": beside other mana");
    return cost;
}

// Reads one cost token. False for a token, or a form of one, that names no cost part.
static bool read_cost_token(const std::string &tok, CostPart &part) {
    if (tok == "T") {
        part = CostPart::of(CostPart::TAP);
        return true;
    }
    if (tok == "Mandatory") {
        // "Mandatory" prefix on a triggered-ability cost (Dark Depths' TrigToken:
        // Cost$ Mandatory Sac<1/CARDNAME>). The sacrifice is a mandatory part of the
        // triggered ability's resolution, not an optional cost the controller may decline.
        // CR 603.8 / the card's "sacrifice it. If you do, ...".
        part = CostPart::of(CostPart::MANDATORY);
        return true;
    }
    if (tok == "X") {
        // A bare {X} (Candelabra of Tawnos: Cost$ X T). parse_mana_cost drops X (it has no fixed
        // value); the activator chooses it, and owes X generic mana per pip: a cost may repeat X
        // (Blast Zone's "Cost$ X X T" = {X}{X}). X = Count$xPaid.
        part = CostPart::of(CostPart::X_MANA, 1);
        return true;
    }
    if (is_plain_mana_token(tok)) {
        part = CostPart::of(CostPart::MANA);
        part.mana = parse_mana_cost(tok);
        return true;
    }
    std::vector<HybridPip> pips;
    if (parse_hybrid_token(tok, &pips)) {
        part = CostPart::of(CostPart::MANA);
        part.hybrid = pips;
        return true;
    }
    std::vector<std::string> args;
    if (cost_token_arg(tok, "PayLife", args)) {
        // PayLife<X> — a VARIABLE life cost: the life paid is X (Count$xPaid), chosen as an
        // additional cost while casting (Toxic Deluge).
        if (args.size() != 1) return false;
        part = CostPart::of(CostPart::LIFE);
        part.count_is_x = args[0] == "X";
        return part.count_is_x || read_cost_count(args[0], part.count);
    }
    if (cost_token_arg(tok, "Waterbend", args)) {
        // Waterbend<N> — pay {N}, tapping an artifact or creature for any of it (CR 701.67a).
        int generic = 0;
        if (args.size() != 1 || !read_cost_count(args[0], generic) || generic == 0) return false;
        part = CostPart::of(CostPart::MANA);
        for (int i = 0; i < generic; i++) part.mana.insert(GENERIC);
        part.tap_to_pay = TapToPay::WATERBEND;
        return true;
    }
    if (cost_token_arg(tok, "Crew", args)) {
        // Crew<N> — what K:Crew:N costs: "Tap any number of other untapped creatures you control
        // with total power N or greater" (CR 702.122a).
        part = CostPart::of(CostPart::TAP_OTHERS);
        part.filter = FilterSpec("Creature.Other");
        return args.size() == 1 && read_cost_count(args[0], part.count);
    }
    if (cost_token_arg(tok, "PayEnergy", args)) {
        // PayEnergy<N> — pay N energy ({E}) as part of the cost (CR 122.1c). Used on
        // Guide of Souls' AttackersDeclared ImmediateTrigger ("you may pay {E}{E}{E}").
        part = CostPart::of(CostPart::ENERGY);
        return args.size() == 1 && read_cost_count(args[0], part.count);
    }
    return read_cost_filter_token(tok, "Sac", CostPart::SACRIFICE, part) ||
           read_cost_filter_token(tok, "Discard", CostPart::DISCARD, part) ||
           read_cost_filter_token(tok, "Return", CostPart::RETURN, part) ||
           read_cost_filter_token(tok, "ExileFromHand", CostPart::EXILE_FROM_HAND, part) ||
           read_cost_filter_token(tok, "Exile", CostPart::EXILE, part) ||
           read_cost_filter_token(tok, "Exert", CostPart::EXERT, part) ||
           read_exile_from_grave_token(tok, part) || read_loyalty_cost_token(tok, part);
}

// <name><N/Filter[/label]>: N objects matching Filter; CARDNAME for the filter is the source, and
// Discard's Hand the whole hand, whatever its N: Discard<0/Hand> (Lion's Eye Diamond),
// Discard<1/Hand> (Phyrexian Dragon Engine).
static bool read_cost_filter_token(const std::string &tok, const char *name, CostPart::Kind kind, CostPart &part) {
    std::vector<std::string> args;
    if (!cost_token_arg(tok, name, args) || args.size() < 2) return false;
    part = CostPart::of(kind);
    if (!read_cost_count(args[0], part.count)) return false;
    if (args[1] == "CARDNAME")
        part.object = ObjectSpec(ObjectSpec::SELF);
    else if (kind == CostPart::DISCARD && args[1] == "Hand") {
        part.whole_hand = true;
        part.count = 0;
    } else
        part.filter = args[1];
    return true;
}

// ExileFromGrave<N/Card.Other/<label>> (Escape: Uro — "Exile five other cards from your graveyard"):
// the fixed number of OTHER graveyard cards to exile. ExileFromGrave<X/Card.Other+withTypesGE<N>/
// <label>> (Escape: Nethergoyf): any number of them, constrained so the chosen set collectively has
// at least N distinct card types (CR 702.139). ExileFromGrave<1/CARDNAME> (Runehorn Hellkite): the
// source, from the graveyard it is activated in.
static bool read_exile_from_grave_token(const std::string &tok, CostPart &part) {
    std::vector<std::string> args;
    if (!cost_token_arg(tok, "ExileFromGrave", args) || args.size() < 2) return false;
    part = CostPart::of(CostPart::EXILE_FROM_GRAVEYARD);
    static const std::string kTypesFilter = "Card.Other+withTypesGE";
    if (args[0] == "X" && args[1].rfind(kTypesFilter, 0) == 0) {
        part.count_is_x = true;
        part.filter = "Card.Other";
        return read_cost_count(args[1].substr(kTypesFilter.size()), part.min_types);
    }
    if (args[1] == "CARDNAME") {
        part.object = ObjectSpec(ObjectSpec::SELF);
        return read_cost_count(args[0], part.count);
    }
    part.filter = args[1];
    return args[1] == "Card.Other" && read_cost_count(args[0], part.count);
}

// Loyalty ability cost (606.4): AddCounter<N/LOYALTY> adds, SubCounter<N/LOYALTY> removes.
// SubCounter<X/LOYALTY> — a VARIABLE loyalty cost (Chandra, Flamecaller's [-X] ultimate). The amount
// X is chosen at activation; the count holds only the sign.
static bool read_loyalty_cost_token(const std::string &tok, CostPart &part) {
    std::vector<std::string> args;
    const bool add_counter = cost_token_arg(tok, "AddCounter", args);
    if (!add_counter && !cost_token_arg(tok, "SubCounter", args)) return false;
    if (args.size() != 2 || args[1] != "LOYALTY") return false;
    part = CostPart::of(CostPart::LOYALTY);
    if (read_cost_count(args[0], part.count)) {
        part.count = add_counter ? part.count : -part.count;
        return true;
    }
    if (args[0] != "X") return false;
    part.count_is_x = true;
    part.count = add_counter ? 1 : -1;
    return true;
}

// Does the engine pay `part` of a cost written in `form`? An activated ability pays its whole cost
// as it is activated, one sacrifice or return at most, of a discard only the whole hand or itself,
// and of an exile only itself, from the zone it is activated in; a variable life cost only exists as a spell's (spell_has_variable_life_cost). A spell's
// Cost$ repeats its mana cost; beyond that the cast path pays a sacrifice of another permanent
// (spell_additional_sac_spec) and PayLife<X>. A triggered ability pays as it resolves:
// Sac<1/CARDNAME>, mana, a discard of N matching cards and of the hand (pay_trigger_cost); an ImmediateTrigger
// Sac<1/CARDNAME> and PayEnergy<N>. An alternative cost
// pays mana, fixed life, N sacrifices or returns of other permanents and a pitch; flashback mana,
// fixed life and a sacrifice of another permanent; escape mana, fixed life and its ExileFromGrave;
// Escalate mana and a discard of N matching cards; a form of AlternateAdditionalCost fixed life or
// a discard of N matching cards. A Ward cost is {N} or fixed life; an unless-cost
// mana, energy or a discard of N cards of the payer's choice (run_discard_unless takes any card).
static bool cost_form_pays(CostForm form, const CostPart &part) {
    const bool sacrifices_one = part.kind == CostPart::SACRIFICE && part.count == 1;
    // A cost's own TapToPay is asked for by the steps of an activation.
    if (part.tap_to_pay != TapToPay::NONE && form != CostForm::ACTIVATED) return false;
    // Hybrid pips are announced where announce_hybrid_pips is called; anywhere else they are a finding.
    if (!part.hybrid.empty() && form != CostForm::ACTIVATED && form != CostForm::ALTERNATIVE) return false;
    const bool fixed_mana_or_life = part.kind == CostPart::MANA || (part.kind == CostPart::LIFE && !part.count_is_x);
    switch (form) {
        case CostForm::ACTIVATED:
            switch (part.kind) {
                case CostPart::LIFE: return !part.count_is_x;
                case CostPart::SACRIFICE: return sacrifices_one;
                case CostPart::RETURN: return part.count == 1 && !part.is_self();
                case CostPart::DISCARD:
                    return (part.whole_hand && part.count == 0) || (part.is_self() && part.count == 1);
                case CostPart::EXILE:
                case CostPart::EXERT: return part.is_self() && part.count == 1;
                case CostPart::EXILE_FROM_HAND:
                case CostPart::EXILE_FROM_GRAVEYARD: return part.is_self() && part.count == 1;
                default: return true;
            }
        case CostForm::SPELL:
            return part.kind == CostPart::X_MANA || part.kind == CostPart::MANA ||
                   (part.kind == CostPart::LIFE && part.count_is_x) || (sacrifices_one && !part.is_self());
        case CostForm::IMMEDIATE_TRIGGER:
            return part.kind == CostPart::ENERGY || part.kind == CostPart::MANDATORY ||
                   (sacrifices_one && part.is_self());
        case CostForm::TRIGGERED:
            return part.kind == CostPart::MANDATORY || (sacrifices_one && part.is_self()) ||
                   part.kind == CostPart::MANA || (part.kind == CostPart::DISCARD && !part.is_self());
        case CostForm::ALTERNATIVE:
            return fixed_mana_or_life || (part.kind == CostPart::SACRIFICE && !part.is_self()) ||
                   (part.kind == CostPart::RETURN && !part.is_self()) ||
                   (part.kind == CostPart::EXILE_FROM_HAND && !part.is_self());
        case CostForm::FLASHBACK:
            return fixed_mana_or_life || (part.kind == CostPart::SACRIFICE && !part.is_self());
        case CostForm::ESCAPE:
            return fixed_mana_or_life || (part.kind == CostPart::EXILE_FROM_GRAVEYARD && !part.is_self());
        case CostForm::MANA_ONLY:
            return part.kind == CostPart::MANA;
        case CostForm::ESCALATE:
            return part.kind == CostPart::MANA ||
                   (part.kind == CostPart::DISCARD && !part.is_self() && !part.whole_hand);
        case CostForm::WARD:
            return (part.kind == CostPart::LIFE && !part.count_is_x) ||
                   (part.kind == CostPart::MANA && part.mana.count(GENERIC) == part.mana.size());
        case CostForm::ADDITIONAL_CHOICE:
            return (part.kind == CostPart::LIFE && !part.count_is_x) ||
                   (part.kind == CostPart::DISCARD && !part.is_self() && !part.whole_hand);
        case CostForm::UNLESS:
            return part.kind == CostPart::MANA || part.kind == CostPart::ENERGY ||
                   (part.kind == CostPart::DISCARD && part.filter == "Card") ||
                   (part.kind == CostPart::SACRIFICE && !part.is_self());
    }
    return false;
}

static bool activation_zone_offered(Zone::ZoneValue zone) { return zone == Zone::HAND || zone == Zone::GRAVEYARD; }

static CostForm ability_cost_form(const AbilityDef &ability) {
    switch (ability.ability_type) {
        case AbilityDef::SPELL:
            return CostForm::SPELL;
        case AbilityDef::TRIGGERED:
            return ability.category == "ImmediateTrigger" ? CostForm::IMMEDIATE_TRIGGER : CostForm::TRIGGERED;
        default:
            return CostForm::ACTIVATED;
    }
}

// `ability`'s Cost$ (or the cost a keyword gives the ability it makes).
static void read_ability_cost(const std::string &cost_str, AbilityDef &ability) {
    ability.cost = parse_cost(cost_str, ability_cost_form(ability), "Cost$ " + cost_str);
    if (ability.cost.has(CostPart::MANDATORY)) ability.mandatory = true;
}

// One of the sorcery-speed activated abilities an equip-style keyword line (K:Equip:<cost>,
// K:Reconfigure:<cost>) represents, with the cost after the first ':' and `label` shown in the
// action menu. `category` "Attach" is "[Cost]: Attach this permanent to target creature you
// control" (CR 702.6a, 702.151a), activatable only while the Equipment can equip some creature
// its controller controls (Activation$ gate "CanEquip", CR 301.5c); "Unattach" is reconfigure's
// "[Cost]: Unattach this permanent", activatable only while it is attached (gate "Attached").
static AbilityDef equip_keyword_ability(const std::string &kw_line, const std::string &category,
                                     const std::string &label) {
    AbilityDef ab;
    ab.ability_type = AbilityDef::ACTIVATED;
    ab.category = category;
    ab.activation_rules.push_back(ActivationRule::as_sorcery());
    ab.keyword_label = label;
    if (category == "Attach") ab.valid_tgts = "Creature.Other+YouCtrl";
    ab.activation_rules.push_back(
        ActivationRule::only_if(activation_condition_named(category == "Attach" ? "CanEquip" : "Attached")));
    size_t colon = kw_line.find(':');
    if (colon != std::string::npos) read_ability_cost(kw_line.substr(colon + 1), ab);
    return ab;
}

Entity parse_card_script(std::string path) {
    const CardData *card = parsed_card_data(path);
    if (card == nullptr) return 0;
    auto id = global_coordinator.CreateEntity();
    global_coordinator.AddComponent(id, *card);
    return id;
}

const CardData *parsed_card_data(const std::string &path) {
    // A script parses the same way every time, so each is parsed once per process: its ability
    // definitions are interned once, and a later load (the next game's init_ecs) reuses them.
    static std::unordered_map<std::string, CardData> parsed;
    auto it = parsed.find(path);
    if (it == parsed.end()) {
        CardData card;
        if (!parse_card_file(path, card)) return nullptr;
        it = parsed.emplace(path, std::move(card)).first;
    }
    return &it->second;
}

static bool parse_card_file(const std::string &path, CardData &card) {
    std::string script_data;
    if (!read_script_file(path, script_data)) {
        fprintf(stderr, "parse_card_script: failed to open '%s'\n", path.c_str());
        return false;
    }

    // Split at ALTERNATE marker for DFCs
    std::string front_script = script_data;
    std::string back_script;
    size_t alt_pos = script_data.find("\nALTERNATE");
    if (alt_pos != std::string::npos) {
        front_script = script_data.substr(0, alt_pos);
        size_t back_start = alt_pos + 1;  // skip initial '\n'
        back_start = script_data.find('\n', back_start);  // skip "ALTERNATE" line
        if (back_start != std::string::npos) {
            back_start++;
            back_script = script_data.substr(back_start);
        }
    }

    parse_card_face(front_script, card);
    // A half of a meld pair with no ALTERNATE block (Phyrexian Dragon Engine) is a plain face: the
    // meld action and the melded back are its other half's (CR 712.4a), and it never transforms
    // (CR 712.4c). The half that holds them isn't built.
    if (!back_script.empty() && value_from_script(front_script, "AlternateMode") == "Meld")
        parse_finding("layout", "Meld", "AlternateMode:Meld is read as a transforming card");

    // Parse the DFC back face as a complete second face so a transformed permanent
    // (Delver -> Insectile Aberration, Ajani Pariah -> Avenger) has its own name,
    // types, P/T, loyalty, abilities, and triggers -- not just a P/T swap.
    if (!back_script.empty()) {
        auto backside = std::make_shared<CardData>();
        parse_card_face(back_script, *backside);
        card.backside = backside;
    }
    build_overlay_faces(card);

    return true;
}

// Reads the script file at `path` into `text` without its '\r' characters; false when it can't be
// opened. A script longer than SCRIPT_MAX_LEN characters is fatal.
static bool read_script_file(const std::string &path, std::string &text) {
    std::ifstream stream(path);
    if (!stream.is_open()) return false;
    text.assign(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
    if (text.size() > SCRIPT_MAX_LEN) fatal_error("Script too long: " + path);
    return true;
}

// Parses one card face (front or DFC back) into `card`: mana cost, types, colors,
// oracle text, P/T, starting loyalty, activated/spell abilities, triggered abilities,
// alternate costs, static abilities, replacement effects, and keywords. Shared by
// both faces so each face of a DFC is a fully-functional permanent definition.
static void parse_card_face_body(const std::string& front_script, CardData& card,
                                 FaceAbilityDefs& face_defs) {
    card.name = value_from_script(front_script, "Name");
    card.uid = name_to_uid(card.name);
    std::string mana_cost_str = value_from_script(front_script, "ManaCost");
    card.no_mana_cost = mana_cost_str == "no cost";
    card.mana_cost = parse_mana_cost(mana_cost_str, &card.phyrexian_mana, &card.hybrid_mana);
    card.x_pip_count = static_cast<int>(std::count(mana_cost_str.begin(), mana_cost_str.end(), 'X'));
    card.has_x_cost = (card.x_pip_count > 0);
    card.types_text = value_from_script(front_script, "Types");
    card.types = parse_types(card.types_text);
    card.is_equipment = card.types.count(Type{SUBTYPE, "Equipment"}) > 0;
    // AlternateMode:Modal marks a MODAL double-faced card (MDFC, CR 712.x) — both faces are
    // playable from hand (front spell OR back face). Only the front face carries this line; the
    // back face (parsed from the ALTERNATE block) leaves it false. Distinct from a transform DFC.
    card.is_modal_dfc = (value_from_script(front_script, "AlternateMode") == "Modal");
    // AlternateMode:Split marks a SPLIT card (CR 709) — both halves playable from hand, neither a
    // permanent. Only the front face carries this line; the back half (from the ALTERNATE block)
    // leaves it false. Distinct from a modal DFC so split cards skip MDFC permanent logic.
    card.is_split = (value_from_script(front_script, "AlternateMode") == "Split");
    // AlternateMode:DoubleFaced is a transforming double-faced card (the ALTERNATE face is its back).
    const std::string alternate_mode = value_from_script(front_script, "AlternateMode");
    card.is_adventure = alternate_mode == "Adventure";
    card.is_prepare = alternate_mode == "Prepare";
    if (!alternate_mode.empty() && alternate_mode != "Modal" && alternate_mode != "Split" &&
        alternate_mode != "DoubleFaced" && alternate_mode != "Meld" && !card.is_adventure && !card.is_prepare)
        parse_finding("layout", alternate_mode, "AlternateMode:" + alternate_mode + " is read as a transforming card");
    // Parse explicit Colors: override (e.g. Dryad Arbor which is a land/creature with green identity)
    card.explicit_colors = parse_colors_field(value_from_script(front_script, "Colors"));
    card.oracle_text = expand_newline_escapes(value_from_script(front_script, "Oracle"));
    // TODO optimize
    card.power = parse_power(value_from_script(front_script, "PT"));
    card.toughness = parse_toughness(value_from_script(front_script, "PT"));
    // Loyalty: line — printed loyalty a planeswalker enters with (306.5b)
    {
        std::string loy = value_from_script(front_script, "Loyalty");
        if (!loy.empty()) script_int(loy, card.starting_loyalty, "Loyalty");
    }
    // parse ability templates; entities are only created when abilities go on the stack
    auto svars = parse_svars(front_script);
    face_defs.abilities = parse_abilities(multi_values_from_script(front_script, "A"), svars, card.name);
    // Detect "shuffle into library" pattern: SVar with DB$ ChangeZone from Stack to Library + Defined$ Parent
    // (e.g. Green Sun's Zenith) — sets a flag so stack manager moves to library instead of graveyard.
    // Strip the sub-ability since the stack manager handles it via the flag.
    for (auto &sv : svars) {
        if (sv.second.find("DB$ ChangeZone") != std::string::npos &&
            sv.second.find("Origin$ Stack") != std::string::npos &&
            sv.second.find("Destination$ Library") != std::string::npos &&
            sv.second.find("Defined$ Parent") != std::string::npos) {
            card.shuffle_into_library = true;
            // Remove the sub-ability from all spell abilities so it doesn't resolve as a ChangeZone
            for (auto &ab : face_defs.abilities) {
                ab.subabilities.erase(
                    std::remove_if(ab.subabilities.begin(), ab.subabilities.end(),
                        [](const AbilityDef &sub) {
                            return sub.category == "ChangeZone" &&
                                   sub.origin == Zone::STACK &&
                                   sub.destination == Zone::LIBRARY;
                        }),
                    ab.subabilities.end());
            }
            break;
        }
    }
    // parse triggered abilities from T: lines
    for (auto &trig : parse_triggered_abilities(front_script, svars, card.name))
        face_defs.abilities.push_back(trig);

    // Parse S: lines for alternate costs (a card has one AltCost)
    bool alt_cost_read = false;
    for (auto& line : multi_values_from_script(front_script, "S")) {
        if (line.find("AlternativeCost") == std::string::npos) continue;
        const FindingLine finding_line("S:" + line);
        std::string cost_str = param_value(line, "Cost");
        if (cost_str.empty()) continue;
        if (alt_cost_read) {
            parse_finding("static_form", "AlternativeCost.Second", "only a card's first alternative cost is offered");
            continue;
        }
        alt_cost_read = true;
        AltCost ac;
        read_alternative_cost(cost_str, ac);
        // Parse CheckSVar$ and SVarCompare$ conditions
        size_t pp = 0;
        std::string key, value;
        while (next_param(line, pp, key, value)) {
            if (key == "CheckSVar") {
                ac.condition_svar = svar_or_literal(svars, value);
            } else if (key == "SVarCompare") {
                ac.condition_compare = value;
            } else if (key == "CheckSecondSVar") {
                ac.condition_second_svar = svar_or_literal(svars, value);
            } else if (key == "SecondSVarCompare") {
                ac.condition_second_compare = value;
            } else if (key == "Condition" && value == "NotPlayerTurn") {
                ac.condition_not_your_turn = true;
            } else if (key == "IsPresent") {
                ac.condition_is_present = value;
            } else if (!alt_cost_param_assumed(key, value)) {
                parse_finding("static_param", key, "AlternativeCost " + key + "$ " + value);
            }
        }
        card.alt_cost = ac;
    }

    // Parse S: lines for static abilities (Continuous, MustAttack, etc.)
    card.static_abilities = parse_static_abilities(front_script, svars);
    for (const StaticAbility &sa : card.static_abilities) {
        if (sa.may_cast_self_from_graveyard) card.may_cast_from_graveyard = true;
        if (sa.category == "ManaRestriction") card.restricts_mana_spent = true;
    }

    // Parse R: lines for replacement effects (e.g. enters tapped)
    card.replacement_effects = parse_replacement_effects(front_script, svars);

    // Parse K: keyword lines
    KeywordContext kw_ctx{card, face_defs, svars};
    for (const auto& kw_line : multi_values_from_script(front_script, "K")) {
        const FindingLine finding_line("K:" + kw_line);
        parse_keyword_line(kw_line, kw_ctx);
    }
}

// Parses one K: keyword line through kKeywordTable: the first entry whose name matches handles it;
// a line no entry matches is a plain comma-separated keyword list.
static void parse_keyword_line(const std::string &kw_line, KeywordContext &ctx) {
    for (const KeywordEntry &entry : kKeywordTable) {
        bool matches = entry.match == KeywordEntry::EXACT    ? kw_line == entry.name
                       : entry.match == KeywordEntry::PREFIX ? kw_line.rfind(entry.name, 0) == 0
                                                             : kw_line.find(entry.name) != std::string::npos;
        if (!matches) continue;
        FaceAbilityDefs &defs = ctx.face_defs;
        const size_t before[] = {defs.abilities.size(), defs.gift_abilities.size(), defs.saga_chapters.size(),
            defs.opening_hand_abilities.size()};
        const size_t statics_before = ctx.card.static_abilities.size();
        const size_t replacements_before = ctx.card.replacement_effects.size();
        entry.handler(kw_line, ctx);
        std::vector<AbilityDef> *lists[] = {
            &defs.abilities, &defs.gift_abilities, &defs.saga_chapters, &defs.opening_hand_abilities};
        for (size_t l = 0; l < 4; ++l)
            for (size_t i = before[l]; i < lists[l]->size(); ++i) mark_keyword_ability((*lists[l])[i], entry, kw_line);
        if (ctx.card.static_abilities.size() > statics_before ||
            ctx.card.replacement_effects.size() > replacements_before) {
            const uint32_t line = intern_script_line("K:" + kw_line);
            for (size_t i = statics_before; i < ctx.card.static_abilities.size(); ++i)
                ctx.card.static_abilities[i].script_line = line;
            for (size_t i = replacements_before; i < ctx.card.replacement_effects.size(); ++i)
                ctx.card.replacement_effects[i].script_line = line;
        }
        return;
    }
    const size_t first = ctx.card.keywords.size();
    split_keywords(kw_line, ctx.card.keywords);
    for (size_t i = first; i < ctx.card.keywords.size(); ++i)
        if (!plain_keyword_modelled(ctx.card.keywords[i]))
            parse_finding("keyword", keyword_finding_name(ctx.card.keywords[i]), ctx.card.keywords[i]);
}

// An Oracle: line with its literal \n escape sequences expanded to real newlines (for word-wrap
// rendering).
static std::string expand_newline_escapes(std::string text) {
    for (size_t i = 0; i + 1 < text.size(); ++i) {
        if (text[i] == '\\' && text[i + 1] == 'n') {
            text.replace(i, 2, "\n");
        }
    }
    return text;
}

// Records on a definition a keyword line built where it came from: its K: line, and its reference
// key — the keyword's name, plus the ability's own label when the keyword builds several
// ("Reconfigure" and "Reconfigure:unattach").
static void mark_keyword_ability(AbilityDef &ab, const KeywordEntry &entry, const std::string &kw_line) {
    ab.script_line = "K:" + kw_line;
    std::string key = keyword_entry_name(entry);
    if (!ab.keyword_label.empty() && ab.keyword_label != key) {
        std::string label = ab.keyword_label;
        for (char &c : label) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        key += ":" + label;
    }
    ab.ref_key = key;
}

// A keyword table entry's name without its trailing ':' ("Cycling:" → "Cycling").
static std::string keyword_entry_name(const KeywordEntry &entry) {
    std::string name = entry.name;
    if (!name.empty() && name.back() == ':') name.pop_back();
    return name;
}

std::vector<std::string> parser_keyword_names() {
    std::vector<std::string> names;
    for (const KeywordEntry &entry : kKeywordTable) names.push_back(keyword_entry_name(entry));
    return names;
}

static std::vector<std::string> &script_line_store() {
    static std::vector<std::string> lines(1);  // id 0 = no line
    return lines;
}

uint32_t intern_script_line(const std::string &line) {
    std::vector<std::string> &lines = script_line_store();
    lines.push_back(line);
    return static_cast<uint32_t>(lines.size() - 1);
}

const std::string &script_line_text(uint32_t id) {
    const std::vector<std::string> &lines = script_line_store();
    return id < lines.size() ? lines[id] : lines[0];
}

// The text after a keyword line's first ':' ("Spectacle:1 R" → "1 R"); "" when it has none.
static std::string keyword_arg(const std::string &kw_line) {
    size_t colon = kw_line.find(':');
    return (colon != std::string::npos) ? kw_line.substr(colon + 1) : "";
}

// An alternative casting cost keyword (<name>:<cost>): the spell may be cast for <cost> instead of
// its normal mana cost, recorded on the shared AltCost with the keyword's `flag` set.
static void add_keyword_alt_cost(const std::string &kw_line, const char *name, bool AltCost::*flag,
                                 CardData &card) {
    AltCost ac;
    read_alternative_cost(keyword_arg(kw_line), ac);
    ac.*flag = true;
    card.alt_cost = ac;
    card.keywords.push_back(name);
}

// K:Overload:<cost> (CR 702.96): an alternative cost that makes the spell act on every object its
// target spec matches (overload_spell), so a spell whose effect doesn't read such a set can't have it.
static void kw_overload(const std::string &kw_line, KeywordContext &ctx) {
    add_keyword_alt_cost(kw_line, "Overload", &AltCost::is_overload, ctx.card);
    for (const AbilityDef &ability : ctx.face_defs.abilities)
        if (ability.ability_type == AbilityDef::SPELL && !defined_name_read(ability, "Valid Permanent"))
            parse_finding("keyword", "Overload." + ability.category, kw_line + ": the effect reads no such set");
}

// An activated ability a keyword grants (Cycling, Ninjutsu, typecycling, Unearth): activated from
// `zone` for `cost`, parsed with the shared Cost$ token grammar.
static AbilityDef keyword_activated_ability(const std::string &category, Zone::ZoneValue zone,
                                            const std::string &cost) {
    AbilityDef ab;
    ab.ability_type = AbilityDef::ACTIVATED;
    ab.category = category;
    ab.activation_zone = zone;
    read_ability_cost(cost, ab);
    return ab;
}

// A mandatory, untargeted triggered ability a keyword synthesizes (Evoke, Offspring, Storm,
// Annihilator) that fires on `event` for the source itself.
static AbilityDef keyword_self_trigger(const std::string &category, EventId event) {
    AbilityDef ab;
    ab.ability_type = AbilityDef::TRIGGERED;
    ab.category = category;
    ab.trigger_on = event;
    ab.trigger_only_self = true;
    ab.valid_tgts = "N_A";
    ab.mandatory = true;
    return ab;
}

// K:Companion:<grouping>:<restriction>:<desc> — the Companion keyword (CR 702.139). Forge
// encodes the deckbuilding restriction as a token in the 3rd colon field (Yorion:
// "Companion:Special:DeckSizePlus20:..."). Store the restriction token structured so
// setup_companions can evaluate it against the starting deck; the trailing prose is display.
static void kw_companion(const std::string &kw_line, KeywordContext &ctx) {
    ctx.card.is_companion = true;
    std::vector<std::string> parts = split(kw_line, ':');
    if (parts.size() >= 3) ctx.card.companion_restriction = parts[2];
    ctx.card.keywords.push_back("Companion");
}

// K:Enchant:<ValidTgts>[:<prompt>] — an Aura's enchant restriction (CR 303.4). The
// middle field is a target filter (e.g. "Creature.YouCtrl") for the object this Aura can
// be attached to. Stored on the card so the cast path targets a matching object and the
// resolved Aura attaches to it (sets equipped_to). The trailing human prompt is ignored.
static void kw_enchant(const std::string &kw_line, KeywordContext &ctx) {
    std::string rest = kw_line.substr(8);  // strip "Enchant:"
    size_t colon = rest.find(':');
    ctx.card.enchant_filter = (colon != std::string::npos) ? rest.substr(0, colon) : rest;
    ctx.card.keywords.push_back("Enchant");
}

// A keyword's cost argument, for a keyword the engine pays in mana alone.
static CostParts keyword_mana_cost(const std::string &cost, const std::string &keyword) {
    return parse_cost(cost, CostForm::MANA_ONLY, keyword + ":" + cost);
}

// K:Crew:N (CR 702.122a): "Tap any number of other untapped creatures you control with total power
// N or greater: This permanent becomes an artifact creature until end of turn."
static void kw_crew(const std::string &kw_line, KeywordContext &ctx) {
    const std::string text = "AB$ Animate | Cost$ Crew<" + keyword_arg(kw_line) + "> | Defined$ Self | Types$ Artifact,Creature";
    AbilityDef crew = parse_ability_text(text, 4, AbilityDef::ACTIVATED, {}, ctx.card.name);
    crew.keyword_label = "Crew";
    ctx.face_defs.abilities.push_back(crew);
    ctx.card.keywords.push_back("Crew");
}

// K:Ward:N — "Whenever this permanent becomes the target of a spell or ability an
// opponent controls, counter that spell or ability unless that player pays {N}."
// (CR 702.21). Stored as the keyword + a numeric cost; the becomes-targeted trigger
// is synthesized when a targeting spell/ability is put on the stack.
static void kw_ward(const std::string &kw_line, KeywordContext &ctx) {
    // K:Ward without a cost arg defaults to a {1} mana ward inside parse_ward_cost. A cost it cannot
    // express is a parse finding: it reads as a {1} ward.
    const std::string arg = keyword_arg(kw_line);
    ctx.card.ward_cost = parse_ward_cost(arg);
    CostPart part;
    if (!arg.empty() && !read_ward_cost(arg, part))
        parse_finding("cost", "Ward", "Ward:" + arg + " is read as a {1} ward");
    ctx.card.keywords.push_back("Ward");
}

// K:Affinity:Artifact — this spell costs {1} less to cast for each artifact you
// control (CR 702.41). A generic cost reduction applied at cast time in
// effective_base_cost(); only the artifact variant is supported.
static void kw_affinity(const std::string &kw_line, KeywordContext &ctx) {
    if (kw_line == "Affinity:Artifact")
        ctx.card.affinity_artifact = true;
    else
        parse_finding("keyword", "Affinity", kw_line + ": only Affinity:Artifact reduces a cost");
    ctx.card.keywords.push_back("Affinity");
}

// K:ETBReplacement:Other:ChooseCT — choose creature type on ETB (Cavern of Souls);
// K:ETBReplacement:Other:DBNameCard — choose a card name on ETB (Disruptor Flute);
// K:ETBReplacement:Other:<SVar> whose SVar is DB$ ChooseColor — choose a color on ETB (Painter's Servant);
// K:ETBReplacement:Other:<SVar> whose SVar is DB$ AlterAttribute | Attributes$ Prepared — this
// creature enters prepared (CR 722.3a);
// K:ETBReplacement:Copy:<SVar>[:Optional] whose SVar is DB$ Clone — it enters as a copy (CR 707.5,
// Mockingbird). Any other ETBReplacement names an effect nothing reads, a parse finding, and is
// kept as a plain keyword.
static void kw_etb_replacement(const std::string &kw_line, KeywordContext &ctx) {
    const std::vector<std::string> parts = split(kw_line, ':');
    const auto svar = ctx.svars.find(parts.size() > 2 ? parts[2] : "");
    if (parts.size() > 1 && parts[1] == "Copy" && svar != ctx.svars.end() && param_value(svar->second, "DB") == "Clone") {
        ctx.face_defs.enters_as_copy.push_back(parse_svar_ability(svar->second, AbilityDef::SPELL, ctx.svars, ctx.card.name));
        ctx.card.enters_as_copy_optional = parts.size() > 3 && parts[3] == "Optional";
    } else if (kw_line.find("ChooseCT") != std::string::npos)
        ctx.card.has_etb_choose_creature_type = true;
    else if (kw_line.find("NameCard") != std::string::npos)
        ctx.card.has_etb_name_card = true;
    else if (svar != ctx.svars.end() && param_value(svar->second, "DB") == "ChooseColor")
        ctx.card.has_etb_choose_color = true;
    else if (svar != ctx.svars.end() && param_value(svar->second, "DB") == "AlterAttribute" &&
             param_value(svar->second, "Attributes") == "Prepared")
        ctx.card.enters_prepared = true;
    else {
        parse_finding("keyword", "ETBReplacement:" + (parts.size() > 2 ? parts[2] : kw_line), kw_line);
        split_keywords(kw_line, ctx.card.keywords);
    }
}

// K:etbCounter:P1P1:X:... — "this card enters with counters"
// Parsed as a static ability; counters applied in apply_permanent_components on ETB.
static void kw_etb_counter(const std::string &kw_line, KeywordContext &ctx) {
    // K:etbCounter:<TYPE>:<count>  where <count> is either a literal number or a
    // SVar key resolving to a Count$ expression (e.g. Chalice's "X" → Count$xPaid).
    std::string sub = kw_line.substr(strlen("etbCounter"));
    StaticAbility sa;
    sa.category = "EtbCounter";
    sa.counter_type = "P1P1";
    if (!sub.empty() && sub[0] == ':') {
        size_t c1 = sub.find(':', 1);
        if (c1 != std::string::npos) {
            sa.counter_type = sub.substr(1, c1 - 1);
            size_t c2 = sub.find(':', c1 + 1);
            std::string count_tok = (c2 != std::string::npos)
                ? sub.substr(c1 + 1, c2 - c1 - 1)
                : sub.substr(c1 + 1);
            // The count is either a literal number (etbCounter:M1M1:6 → 6) or an SVar
            // key resolving to a Count$ expression (delve / X paid at cast).
            int literal = 0;
            if (!count_tok.empty() && count_tok[0] != '-' && parse_int_literal(count_tok, literal)) {
                sa.counter_count = literal;
            } else {
                auto svar_it = ctx.svars.find(count_tok);
                if (svar_it != ctx.svars.end()) {
                    if (svar_it->second.find("ExiledWithSource") != std::string::npos) {
                        sa.counter_count_from_delve = true;
                        // Capture the Count$ValidExile printed-characteristics filter
                        // (Murktide Regent: "Instant.ExiledWithSource,
                        // Sorcery.ExiledWithSource") so the ETB counter count is
                        // restricted to the matching delve exiles — Delve itself may
                        // exile ANY card (CR 702.66a). The ExiledWithSource qualifier
                        // is implied by the spell's cost having exiled it, so strip
                        // it; the remainder ("Instant,Sorcery") is a card_matches_filter
                        // spec.
                        const std::string ve_prefix = "Count$ValidExile ";
                        size_t vp = svar_it->second.find(ve_prefix);
                        if (vp != std::string::npos) {
                            std::string delve_filter = svar_it->second.substr(vp + ve_prefix.size());
                            for (const char *qual : {".ExiledWithSource", "+ExiledWithSource"}) {
                                size_t qp;
                                while ((qp = delve_filter.find(qual)) != std::string::npos)
                                    delve_filter.erase(qp, strlen(qual));
                            }
                            sa.counter_count_delve_filter = delve_filter;
                        }
                    }
                    // Count$xPaid — the count equals the X value paid at cast time
                    // (Chalice of the Void enters with X charge counters).
                    else if (svar_it->second.find("xPaid") != std::string::npos)
                        sa.counter_count_from_xpaid = true;
                }
            }
        }
    }
    ctx.card.static_abilities.push_back(sa);
}

// K:Sunburst (CR 702.44a): an "enters with counters" whose count is the colors of mana spent to cast
// it and whose kind is the card's (replacement_effects.cpp).
static void kw_sunburst(const std::string &, KeywordContext &ctx) {
    StaticAbility sa;
    sa.category = "EtbCounter";
    sa.counter_count_from_sunburst = true;
    ctx.card.static_abilities.push_back(sa);
    ctx.card.keywords.push_back("Sunburst");
}

// K:Equip:<cost> (CR 702.6a): "[Cost]: Attach this permanent to target creature you
// control. Activate only as a sorcery." Stored as an ordinary activated ability on the
// card (resolved by effects::attach), gated on the Equipment being able to equip some
// creature (CR 301.5c).
static void kw_equip(const std::string &kw_line, KeywordContext &ctx) {
    ctx.face_defs.abilities.push_back(equip_keyword_ability(kw_line, "Attach", "Equip"));
    ctx.card.keywords.push_back("Equip");
}

// K:Reconfigure:<cost> (CR 702.151a): an Equipment keyword on a creature card, two
// activated abilities: "[Cost]: Attach this permanent to another target creature you
// control. Activate only as a sorcery." and "[Cost]: Unattach this permanent. Activate
// only if this permanent is attached to a creature and only as a sorcery." It shares the
// equip-attach machinery; is_reconfigure additionally lets it equip while a creature
// (CR 301.5c) and makes it stop being a creature while attached (CR 702.151b).
static void kw_reconfigure(const std::string &kw_line, KeywordContext &ctx) {
    ctx.card.is_reconfigure = true;
    ctx.face_defs.abilities.push_back(equip_keyword_ability(kw_line, "Attach", "Reconfigure"));
    ctx.face_defs.abilities.push_back(equip_keyword_ability(kw_line, "Unattach", "Unattach"));
    ctx.card.keywords.push_back("Reconfigure");
}

// K:Impending:<N>:<mana> — Impending (CR 702.175). An alternative casting cost: the spell
// may be cast for <mana> instead of its normal mana cost; if so the permanent enters with N
// time counters and isn't a creature until the last is removed (CR 702.175d-e). Encoded on
// the shared AltCost (its cost = <mana>, is_impending + impending_count
// flag the impending-specific entry/shed behaviour). The format mirrors Reconfigure's
// colon-split (Equip/Reconfigure), with an extra leading count field: "Impending:5:1 B".
static void kw_impending(const std::string &kw_line, KeywordContext &ctx) {
    std::string rest = kw_line.substr(strlen("Impending"));
    if (!rest.empty() && rest[0] == ':') rest = rest.substr(1);  // "5:1 B"
    size_t colon = rest.find(':');
    if (colon != std::string::npos) {
        AltCost ac;
        ac.has_alt_cost = true;
        ac.is_impending = true;
        script_int(rest.substr(0, colon), ac.impending_count, "Impending");
        ac.cost = keyword_mana_cost(rest.substr(colon + 1), "Impending");
        ctx.card.alt_cost = ac;
    }
    ctx.card.keywords.push_back("Impending");
}

// K:Suspend:<N>:<cost> — Suspend (CR 702.62). NOT an alternative casting cost: it is a
// special action taken from the HAND. Its owner may pay <cost> and exile the card with N
// time counters on it (state_manager offers the action; action_processor performs the
// exile). The count/cost are stored on CardData (has_suspend/suspend_count/suspend_cost);
// the upkeep time-counter removal and free cast are driven from those. Format mirrors
// Impending's colon-split: "Suspend:1:R".
static void kw_suspend(const std::string &kw_line, KeywordContext &ctx) {
    std::string rest = kw_line.substr(strlen("Suspend"));
    if (!rest.empty() && rest[0] == ':') rest = rest.substr(1);  // "1:R"
    size_t colon = rest.find(':');
    if (colon != std::string::npos) {
        ctx.card.has_suspend = true;
        script_int(rest.substr(0, colon), ctx.card.suspend_count, "Suspend");
        ctx.card.suspend_cost = keyword_mana_cost(rest.substr(colon + 1), "Suspend");
    }
    ctx.card.keywords.push_back("Suspend");
}

// K:Morph:<cost> — Morph (CR 702.37a). The cast face down for {3} is a row of the cast table, and
// the turn up for <cost> a special action; neither is a cost of the printed card.
static void kw_morph(const std::string &kw_line, KeywordContext &ctx) {
    ctx.card.has_morph = true;
    ctx.card.morph_cost = keyword_mana_cost(keyword_arg(kw_line), "Morph");
    ctx.card.keywords.push_back("Morph");
}

// K:Chapter:<final>:<svar1>,<svar2>,...,<svarN> — a Saga's chapter abilities (CR 714). The
// first field is the Saga's final chapter number (= the number of chapter slots, CR 714.2d);
// each subsequent comma-separated entry is an SVar naming the DB$ ability run when the Saga's
// lore counters reach that chapter (CR 714.2b/714.3). Multiple chapters may name the SAME
// SVar (Summon: Bahamut I & II both DBDestroy) — each becomes its own chapter slot, so two
// independent triggers fire at lore 1 and lore 2. Parsed 1-indexed into card.saga_chapters;
// the Saga lifecycle (lore counters, chapter triggers, sacrifice SBA) lives in src/saga.cpp.
static void kw_chapter(const std::string &kw_line, KeywordContext &ctx) {
    std::vector<std::string> parts = split(kw_line, ':');
    if (parts.size() >= 3) {
        for (const std::string &name : split(parts[2], ',', /*skip_empty=*/true)) {
            auto it = ctx.svars.find(name);
            AbilityDef chapter;  // an unknown SVar keeps chapter indexing aligned
            if (it != ctx.svars.end())
                chapter = parse_svar_ability(it->second, AbilityDef::TRIGGERED, ctx.svars, ctx.card.name);
            // A chapter ability is a triggered ability (CR 714.2b) the Saga lifecycle
            // tracks until it leaves the stack (CR 714.4).
            chapter.ability_type = AbilityDef::TRIGGERED;
            chapter.is_saga_chapter = true;
            ctx.face_defs.saga_chapters.push_back(chapter);
        }
    }
    ctx.card.keywords.push_back("Chapter");
}

// K:Dredge:N — replacement effect: while in graveyard, may replace a draw by
// milling N cards and returning this card to hand. Value stored on CardData;
// the replacement is offered by replacement::collect_draw_replacements.
static void kw_dredge(const std::string &kw_line, KeywordContext &ctx) {
    script_int(kw_line.substr(strlen("Dredge:")), ctx.card.dredge, "Dredge");
    ctx.card.keywords.push_back("Dredge");
}

// K:Landwalk:Swamp / Forest / Island / Mountain / Plains
static void kw_landwalk(const std::string &kw_line, KeywordContext &ctx) {
    ctx.card.keywords.push_back(kw_line.substr(strlen("Landwalk:")) + "walk");
}

// K:Cycling:<cost> — activated ability from hand: pay cost, discard this card, draw a card
static void kw_cycling(const std::string &kw_line, KeywordContext &ctx) {
    AbilityDef ab = keyword_activated_ability("Draw", Zone::HAND, kw_line.substr(strlen("Cycling:")));
    ab.amount = 1;
    ctx.face_defs.abilities.push_back(ab);
    ctx.card.keywords.push_back("Cycling");
}

// K:Ninjutsu:<cost> (CR 702.49a): "[Cost], Reveal this card from your hand, Return an
// unblocked attacking creature you control to its owner's hand: Put this card onto the
// battlefield from your hand tapped and attacking." A hand-activated ability whose cost is
// the ninjutsu mana plus the return (an ordinary return-to-hand cost over unblocked
// attackers), resolved by effects::ninjutsu. It moves its own source (Defined$ Self), so
// activating it doesn't consume the card from hand. General over any K:Ninjutsu.
static void kw_ninjutsu(const std::string &kw_line, KeywordContext &ctx) {
    AbilityDef ab = keyword_activated_ability(
        "Ninjutsu", Zone::HAND,
        kw_line.substr(strlen("Ninjutsu:")) + " Return<1/Creature.attacking+unblocked>");
    ab.is_ninjutsu = true;
    ab.defined = ObjectSpec(ObjectSpec::SELF);
    ctx.face_defs.abilities.push_back(ab);
    ctx.card.keywords.push_back("Ninjutsu");
}

// K:TypeCycling:<Subtype>:<cost> — typecycling (CR 702.29f). Like Cycling, an
// activated ability usable from hand whose cost is the given mana plus discarding
// this card; but instead of drawing, it searches the library for a card of the
// named subtype, reveals it, puts it into hand, then shuffles. General over the
// subtype (Islandcycling/Swampcycling/Plainscycling/...). The discard-this-card
// cost is the auto-consume that fires for any hand-activated ability (the source
// goes to the graveyard at activation); the effect is a Library→Hand search.
static void kw_type_cycling(const std::string &kw_line, KeywordContext &ctx) {
    std::string rest = kw_line.substr(strlen("TypeCycling:"));
    size_t colon = rest.find(':');
    std::string subtype = (colon != std::string::npos) ? rest.substr(0, colon) : rest;
    std::string cost_str = (colon != std::string::npos) ? rest.substr(colon + 1) : "";
    AbilityDef ab = keyword_activated_ability("ChangeZone", Zone::HAND, cost_str);
    ab.origin = Zone::LIBRARY;
    ab.destination = Zone::HAND;
    ab.change_type = subtype;       // subtype filter (search_zones matches card subtypes)
    ab.mandatory = false;           // searches may fail to find (CR 701.19c)
    ctx.face_defs.abilities.push_back(ab);
    ctx.card.keywords.push_back(subtype + "cycling");
}

// K:Flashback:<cost> — cast from graveyard for flashback cost, then exile
static void kw_flashback(const std::string &kw_line, KeywordContext &ctx) {
    ctx.card.has_flashback = true;
    // The cost reads as an activated ability's, then the cast path pays what it can of it. Deep
    // Analysis is "1 U PayLife<3>" — both mana and life — and Cabal Therapy's Flashback—Sacrifice a
    // creature is Sac<1/Creature>.
    const std::string cost_str = kw_line.substr(strlen("Flashback:"));
    const CostParts cost = parse_cost(cost_str, CostForm::ACTIVATED, "Cost$ " + cost_str);
    bool unpaid = false;
    for (const CostPart &part : cost.parts()) {
        if (cost_form_pays(CostForm::FLASHBACK, part))
            ctx.card.flashback_cost.add(part);
        else
            unpaid = true;
    }
    if (unpaid)
        parse_finding("cost", "Flashback", "the cast path pays only the mana, PayLife<N> and Sac<1/Type> of " + kw_line);
    ctx.card.keywords.push_back("Flashback");
}

// K:Unearth:<cost> — Unearth (CR 702.84): an activated ability usable only from the
// graveyard, at sorcery speed, that returns this card to the battlefield. The returned
// permanent gains haste, is exiled at the beginning of the next end step (a delayed
// triggered ability, CR 603.7b), and is exiled instead if it would leave the battlefield.
// Modeled as a synthetic graveyard-activated ChangeZone (Graveyard -> Battlefield, Defined$
// Self); is_unearth flags it so the resolution marks the permanent unearthed (haste +
// delayed exile + leaves-the-battlefield replacement). General over any K:Unearth:<cost>.
static void kw_unearth(const std::string &kw_line, KeywordContext &ctx) {
    AbilityDef ab = keyword_activated_ability("ChangeZone", Zone::GRAVEYARD,
                                              kw_line.substr(strlen("Unearth:")));
    ab.origin = Zone::GRAVEYARD;
    ab.destination = Zone::BATTLEFIELD;
    ab.defined = ObjectSpec(ObjectSpec::SELF);  // returns its own source from the graveyard
    ab.activation_rules.push_back(ActivationRule::as_sorcery());  // "Unearth only as a sorcery." (CR 702.84a)
    ab.is_unearth = true;
    ctx.face_defs.abilities.push_back(ab);
    ctx.card.keywords.push_back("Unearth");
}

// K:AlternateAdditionalCost:<cost>:<cost>... — an additional cost the caster pays in one of several
// forms (CR 118.8, 601.2b).
static void kw_alternate_additional_cost(const std::string &kw_line, KeywordContext &ctx) {
    const std::string forms = kw_line.substr(strlen("AlternateAdditionalCost:"));
    for (const std::string &form : split(forms, ':'))
        ctx.card.additional_choices.push_back(
            parse_cost(form, CostForm::ADDITIONAL_CHOICE, "AlternateAdditionalCost:" + form));
}

// K:Escape:<mana> [<additional cost>] — cast this card from your graveyard for the
// escape cost (CR 702.139): its mana (e.g. "2 B") and any additional cost token (e.g.
// ExileFromGrave<.../withTypesGE4/...> for Nethergoyf).
static void kw_escape(const std::string &kw_line, KeywordContext &ctx) {
    const std::string cost_str = kw_line.substr(strlen("Escape:"));
    ctx.card.has_escape = true;
    ctx.card.escape_cost = parse_cost(cost_str, CostForm::ESCAPE, "Escape:" + cost_str);
    ctx.card.keywords.push_back("Escape");
}

// K:Evoke:<cost> — alternate cost; when paid, the creature sacrifices itself as it
// enters. The cost may be a pitch (ExileFromHand), mana (e.g. R), or life. The
// self-sacrifice is a synthetic ETB self-trigger gated on Permanent::evoked, which
// is set only when the spell was cast for its evoke cost.
static void kw_evoke(const std::string &kw_line, KeywordContext &ctx) {
    add_keyword_alt_cost(kw_line, "Evoke", &AltCost::is_evoke, ctx.card);
    AbilityDef sac = keyword_self_trigger("ChangeZone", Events::CARD_CHANGED_ZONE);
    sac.trigger_zone_destination = Zone::BATTLEFIELD;
    sac.is_evoke_sacrifice = true;
    sac.defined = ObjectSpec(ObjectSpec::SELF);  // moves its own source (no targeting)
    sac.origin = Zone::BATTLEFIELD;
    sac.destination = Zone::GRAVEYARD;
    ctx.face_defs.abilities.push_back(sac);
}

// K:Offspring:<cost> — an optional additional cost (CR 702.171). You may pay the
// offspring cost in addition to the spell's mana cost as you cast it; if you do,
// when this creature enters, create a 1/1 token that's a copy of it. Modeled as a
// second cast option (paying base + offspring) that sets Permanent::entered_with_offspring,
// gating a synthetic ETB self-trigger that creates the 1/1 token copy.
static void kw_offspring(const std::string &kw_line, KeywordContext &ctx) {
    if (kw_line.find(':') != std::string::npos)
        ctx.card.offspring_cost = keyword_mana_cost(keyword_arg(kw_line), "Offspring");
    ctx.card.has_offspring = true;
    ctx.card.keywords.push_back("Offspring");
    AbilityDef tok = keyword_self_trigger("CopyPermanent", Events::CARD_CHANGED_ZONE);
    tok.trigger_zone_destination = Zone::BATTLEFIELD;
    tok.is_offspring_token = true;
    tok.copy_overlay.sets_pt = true;  // "except it's 1/1"
    tok.copy_overlay.power = 1;
    tok.copy_overlay.toughness = 1;
    tok.defined = ObjectSpec(ObjectSpec::SELF);  // copies its own source (no targeting)
    ctx.face_defs.abilities.push_back(tok);
}

// K:Kicker:<cost1>[:<cost2>...] — one or more OPTIONAL ADDITIONAL costs (CR 702.33).
// Forge encodes "Kicker [A] and/or [B]" as two colon-separated costs (CR 702.33b:
// it means "Kicker [A], kicker [B]" — two independent kickers). Each segment is a mana
// cost paid in addition to the spell's cost as it's cast; paying it makes the spell
// "kicked with its Nth kicker". Stored as a list so the model is multikicker-ready and
// the linked "if it was kicked with its [N] kicker" triggers index into it.
static void kw_kicker(const std::string &kw_line, KeywordContext &ctx) {
    for (const std::string &seg : split(kw_line.substr(strlen("Kicker:")), ':', /*skip_empty=*/true))
        ctx.card.kicker_costs.push_back(keyword_mana_cost(seg, "Kicker"));
    ctx.card.keywords.push_back("Kicker");
}

// K:Replicate:<cost> — an OPTIONAL ADDITIONAL cost (CR 702.x) that may be paid any
// number of times as the spell is cast. Each payment copies the spell once on cast
// (the copies may choose new targets). Stored as a single per-instance mana cost; the
// count paid is decided at cast time (see action_processor) and recorded per-Spell.
static void kw_replicate(const std::string &kw_line, KeywordContext &ctx) {
    ctx.card.replicate_cost = keyword_mana_cost(kw_line.substr(strlen("Replicate:")), "Replicate");
    ctx.card.has_replicate = true;
    ctx.card.keywords.push_back("Replicate");
}

// K:Escalate:<cost> — an ADDITIONAL cost of a modal spell paid for each mode chosen beyond the
// first (CR 702.120a). Its mana tokens are a mana cost; Discard<N/Filter> discards N cards matching
// Filter from the hand. Any other cost token is a parse finding (paid as nothing).
static void kw_escalate(const std::string &kw_line, KeywordContext &ctx) {
    const std::string cost = keyword_arg(kw_line);
    ctx.card.escalate_cost = parse_cost(cost, CostForm::ESCALATE, "Escalate:" + cost);
    ctx.card.has_escalate = true;
    ctx.card.keywords.push_back("Escalate");
}

// K:Devoid — the object is colorless (CR 702.114a). Forge cards with Devoid omit a
// Colors: line and rely on the keyword for their colorlessness, so apply it here as a
// general color override (e.g. an Eldrazi printed with colored mana symbols is still
// colorless). explicit_colors = {COLORLESS} marks the card colorless (card_colors).
static void kw_devoid(const std::string &, KeywordContext &ctx) {
    ctx.card.explicit_colors.clear();
    ctx.card.explicit_colors.insert(COLORLESS);
    ctx.card.keywords.push_back("Devoid");
}

// K:Gift — the Gift keyword (CR 702.176). As the spell is cast its controller MAY promise
// the gift to an opponent (an optional choice, not a cost); if promised, the opponent
// receives the gift as the spell resolves, before its other effects. The gift effect is
// held in the card's GiftAbility SVar (a DB$ Token making the gift token). Parse it into
// card.gift_abilities; the cast path (action_processor) offers the promise choice and the
// resolving spell runs these when ChosenCost::gift_promised is set (resolve_ability).
static void kw_gift(const std::string &, KeywordContext &ctx) {
    ctx.card.has_gift = true;
    ctx.card.keywords.push_back("Gift");
    auto git = ctx.svars.find("GiftAbility");
    if (git == ctx.svars.end()) return;
    ctx.face_defs.gift_abilities.push_back(
        parse_svar_ability(git->second, AbilityDef::SPELL, ctx.svars, ctx.card.name));
    ctx.card.gift_description = param_value(git->second, "GiftDescription");
}

// K:MayEffectFromOpeningHand:<SVar>[:!PlayFirst] — "If this card is in your opening
// hand, you may [effect]" (CR 103.6b; Leyline of the Void's begin-the-game-on-the-
// battlefield). The colon field names the SVar holding the effect body (Leyline:
// DB$ ChangeZone | Defined$ Self | Origin$ Hand | Destination$ Battlefield); an optional
// !PlayFirst field (Gemstone Caverns) limits the offer to the player NOT going first.
// The offer itself happens after mulligans in the pregame gate's
// OPENING_ACTIONS stage (game_driver.cpp).
static void kw_opening_hand(const std::string &kw_line, KeywordContext &ctx) {
    ctx.card.keywords.push_back("MayEffectFromOpeningHand");
    std::vector<std::string> parts = split(kw_line, ':');
    if (parts.size() >= 2) {
        auto oit = ctx.svars.find(parts[1]);
        if (oit != ctx.svars.end())
            ctx.face_defs.opening_hand_abilities.push_back(
                parse_svar_ability(oit->second, AbilityDef::SPELL, ctx.svars, ctx.card.name));
    }
    for (size_t pi = 2; pi < parts.size(); pi++)
        if (parts[pi] == "!PlayFirst") ctx.card.opening_hand_not_first = true;
}

// K:Storm — Storm (CR 702.40). A triggered ability that functions on the stack: "When
// you cast this spell, copy it for each spell cast before it this turn. You may choose new
// targets for the copies." Synthesize the self-cast SPELL_CAST trigger here (general over
// any Storm card); the copy count is locked in when the trigger fires
// (state_manager_triggers) and the copies are put on the stack at resolution
// (effects::storm). The trigger itself takes no target — each copy chooses its own.
static void kw_storm(const std::string &, KeywordContext &ctx) {
    ctx.card.keywords.push_back("Storm");
    // ValidCard$ Card.Self — fires for the cast spell itself
    ctx.face_defs.abilities.push_back(keyword_self_trigger("Storm", Events::SPELL_CAST));
}

// K:Annihilator:N — Annihilator N (CR 702.85). "Whenever this creature attacks, defending
// player sacrifices N permanents." Synthesize the self-attack trigger here (general over any
// Annihilator card): a TRIGGERED Sacrifice that fires once per declared attack of this
// creature (CREATURE_ATTACKED). ObjectSpec::OPPONENT routes the edict to the defending
// player (the controller's opponent in the two-player engine), who chooses and sacrifices N
// of their own permanents one at a time (sac_count). It resolves like any triggered ability,
// i.e. before blockers are declared. SacValid$ Permanent = any permanent they control.
static void kw_annihilator(const std::string &kw_line, KeywordContext &ctx) {
    size_t colon = kw_line.find(':');
    int n = 1;
    if (colon != std::string::npos) script_int(kw_line.substr(colon + 1), n, "Annihilator");
    ctx.card.keywords.push_back(kw_line);
    // ValidCard$ Card.Self — only this creature's own attack
    AbilityDef ab = keyword_self_trigger("Sacrifice", Events::CREATURE_ATTACKED);
    ab.defined = ObjectSpec(ObjectSpec::OPPONENT);  // the defending player sacrifices (CR 702.85b)
    ab.sac_valid = "Permanent";       // any permanent the defending player controls
    ab.sac_count = static_cast<size_t>(n);
    ctx.face_defs.abilities.push_back(ab);
}

// K:Protection:<quality>:<desc> — structured Protection keyword (CR 702.16). The middle
// field is the quality. Emrakul uses Protection:Spell.nonColorless ("protection from
// colored spells"): a one-or-more-colors SPELL can't target it (702.16b/e). Modeled as a
// creature keyword consulted in has_protection_from. A structured single-color quality is
// normalized to the literal "Protection from <color>" form the color-protection path
// already understands (the common color-protection cards spell that form out directly).
static void kw_protection(const std::string &kw_line, KeywordContext &ctx) {
    std::vector<std::string> parts = split(kw_line, ':');
    std::string spec = parts.size() > 1 ? parts[1] : "";
    if (spec.rfind("Spell", 0) == 0 && spec.find("nonColorless") != std::string::npos)
        ctx.card.keywords.push_back("Protection from colored spells");
    else
        ctx.card.keywords.push_back("Protection from " + ascii_lower(spec));
}

static void parse_card_face(const std::string& front_script, CardData& card) {
    FaceAbilityDefs face_defs;
    parse_card_face_body(front_script, card, face_defs);
    card.abilities = intern_ability_defs(std::move(face_defs.abilities));
    card.gift_abilities = intern_ability_defs(std::move(face_defs.gift_abilities));
    card.saga_chapters = intern_ability_defs(std::move(face_defs.saga_chapters));
    if (!face_defs.enters_as_copy.empty()) card.enters_as_copy = intern_ability_def(std::move(face_defs.enters_as_copy.front()));
    card.opening_hand_abilities = intern_ability_defs(std::move(face_defs.opening_hand_abilities));
}

Token parse_token_script(const std::string &script_name) {
    // Parsed once per script per process, like a card script (parse_card_script).
    static std::unordered_map<std::string, Token> parsed;
    auto it = parsed.find(script_name);
    if (it != parsed.end()) return it->second;
    Token tok;
    if (!parse_token_file(script_name, tok)) return tok;
    parsed.emplace(script_name, tok);
    return tok;
}

static bool parse_token_file(const std::string &script_name, Token &tok) {
    tok.script_name = script_name;
    std::string path = RESOURCE_DIR + "/tokenscripts/" + script_name + ".txt";
    std::string script_data;
    if (!read_script_file(path, script_data)) {
        non_fatal_error("Could not open token script: " + path);
        return false;
    }

    tok.name = value_from_script(script_data, "Name");
    // Forge token scripts usually name the token "<Name> Token" ("Cat Warrior Token").
    // Store the clean name once here — display code (entity_name's " token" tag)
    // adds its own token marker, so keeping the suffix doubled
    // every log line ("Cat Warrior Token token"). Per CR 111.4 the token's real name is
    // the part without "Token" anyway.
    static const std::string kTokenSuffix = " Token";
    if (tok.name.size() > kTokenSuffix.size() &&
        tok.name.compare(tok.name.size() - kTokenSuffix.size(), kTokenSuffix.size(),
                         kTokenSuffix) == 0)
        tok.name.erase(tok.name.size() - kTokenSuffix.size());
    tok.types_text = value_from_script(script_data, "Types");
    tok.types = parse_types(tok.types_text);
    tok.oracle_text = expand_newline_escapes(value_from_script(script_data, "Oracle"));
    tok.explicit_colors = parse_colors_field(value_from_script(script_data, "Colors"));

    std::string pt = value_from_script(script_data, "PT");
    tok.power = parse_power(pt);
    tok.toughness = parse_toughness(pt);

    // Parse K: keyword lines — keyword stored; triggered ability applied by apply_keyword_abilities
    for (auto &kw_line : multi_values_from_script(script_data, "K")) {
        split_keywords(kw_line, tok.keywords);
    }

    // Parse T: triggered abilities, then A: activated/spell abilities. A token can carry an
    // intrinsic activated ability (e.g. the Eldrazi Spawn token's "Sacrifice this creature:
    // Add {C}.", c_0_1_eldrazi_spawn_sac) — parse_abilities honours the same cost/category
    // grammar as a real card's A: line, so the sac-for-mana ability resolves identically to
    // Lotus Petal's.
    auto svars = parse_svars(script_data);
    std::vector<AbilityDef> tok_defs = parse_triggered_abilities(script_data, svars, tok.name);
    for (auto &ab : parse_abilities(multi_values_from_script(script_data, "A"), svars, tok.name))
        tok_defs.push_back(ab);
    tok.abilities = intern_ability_defs(std::move(tok_defs));
    // S: lines — continuous static abilities (e.g. the Construct token's "+1/+1 for each
    // artifact you control" self-buff). Applied via the Permanent once bootstrapped.
    tok.static_abilities = parse_static_abilities(script_data, svars);

    return true;
}

// private util functions
static std::string value_from_script(const std::string &script, const std::string &key) {
    // Match the key only as a line-start field header ("Key:value"), never as a substring inside
    // a later line. Top-level fields are one per line, so the key must begin the script or follow
    // a '\n' AND be immediately followed by ':'. Without this, a short key like "PT" would match
    // inside an ability line (e.g. Karn's "AILogic$ PTByCMC"), returning garbage that downstream
    // numeric parsers (parse_power) then crash on.
    size_t search = 0;
    while (true) {
        auto pos = script.find(key, search);
        if (pos == std::string::npos) return "";
        bool at_line_start = (pos == 0 || script[pos - 1] == '\n');
        size_t after = pos + key.length();
        bool followed_by_colon = (after < script.size() && script[after] == ':');
        if (at_line_start && followed_by_colon) {
            size_t valstart = after + 1;  // skip the ':'
            auto end_pos = script.find("\n", valstart);
            return script.substr(valstart, (end_pos - valstart));  // omit linebreak at end
        }
        search = pos + 1;
    }
}

static std::vector<std::string> multi_values_from_script(const std::string &script, const std::string &key) {
    // Match the key only as a line-start field header ("Key:value"), same rule as
    // value_from_script above. The old bare substring find leaked SVar bodies into the "A"
    // scan: on Urza's Saga, the 'A' inside "SVar:ABMana:AB$ Mana | ..." matched, the tail of
    // the line ("Mana:AB$ Mana | Cost$ T | ...") was returned as an ability line, and the Saga
    // got its chapter-granted activated abilities at parse time — available from ETB instead
    // of only after the granting chapter ability resolved.
    std::vector<std::string> ret_val;
    size_t search = 0;
    while (true) {
        auto pos = script.find(key, search);
        if (pos == std::string::npos) break;
        bool at_line_start = (pos == 0 || script[pos - 1] == '\n');
        size_t after = pos + key.length();
        bool followed_by_colon = (after < script.size() && script[after] == ':');
        if (!at_line_start || !followed_by_colon) {
            search = pos + 1;
            continue;
        }
        size_t valstart = after + 1;  // skip the ':'
        auto end_pos = script.find("\n", valstart);
        std::string line = script.substr(valstart, (end_pos - valstart));  // end_pos is at \n, so no -1 needed
        if (!line.empty() && line.back() == '\r') line.pop_back();  // strip \r for Windows line endings
        ret_val.push_back(line);
        if (end_pos == std::string::npos) break;
        search = end_pos + 1;
    }
    return ret_val;
}

// Map a single mana-cost color letter to its color, or NO_COLOR for a non-color char.
static Colors mana_letter_color(char c) {
    for (const auto &cn : kColorNames)
        if (cn.letter == c) return cn.color;
    return NO_COLOR;
}

// A mana-cost letter naming one of the five colors (W U B R G; not C).
static bool is_colored_mana_letter(char c) {
    Colors color = mana_letter_color(c);
    return color != NO_COLOR && color != COLORLESS;
}

// The color a Colors: field word names ("green", case-insensitive), or NO_COLOR.
static Colors color_word_color(const std::string &word) {
    const std::string lower = ascii_lower(word);
    for (const auto &cn : kColorNames)
        if (lower == ascii_lower(cn.word)) return cn.color;
    return NO_COLOR;
}

// Recognize a HYBRID mana token (CR 107.4b/107.4e) within a single space-separated ManaCost
// token and, if matched, append the pip to *hybrid_out and return true. Two Forge encodings:
//   - color hybrid: two adjacent color letters ("WU") or a slashed pair ("W/U") → one pip
//     payable by either color, MV 1.
//   - monocolored hybrid / "twobrid": "<N>/<color>" (e.g. "2/W") → one pip payable by N generic
//     OR one mana of the color, MV N.
// Phyrexian ("WP"/"W/P") is NOT handled here — it is left to the phyrexian path. A token that is
// not a hybrid (single color, generic number, X, phyrexian) returns false so the caller can fall
// back to the per-character parse. Color letters here exclude COLORLESS ('C') for color hybrids,
// as Forge has no {C/x} color-hybrid pip.
static bool parse_hybrid_token(const std::string &tok, std::vector<HybridPip> *hybrid_out) {
    if (!hybrid_out) return false;
    // Two adjacent color letters: "WU" (color hybrid, no slash).
    if (tok.size() == 2 && is_colored_mana_letter(tok[0]) && is_colored_mana_letter(tok[1])) {
        HybridPip pip;
        pip.colors = {mana_letter_color(tok[0]), mana_letter_color(tok[1])};
        pip.generic_alt = 0;
        pip.mana_value = 1;
        hybrid_out->push_back(pip);
        return true;
    }
    // Slashed forms: "<A>/<B>".
    size_t slash = tok.find('/');
    if (slash != std::string::npos && slash > 0 && slash + 1 < tok.size()) {
        std::string lhs = tok.substr(0, slash);
        std::string rhs = tok.substr(slash + 1);
        // Phyrexian ("W/P") is handled elsewhere — not a hybrid pip.
        if (rhs == "P") return false;
        // Twobrid "<N>/<color>": generic alternative N, single color option.
        int generic_alt = 0;
        bool lhs_num = !lhs.empty() && lhs[0] != '-' && parse_int_literal(lhs, generic_alt);
        if (lhs_num && rhs.size() == 1 && is_colored_mana_letter(rhs[0])) {
            HybridPip pip;
            pip.colors = {mana_letter_color(rhs[0])};
            pip.generic_alt = generic_alt;
            pip.mana_value = pip.generic_alt;
            hybrid_out->push_back(pip);
            return true;
        }
        // Slashed color hybrid "W/U".
        if (lhs.size() == 1 && rhs.size() == 1 && is_colored_mana_letter(lhs[0]) && is_colored_mana_letter(rhs[0])) {
            HybridPip pip;
            pip.colors = {mana_letter_color(lhs[0]), mana_letter_color(rhs[0])};
            pip.generic_alt = 0;
            pip.mana_value = 1;
            hybrid_out->push_back(pip);
            return true;
        }
    }
    return false;
}

static std::multiset<Colors> parse_mana_cost(std::string value, std::vector<Colors> *phyrexian_out,
                                             std::vector<HybridPip> *hybrid_out) {
    std::multiset<Colors> ret_val;
    if (value == "no cost") return ret_val;
    // Hybrid pips are space-separated tokens in Forge's ManaCost encoding ("3 WU WU", "2/B 2/R").
    // Pull those out first so a two-color token isn't mis-read as two separate colored pips by the
    // per-character scan below; everything else falls through to the original char-by-char parse.
    if (hybrid_out) {
        std::string rest;
        for (const auto &tok : split(value, ' ', /*skip_empty=*/true)) {
            if (parse_hybrid_token(tok, hybrid_out)) continue;
            if (!rest.empty()) rest += ' ';
            rest += tok;
        }
        value = rest;
    }
    auto len = value.length();
    for (size_t i = 0; i < len; i++) {
        // Check for Phyrexian mana: XP where X is a color letter
        if (i + 1 < len && value[i + 1] == 'P' && is_colored_mana_letter(value[i])) {
            if (phyrexian_out) phyrexian_out->push_back(mana_letter_color(value[i]));
            i++;  // skip the 'P'
            continue;
        }
        // X is variable (no letter color, not a digit); handled separately by has_x_cost flag
        Colors color = mana_letter_color(value[i]);
        if (color != NO_COLOR) {
            ret_val.emplace(color);
        } else if (std::isdigit(static_cast<unsigned char>(value[i]))) {
            // Consume the entire run of digits so a multi-digit generic cost
            // (e.g. "10") parses as one number, not one generic per digit.
            size_t j = i;
            while (j < len && std::isdigit(static_cast<unsigned char>(value[j]))) j++;
            int generic = 0;
            if (script_int(value.substr(i, j - i), generic, "ManaCost"))
                for (int g = 0; g < generic; g++) ret_val.emplace(GENERIC);
            i = j - 1;  // for-loop ++ advances past the last digit
        }
    }
    return ret_val;
}

// Parse a Forge "Colors:" field (space-separated color words) into an explicit color set.
// Shared by card and token parsing so both compute colorlessness identically: an empty set
// (no Colors: line) leaves the object's color to be derived from its mana cost (CR 105.2),
// which for a costless token means colorless.
// The exceptions a copy effect's params make (CopyOverlay, CR 707.9): a param of a CopyPermanent or
// Clone is a row here.
static bool read_copy_overlay_param(AbilityDef &ability, const std::string &key, const std::string &value) {
    if (ability.category != "CopyPermanent" && ability.category != "Clone") return false;
    CopyOverlay &overlay = ability.copy_overlay;
    if (key == "GainThisAbility") {
        overlay.gains_this_ability = (value == "True");
    } else if (key == "AddKeywords") {
        overlay.add_keywords = split_keyword_list(value);
    } else if (key == "AddTypes") {
        overlay.add_types = parse_added_types(value);
    } else if (key == "SetCreatureTypes") {
        overlay.set_creature_types = parse_added_types(value);
    } else if (key == "SetColor") {
        overlay.set_colors = parse_colors_field(value);
    } else if ((key == "SetPower" || key == "SetToughness") && !value.empty() && std::isdigit(static_cast<unsigned char>(value[0]))) {
        int pt = 0;
        if (!script_int(value, pt, key)) return true;
        overlay.sets_pt = true;
        (key == "SetPower" ? overlay.power : overlay.toughness) = static_cast<uint32_t>(pt);
    } else {
        return false;
    }
    return true;
}

static std::set<Colors> parse_colors_field(const std::string &colors_field) {
    std::set<Colors> ret;
    if (colors_field.empty()) return ret;
    // Forge separates a multicolor indicator with commas ("Colors:green,blue"); accept spaces too.
    std::string words = colors_field;
    std::replace(words.begin(), words.end(), ',', ' ');
    for (const std::string &word : split(words, ' ', /*skip_empty=*/true)) {
        Colors color = color_word_color(word);
        if (color != NO_COLOR) ret.insert(color);
    }
    return ret;
}

// The subtype a type line's tokens spell from `at` on, longest first (a multi-word subtype such as
// Time Lord or a planar type, CR 205.3m-n), with the number of tokens it takes; nullptr when none.
static const std::string *type_line_subtype(const std::vector<std::string> &tokens, size_t at, size_t &taken) {
    for (size_t n = std::min(subtype_max_words(), tokens.size() - at); n >= 1; --n) {
        std::string name = tokens[at];
        for (size_t k = 1; k < n; ++k) name += " " + tokens[at + k];
        if (const std::string *entry = subtype_entry(name)) {
            taken = n;
            return entry;
        }
    }
    return nullptr;
}

static std::set<Type> parse_types(const std::string &value) {
    std::set<Type> ret_val;
    const std::vector<std::string> tokens = split(value, ' ', /*skip_empty=*/true);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const std::string &name = tokens[i];
        Type found;
        found.name = name;
        size_t taken = 1;
        // subtypes before types as bandaid for weird types in my list due to... unset cards?
        if (const std::string *entry = type_line_subtype(tokens, i, taken)) {
            found.name = *entry;
            found.kind = SUBTYPE;
            i += taken - 1;
        } else if (all_types.find(name) != all_types.end()) {
            found.kind = TYPE;
        } else if (all_supertypes.find(name) != all_supertypes.end()) {
            found.kind = SUPERTYPE;
        } else {
            // A token no type list has (a subtype newer than all_subtypes, a misspelling): the parse
            // report's finding while findings are collected, a game's non-fatal error otherwise.
            if (g_findings)
                parse_finding("type_token", name, "Types:" + value + " (read as a subtype)");
            else
                non_fatal_error("UNRECOGNIZED TYPE TOKEN: " + name + " registering as subtype");
            found.kind = SUBTYPE;
        }
        ret_val.emplace(found);
    }
    return ret_val;
}

static uint32_t parse_power(std::string value) {
    if (value == "") return 0;
    auto slash_pos = value.find("/");
    std::string pow_string = value.substr(0, slash_pos);
    if (pow_string.find('*') != std::string::npos) return 0;  // characteristic-defining; base 0
    int power = 0;
    script_int(pow_string, power, "PT");
    return static_cast<uint32_t>(power);
}

static uint32_t parse_toughness(std::string value) {
    if (value == "") return 0;
    auto slash_pos = value.find("/");
    std::string tough_string = value.substr(slash_pos + 1);
    // "1+*" → base is the numeric prefix (1); * is characteristic-defining
    size_t star_pos = tough_string.find('*');
    if (star_pos != std::string::npos) {
        if (star_pos == 0) return 0;
        std::string prefix = tough_string.substr(0, star_pos);
        // Strip trailing '+' from "1+"
        while (!prefix.empty() && (prefix.back() == '+' || prefix.back() == '-'))
            prefix.pop_back();
        int base = 0;
        if (!prefix.empty()) script_int(prefix, base, "PT");
        return static_cast<uint32_t>(base);
    }
    int toughness = 0;
    script_int(tough_string, toughness, "PT");
    return static_cast<uint32_t>(toughness);
}

// The body of SVar `name`, or `name` itself when the script has no such SVar (a literal value).
static std::string svar_or_literal(const std::map<std::string, std::string> &svars,
                                   const std::string &name) {
    auto it = svars.find(name);
    return (it != svars.end()) ? expand_svar_head(it->second, svars) : name;
}

// An SVar body that opens with a reference to another SVar reads as that SVar's body with this one's
// trailing steps after it, which the evaluator can read alone (Dark Matter Manipulator's X:
// SVar$Y/Times.2, Y a count). A body with no such head, or naming no SVar, is left as it is.
static std::string expand_svar_head(const std::string &body, const std::map<std::string, std::string> &svars) {
    const std::string prefix = "SVar$";
    if (body.rfind(prefix, 0) != 0) return body;
    const size_t steps = body.find('/', prefix.size());
    auto it = svars.find(body.substr(prefix.size(), steps == std::string::npos ? steps : steps - prefix.size()));
    if (it == svars.end()) return body;
    return expand_svar_head(it->second, svars) + (steps == std::string::npos ? "" : body.substr(steps));
}

// Replaces a non-empty SVar reference with the SVar's body; a name the script has no SVar for is
// left as it is.
static void resolve_svar_ref(std::string &ref, const std::map<std::string, std::string> &svars) {
    if (ref.empty()) return;
    auto it = svars.find(ref);
    if (it != svars.end()) ref = it->second;
}

// Extracts all SVar:name:content entries from a card script into a name→content map.
static std::map<std::string, std::string> parse_svars(const std::string& script) {
    std::map<std::string, std::string> svars;
    const std::string prefix = "SVar:";
    size_t pos = 0;
    while ((pos = script.find(prefix, pos)) != std::string::npos) {
        pos += prefix.size();
        size_t colon = script.find(':', pos);
        if (colon == std::string::npos) break;
        std::string name = script.substr(pos, colon - pos);
        pos = colon + 1;
        size_t end = script.find('\n', pos);
        if (end == std::string::npos) end = script.size();
        svars[name] = trim(script.substr(pos, end - pos));
        pos = end;
    }
    return svars;
}

// The handlers that run an UnlessCost$ (run_unless_loop, DestroyAll's energy payment); on any other
// effect it is a parse finding, and the effect happens unconditionally.
static bool unless_cost_read_by(const std::string &category) {
    for (const char *c : {"Counter", "Destroy", "Sacrifice", "CopySpellAbility", "CopyPermanent", "DestroyAll", "DealDamage",
                          "ImmediateTrigger"})
        if (category == c) return true;
    return false;
}

// Reads UnlessCost$ onto `ability`. A token it cannot express is a parse finding and adds nothing.
static void read_unless_cost(AbilityDef &ability, const std::string &value) {
    if (!unless_cost_read_by(ability.category)) {
        parse_finding("ability_param", ability.category + ".UnlessCost", "UnlessCost$ " + value + " is not offered");
        return;
    }
    std::vector<std::string> parts;
    if (cost_token_arg(value, "PayEnergy", parts) && parts.size() == 1 &&
        (ability.category == "DestroyAll" || ability.category == "DealDamage")) {
        // UnlessCost$ PayEnergy<N> (Wrath of the Skies' DestroyAll) is an energy unless-cost,
        // not the generic {N} mana unless-cost: the energy amount is an SVar read as it resolves.
        // Galvanic Discharge's DealDamage pays the same way.
        ability.unless_energy_expr = parts[0];  // SVar token; resolved post-parse
        return;
    }
    if (ability.category == "DealDamage") {
        parse_finding("ability_param", "DealDamage.UnlessCost", "UnlessCost$ " + value + " is not offered");
        return;
    }
    ability.unless_cost = parse_cost(value, CostForm::UNLESS, "UnlessCost$ " + value);
    // Only a reflexive trigger's offer pays a sacrifice, of one permanent.
    const int sacrifices = ability.unless_cost.count(CostPart::SACRIFICE);
    if (sacrifices != 0 && (ability.category != "ImmediateTrigger" || sacrifices != 1)) {
        parse_finding("ability_param", ability.category + ".UnlessCost", "UnlessCost$ " + value + " is not offered");
        ability.unless_cost = CostParts{};
    }
}

// Applies a single key/value parameter to an ability struct.
static void apply_param_to_ability(AbilityDef& ability, const std::string& key, const std::string& value,
                                   const std::string& card_name) {
    const bool memory_param = read_memory_param(ability, key, value);
    if (key == "NumCards" || key == "ChangeNum" || key == "Amount" ||
        key == "TokenAmount" || key == "ScryNum" || key == "Num" || key == "NumTurns") {
        if (value == "DamageAmount" || value == "TriggerCount$DamageAmount") {
            ability.amount_from_damage = true;
        } else if (key == "ChangeNum" && value == "Any") {
            // "Any" = the player may take any number of the looked-at cards (Dig/Fateseal).
            ability.change_num_any = true;
        } else if (key == "ChangeNum" && value == "All") {
            // "All" = take every matching looked-at card, mandatorily and automatically
            // (no player choice / DIG_CHOICE prompt). Goblin Guide reveals the top card and
            // the defender takes it if it's a land.
            ability.change_num_all = true;
        } else if (key == "Amount" && value == "All" && ability.category == "Play") {
            // Every Defined$ card: Beseech the Mirror, the one script that says so, names one.
        } else if (!value.empty() && std::isdigit(static_cast<unsigned char>(value[0]))) {
            int n = 0;
            if (script_int(value, n, key)) {
                ability.amount = static_cast<size_t>(n);
                // For Dig, ChangeNum$ is the exact take count and 0 is meaningful ("take nothing"),
                // which amount==0 (the unset default) can't express — record it explicitly.
                if (key == "ChangeNum") ability.change_num = n;
            }
        } else if (!value.empty()) {
            // Non-numeric value is a SVar key — store for runtime resolution
            ability.amount_svar = value;
        }
    } else if (key == "ValidTgts") {
        ability.valid_tgts = value;
    } else if (read_copy_overlay_param(ability, key, value)) {
    } else if (key == "Mandatory") {
        ability.mandatory = (value == "True");
    } else if (key == "UnlessCost") {
        read_unless_cost(ability, value);
    } else if (key == "UnlessPayer") {
        // UnlessPayer$ You — the controller is the payer of the unless-cost (the only payer we
        // model for the energy unless-cost). Cosmetic given the energy is paid by the controller.
        // UnlessPayer$ TriggeredSourceSAController — the payer is the controller of the spell that
        // targeted the source (Reality Smasher's opponent), bound at trigger-fire time.
        if (value == "TriggeredSourceSAController")
            ability.unless_payer_is_triggered_source_sa_ctrl = true;
        // UnlessPayer$ TargetedOrController (Chain Lightning) — the targeted player, or the targeted
        // permanent's controller; derived from the target at resolution.
        else if (value == "TargetedOrController")
            ability.unless_payer_is_targeted_or_controller = true;
    } else if (key == "UnlessResolveSubs") {
        ability.unless_subs_when_not_paid = value == "WhenNotPaid";
    } else if (key == "UnlessSwitched") {
        // UnlessSwitched$ True inverts the normal "do unless paid" into "do only if paid" (Wrath of
        // the Skies: destroy only if the energy was paid; Chain Lightning's CopySpellAbility: copy
        // only if {R}{R} was paid).
        ability.unless_switched = (value == "True");
    } else if (key == "MayChooseTarget") {
        // MayChooseTarget$ True (Chain Lightning): the copy's controller may choose new targets.
        // The shared copy machine (effect_copy_spell.cpp) re-runs target selection for every copy
        // (CR 707.10c), so the flag needs no field.
    } else if (key == "LifeAmount") {
        int n = 0;
        if (!value.empty() && std::isdigit(static_cast<unsigned char>(value[0]))) {
            if (script_int(value, n, key)) ability.amount = static_cast<size_t>(n);
        } else if (!value.empty()) {
            ability.amount_svar = value;
        }
    } else if (key == "Shuffle") {
        // Shuffle$ True on a ChangeZoneAll into Library (Emrakul's death trigger: "shuffle their
        // graveyard into their library"): shuffle the destination library after the move. For the
        // sameName search/move path (Extirpate/Surgical) the destination is Exile, so this flag is
        // inert there — the change_zone_same_name handler doesn't consult it.
        ability.shuffle_after = (value == "True");
    } else if (key == "TargetType") {
        ability.target_type = value;  // "Spell", "Activated,Triggered", etc.
    } else if (key == "Optional") {
        ability.optional_choice = (value == "True");
    } else if (key == "Defined" || key == "DefinedPlayer") {
        ability.defined = parse_object_spec(value);
    } else if (key == "Chooser") {
        // Chooser$ You on a search/move ChangeZone over another player's hidden zone: the
        // ABILITY'S CONTROLLER makes the selection, not the searched zone's owner (Thought-Knot
        // Seer — you choose a nonland card from the targeted opponent's revealed hand to exile).
        // Any other Chooser value (e.g. the sameName cosmetic) leaves the zone owner choosing.
        ability.chooser_is_controller = (value == "You");
    } else if (key == "Condition" && value == "Blessing") {
        ability.condition_city_blessing = true;  // CopyPermanent gated on the city's blessing
    } else if (key == "GainControl") {
        // GainControl$ True on a ChangeZone Destination$ Battlefield: the moved card enters under
        // the ability controller's control, not its owner's (Animate Dead's reanimation). CR 110.2a.
        ability.gain_control = (value == "True");
    } else if (key == "RememberObjects") {
        // What an Effect's object remembers (EffectObject::remembered), for its abilities' IsRemembered.
        if (ability.category == "Effect") ability.effect_remember = parse_object_spec(value);
        // RememberObjects$ Self — a DB$ Effect that tracks its own source (Kappa Cannoneer's
        // can't-be-blocked effect remembers the creature it applies to).
        if (value.find("Self") != std::string::npos) ability.effect_remember_self = true;
        // RememberObjects$ RememberedLKI — a DB$ DelayedTrigger snapshots the objects the
        // preceding RememberChanged$ ChangeZone just moved, so its Execute$ ability can act on
        // those same objects when it fires later (Flickerwisp / Phelia exile-and-return).
        if (value.find("RememberedLKI") != std::string::npos)
            effect_params<DelayedTriggerParams>(ability).remember_objects_lki = true;
        // RememberObjects$ ChosenCard — a DB$ Effect applies to the card the preceding ChooseCard
        // chose (Dauthi Voidwalker's "You may play it this turn").
        if (value.find("ChosenCard") != std::string::npos) ability.effect_remember_chosen_card = true;
    } else if (key == "TgtZone") {
        for (const std::string &name : split(value, ',')) {
            Zone::ZoneValue zone;
            if (Zone::from_script_name(name, zone)) ability.add_target_zone(zone);
        }
    } else if (key == "TargetsWithSameController") {
        ability.targets_same_controller = value == "True";
    } else if (key == "TargetsWithDefinedController") {
        ability.targets_defined_controller = parse_object_spec(value);
    } else if (key == "ChooseEach") {
        ability.choose_each = value;
    } else if (key == "TargetMin") {
        // A numeric minimum (TargetMin$ 0 = optional, TargetMin$ 2 = at least 2) is used
        // directly. A non-numeric value is an SVar key (TargetMin$ X, X = Count$xPaid →
        // "exactly X targets"): stash the token; resolve_ability_svars resolves it and,
        // when it is Count$xPaid, sets target_min_from_xpaid so select_target requires X targets.
        if (!value.empty() && std::isdigit(static_cast<unsigned char>(value[0])))
            script_int(value, ability.target_min, key);
    } else if (key == "TargetMax") {
        // A numeric cap (TargetMax$ 3) is used directly. A count-SVar cap means there is no
        // fixed upper bound, so fall back to "effectively unlimited" (MAX_ENTITIES); the
        // multi-target selection loop stops on its own once no further legal targets remain
        // (Mindbreak Trap). The post-pass resolves the stashed token: a Count$xPaid cap
        // (TargetMax$ X) sets target_max_from_xpaid so the loop clamps to X (Kozilek's Command;
        // with the matching TargetMin$ X this yields EXACTLY-X targeting).
        if (!value.empty() && std::isdigit(static_cast<unsigned char>(value[0]))) {
            script_int(value, ability.target_max, key);
        } else {
            ability.target_max = MAX_ENTITIES;
        }
    } else if (key == "ActivationZone") {
        Zone::ZoneValue zone;
        if (Zone::from_script_name(value, zone) && activation_zone_offered(zone)) ability.activation_zone = zone;
    } else if (key == "Activation") {
        // Activation$ <condition> — "activate only if <condition>" gate (CR 602.5). The
        // named condition (e.g. "Metalcraft") is evaluated against the activator at
        // activation-legality time through the rule list; kept general so other
        // gated activations name their condition here without retagging.
        ability.activation_rules.push_back(ActivationRule::only_if(activation_condition_named(value)));
    } else if (key == "ActivationLimit") {
        int limit = 0;
        if (script_int(value, limit, key)) ability.activation_rules.push_back(ActivationRule::per_turn(limit));
    } else if (key == "Boast") {
        // Boast$ True (CR 702.142a): "Activate only if this creature attacked this turn and only
        // once each turn."
        if (value == "True") {
            ability.activation_rules.push_back(ActivationRule::only_if(activation_condition_named("AttackedThisTurn")));
            ability.activation_rules.push_back(ActivationRule::per_turn(1));
        }
    } else if (key == "Exhaust") {
        // Exhaust$ True (CR 702.177a): "Activate only once."
        if (value == "True") ability.activation_rules.push_back(ActivationRule::per_lifetime(1));
    } else if (key == "ReduceCost") {
        // ReduceCost$ on an activated ability (Eiganjo Channel). Store the raw value
        // verbatim: a literal integer ("1") is used as-is; a single SVar key ("X") is
        // resolved to its Count$/dynamic expression by resolve_ability_svars. The
        // generic mana portion of the activation cost is reduced by the resolved amount at
        // activation time (CR 601.2f).
        ability.reduce_cost_expr = value;
    } else if (key == "RestrictValid") {
        // An Activated. clause lets the mana pay for abilities as well as cast spells (Secluded
        // Courtyard); with inZoneBattlefield, abilities of battlefield permanents only (Eldrazi
        // Temple). The subject is the same as the Spell. clause's, which the branches below read.
        for (const std::string &clause : split(value, ',')) {
            if (clause.rfind("Activated.", 0) != 0) continue;
            ability.mana_restriction.allows_activated = true;
            ability.mana_restriction.activated_on_battlefield = filter_names_token(clause, "inZoneBattlefield");
        }
        if (filter_names_token(value, "Creature") &&
            value.find("ChosenType") != std::string::npos) {
            ability.mana_restriction.kind = ManaRestriction::CHOSEN_TYPE_CREATURE;
        } else if (value.find("Eldrazi") != std::string::npos &&
                   value.find("Colorless") != std::string::npos) {
            // RestrictValid$ Spell.Eldrazi+Colorless,... — mana usable only to cast a
            // colorless Eldrazi spell (Eldrazi Temple) or, by its Activated. clause, to
            // activate an ability of a colorless Eldrazi. CR 106.7.
            ability.mana_restriction.kind = ManaRestriction::COLORLESS_ELDRAZI;
        } else if (filter_names_token(value, "Creature")) {
            // RestrictValid$ Spell.Creature — mana usable only to cast a creature spell
            // (any creature, no subtype constraint), e.g. Abundant Countryside. CR 106.7.
            ability.mana_restriction.kind = ManaRestriction::CREATURE;
        } else if (value == "CantCastNonArtifactSpells") {
            // A Powerstone's mana: spendable on anything but casting a nonartifact spell.
            ability.mana_restriction.kind = ManaRestriction::NO_NONARTIFACT_SPELLS;
        }
    } else if (key == "InstantSpeed") {
        ability.instant_speed = (value == "True");
    } else if (key == "SorcerySpeed") {
        // SorcerySpeed$ True — this activated ability can be activated only any time its
        // controller could cast a sorcery (main phase, their turn, empty stack). Used by the
        // activated form of Earthbend (Ba Sing Se). Gated in the legal-action enumeration.
        if (value == "True") ability.activation_rules.push_back(ActivationRule::as_sorcery());
    } else if (key == "ETB") {
        // ETB$ True on a DB$ Tap (Ba Sing Se's LandTapped replacement SVar): the tap happens as
        // the permanent enters the battlefield. The conditional "enters tapped" is realized via
        // the ENTERS_TAPPED replacement, so the flag needs no field.
    } else if (key == "Planeswalker") {
        ability.is_loyalty_ability = (value == "True");
        // CR 606.3: a loyalty ability is activated only as a sorcery could be cast, and once each
        // turn among all its permanent's loyalty abilities.
        if (ability.is_loyalty_ability) {
            ability.activation_rules.push_back(ActivationRule::as_sorcery());
            ability.activation_rules.push_back(ActivationRule::per_turn(1, ActivationRule::LOYALTY_ABILITIES));
        }
    } else if (key == "Cost") {
        read_ability_cost(value, ability);
    } else if (key == "ConditionCheckSVar") {
        // ConditionCheckSVar$ <SVar> (Veil of Summer's SP$ Draw gate). Store the raw SVar name;
        // resolve_condition_svars resolves it to its Count$ expression and defaults the
        // comparator (ConditionSVarCompare) to GE1 when none is given.
        ability.condition_check_svar = value;
    } else if (key == "ConditionSVarCompare") {
        ability.condition_svar_compare = value;
    } else if (key == "ConditionPresent") {
        ability.condition_present = value;
    } else if (key == "ConditionNotPresent") {
        // Inverted intervening-if (CR 603.4-style): the gated body runs only when the filter is
        // NOT present (Uro's TrigSac: DB$ Sacrifice | ConditionNotPresent$ Card.Self+escaped —
        // sacrifice unless the permanent escaped). Mark it as an intervening-if so it is
        // re-checked when the trigger goes on the stack AND at resolution, and negate the result.
        ability.condition_present = value;
        ability.condition_negate = true;
        ability.intervening_if = true;
    } else if (key == "ConditionDefined") {
        // "Targeted" → the condition is evaluated against the chosen target at
        // resolution, so it must not gate cast-time legality.
        ability.condition_on_target = (value == "Targeted");
        // "Remembered" → condition_present is counted over the remembered cards at
        // resolution (Birthing Ritual: only dig if a creature was sacrificed).
        // "Imprinted" → the same evaluation, over the imprinted cards (Phelia's returned card,
        // the card Beseech the Mirror cast).
        // "RememberedLKI" → the same remembered-set condition path, but the remembered card is
        // now off the battlefield (Boomerang Basics bounced it to hand); its controller qualifier
        // is resolved from last-known information at resolution. See evaluate_present_condition.
        ability.condition_on_remembered = (value == "Remembered" || value == "Imprinted" ||
                                           value == "RememberedLKI");
        ability.condition_on_imprinted = (value == "Imprinted");
        // "TriggeredCard" → condition_present is a property check on the ability's source/
        // triggering card (Amped Raptor: Card.wasCastFromYourHandByYou), evaluated at
        // resolution against that card's permanent state.
        ability.condition_on_triggered_card = (value == "TriggeredCard");
        // "ExiledWith" → condition_present is a property check on the card the source Saga exiled
        // face down (The Creation of Avacyn: lose life / put onto battlefield only if it's a
        // Creature). Evaluated at resolution against that card's printed characteristics.
        ability.condition_on_exiled_with = (value == "ExiledWith");
    } else if (key == "ConditionCompare") {
        ability.condition_compare = value;
    } else if (key == "ValidCards" && ability.category == "NameCard") {
        // SP$/DB$ NameCard ValidCards$ <filter> — the filter restricting the nameable card
        // set (Petrified Hamlet's Land, Cabal Therapy's Card.nonLand). The name_card handler
        // passes it to build_name_card_choices, which applies it to each candidate via the
        // unified matcher (card_matches_filter).
        ability.valid_cards_filter = value;
    } else if (key == "VoteCard") {
        // SP$/AB$ Vote VoteCard$ <filter> (Council's Judgment): the permanent filter the vote
        // chooses among. In the two-player engine the vote handler offers the controller every
        // battlefield permanent matching this filter to choose one. See effect_vote.cpp.
        ability.vote_card_filter = value;
    } else if (key == "SacValid") {
        ability.sac_valid = value;            // DB$ Sacrifice — what may be sacrificed
    } else if (key == "RepeatPlayers") {
        ability.repeat_players = parse_object_spec(value);  // RepeatEach over players (Price of Progress)
    } else if (key == "RepeatTypesFrom") {
        // DB$ RepeatEach | RepeatTypesFrom$ ValidLibrary Card.IsImprinted (Atraxa, Grand Unifier):
        // loop the RepeatSubAbility once per distinct card type among the imprinted cards.
        ability.repeat_types_from = value;
    } else if (key == "Choices" && (ability.category == "ChooseCard" || ability.category == "Clone")) {
        // ChooseCard | Choices$ <filter>: the cards the choice is made from (Dauthi Voidwalker:
        // Card.OppOwn+counters_GE1_VOID). Choices$ Card.ChosenType+YouOwn+IsImprinted (Atraxa)
        // chooses one imprinted card of the current cur_game.resolution.memory.chosen_type. (The Ajani -4
        // umbrella Choices$ is superseded by its per-type ChooseEach$.) A Clone's names what it may
        // copy (Mockingbird's Creature.Other+cmcLEY).
        ability.choose_card_filter = value;
        ability.choose_imprinted = filter_names_token(value, "IsImprinted");
    } else if (key == "AtRandom" && ability.category == "ChooseCard") {
        ability.choose_at_random = (value == "True");
    } else if (key == "ChoiceZone" && ability.category == "ChooseCard") {
        // ChooseCard | ChoiceZone$ <zone>: the zone the Choices$ cards are chosen from. (Atraxa's
        // ChoiceZone$ Library is implied by its imprinted set, which stays in the library.)
        if (value == "Exile") ability.choose_card_zone = Zone::EXILE;
        else if (value == "Graveyard") ability.choose_card_zone = Zone::GRAVEYARD;
        else if (value == "Hand") ability.choose_card_zone = Zone::HAND;
        else if (value == "Library") ability.choose_card_zone = Zone::LIBRARY;
    } else if (key == "Types" && (ability.category == "Animate" || ability.category == "AnimateAll")) {
        // DB$ Animate | Types$ Angel [Cleric ...] — the type/subtype list the animated permanent
        // gains "in addition to its other types" (Guide of Souls: "Angel"; The Fantasticar:
        // "Creature,Artifact"). Forge separates this list with COMMAS (unlike the printed Types:
        // line, which is space-separated), so normalize commas to spaces before classifying each
        // token (TYPE/SUBTYPE/SUPERTYPE) the same way the printed Types: line is parsed.
        std::string normalized = value;
        std::replace(normalized.begin(), normalized.end(), ',', ' ');
        for (const auto &t : parse_types(normalized)) ability.animate_types.push_back(t);
    } else if (key == "CloneTarget" && ability.category == "Clone") {
        ability.clone_target_targeted = (value == "Targeted");
    } else if (key == "Duration" && ability.category == "Clone") {
        ability.clone_until_eot = (value == "UntilEndOfTurn");
    } else if (key == "Duration" && ability.category == "Animate") {
        ability.animate_duration_permanent = (value == "Permanent");
        // Duration$ UntilYourNextTurn (Karn +1): a longer-than-EOT continuous effect that
        // reverts at the start of the animating player's next turn (see effect_animate.cpp).
        ability.animate_duration_until_your_next_turn = (value == "UntilYourNextTurn");
    } else if (key == "Keywords" && ability.category == "Animate") {
        // DB$ Animate | Keywords$ Haste [& …] — the keywords the animated creature gains; an
        // Enchant keyword is Animate Dead's cosmetic swap (see AbilityDef::animate_keywords).
        for (const std::string &kw : split_keyword_list(value))
            if (kw.rfind("Enchant", 0) != 0) ability.animate_keywords.push_back(kw);
    } else if (key == "AtEOT" && (ability.category == "Animate" || ability.category == "CopyPermanent")) {
        // AtEOT$ Sacrifice (Sneak Attack, Reflection of Kiki-Jiki's copy), Exile (Shallow Grave):
        // where it goes at the next end step. Any other value is an unmodelled param.
        if (value == "Sacrifice") {
            ability.at_eot = AtEotMove::SACRIFICE;
        } else if (value == "Exile") {
            ability.at_eot = AtEotMove::EXILE;
        } else {
            warning("Unrecognized ability param: AtEOT$ " + value + (card_name.empty() ? "" : " (card: " + card_name + ")"));
            parse_finding("ability_param", ability.category + "." + key, ability.category + " " + key + "$ " + value);
        }
    } else if ((key == "Power" || key == "Toughness") && (ability.category == "Animate" || ability.category == "AnimateAll")) {
        // AB$ Animate | Power$/Toughness$ — the animated creature's base P/T. A bare integer is
        // the literal base; any other token is an SVar key resolved post-parse (Karn: Power$ X,
        // X = Targeted$CardManaCost → the target's mana value).
        ability.animate_has_pt = true;
        int *base = (key == "Power") ? &ability.animate_base_power : &ability.animate_base_toughness;
        if (!value.empty() && std::isdigit(static_cast<unsigned char>(value[0])))
            script_int(value, *base, key);
    } else if (key == "Duration" && value == "UntilHostLeavesPlay") {
        // Duration$ UntilHostLeavesPlay on a ChangeZone | Destination$ Exile (CR 603.6e): the
        // exiled card(s) return when the ability's host leaves the battlefield. See
        // effects::register_exile_until_host_leaves.
        ability.duration_until_host_leaves = true;
    } else if (key == "Duration" && value == "Permanent" && ability.category == "Effect") {
        ability.duration_permanent = true;
    } else if (key == "Duration" && value == "UntilYourNextTurn") {
        // Generic "until your next turn" duration on a non-Animate effect (The One Ring's ETB Pump
        // granting the controller protection from everything). Reverted at the controller's untap.
        ability.duration_until_your_next_turn = true;
    } else if (key == "Duration" && value == "UntilTheEndOfYourNextTurn") {
        // "Until the end of your next turn" (Light Up the Stage's play-permission Effect) — one
        // turn cycle longer than UntilYourNextTurn. Expired at the controller's next-turn cleanup.
        ability.duration_until_end_of_your_next_turn = true;
    } else if (effects::apply_parse_hook(ability, key, value)) {
        // Consumed by an effect-specific parse hook co-located with its handler.
    } else if (memory_param) {
        // A row of the memory table (resolution_memory.cpp).
    } else {
        // Params with no effect of their own: prose shown to players, hints for Forge's AI, or a
        // fact another param already states. A key that carries rules in some forms is checked once
        // the whole ability is parsed instead (param_form_checked, param_form_read).
        static const std::set<std::string> ignored_keys = {
            "SpellDescription", "AILogic", "AINoRecursiveCheck", "TgtPrompt", "StackDescription",
            "ConditionDescription", "Secondary",
            // SelectPrompt$ — the prose prompt shown when a ChangeZone effect asks the player to
            // pick which permanents to move (Yorion: "Select any number of other nonland
            // permanents..."). Purely cosmetic, like TgtPrompt; the selection is driven by
            // ChangeType$/Origin$/Destination$.
            "SelectPrompt",
            // ValidTgtsDesc$ — the prose name of a target restriction shown to the player (e.g.
            // Cloak and Dagger's "creature controlled by the targeted opponent"). Purely cosmetic;
            // the load-bearing restriction is ValidTgts$, parsed above.
            "ValidTgtsDesc",
            // PrecostDesc$ — the reminder-text prefix Forge prints before an activated
            // ability's cost (e.g. "Metalcraft —" on Mox Opal). Purely cosmetic; the
            // load-bearing gate is Activation$ (parsed above).
            "PrecostDesc",
            // TriggerDescription$ — reminder/Oracle prose on an AB$ ImmediateTrigger's reflexive
            // ability (Guide of Souls). Purely cosmetic, like SpellDescription/StackDescription.
            "TriggerDescription",
            // Hidden$ True tells Forge a ChangeZone's origin is a hidden zone. The handlers take the
            // same decision from ChangeType$ (a search) or Defined$ (a named object), which every
            // Hidden$ script states.
            "Hidden",
            // ChoiceTitle$ <text> (Dauthi Voidwalker's ChooseCard): the prose prompt shown for the
            // choice. Purely cosmetic — the load-bearing Choices$ / ChoiceZone$ are parsed above.
            "ChoiceTitle",
            // Ultimate$ True is informational: ultimate legality is already covered by the
            // minus-loyalty cost check, so the flag is unused.
            "Ultimate",
            // Stackable$ False on an emblem-making Effect (Tamiyo's ultimate): tells Forge not to
            // create a second identical emblem. We don't model emblem de-duplication; cosmetic.
            "Stackable",
            // SP$ NameCard ValidDescription$ nonland (Cabal Therapy) and DigUntil's: the prose of
            // the ValidCards$ / Valid$ filter, which is the load-bearing one.
            "ValidDescription",
            // SP$/AB$ Vote VoteMessage$ <text> (Council's Judgment): the prose shown to voters
            // ("for a nonland permanent you don't control"). Purely cosmetic — the load-bearing
            // VoteCard$ filter and VoteSubAbility$ are parsed above.
            "VoteMessage",
            // DB$ Sacrifice SacMessage$ <text> (Pick Your Poison): the prose naming what is
            // sacrificed ("creature with flying"). Purely cosmetic — the load-bearing SacValid$
            // filter is parsed above.
            "SacMessage",
            // ChangeTypeDesc$ <text> (Prismatic Vista / Price of Freedom): the prose name of the
            // searched-for type ("basic land"). Purely cosmetic — the load-bearing ChangeType$
            // filter is parsed above.
            "ChangeTypeDesc",
            // ── AI-only / cosmetic params — no rules impact, safely ignored ──────────────
            // AITgts$ <filter> (Into the Flood Maw, Pyroblast, Hydroblast, Fatal Push) and
            // AIXMax$ <svar> (Green Sun's Zenith): hints that steer Forge's own AI (which
            // target to pick / how big an X to pay). Our engine picks targets and X itself,
            // so these are advisory only and irrelevant to the modeled rules.
            "AITgts", "AIXMax",
            // AISearchGoal$ <filter> (Natural Order): tells Forge's AI which card to look for.
            // It repeats the load-bearing ChangeType$ filter, which drives the search here.
            "AISearchGoal",
            // AIManaPref$ <hint> (Basalt Monolith): which mana source Forge's AI prefers to pay with.
            "AIManaPref",
            // DiscardValidDesc$ <text> (Collective Brutality): the prose name of the DiscardValid$
            // filter, which is the load-bearing one.
            "DiscardValidDesc",
            // GiftDescription$ <text> (Into the Flood Maw) and ChangeValidDesc$ <text>
            // (Once Upon a Time): prose describing the gift offered / the ChangeZone filter.
            // Purely cosmetic — the load-bearing filters are parsed from the other params.
            "GiftDescription", "ChangeValidDesc",
            // ForceRevealToController$ True (Once Upon a Time): shows the looked-at cards to the
            // ability's controller, who is the player digging, and sees them anyway.
            "ForceRevealToController",
            // NoRegen$ True (Snuff Out's SP$ Destroy): "it can't be regenerated". The engine has
            // no regeneration (no vocab card creates a regeneration shield), so a destroy is
            // never replaced by one and the tag has nothing to prevent.
            "NoRegen",
            // LockTokenScript$ True (Into the Flood Maw): keeps Forge from swapping the gifted Fish's
            // script. Nothing here replaces a token's script.
            "LockTokenScript",
            // UseAllOriginZones$ True (Echo of Eons): the move takes every zone of Origin$, as it
            // always does here.
            "UseAllOriginZones"
        };
        if (ignored_keys.find(key) == ignored_keys.end() && !param_form_checked(key)) {
            std::string msg = "Unrecognized ability param: " + key + "$ " + value;
            if (!card_name.empty()) msg += " (card: " + card_name + ")";
            warning(msg);
            parse_finding("ability_param", ability.category + "." + key, ability.category + " " + key + "$ " + value);
        }
    }
}

// The ability params that carry rules in some forms and have no field of their own, which
// apply_param_to_ability passes over for param_form_read to judge with the whole ability parsed.
static bool param_form_checked(const std::string &key) {
    static const std::set<std::string> kKeys = {"Name", "Image", "Duration", "ForgetOnMoved", "ExileOnMoved",
        "ControlledByPlayer", "Reveal", "ForgetOtherRemembered", "DamageMap", "Announce", "Imprint", "Reorder",
        "TriggerAmount", "RememberOriginalTokens", "Controller", "RemoveKeywords"};
    return kKeys.count(key) > 0;
}

// Does the engine honour param `key` as `value` on the fully parsed `ability`? The params of
// param_form_checked, and the ones a branch of apply_param_to_ability reads only some values of.
// True for any other key.
static bool param_form_read(const AbilityDef &ability, const std::string &text, const std::string &key,
                            const std::string &value) {
    const std::string &category = ability.category;
    // AB$ Effect emblem (Kaito's [+1]): Name$ is the emblem's display name and Image$ its art.
    if (key == "Name" || key == "Image") return category == "Effect";
    if (key == "Duration") return duration_read(ability, value);
    // ForgetOnMoved$ Exile (the play-from-exile Effects of Ugin -11, Light Up the Stage, Dauthi
    // Voidwalker): tells Forge to drop a remembered object from the effect once it leaves the named
    // zone. The exile-play permission already covers a card only while it stays in exile
    // (play_permissions).
    // An object the effect's object remembers is held by identity, so it is forgotten as it moves
    // whatever the zone (CR 400.7): what a spell's protection needs of ForgetOnMoved$ Stack.
    if (key == "ForgetOnMoved")
        return (ability.effect_may_play_from_exile && value == "Exile") ||
               (ability.has_effect_replacement(Effect::Replacement::CANT_BE_COUNTERED) && value == "Stack");
    // ExileOnMoved$ <zone>: the Effect ends when its object leaves that zone. Each grant of
    // grant_cast is kept on the object's own state or by identity, and ends with it: the
    // can't-be-blocked mark and a prevention shield on the battlefield (Kappa Cannoneer, Maze of
    // Ith), an exile permission in exile, a may-cast in the graveyard (Emry).
    if (key == "ExileOnMoved") {
        if (value == "Battlefield")
            return ability.effect_static_ability == "Unblockable" ||
                   ability.has_effect_replacement(Effect::Replacement::PREVENT_COMBAT_DAMAGE);
        return value == "Exile" ? ability.effect_may_play_from_exile : value == "Graveyard" && ability.targets_in(Zone::GRAVEYARD);
    }
    // ChooseCard ChooseEach (Ajani -4): the per-type breakdown is the load-bearing ChooseEach$;
    // ControlledByPlayer$ Chooser is captured by the choose_each handler.
    if (key == "ControlledByPlayer") return !ability.choose_each.empty() && value == "Chooser";
    // Reveal$ True on a ChooseCard among public objects shows what is already public (Ajani -4); a
    // restricted search reveals its find anyway (search_reveals_card).
    if (key == "Reveal") {
        if (category == "Dig") return true;
        if (category == "ChooseCard") return param_value(text, "ChoiceZone").empty();
        return category == "ChangeZone" && !ability.change_type.empty() && ability.change_type != "Card";
    }
    // ForgetOtherRemembered$ True drops what the resolution remembered before this move: nothing,
    // at the head of a chain (Sneak Attack), or the move's own object (Tamiyo's Defined$ Remembered).
    if (key == "ForgetOtherRemembered")
        return category == "ChangeZone" && (ability.defined.is_remembered() || text.find("DB$") == std::string::npos);
    // DamageMap$ True (RepeatEach DealDamage, e.g. Price of Progress): a Forge bookkeeping flag that
    // the per-iteration damage is collected into one simultaneous damage event. Our resolution deals
    // each player's damage in the repeat loop, and state-based actions wait for the whole spell.
    if (key == "DamageMap") return category == "RepeatEach";
    // Announce$ X (Kozilek's Command): declares the X to announce while casting. The X cost is
    // already auto-detected from a ManaCost containing X (has_x_cost).
    if (key == "Announce") return value == "X";
    // Reorder$ True (Brainstorm): cards go back on top one pick at a time, so the picks are the
    // order the player chooses.
    if (key == "Reorder") return ability.origin == Zone::HAND && ability.destination == Zone::LIBRARY;
    // TriggerAmount$ (Ajani, Nacatl Avenger): how many times a reflexive ability triggers. It
    // triggers once.
    if (key == "TriggerAmount") return false;
    // RememberOriginalTokens$ True: token() remembers every token it creates, and no effect here
    // makes a token beyond the originals.
    if (key == "RememberOriginalTokens") return category == "Token";
    // Controller$ <token> (Chain Lightning's DB$ CopySpellAbility: Controller$ TargetedOrController)
    // names who controls the resolving sub-ability. The copy_spell_ability handler derives the
    // copy's controller from UnlessPayer$ TargetedOrController directly; a Play is the controller's.
    if (key == "Controller")
        return value == (category == "CopySpellAbility" ? "TargetedOrController" : category == "Play" ? "You" : "");
    // DB$ Animate | RemoveKeywords$ (Animate Dead): the Enchant keyword swap re-anchors the aura to
    // the creature put onto the battlefield with it. The reanimation + Attach chain already anchors
    // it (equipped_to), and the "unattached aura" state-based action reads that link.
    if (key == "RemoveKeywords") return category == "AnimateAll" || (category == "Animate" && value.rfind("Enchant", 0) == 0);
    if (key == "Defined" || key == "DefinedPlayer") return defined_name_read(ability, value);
    if (key == "RepeatPlayers") return !ability.repeat_players.is(ObjectSpec::UNREAD);
    // UnlessCost$ on an effect that does not run it is reported where it is read (read_unless_cost).
    if (key == "UnlessPayer") {
        if (!unless_cost_read_by(category)) return true;
        if (category == "Counter") return value == "TriggeredSourceSAController";
        return value == (category == "CopySpellAbility" ? "TargetedOrController" : "You");
    }
    // DealDamage reads only the form that pays before it deals.
    if (key == "UnlessCost") return category != "DealDamage" || ability.unless_switched;
    if (key == "UnlessSwitched") return !unless_cost_read_by(category) || category == "DestroyAll" || category == "CopySpellAbility" ||
                                        category == "DealDamage" || category == "CopyPermanent" ||
                                        category == "ImmediateTrigger";
    if (key == "UnlessResolveSubs") return category == "CopyPermanent" && value == "WhenNotPaid";
    if (key == "Chooser") return value == "You";
    if (key == "RememberObjects") {
        for (const char *name : {"Targeted", "Self", "RememberedLKI", "ChosenCard"})
            if (value.find(name) != std::string::npos) return true;
        return category == "Effect" && (value == "Remembered" || value == "TriggeredCard");
    }
    if (key == "TgtZone") {
        for (const std::string &name : split(value, ','))
            if (name != "Graveyard" && name != "Battlefield" && name != "Stack") return false;
        return true;
    }
    if (key == "ActivationZone") return ability.activation_zone != -1;
    if (key == "Activation") return activation_condition_known(value);
    if (key == "RestrictValid")
        return ability.mana_restriction.kind != ManaRestriction::NONE;
    if (key == "ConditionDefined") {
        for (const char *name : {"Targeted", "Remembered", "Imprinted", "RememberedLKI", "TriggeredCard", "ExiledWith"})
            if (value == name) return true;
        return false;
    }
    if (key == "ChoiceZone")
        return value == "Exile" || value == "Graveyard" || value == "Hand" || (value == "Library" && ability.choose_imprinted);
    if (key == "TokenOwner") {
        for (const char *name : {"You", "Targeted", "Remembered", "Promised"})
            if (value.find(name) != std::string::npos) return true;
        return false;
    }
    if (key == "ColorOrType") return value == "Color";
    if (key == "ReflectProperty") return value == "Is";
    if (key == "Produced")
        return value == "Any" || value.rfind("Combo", 0) == 0 || effects::produced_pips(value) > 0;
    if (key == "AtEOT") return category == "Animate" || category == "CopyPermanent" || (category == "Token" && value == "ExileCombat");
    if (key == "GainControl") return category == "ChangeZone" || category == "ChangeZoneAll";
    if (key == "CloneTarget") return value == "Targeted";
    return true;
}

// Does a reader honour Duration$ `value` on `ability`? Each effect has its own durations: an
// Effect's by what it grants (grant_cast).
static bool duration_read(const AbilityDef &ability, const std::string &value) {
    const std::string &category = ability.category;
    if (category == "Animate") return value == "Permanent" || value == "UntilYourNextTurn" || value == "UntilEndOfTurn";
    if (category == "ChangeZone") return value == "UntilHostLeavesPlay";
    if (category == "Clone") return value == "UntilEndOfTurn";
    if (category == "Pump") {
        const auto *pp = std::get_if<PumpParams>(&ability.params);
        return value == "UntilEndOfTurn" || (value == "UntilYourNextTurn" && pp && pp->grant_protection_from_everything);
    }
    if (category != "Effect") return false;
    if (value == "Permanent") return !ability.effect_statics.empty() || !ability.effect_floating_triggers.empty();
    if (value == "UntilTheEndOfYourNextTurn") return ability.effect_may_play_from_exile;
    return value == "UntilYourNextTurn" && (!ability.effect_floating_triggers.empty() || ability.effect_cast_with_flash);
}

// Reports what a parsed ability's reader ignores, read off its script `text` and its fields.
static void ability_form_findings(const AbilityDef &ability, const std::string &text,
                                  const std::map<std::string, std::string> &svars) {
    size_t pos = text.find('|');
    std::string key, value;
    while (next_param(text, pos, key, value))
        if (!param_form_read(ability, text, key, value))
            parse_finding("ability_param", ability.category + "." + key, ability.category + " " + key + "$ " + value);
    effect_form_findings(ability, svars);
    if (ability.amount_from_damage && !reads_trigger_damage_amount(ability))
        parse_finding("ability_param", ability.category + ".DamageAmount",
                      ability.category + " amount TriggerCount$DamageAmount");
    if (const auto *pp = std::get_if<PumpParams>(&ability.params))
        for (const std::string &kw : pp->grant_keywords)
            if (!granted_keyword_modelled(kw)) parse_finding("keyword", keyword_finding_name(kw), "granted by " + ability.category);
    for (const std::vector<std::string> *list : {&ability.animate_keywords, &ability.add_keywords})
        for (const std::string &kw : *list)
            if (!granted_keyword_modelled(kw)) parse_finding("keyword", keyword_finding_name(kw), "granted by " + ability.category);
}

// The effects whose amount is the combat damage a trigger captured when amount_from_damage is set
// (TriggerCount$DamageAmount): the handlers that read Ability::trigger_damage_amount.
static bool reads_trigger_damage_amount(const AbilityDef &ability) {
    return ability.category == "Mill" || ability.category == "DealDamage";
}

// An Effect's static is honoured only as one of the forms parse_ability_text resolves.
static void effect_form_findings(const AbilityDef &ability, const std::map<std::string, std::string> &svars) {
    if (ability.category != "Effect") return;
    const bool holds_static = !ability.effect_statics.empty();
    const std::string &name = ability.effect_static_ability;
    if (name.empty()) return;
    const auto it = svars.find(name);
    if (it == svars.end()) {
        parse_finding("svar_missing", name, "StaticAbilities$ names no SVar");
        return;
    }
    const std::string &body = it->second;
    const std::string mode = param_value(body, "Mode");
    const std::string zone = param_value(body, "AffectedZone");
    const bool may_play = param_value(body, "MayPlay") == "True";
    const bool remembered = filter_names_token(param_value(body, "Affected"), "IsRemembered");
    const bool read = (may_play && zone == "Exile") || (may_play && zone == "Graveyard" && remembered && ability.targets_in(Zone::GRAVEYARD)) ||
                      (holds_static && mode == "Continuous") || mode == "CantGainLife" || mode == "CastWithFlash" ||
                      (name == "Unblockable" && mode == "CantBlockBy" && param_value(body, "ValidAttacker") == "Card.IsRemembered");
    if (read) return;
    if (may_play)
        parse_finding("static_form", "MayPlay." + zone, "an Effect's permission to play from " + zone);
    else
        parse_finding("static_form", "Effect." + mode, body);
}

// Normalizes script category names to the internal names used throughout the engine. A category
// with no EffectKind (effect_kinds.def) would resolve as a no-op, so it is reported here.
static std::string normalize_category(std::string category, const std::string& card_name) {
    if (category == "Mana") category = "AddMana";
    EffectKind kind;
    if (!effect_kind_from_category(category, kind)) {
        std::string msg = "Unknown ability category: " + category + " (resolves as a no-op)";
        if (!card_name.empty()) msg += " (card: " + card_name + ")";
        warning(msg);
        parse_finding("category", category, "resolves as a no-op");
    }
    return category;
}

// Resolves a TargetMin$/TargetMax$ that was given as an SVar key (read back from the ability's
// script `line`) to its runtime meaning. When the SVar resolves to Count$xPaid the bound equals the X paid at
// cast/activation (CR 601.2b chooses X before targets, so x_paid is known when targets are
// selected). Setting BOTH target_min_from_xpaid and target_max_from_xpaid yields EXACTLY-X
// targeting (Candelabra of Tawnos, Hide on the Ceiling); a lone TargetMax$ X gives "up to X"
// (Kozilek's Command). Other count-SVar caps keep the "effectively unlimited" fallback already
// stored by apply_param_to_ability.
static void resolve_xpaid_target_counts(AbilityDef& ability,
                                        const std::map<std::string, std::string>& svars,
                                        const std::string& line) {
    const std::string min_key = svar_key_param(line, "TargetMin");
    const std::string max_key = svar_key_param(line, "TargetMax");
    if (!min_key.empty()) {
        auto it = svars.find(min_key);
        if (it != svars.end()) {
            if (it->second.find("xPaid") != std::string::npos)
                ability.target_min_from_xpaid = true;
            else if (it->second.find("Count$") != std::string::npos)
                // A non-xPaid count-SVar minimum (Into the Flood Maw: X = Count$PromisedGift.0.1).
                // select_target evaluates it at cast and stamps target_min; default it to 0 now so
                // cast-time legality treats it as optional rather than over-requiring a target.
                { ability.target_min_count_expr = it->second; ability.target_min = 0; }
        }
    }
    if (!max_key.empty()) {
        auto it = svars.find(max_key);
        if (it != svars.end()) {
            if (it->second.find("xPaid") != std::string::npos)
                ability.target_max_from_xpaid = true;
            else if (it->second.find("Count$") != std::string::npos)
                // A non-xPaid count-SVar cap; select_target evaluates it at cast and stamps the
                // real max (0 → the ability targets nothing and does nothing).
                ability.target_max_count_expr = it->second;
        }
    }
}

// Resolves a Pump/PumpAll NumAtt$/NumDef$ count-SVar key (e.g. "X" or "-X" → att_expr/def_expr
// "X") to its runtime Count$ expression (e.g. Count$xPaid), so the pump effect can evaluate the
// signed magnitude at resolution (Toxic Deluge's -X/-X; Eldrazi Linebreaker's +X). The sign was
// captured separately (att_sign/def_sign) by parse_pump_amount.
static void resolve_pump_exprs(AbilityDef& ability,
                               const std::map<std::string, std::string>& svars) {
    if (auto *pp = std::get_if<PumpParams>(&ability.params)) {
        resolve_svar_ref(pp->att_expr, svars);
        resolve_svar_ref(pp->def_expr, svars);
    }
}

// A non-numeric amount param (NumCards$, LifeAmount$, ...) that contains '$' is a DIRECT dynamic
// expression rather than an SVar name (Kaito, Bane of Nightmares: NumCards$
// PlayerCountRegisteredOpponents$HasPropertyLostLifeThisTurn; The Creation of Avacyn:
// ExiledWith$CardManaCost). Keep it verbatim for evaluate_amount at resolution (CR 608.2c).
static bool take_direct_amount_expr(AbilityDef &ability) {
    if (ability.amount_svar.find('$') == std::string::npos) return false;
    ability.dynamic_amount_expr = ability.amount_svar;
    ability.amount_svar = "";
    return true;
}

// An amount SVar name with no SVar body cannot be evaluated; flag it instead of silently falling
// back to the effect's default amount.
static void warn_unresolved_amount_svar(const AbilityDef &ability, const std::string &card_name) {
    std::string msg = "Unresolved amount SVar: " + ability.amount_svar;
    if (!card_name.empty()) msg += " (card: " + card_name + ")";
    warning(msg);
    parse_finding("amount_svar", ability.amount_svar, ability.category + ": the amount names no SVar");
}

// StaticEffect$ <svar>: the Mode$ Continuous body as the Animate it amounts to, on the moved cards
// (Affected$ Card.IsRemembered names them). Any other form is a finding.
static void read_static_effect(AbilityDef &ability, const std::string &svar, const std::map<std::string, std::string> &svars) {
    const auto it = svars.find(svar);
    AbilityDef effect;
    effect.category = "Animate";
    effect.animate_duration_permanent = true;
    bool read = it != svars.end() && param_value(it->second, "Mode") == "Continuous" &&
                param_value(it->second, "Affected") == "Card.IsRemembered";
    if (it != svars.end()) {
        size_t pos = 0;
        std::string key, value;
        while (next_param(it->second, pos, key, value)) {
            if (key == "AddType") {
                effect.animate_types = parse_added_types(value);
            } else if ((key == "SetPower" || key == "SetToughness") && !value.empty() && std::isdigit(static_cast<unsigned char>(value[0]))) {
                effect.animate_has_pt = true;
                script_int(value, key == "SetPower" ? effect.animate_base_power : effect.animate_base_toughness, key);
            } else if (key != "Mode" && key != "Affected") {
                read = false;
            }
        }
    }
    if (!read) {
        parse_finding("ability_param", "ChangeZoneAll.StaticEffect", "ChangeZoneAll StaticEffect$ " + svar);
        return;
    }
    ability.static_effect.push_back(effect);
}

// Resolve a Clone's Choices$ mana-value bound (Mockingbird's cmcLEY, Y = Count$CastTotalManaSpent)
// to its Count$ expression.
static void resolve_clone_bound(AbilityDef &ability, const std::map<std::string, std::string> &svars) {
    if (ability.category != "Clone") return;
    std::string op, bound;
    if (!find_cmc_bound(ability.choose_card_filter, nullptr, op, bound)) return;
    const auto it = svars.find(bound);
    if (it != svars.end()) ability.clone_cmc_expr = it->second;
}

// Resolve a DestroyAll ValidCards$ dynamic mana-value bound (Blast Zone:
// "Permanent.nonLand+cmcEQY", Y = Count$CardCounters.CHARGE; its first, for alternatives all naming
// the one SVar: Powder Keg's "Artifact.cmcEQX,Creature.cmcEQX") and an energy UnlessCost SVar into
// their runtime Count$ expressions + comparator on DestroyAllParams, so effect_destroy_all can
// gate candidates by mana value at resolution.
static void resolve_destroyall_svars(AbilityDef &ability,
                                     const std::map<std::string, std::string> &svars) {
    if (ability.category != "DestroyAll") return;
    auto &dp = effect_params<DestroyAllParams>(ability);
    std::string op, bound;
    // A pure-numeric bound is its qualifier's own and cmcLEX reads the X paid (Meltdown); any other
    // named SVar resolving to a Count$ expression routes here (Powder Keg's cmcEQX).
    if (dp.cmc_expr.empty() && find_cmc_bound(ability.valid_cards_filter, nullptr, op, bound) &&
        !(op == "LE" && bound == "X")) {
        auto it = svars.find(bound);
        if (it != svars.end()) {
            dp.cmc_expr = it->second;
        }
    }
}

// The first "cmc<OP><bound>" mana-value qualifier in a card filter (e.g. "Creature.cmcLEX+YouCtrl"
// → "LE", "X"): its two-letter comparator and its bound, the SVar name or number that follows. OP
// is tried in the order EQ, LE, GE, LT, GT, NE, or is only `only_op` when given. False when the
// filter has no such qualifier.
static bool find_cmc_bound(const FilterSpec &filter, const char *only_op, std::string &op,
                           std::string &bound) {
    const std::vector<FilterCmcBound> bounds = filter_cmc_bounds(filter);
    for (const char *cmp : {"EQ", "LE", "GE", "LT", "GT", "NE"}) {
        if (only_op && std::strcmp(cmp, only_op) != 0) continue;
        for (const FilterCmcBound &b : bounds) {
            if (b.op != cmp) continue;
            op = cmp;
            bound = b.bound;
            return true;
        }
    }
    return false;
}

// Parses a spell, activated or DB$ ability body: the category at `category_pos` (just past its
// SP$/AB$/DB$ prefix), then every `| Key$ Value` param — the sub-ability chain, modes, granted
// bodies and plain params alike — then the SVar references those params name. Its sub-abilities
// and modes share its `type`. The one ability parser behind a card's A: lines, SVar bodies,
// trigger Execute$ bodies and granted ability bodies.
static AbilityDef parse_ability_text(const std::string &text, size_t category_pos,
                                     AbilityDef::AbilityType type,
                                     const std::map<std::string, std::string> &svars,
                                     const std::string &card_name) {
    AbilityDef ability;
    ability.ability_type = type;
    size_t cat_end = text.find_first_of(" |", category_pos);
    if (cat_end == std::string::npos) cat_end = text.length();
    if (cat_end > category_pos)
        ability.category = normalize_category(text.substr(category_pos, cat_end - category_pos), card_name);

    // Earthbend (CR keyword action) inherently targets a land the controller controls; the
    // Forge scripts carry no ValidTgts$, so default it here (overridden if the script ever
    // states one explicitly).
    if (ability.category == "Earthbend") ability.valid_tgts = "Land.YouCtrl";

    size_t param_pos = text.find('|', category_pos);
    std::string key, value;
    while (next_param(text, param_pos, key, value))
        if (!apply_composite_param(ability, key, value, svars, card_name))
            apply_param_to_ability(ability, key, value, card_name);
    resolve_ability_svars(ability, text, svars, card_name);
    if (g_findings) ability_form_findings(ability, text, svars);
    return ability;
}

// Parses a SVar's content (normally a DB$ ability; an AB$ or SP$ body parses the same way, e.g.
// Guide of Souls' TrigImmediateTrig: "AB$ ImmediateTrigger | Cost$ PayEnergy<3>") into an
// ability of `ability_type`. Content with no ability prefix yields an empty ability.
static AbilityDef parse_svar_ability(const std::string &content, AbilityDef::AbilityType ability_type,
                                     const std::map<std::string, std::string> &svars,
                                     const std::string &card_name) {
    size_t prefix = content.find("DB$");
    if (prefix == std::string::npos) prefix = content.find("AB$");
    if (prefix == std::string::npos) prefix = content.find("SP$");
    if (prefix == std::string::npos) {
        AbilityDef empty;
        empty.ability_type = ability_type;
        return empty;
    }
    // All three prefixes are 3 chars + a space.
    return parse_ability_text(content, prefix + 4, ability_type, svars, card_name);
}

// The params whose value names SVars to parse as further abilities or bodies (the sub-ability
// chain, modes, granted abilities, triggers, replacement and static effects). Returns false for
// any other key, which apply_param_to_ability handles.
static bool apply_composite_param(AbilityDef &ability, const std::string &key, const std::string &value,
                                  const std::map<std::string, std::string> &svars,
                                  const std::string &card_name) {
    if (key == "SubAbility" || key == "RepeatSubAbility" || key == "VoteSubAbility") {
        // RepeatSubAbility$ (RepeatEach) / VoteSubAbility$ (Vote, Council's Judgment) resolve like
        // SubAbility$: the value names an SVar holding a DB$ ability, pushed as a sub-ability. For a
        // per-type RepeatEach (Atraxa) the RepeatSubAbility entries are the per-iteration body; count
        // them so repeat_each_types knows how many leading subs are the body vs. trailing links.
        auto it = svars.find(value);
        if (it == svars.end()) {
            parse_finding("svar_missing", value, key + "$ names no SVar");
            return true;
        }
        ability.subabilities.push_back(parse_svar_ability(it->second, ability.ability_type, svars, card_name));
        if (key == "RepeatSubAbility") ability.repeat_sub_count++;
        return true;
    }
    if ((key == "TrueSubAbility" || key == "FalseSubAbility") && ability.category == "Branch") {
        auto it = svars.find(value);
        if (it == svars.end()) {
            parse_finding("svar_missing", value, key + "$ names no SVar");
            return true;
        }
        (key == "TrueSubAbility" ? ability.branch_true : ability.branch_false) =
            static_cast<int>(ability.subabilities.size());
        ability.subabilities.push_back(parse_svar_ability(it->second, ability.ability_type, svars, card_name));
        ability.repeat_sub_count++;
        return true;
    }
    if (key == "StaticEffect" && ability.category == "ChangeZoneAll") {
        read_static_effect(ability, value, svars);
        return true;
    }
    if (key == "Choices" && ability.category != "ChooseCard" && ability.category != "Clone") {
        // Charm modal: resolve comma-separated SVar names into modes. Excludes ChooseCard, whose
        // Choices$ is a card FILTER (Atraxa: Card.ChosenType+YouOwn+IsImprinted) consumed by
        // apply_param_to_ability, not a list of modal SVars.
        for (const std::string &svar_name : split(value, ',')) {
            auto it = svars.find(svar_name);
            if (it == svars.end()) {
                parse_finding("svar_missing", svar_name, "Choices$ names no SVar");
                continue;
            }
            ability.charm_choices.push_back(parse_svar_ability(it->second, ability.ability_type, svars, card_name));
            // The mode's SpellDescription$, shown when the modes are offered.
            ability.charm_choice_descriptions.push_back(param_value(it->second, "SpellDescription"));
        }
        return true;
    }
    if (key == "CharmNum") {
        if (!parse_int_literal(value, ability.charm_num)) read_charm_num_expr(ability, value, svars);
        return true;
    }
    if (key == "MinCharmNum") {
        script_int(value, ability.charm_min_num, key);
        return true;
    }
    if (key == "CanRepeatModes") {
        ability.charm_repeat_modes = value == "True";
        return true;
    }
    if (key == "Abilities" && ability.category == "Animate") {
        // DB$ Animate | Abilities$ <svar>[,<svar>...] — the activated ability(ies) the Animate
        // grants to the target permanent (Urza's Saga: ABMana "{T}: Add {C}." / ABToken
        // "{2},{T}: Create a Construct"). Each named SVar is a self-contained AB$ ability;
        // parse it as an ACTIVATED ability and store it for the Animate handler to attach.
        for (const std::string &svar_name : split(value, ',', /*skip_empty=*/true)) {
            auto it = svars.find(svar_name);
            if (it != svars.end())
                ability.animate_granted_abilities.push_back(
                    parse_svar_ability(it->second, AbilityDef::ACTIVATED, svars, card_name));
            else
                parse_finding("svar_missing", svar_name, "Abilities$ names no SVar");
        }
        return true;
    }
    if (key == "Execute") {
        // Execute$ references an SVar containing the ability to fire (delayed triggers)
        effect_params<DelayedTriggerParams>(ability).execute_svar = value;
        auto it = svars.find(value);
        if (it != svars.end()) {
            AbilityDef exec = parse_svar_ability(it->second, ability.ability_type, svars, card_name);
            exec.from_delayed_execute = true;  // delayed_trigger() fires this one
            ability.subabilities.push_back(exec);
        } else {
            parse_finding("svar_missing", value, "Execute$ names no SVar");
        }
        return true;
    }
    if (key == "Triggers") {
        // Effect | Triggers$ <SVar>[,<SVar>...] — a transient floating triggered ability (Forth
        // Eorlingas!'s monarch trigger; Tamiyo, Seasoned Scholar's +2, whose Duration$ the
        // GrantCast handler applies to it). Each named SVar holds a trigger line (Mode$ ... |
        // Execute$ ...); parse it like a card's T: line so it carries the same trigger metadata and
        // its Execute$ effect, and store it on the Effect to be put (controller-bound) on an
        // EffectObject at resolution.
        for (const std::string &svar_name : split(value, ',', /*skip_empty=*/true)) {
            auto it = svars.find(svar_name);
            if (it != svars.end()) {
                AbilityDef trig = parse_one_trigger(it->second, svars, card_name);
                if (trig.trigger_on != 0) ability.effect_floating_triggers.push_back(trig);
                // A trigger's count is kept by its source, and an effect object has none.
                if (trig.trigger_turn_limit > 0)
                    parse_finding("trigger_param", "ActivationLimit", "on an Effect: " + it->second);
            } else {
                parse_finding("svar_missing", svar_name, "Triggers$ names no SVar");
            }
        }
        return true;
    }
    if (key == "ReplacementEffects") {
        // Effect | ReplacementEffects$ <SVar>[,<SVar>...] — one or more named replacement effects
        // the transient Effect carries, each read through the table's EFFECT rows and held for the
        // GrantCast handler to put on the EffectObject it creates.
        for (const std::string &svar_name : split(value, ',', /*skip_empty=*/true)) {
            auto it = svars.find(svar_name);
            if (it == svars.end()) {
                parse_finding("svar_missing", svar_name, "ReplacementEffects$ names no SVar");
                continue;
            }
            const std::string &body = it->second;
            if (read_replacement_rows(body, svars, ReplacementHost::EFFECT, ability.effect_replacements) == 0)
                parse_finding("replacement", "Effect:" + param_value(body, "Event"), body);
        }
        return true;
    }
    if (key == "StaticAbilities") {
        // Effect | StaticAbilities$ <name> — names the continuous static the transient effect
        // grants. The value may be a literal keyword (Unblockable) or a named SVar holding a
        // continuous static-ability line. Keep the raw value (the Unblockable path reads it), and
        // additionally resolve a named SVar to detect a MayPlay$ True grant over exiled cards
        // (Light Up the Stage, Ugin -11, Dauthi Voidwalker), which the GrantCast handler turns into
        // play-from-exile permissions: free with MayPlayWithoutManaCost$ True, lands included
        // unless Affected$ says nonLand.
        ability.effect_static_ability = value;
        auto it = svars.find(value);
        if (it != svars.end() && param_value(it->second, "MayPlay") == "True" &&
            param_value(it->second, "AffectedZone") == "Exile") {
            ability.effect_may_play_from_exile = true;
            ability.effect_may_play_free =
                param_value(it->second, "MayPlayWithoutManaCost") == "True";
            ability.effect_may_play_lands =
                !filter_names_token(param_value(it->second, "Affected"), "nonLand");
        }
        return true;
    }
    return false;
}

// Resolves the SVar references an ability's params named (amounts, counts, bounds, conditions and
// the statics an Effect grants) into the runtime expressions its effect evaluates. `text` is the
// ability's own script text.
static void resolve_ability_svars(AbilityDef &ability, const std::string &text,
                                  const std::map<std::string, std::string> &svars,
                                  const std::string &card_name) {
    resolve_effect_static_svars(ability, text, svars);
    std::string op, bound;  // a filter's cmc<OP><bound> qualifier (find_cmc_bound)
    // Fatal Push pattern: ConditionPresent "Creature.cmcLE<SVar>" references an SVar
    // (X = Count$Revolt.4.2) for the cmc threshold but sets no Amount/NumDmg, so
    // amount_svar would be empty and the revolt-scaled threshold never resolves.
    // Wire the referenced SVar into amount_svar so resolve_amount_svar resolves it into
    // dynamic_amount_expr (evaluated at resolution by effects::destroy).
    if (ability.amount_svar.empty() && find_cmc_bound(ability.condition_present, "LE", op, bound) &&
        svars.find(bound) != svars.end())
        ability.amount_svar = bound;
    resolve_amount_svar(ability, svars, card_name);
    if (auto *dp = std::get_if<DamageParams>(&ability.params)) {
        const auto it = svars.find(dp->divided_expr);
        if (it != svars.end()) {
            const std::string compared = compare_of_svars(it->second, svars);
            dp->divided_expr = compared.empty() ? it->second : compared;
        }
    }
    // Resolve an activated-ability ReduceCost$ SVar reference (Eiganjo's Channel:
    // ReduceCost$ X, X = Count$Valid Creature.Legendary+YouCtrl) into its runtime Count$
    // expression. A literal integer (e.g. "1") is kept verbatim; a single SVar key is
    // expanded to its Count$/dynamic expression for evaluation at activation time. The
    // generic mana portion is reduced by the resolved amount (CR 601.2f).
    if (!ability.reduce_cost_expr.empty() &&
        !std::isdigit(static_cast<unsigned char>(ability.reduce_cost_expr[0])))
        resolve_svar_ref(ability.reduce_cost_expr, svars);
    // Aether Vial pattern: a ChangeType search filter whose mana-value bound is dynamic,
    // e.g. "Creature.cmcEQX+YouCtrl" with SVar:X:Count$CardCounters.CHARGE. Resolve the
    // "cmcEQ<svar>"/"cmcLE<svar>" SVar reference to its runtime Count$ expression and stash
    // it (with the comparator) so the ChangeZone search can gate hand cards by mana value
    // == the source's charge-counter count at resolution time.
    if (ability.change_type_cmc_expr.empty() && find_cmc_bound(ability.change_type, nullptr, op, bound)) {
        auto it = svars.find(bound);
        if (it != svars.end()) {
            ability.change_type_cmc_expr = it->second;
        }
    }
    // DestroyAll with a dynamic mana-value bound and/or an energy unless-cost (Wrath of the
    // Skies, Blast Zone): resolve the "cmc<op><SVar>" threshold from the ValidCards$ filter and
    // the PayEnergy<SVar> amount into their runtime Count$ expressions.
    resolve_destroyall_svars(ability, svars);
    resolve_clone_bound(ability, svars);
    resolve_condition_svars(ability, svars);
    // Resolve a Pump NumAtt$/NumDef$ given as a count-SVar (Toxic Deluge: -X/-X → Count$xPaid;
    // Eldrazi Linebreaker: +X, X = Count$Valid Eldrazi.YouCtrl) to its runtime Count$ expression,
    // and a TargetMin$/TargetMax$ SVar to its exactly-X / up-to-X meaning (Candelabra, Hide on
    // the Ceiling, Kozilek's Command).
    resolve_pump_exprs(ability, svars);
    resolve_xpaid_target_counts(ability, svars, text);
    // Resolve AB$ Animate Power$/Toughness$ SVar tokens (Karn: Power$ X, X =
    // Targeted$CardManaCost) into their runtime dynamic_amount expression, evaluated against
    // the animate target at resolution. A token that is not an SVar key is left as no dynamic
    // expr (the numeric base, parsed by apply_param_to_ability, stands).
    if (ability.category == "Animate" || ability.category == "AnimateAll") {
        for (int which = 0; which < 2; which++) {
            const std::string tok = svar_key_param(text, which == 0 ? "Power" : "Toughness");
            std::string &expr = which == 0 ? ability.animate_power_expr : ability.animate_toughness_expr;
            if (tok.empty()) continue;
            auto it = svars.find(tok);
            if (it != svars.end()) expr = it->second;
        }
    }
    // Resolve dig_num_expr SVar reference (e.g. "X" → "Count$Devotion.Blue")
    resolve_svar_ref(ability.dig_num_expr, svars);
    // ChooseNumber Max$ and a dynamic CounterNum$ both stash a raw SVar token (Wrath of the
    // Skies: Max$ Max → Count$YourCountersEnergy; CounterNum$ X → Count$xPaid). Resolve those
    // SVar references to their runtime Count$ expressions so the effect can evaluate them at
    // resolution.
    if (ability.category == "ChooseNumber") resolve_svar_ref(ability.dynamic_amount_expr, svars);
    resolve_svar_ref(ability.repeat_check_svar, svars);
    if (ability.category == "Branch") resolve_additive_svar(ability.repeat_check_svar, svars, ability.branch_terms);
    resolve_svar_ref(ability.unless_energy_expr, svars);
    if (auto *cp = std::get_if<CounterParams>(&ability.params)) resolve_svar_ref(cp->count_expr, svars);
    // TokenPower$/TokenToughness$ given as an SVar token (Skyclave Apparition: "X" →
    // Remembered$CardManaCost): resolve the reference to its runtime expression so the Token
    // effect can size the created token's P/T at creation time.
    if (auto *tkp = std::get_if<TokenParams>(&ability.params)) {
        resolve_svar_ref(tkp->power_expr, svars);
        resolve_svar_ref(tkp->toughness_expr, svars);
    }
    // Resolve a cmcLE<SVar> threshold inside ChangeValid$ (Birthing Ritual: "Creature.cmcLEX")
    // into dynamic_amount_expr, evaluated by the Dig effect at resolution.
    if (ability.dynamic_amount_expr.empty() && find_cmc_bound(ability.change_valid, "LE", op, bound)) {
        auto it = svars.find(bound);
        if (it != svars.end()) ability.dynamic_amount_expr = it->second;
    }
}

// Resolves the statics an Effect's StaticAbilities$ SVar names into what the GrantCast handler
// registers: an emblem's permanent continuous static, a CantGainLife scope, a CastWithFlash
// permission.
static void resolve_effect_static_svars(AbilityDef &ability, const std::string &text,
                                        const std::map<std::string, std::string> &svars) {
    if (ability.category != "Effect" || ability.effect_static_ability.empty()) return;
    auto it = svars.find(ability.effect_static_ability);
    if (it == svars.end()) return;
    const std::string &body = it->second;
    // A continuous static the Effect's object holds: an emblem's (Kaito's "[+1]: You get an emblem
    // with 'Ninjas you control get +1/+1.'"; Tamiyo, Seasoned Scholar's ultimate), or one for the
    // Effect's duration (Sundering Eruption's "Creatures without flying can't block this turn.").
    // Resolve the named SVar into a StaticAbility on the ability for the GrantCast handler. A play
    // permission over cards the Effect remembers or in exile is no such static: its grant is typed
    // (Light Up the Stage, Emry), kept per card.
    const bool may_play = param_value(body, "MayPlay") == "True";
    const bool typed_grant = may_play && (param_value(body, "AffectedZone") == "Exile" ||
                                          filter_names_token(param_value(body, "Affected"), "IsRemembered"));
    if (param_value(body, "Mode") == "Continuous" && !typed_grant) {
        StaticAbility est = parse_one_static_ability(body, svars, "Continuous");
        if (!est.category.empty()) ability.effect_statics.push_back(est);
    }
    // StaticAbilities$ <SVar(Mode$ CantGainLife | ValidPlayer$ ...)> — a turn-long life-gain
    // prohibition (CR 119.x, Roiling Vortex's {R}: "Your opponents can't gain life this turn.").
    // Classify its ValidPlayer scope relative to the effect's controller so the GrantCast
    // handler registers the right player(s).
    if (body.find("CantGainLife") != std::string::npos) {
        if (body.find("ValidPlayer$ Player.Opponent") != std::string::npos ||
            body.find("ValidPlayer$ Opponent") != std::string::npos)
            ability.effect_cant_gain_life = AbilityDef::CantGainLifeScope::OPPONENTS;
        else if (body.find("ValidPlayer$ You") != std::string::npos)
            ability.effect_cant_gain_life = AbilityDef::CantGainLifeScope::YOU;
        else
            ability.effect_cant_gain_life = AbilityDef::CantGainLifeScope::ALL;
    }
    // StaticAbilities$ <SVar(Mode$ CastWithFlash | ValidCard$ <filter> | Caster$ You)> (Teferi,
    // Time Raveler's +1): a cast-timing PERMISSION — the controller may cast matching (sorcery)
    // spells as though they had flash for the effect's Duration. The GrantCast handler records a
    // cur_game.resolved_effects.cast_with_flash_permissions entry for the effect's Duration
    // (duration_until_your_next_turn).
    if (body.find("CastWithFlash") != std::string::npos) {
        ability.effect_cast_with_flash = true;
        ability.effect_cast_with_flash_filter = param_value(body, "ValidCard");
    }
}

// Resolves a non-numeric amount param (NumCards$, NumDmg$, LifeAmount$, ...) that named an SVar:
// a direct dynamic expression is kept as is; otherwise the SVar body becomes the combat-damage
// amount, a conditional amount (Flow State), a delirium scale (Unholy Heat), or a runtime
// expression the evaluator recognises (svar_expr_recognized), evaluated at activation/resolution;
// any other body is an amount_expr finding.
static void resolve_amount_svar(AbilityDef &ability, const std::map<std::string, std::string> &svars,
                                const std::string &card_name) {
    if (ability.amount_svar.empty() || take_direct_amount_expr(ability)) return;
    auto it = svars.find(ability.amount_svar);
    if (it == svars.end()) warn_unresolved_amount_svar(ability, card_name);
    ability.amount_svar = "";
    if (it == svars.end()) return;
    const std::string &sv = it->second;
    // TriggerCount$DamageAmount → use combat damage trigger's damage amount at runtime
    if (sv == "TriggerCount$DamageAmount") {
        ability.amount_from_damage = true;
        return;
    }
    if (resolve_conditional_amount(ability, sv, svars)) return;
    ability.dynamic_amount_expr = compare_of_svars(sv, svars);
    if (!ability.dynamic_amount_expr.empty()) return;
    // Delirium-conditional value. Two equivalent Forge spellings, both
    // meaning "<yes> if the caster has delirium, else <no>":
    //   Count$Delirium.<yes>.<no>           (compact form, e.g. Unholy Heat)
    //   Count$Compare Y GE4.<yes>.<no>      (explicit GE form)
    size_t scale_pos = delirium_scale_pos(sv);
    if (scale_pos != std::string::npos) {
        std::string rest = sv.substr(scale_pos);
        size_t d1 = rest.find('.');
        if (d1 == std::string::npos) return;
        size_t d2 = rest.find('.', d1 + 1);
        if (d2 == std::string::npos) return;
        // Literal amounts on both branches; any other branch is read as an expression below.
        int if_delirium = 0, otherwise = 0;
        if (parse_int_literal(rest.substr(d1 + 1, d2 - d1 - 1), if_delirium) &&
            parse_int_literal(rest.substr(d2 + 1), otherwise)) {
            ability.amount = static_cast<size_t>(otherwise);
            DamageParams &dp = effect_params<DamageParams>(ability);
            dp.delirium_amount = static_cast<size_t>(if_delirium);
            dp.is_delirium_scale = true;
            return;
        }
    }
    const std::string expanded = expand_svar_head(sv, svars);
    if (svar_expr_recognized(expanded)) {
        ability.dynamic_amount_expr = expanded;
        return;
    }
    parse_finding("amount_expr", expanded.substr(0, expanded.find(' ')),
                  ability.category + ": " + it->first + " = " + sv +
                      " is not kept for runtime: the amount falls back to its default");
}

// Where the ".<yes>.<no>" tail of a delirium-conditional amount starts in `sv`: right after
// "Count$Delirium", or after the "GE<n>" compare of the explicit "Count$Compare <var> GE<n>." form
// (a <var> that is an SVar$ chain is resolve_conditional_amount's). npos for any other amount —
// a "GE" elsewhere in the string (Count$CardCounters.CHARGE, a cmcGE4 filter) is not this form.
static size_t delirium_scale_pos(const std::string &sv) {
    static const std::string kDelirium = "Count$Delirium";
    static const std::string kCompare = "Count$Compare ";
    if (sv.rfind(kDelirium, 0) == 0) return kDelirium.size();
    if (sv.rfind(kCompare, 0) != 0) return std::string::npos;
    size_t sp = sv.find(' ', kCompare.size());
    if (sp == std::string::npos || sv.compare(sp + 1, 2, "GE") != 0) return std::string::npos;
    return sp + 3;
}

// The generalized conditional amount (Flow State): "Count$Compare <Var> <op><n>.<t>.<f>" where
// <Var> is an SVar that resolves to a sum of (capped) runtime counts. The effective amount is <t>
// when the summed counts satisfy the compare, else <f>. Distinguished from the delirium GE form by
// <Var> being a nested SVar$ chain (e.g. SVar$Z1/Plus.Z2) rather than a direct Count$ expression.
// Returns true when `sv` is such an amount (now set on `ability`).
static bool resolve_conditional_amount(AbilityDef &ability, const std::string &sv,
                                       const std::map<std::string, std::string> &svars) {
    if (sv.rfind("Count$Compare ", 0) != 0) return false;
    std::string rest = sv.substr(14);  // "Y GE2.2.1"
    size_t sp = rest.find(' ');
    if (sp == std::string::npos) return false;
    std::string var = rest.substr(0, sp);    // "Y"
    std::string tail = rest.substr(sp + 1);  // "GE2.2.1"
    auto vit = svars.find(var);
    if (vit == svars.end() || vit->second.rfind("SVar$", 0) != 0) return false;
    size_t d2 = tail.rfind('.');
    size_t d1 = (d2 == std::string::npos || d2 == 0) ? std::string::npos : tail.rfind('.', d2 - 1);
    if (d1 == std::string::npos) return false;
    int if_true = 0, otherwise = 0;
    if (!parse_int_literal(tail.substr(d1 + 1, d2 - d1 - 1), if_true) ||
        !parse_int_literal(tail.substr(d2 + 1), otherwise))
        return false;
    std::vector<std::string> terms;
    resolve_additive_svar(vit->second, svars, terms);
    if (terms.empty()) return false;
    ability.cond_amount_active = true;
    ability.cond_amount_exprs = terms;
    ability.cond_amount_compare = tail.substr(0, d1);  // "GE2"
    ability.cond_amount_if_true = static_cast<size_t>(if_true);
    ability.amount = static_cast<size_t>(otherwise);
    return true;
}

// "Count$Compare <SVar> <op><n>.<then>.<else>" (Shatterskull Smashing: Count$Compare X LT6.X.Z;
// Molten Collapse's CharmNum$: Count$Compare Y GE1.2.1) as the expression the evaluator reads,
// each SVar's body in place and each other branch (a literal number) as it is. "" for any other body.
static std::string compare_expression(const std::string &sv, const std::map<std::string, std::string> &svars) {
    const std::string head = "Count$Compare ";
    if (sv.rfind(head, 0) != 0) return "";
    const size_t space = sv.find(' ', head.size());
    if (space == std::string::npos) return "";
    const std::vector<std::string> tail = split(sv.substr(space + 1), '.');
    if (tail.size() != 3) return "";
    return head + svar_or_literal(svars, sv.substr(head.size(), space - head.size())) + ";" + tail[0] + ";" +
           svar_or_literal(svars, tail[1]) + ";" + svar_or_literal(svars, tail[2]);
}

// compare_expression for a Count$Compare with SVars on both its branches; "" for any other body:
// numbers on the branches of an amount are resolve_conditional_amount's or delirium's.
static std::string compare_of_svars(const std::string &sv, const std::map<std::string, std::string> &svars) {
    const std::string expr = compare_expression(sv, svars);
    if (expr.empty()) return "";
    const std::vector<std::string> tail = split(sv.substr(sv.find(' ', std::strlen("Count$Compare ")) + 1), '.');
    return svars.find(tail[1]) != svars.end() && svars.find(tail[2]) != svars.end() ? expr : "";
}

// A CharmNum$ that is no literal number: a Count$Compare written in place or an SVar's name, kept
// as the expression charm_max_picks evaluates as the modes are chosen. One the evaluator cannot
// read is a finding, and the ability keeps CharmNum$'s default of one mode.
static void read_charm_num_expr(AbilityDef &ability, const std::string &value,
                                const std::map<std::string, std::string> &svars) {
    const std::string expr =
        value.rfind("Count$Compare ", 0) == 0 ? compare_expression(value, svars) : svar_or_literal(svars, value);
    if (expr.empty() || !svar_expr_recognized(expr)) {
        parse_finding("ability_param", ability.category + ".CharmNum", "CharmNum$ " + value);
        return;
    }
    ability.charm_num_expr = expr;
}

// Resolves a ConditionCheckSVar$ reference (Veil of Summer's SP$ Draw: "X" →
// "Count$ThisTurnCast_Card.OppCtrl+Blue,Card.OppCtrl+Black"; Thassa's Oracle) to its Count$
// expression, defaults a bare ConditionCheckSVar's comparator to Forge's GE1 (the value must be
// >= 1), and resolves a ConditionSVarCompare$ whose right-hand side is an SVar (e.g. "LEX" where
// X = "Count$Devotion.Blue").
static void resolve_condition_svars(AbilityDef &ability,
                                    const std::map<std::string, std::string> &svars) {
    if (!ability.condition_check_svar.empty()) {
        resolve_svar_ref(ability.condition_check_svar, svars);
        if (ability.condition_svar_compare.empty()) ability.condition_svar_compare = "GE1";
    }
    if (ability.condition_svar_compare.size() >= 3) {
        std::string rhs_str = ability.condition_svar_compare.substr(2);
        // If RHS is not a pure integer, it might be an SVar reference
        if (!rhs_str.empty() && !std::isdigit(static_cast<unsigned char>(rhs_str[0])) && rhs_str[0] != '-') {
            auto it = svars.find(rhs_str);
            if (it != svars.end()) {
                ability.condition_compare_svar_expr = it->second;
                ability.condition_svar_compare = ability.condition_svar_compare.substr(0, 2);  // keep just "LE"
            }
        }
    }
}

// Public entry: parse one activated/spell ability body (the resolved RHS of an SVar, e.g.
// "AB$ Mana | Cost$ T | Produced$ C") into an Ability, honouring the full Forge ability
// grammar via parse_svar_ability. Used to materialize an AddAbility$ static's granted
// ability (Petrified Hamlet). No SVar table is available at the grant site, so an empty map
// is passed; the granted bodies in use are self-contained (no SVar references).
const AbilityDef *parse_ability_body(const std::string &body, AbilityDef::AbilityType type) {
    std::string key = "body:" + std::to_string(static_cast<int>(type)) + ":" + body;
    return keyed_ability_def(key, [&body, type] {
        static const std::map<std::string, std::string> kNoSvars;
        return parse_svar_ability(body, type, kNoSvars, "");
    });
}

const AbilityDef *parse_granted_trigger(const std::string &trigger_line,
                                        const std::string &svar_name,
                                        const std::string &svar_body) {
    std::string key = "granted_trigger:" + trigger_line + "\n" + svar_name + "\n" + svar_body;
    return keyed_ability_def(key, [&] {
        // Build the minimal svars table the trigger's Execute$ resolves against (its named execute
        // SVar), then run the shared trigger parser — so the granted trigger honours the full trigger
        // grammar (Mode$/Phase$/ValidPlayer$/Execute$ + the DB$ effect body) exactly as a printed T:.
        std::map<std::string, std::string> svars;
        if (!svar_name.empty()) svars[svar_name] = svar_body;
        AbilityDef d = parse_one_trigger(trigger_line, svars, "");
        d.ability_type = AbilityDef::TRIGGERED;
        return d;
    });
}

// Resolves an additive SVar chain (e.g. "SVar$Z1/Plus.Z2") into the list of
// runtime Count$ expressions to be summed at resolution. Each "SVar$<name>"
// token is looked up in `svars`; if its value is itself an SVar$ chain it is
// resolved recursively, otherwise the raw Count$ expression is collected as a
// term. A non-SVar$ expression is returned as a single term. Used for the
// conditional take-count of Flow State (Y = Z1 + Z2, each a capped yard count).
static void resolve_additive_svar(const std::string& expr, const std::map<std::string, std::string>& svars,
                                  std::vector<std::string>& terms) {
    // A leaf runtime expression (not an SVar$ reference) is collected as one term.
    if (expr.rfind("SVar$", 0) != 0) {
        terms.push_back(expr);
        return;
    }
    // Head term: the name between "SVar$" and the first '/' (or end of string).
    size_t head_end = expr.find('/', 5);
    std::string head = (head_end == std::string::npos) ? expr.substr(5) : expr.substr(5, head_end - 5);
    auto hit = svars.find(head);
    if (hit != svars.end()) resolve_additive_svar(hit->second, svars, terms);
    // Each subsequent "/Plus.<name>" segment adds another (bare) SVar term.
    size_t plus = (head_end == std::string::npos) ? std::string::npos : expr.find("/Plus.", head_end);
    while (plus != std::string::npos) {
        size_t name_start = plus + 6;  // skip "/Plus."
        size_t name_end = expr.find('/', name_start);
        std::string name = (name_end == std::string::npos) ? expr.substr(name_start)
                                                           : expr.substr(name_start, name_end - name_start);
        auto it = svars.find(name);
        if (it != svars.end()) resolve_additive_svar(it->second, svars, terms);
        plus = (name_end == std::string::npos) ? std::string::npos : expr.find("/Plus.", name_end);
    }
}

// Parses a card's (or token's) A: lines: "SP$ <category> | ..." is a spell ability, "AB$ <category>
// | ..." an activated ability (whichever prefix comes first names it). A line with neither, or with
// no category, is skipped.
static std::vector<AbilityDef> parse_abilities(const std::vector<std::string> &lines,
                                               const std::map<std::string, std::string> &svars,
                                               const std::string &card_name) {
    std::vector<AbilityDef> ret_val;
    for (const auto &line : lines) {
        size_t sp_pos = line.find("SP$");
        size_t ab_pos = line.find("AB$");
        if (sp_pos == std::string::npos && ab_pos == std::string::npos) continue;
        bool is_spell = sp_pos != std::string::npos && (ab_pos == std::string::npos || sp_pos < ab_pos);
        size_t pos = (is_spell ? sp_pos : ab_pos) + 4;  // skip "SP$ " / "AB$ "
        if (pos >= line.length()) continue;
        size_t category_end = line.find_first_of(" |", pos);
        if (category_end == std::string::npos) category_end = line.length();
        if (category_end <= pos) continue;
        const FindingLine finding_line("A:" + line);
        ret_val.push_back(parse_ability_text(
            line, pos, is_spell ? AbilityDef::SPELL : AbilityDef::ACTIVATED, svars, card_name));
        ret_val.back().script_line = "A:" + line;
    }
    return ret_val;
}

// Parses a single T: trigger line and its Execute$ SVar into a triggered Ability.
// Returns a default Ability with trigger_on == 0 if the trigger is unrecognised.
static AbilityDef parse_one_trigger(const std::string &line, const std::map<std::string, std::string> &svars,
                                 const std::string& card_name) {
    // The Execute$ SVar supplies the effect; the trigger metadata parsed from the T: line below is
    // written directly onto it, so no trigger field has to be carried over by hand.
    AbilityDef ability;
    const std::string execute = param_value(line, "Execute");
    auto exec_it = svars.find(execute);
    if (exec_it == svars.end())
        parse_finding("svar_missing", execute, execute.empty() ? "the trigger has no Execute$" : "Execute$ names no SVar");
    if (exec_it != svars.end()) {
        // Check for Sylvan Library pattern: ChooseCard with DrawnThisTurn
        if (exec_it->second.find("ChooseCard") != std::string::npos &&
            exec_it->second.find("DrawnThisTurn") != std::string::npos)
            ability.category = "SylvanLibrary";
        else
            ability = parse_svar_ability(exec_it->second, AbilityDef::TRIGGERED, svars, card_name);
    }
    ability.ability_type = AbilityDef::TRIGGERED;
    const TriggerLine t = read_trigger_line(line, svars, ability);
    ability.trigger_mode = t.mode;
    const bool mode_bound = bind_trigger_line(t, ability);
    if (mode_bound) trigger_form_findings(line, t);
    // It resolves inside the trigger scan, which can't suspend: no card's body asks anything.
    if (t.is_static && (t.optional || (!ability.valid_tgts.empty() && ability.valid_tgts != "N_A")))
        parse_finding("trigger_form", t.mode + ".Static", "a Static$ True ability that asks is blocking");
    if (!mode_bound)
        parse_finding("trigger_mode", t.mode, "no event binding: the trigger is dropped");
    else if (ability.trigger_on == 0 && !ability.trigger_state_condition)
        parse_finding("trigger_form", t.mode, "this form of the mode binds no event: the trigger is dropped");
    return ability;
}

// Reads a trigger line's params. Filters and gates that need no event binding are written straight
// onto `ability`; the facts the event binding depends on are returned.
static TriggerLine read_trigger_line(const std::string &line,
                                     const std::map<std::string, std::string> &svars,
                                     AbilityDef &ability) {
    TriggerLine t;
    size_t param_pos = 0;
    std::string key, value;
    while (next_param(line, param_pos, key, value)) {
        if (key == "Mode") {
            t.mode = value;
        } else if (key == "ValidSource") {
            // Mode$ BecomesTarget | ValidSource$ Spell.OppCtrl — the targeting object must be a
            // SPELL (not an ability) controlled by an opponent of the source's controller.
            if (value.rfind("Spell", 0) == 0) t.source_is_spell = true;
            if (value.find("OppCtrl") != std::string::npos) t.source_opp_ctrl = true;
            // Mode$ DamageAll | ValidSource$ Creature.YouCtrl — the damaging creature must be one
            // this trigger's controller controls (Forth Eorlingas!'s floating monarch trigger).
            if (filter_has_head(value, "Creature") && filter_names_token(value, "YouCtrl"))
                t.source_creature_youctrl = true;
        } else if (key == "ValidTarget") {
            // ValidTarget$ Card.Self — the permanent that became a target must be this source.
            if (value == "Card.Self") t.target_self = true;
            // ValidTarget$ Opponent — the damaged player must be an opponent of the trigger's
            // controller (Questing Beast's "deals combat damage to an opponent").
            if (value == "Opponent") t.target_opponent = true;
        } else if (key == "Activator") {
            // Mode$ TapsForMana | Activator$ You — only the source controller tapping a
            // permanent for mana fires this ("whenever YOU tap ...").
            if (value == "You") t.player_is_you = true;
        } else if (key == "Static") {
            // Static$ True: the ability never uses the stack. It resolves as the trigger scan finds
            // it (fire_trigger), a TapsForMana one inside the mana system (CR 605.1a).
            if (value == "True")
                t.is_static = true;
            else
                parse_finding("trigger_param", key, t.mode + " " + key + "$ " + value);
        } else if (key == "AttackingPlayer") {
            // Mode$ AttackersDeclared | AttackingPlayer$ You — the trigger fires only when
            // the player who declared attackers is this ability's controller ("whenever you attack").
            if (value == "You") t.attacking_player_is_you = true;
        } else if (key == "Phase") {
            // A Phase trigger may list several phases comma-separated (Carpet of Flowers:
            // Phase$ Main1,Main2 — "at the beginning of each of your main phases").
            t.phases = split(value, ',');
        } else if (key == "TriggerZones") {
            // The zone(s) the source must be in for this triggered ability to function
            // (CR 113.6 / 603.6). Arclight Phoenix's combat trigger functions from the
            // graveyard, so the trigger scan must look at graveyard cards, not just the
            // battlefield.
            if (value.find("Graveyard") != std::string::npos) t.from_graveyard = true;
            // Command: a trigger an Effect carries (Triggers$), registered as a floating trigger.
            for (const std::string &zone : split(value, ','))
                if (zone != "Battlefield" && zone != "Graveyard" && zone != "Command")
                    parse_finding("trigger_zone", "TriggerZones:" + zone, "the ability functions only on the battlefield or in a graveyard");
        } else if (key == "ValidPlayer" || key == "ValidActivatingPlayer") {
            if (value == "You") t.player_is_you = true;
            // ValidActivatingPlayer$ Opponent (Lavinia, Azorius Renegade): the trigger fires only
            // when an OPPONENT of the source's controller is the acting player.
            if (value == "Opponent") ability.trigger_valid_player_is_opponent = true;
        } else if (key == "ValidSA") {
            read_mana_spent_filter(value, ability);
            if (value == "Spell.ManaFromCard.StrictlySelf") ability.trigger_mana_from_self = true;
            if (value.find("YouCtrl") != std::string::npos) t.player_is_you = true;
        } else if (key == "Origin") {
            t.origin = trigger_zone_filter(value);
        } else if (key == "Destination") {
            t.destination = trigger_zone_filter(value);
        } else if (key == "ValidCard" || key == "ValidCards") {
            read_trigger_valid_card(value, svars, t, ability);
        } else if (key == "OptionalDecider") {
            // Any named decider ("You" / "TriggeredCardController" / "Controller") makes the
            // whole triggered ability optional ("you may ...") for that player — the controller
            // of the source, which is who the engine prompts in every supported case.
            if (value.find("You") != std::string::npos ||
                value.find("Controller") != std::string::npos)
                t.optional = true;
        } else if (key == "ResolvedLimit") {
            // ResolvedLimit$ N: the ability resolves at most N times each turn for this source
            // (Carpet of Flowers' "if you haven't added mana with this ability this turn").
            if (value.empty() || value[0] == '-' || !parse_int_literal(value, t.resolved_limit))
                parse_finding("trigger_param", key, t.mode + " " + key + "$ " + value);
        } else if (key == "ActivationLimit") {
            // ActivationLimit$ N: "this ability triggers only N times each turn", for this source.
            if (value.empty() || value[0] == '-' || !parse_int_literal(value, t.turn_limit))
                parse_finding("trigger_param", key, t.mode + " " + key + "$ " + value);
        } else if (key == "NoResolvingCheck") {
            // NoResolvingCheck$ True: the trigger's condition is checked when the trigger event
            // occurs and not again at resolution (Moonshadow's "while" condition, part of the
            // trigger event rather than an intervening "if").
            if (value == "True")
                t.no_resolving_check = true;
            else
                parse_finding("trigger_param", key, t.mode + " " + key + "$ " + value);
        } else if (key == "FirstCardInDrawStep") {
            if (value == "False") t.exclude_first_draw_step = true;
        } else if (key == "Number") {
            // Number$ N on a Mode$ Drawn trigger (Tamiyo, Inquisitive Student: "your THIRD card
            // in a turn"). Fire only on the Nth card the player draws this turn.
            int nth = 0;
            if (!value.empty() && isdigit((unsigned char)value[0]) && script_int(value, nth, key))
                t.draw_number_eq = static_cast<size_t>(nth);
        } else if (key == "Attacked") {
            // Attacked$ You,Planeswalker.YouCtrl (Tamiyo, Seasoned Scholar's +2 trigger): in a
            // two-player game an opponent's attacker can only be attacking the trigger's
            // controller or a planeswalker they control (CR 508.1), so it needs no gate.
        } else if (key == "CombatDamage") {
            if (value == "True") t.combat_damage_only = true;
        } else if (key == "ActivatorThisTurnCast") {
            int cast_count = 0;
            if (value.rfind("EQ", 0) == 0 && script_int(value.substr(2), cast_count, key))
                t.cast_count_eq = static_cast<size_t>(cast_count);
        } else if (key == "IsPresent") {
            // Intervening-if (603.4): "..., if you control a <thing>, ...". Checked both
            // when the trigger would go on the stack and again on resolution.
            t.condition_present = value;
            t.intervening_if = true;
        } else if (key == "PresentCompare") {
            t.condition_compare = value;  // e.g. "GE2"; empty defaults to ">= 1"
        } else if (key == "Revolt") {
            // Revolt$ True: the intervening-if (603.4) "if a permanent you controlled left the
            // battlefield this turn", on the player flag Count$Revolt reads.
            if (value == "True") {
                t.condition_present = "Count$Revolt.1.0";
                t.intervening_if = true;
            } else {
                parse_finding("trigger_param", key, t.mode + " " + key + "$ " + value);
            }
        } else if (key == "CheckSVar") {
            auto it = svars.find(value);
            const std::string svdef = (it != svars.end()) ? it->second : std::string();
            if (svdef.rfind("Number$", 0) == 0) {
                // Per-permanent stored-SVar gate (CheckSVar$ NAME, where SVar:NAME:Number$0 is a
                // scratch int latched by DB$ StoreSVar). Read the SOURCE permanent's
                // stored_svars[name] at trigger time AND resolution, NOT a board-presence count.
                ability.stored_svar_gate_name = value;
            } else {
                // Intervening-if (603.4) gated on an SVar count rather than a board presence,
                // e.g. Ocelot Pride's "if you gained life this turn" (CheckSVar$ YouLifeGained →
                // Count$LifeYouGainedThisTurn). Resolve the SVar to its Count$ expression and store
                // it as the intervening-if condition so the whole trigger fizzles when false.
                // CastSA> names the spell that cast the source: the expression reads the source's
                // record of it (Vibrance: CastSA>Count$Adamant_2.Red.2.0).
                static const std::string kCastSa = "CastSA>";
                const std::string expr = (it != svars.end()) ? it->second : value;
                const bool of_cast = expr.rfind(kCastSa, 0) == 0;
                t.condition_present = of_cast ? expr.substr(kCastSa.size()) : expr;
                if (of_cast && !svar_expr_recognized(t.condition_present))
                    parse_finding("svar_expr", key, value);
                t.intervening_if = true;
            }
        } else if (key == "SVarCompare") {
            // SVarCompare follows CheckSVar on the line; route it to whichever gate CheckSVar set up.
            if (!ability.stored_svar_gate_name.empty())
                ability.stored_svar_gate_compare = value;  // per-permanent stored-SVar latch compare
            else
                read_svar_compare(value, svars, t);  // explicit compare for the CheckSVar count gate
        } else if (!trigger_param_assumed(key, value)) {
            parse_finding("trigger_param", key, t.mode + " " + key + "$ " + value);
        }
    }
    return t;
}

// A trigger's SVarCompare$: a comparator with its integer, or (Sand Scout's GTX) with an SVar on its
// right-hand side, kept as that SVar's expression.
static void read_svar_compare(const std::string &value, const std::map<std::string, std::string> &svars,
                              TriggerLine &t) {
    t.condition_compare = value;
    if (value.size() < 3) return;
    auto rhs = svars.find(value.substr(2));
    if (rhs == svars.end()) return;
    t.condition_compare = value.substr(0, 2);
    t.condition_compare_expr = rhs->second;
}

// The zone a ChangesZone trigger's Origin$/Destination$ names (-1 = any zone).
static int trigger_zone_filter(const std::string &value) {
    Zone::ZoneValue zone;
    if (Zone::from_script_name(value, zone)) return zone;
    if (value != "Any") parse_finding("trigger_zone", "ChangesZone:" + value, "read as any zone");
    return -1;
}

// SpellCast trigger ValidSA$ Spell.ManaSpent <op><n> (Roiling Vortex: "if no mana was spent to
// cast that spell" = Spell.ManaSpent EQ0). Parse the ManaSpent comparison (op + integer) into the
// runtime filter; a ".YouCtrl"/".OppCtrl" restriction on the spell's controller is handled by the
// ValidActivatingPlayer path. General over any Spell.ManaSpent-gated SpellCast trigger.
static void read_mana_spent_filter(const std::string &value, AbilityDef &ability) {
    size_t mp = value.find("ManaSpent");
    if (mp == std::string::npos) return;
    size_t p = mp + strlen("ManaSpent");
    while (p < value.size() && value[p] == ' ') p++;
    for (const char *op : {"EQ", "NE", "LE", "GE", "LT", "GT"}) {
        if (value.compare(p, 2, op) != 0) continue;
        ability.trigger_mana_spent_op = op;
        p += 2;
        int n = 0;
        bool any = false;
        while (p < value.size() && isdigit((unsigned char)value[p])) {
            n = n * 10 + (value[p++] - '0');
            any = true;
        }
        if (any) ability.trigger_mana_spent_val = n;
        return;
    }
}

// A trigger's ValidCard$ / ValidCards$ filter. The filter itself is matched against the event's
// object at trigger time (zone_change_object_matches); only the tokens that select an event
// binding or an identity gate are read here, as whole filter tokens (so "nonCreature" is not read
// as "Creature", nor "nonLand" as "Land").
static void read_trigger_valid_card(const std::string &value,
                                    const std::map<std::string, std::string> &svars, TriggerLine &t,
                                    AbilityDef &ability) {
    ability.trigger_valid_card = value;
    if (filter_has_head(value, "Creature"))          t.valid_card_creature     = true;
    if (filter_names_token(value, "nonCreature"))    t.valid_card_non_creature = true;
    if (filter_names_token(value, "Other"))          ability.trigger_self_excluded = true;
    // Self may be the head qualifier (Card.Self) or a later one (The One Ring's
    // Card.wasCastByYou+Self). In one alternative of several (Pyrogoyf's
    // Card.Self,Creature.Lhurgoyf+YouCtrl) it is no identity gate: the matcher reads the alternative.
    if (filter_names_token(value, "Self")) {
        if (value.find_first_of(",;") == std::string::npos)
            t.valid_card_self = true;
        else
            ability.trigger_self_alternative = true;
    }
    // wasCastByYou — "if you cast it" cast-condition on an ETB trigger (The One Ring): the
    // source must have entered by being cast (Permanent::entered_by_cast).
    if (filter_names_token(value, "wasCastByYou"))
        ability.trigger_requires_entered_by_cast = true;
    // Kicker-linked condition (CR 702.33f): "Card.Self+kicked N" — fires only when the
    // Nth kicker was paid. Parse the 1-based index after "kicked " (a missing number
    // defaults to the first kicker). General over any "+kicked N" SpellCast trigger.
    size_t kp = value.find("kicked");
    if (kp != std::string::npos) {
        size_t np = kp + strlen("kicked");
        while (np < value.size() && value[np] == ' ') np++;
        int n = 0;
        while (np < value.size() && isdigit((unsigned char)value[np]))
            n = n * 10 + (value[np++] - '0');
        t.kicked_index = (n > 0) ? n : 1;
    }
    if (filter_names_token(value, "OppOwn"))         t.valid_card_opp_own      = true;
    if (filter_names_token(value, "OppCtrl"))        t.valid_card_opp_ctrl     = true;
    // "untapped" qualifier — the changing card must be untapped when the trigger checks
    // it (Mystic Sanctuary: ValidCard$ Card.Self+untapped, "enters untapped").
    if (filter_names_token(value, "untapped"))       t.valid_card_untapped     = true;
    // YouCtrl on a Drawn / SpellCast trigger names the event's player (the drawer / caster).
    if (filter_names_token(value, "YouCtrl"))        t.player_is_you           = true;
    // Dynamic mana-value filter on the cast spell (Chalice of the Void:
    // "Card.cmcEQY", Y = Count$CardCounters.CHARGE). Resolve the cmc<op><svar>
    // qualifier to its runtime Count$ expression + comparison op, mirroring the
    // ChangeType cmcEQ handling used by Aether Vial.
    std::string op, bound;
    if (find_cmc_bound(FilterSpec(value), nullptr, op, bound)) {
        auto it = svars.find(bound);
        if (it != svars.end()) {
            ability.trigger_cmc_expr = it->second;
            ability.trigger_cmc_op = op;
        } else if (!bound.empty() && bound.find_first_not_of("0123456789") == std::string::npos) {
            // A LITERAL numeric bound (Eidolon of the Great Revel: Card.cmcLE3).
            // evaluate_svar returns a plain integer literal as itself, so store
            // the number directly; without this the filter would be dropped and the
            // trigger would fire on every spell.
            ability.trigger_cmc_expr = bound;
            ability.trigger_cmc_op = op;
        }
    }
}

// Binds a read trigger line onto `ability`: its intervening-if and optionality, then the event its
// Mode$ fires on together with that mode's filters. False when the mode has no binding.
static bool bind_trigger_line(const TriggerLine &t, AbilityDef &ability) {
    // 603.4 intervening-if from the trigger line (IsPresent$ / CheckSVar$). It replaces any
    // condition the Execute SVar declared; an SVar-only intervening-if (Uro's TrigSac
    // ConditionNotPresent$ Card.Self+escaped) is kept when the line declares none.
    if (t.intervening_if) {
        ability.intervening_if = true;
        ability.condition_present = t.condition_present;
        ability.condition_compare = t.condition_compare;
        ability.condition_compare_expr = t.condition_compare_expr;
    }
    // OptionalDecider$ You ("At the beginning of your upkeep, you may ...") makes the whole
    // triggered ability optional at resolution, independent of the trigger mode (Aether
    // Vial's upkeep charge-counter trigger is a Phase trigger, not a zone-change trigger).
    ability.trigger_optional = t.optional;
    // ResolvedLimit$ N — an intervening-if (CR 603.4) on how often the ability has resolved this
    // turn, checked as the trigger is collected and again as it resolves.
    ability.trigger_resolved_limit = t.resolved_limit;
    ability.trigger_turn_limit = t.turn_limit;
    // NoResolvingCheck$ True — the trigger's condition is not rechecked as the ability resolves.
    ability.trigger_no_resolving_check = t.no_resolving_check;
    // Static$ True (Animate Dead's leave-battlefield ClearRemembered cleanup) is a bookkeeping trigger
    // that resolves immediately off the stack in any mode; the mode's row may take it over.
    ability.trigger_static_offstack = t.is_static;
    // TriggerZones$ Graveyard — the ability functions while its source is in the graveyard.
    ability.trigger_from_graveyard = t.from_graveyard;

    const TriggerMode *mode = trigger_mode_named(t.mode);
    if (!mode) return false;
    mode->bind(*mode, t, ability);
    return true;
}

static std::vector<AbilityDef> parse_triggered_abilities(const std::string &script,
                                                      const std::map<std::string, std::string> &svars,
                                                      const std::string& card_name) {
    std::vector<AbilityDef> result;
    for (const auto &line : multi_values_from_script(script, "T")) {
        const FindingLine finding_line("T:" + line);
        AbilityDef ab = parse_one_trigger(line, svars, card_name);
        ab.script_line = "T:" + line;
        // Keep event-driven triggers (trigger_on != 0) and state-triggered abilities
        // (Mode$ Always, CR 603.8), which have no event but are fired by the state-trigger scan.
        if (ab.trigger_on != 0 || ab.trigger_state_condition)
            result.push_back(ab);
    }
    return result;
}

// Parse a single static-ability line (the "Mode$ ... | ..." body of an S: line or a continuous
// static SVar) into a StaticAbility. Factored out of parse_static_abilities so a named continuous
// static referenced elsewhere — e.g. an AB$ Effect emblem's StaticAbilities$ SVar — can be parsed
// with the same grammar. Returns a StaticAbility with an empty category if the line is not a Mode$
// static (the caller skips it). `mode` is the one of the line's Mode$ modes this static is.
static StaticAbility parse_one_static_ability(const std::string &line,
                                              const std::map<std::string, std::string> &svars,
                                              const std::string &mode) {
    StaticAbility sa;
    if (line.find("Mode$") == std::string::npos) return sa;

    std::set<std::string> unread_keys;  // keys already reported by the branch chain below
    bool cant_attack_targeted = false;  // CantAttack with a Target$ player restriction (handled below)
    bool may_play = false;              // MayPlay$ True (resolve_may_play_form)
    bool may_look_at = false;           // MayLookAt$ You (resolve_may_look_form)
    bool may_play_no_zone_grant = false;  // MayPlayDontGrantZonePermissions$ True
    std::string affected_defined;       // AffectedDefined$, read with the whole line parsed
    size_t param_pos = 0;
    std::string key, value;
    while (next_param(line, param_pos, key, value)) {
            if (key == "Mode") {
                sa.category = mode;
            } else if (key == "Condition") {
                sa.condition = value;
            } else if (key == "AddPower") {
                read_static_pt_change(sa, key, value, svars, sa.add_power, sa.add_power_svar);
            } else if (key == "AddToughness") {
                read_static_pt_change(sa, key, value, svars, sa.add_toughness, sa.add_toughness_svar);
            } else if (key == "AddKeyword") {
                sa.add_keyword = value;
                granted_keyword_findings(value);
            } else if (key == "SetMaxHandSize") {
                // SetMaxHandSize$ Unlimited (Tamiyo, Seasoned Scholar's emblem: "You have no
                // maximum hand size.") → -1 (no maximum); a numeric value sets the maximum to N.
                if (value == "Unlimited") sa.set_max_hand_size = -1;
                else if (value.empty() || !isdigit((unsigned char)value[0]) ||
                         !parse_int_literal(value, sa.set_max_hand_size))
                    static_value_finding(sa, key, value);
            } else if (key == "AddHiddenKeyword") {
                // "CARDNAME can't block." is a rule of the game, not an ability the creature has
                // (CR 509.1b, 611.2c): Humility takes nothing away, and it reaches a creature that
                // comes later. Read by the block restrictions (rules_mod::block_prohibited).
                if (value == "CARDNAME can't block.") sa.cant_block = true;
                else static_value_finding(sa, key, value);
            } else if (key == "AddAbility") {
                // AddAbility$ <SVarName> (Petrified Hamlet): a continuous static that grants
                // a full activated ability to every Affected$ permanent (CR 613.1f, layer 6).
                // Resolve the named SVar to its ability body now (e.g. "AB$ Mana | Cost$ T |
                // Produced$ C"); the layer-6 grant pass parses it to an Ability per recipient.
                sa.add_ability = svar_or_literal(svars, value);
            } else if (key == "AddTrigger") {
                // AddTrigger$ <SVarName> (The Tabernacle): a continuous static that grants a full
                // TRIGGERED ability to every Affected$ permanent (CR 613.1f, layer 6). Resolve the
                // named SVar to the trigger line body now; the paired AddSVar$ supplies the
                // Execute$ SVar the layer-6 grant pass needs to reparse it (parse_granted_trigger).
                sa.add_trigger = svar_or_literal(svars, value);
            } else if (key == "AddSVar") {
                // AddSVar$ <SVarName> — the Execute$ SVar the granted trigger references. Store both
                // its name (so the reparse's svars map is keyed correctly) and its resolved body.
                sa.add_trigger_svar_name = value;
                sa.add_trigger_svar = svar_or_literal(svars, value);
            } else if (key == "AffectedDefined") {
                affected_defined = value;
            } else if (key == "Affected") {
                sa.affected = value;
                // Per-source counter gate (Kaito: Affected$ Permanent.Self+counters_GE1_LOYALTY).
                // Forge spells the qualifier "counters_<CMP><N>_<TYPE>" (e.g. counters_GE1_LOYALTY =
                // "the source has 1 or more LOYALTY counters"). Extract compare ("GE1") and counter
                // type ("LOYALTY") so gather_active_statics can AND it into the static's condition.
                {
                    size_t cp = value.find("counters_");
                    if (cp != std::string::npos) {
                        std::string rest = value.substr(cp + 9);  // after "counters_"
                        size_t end = rest.find_first_of(".+");    // stop at the next qualifier
                        if (end != std::string::npos) rest = rest.substr(0, end);
                        size_t us = rest.find('_');               // split "<CMP><N>_<TYPE>"
                        if (us != std::string::npos) {
                            sa.self_counter_compare = rest.substr(0, us);
                            sa.self_counter_type = rest.substr(us + 1);
                        }
                    }
                }
            } else if (key == "Amount") {
                // Used by RaiseCost / ReduceCost (generic mana added to / removed from cost)
                // and SetCost (the minimum total mana value a cost floor raises spells up to).
                if (!value.empty() && std::isdigit(static_cast<unsigned char>(value[0]))) {
                    int amount = 0;
                    if (!parse_int_literal(value, amount))
                        static_value_finding(sa, key, value);
                    else if (sa.category == "ReduceCost")
                        sa.reduce_cost = amount;
                    else if (sa.category == "SetCost")
                        sa.set_cost_min = amount;
                    else
                        sa.raise_cost = amount;
                } else if (sa.category == "RaiseCost" && !value.empty()) {
                    // Non-numeric Amount$ — an SVar reference (Damping Sphere: Amount$ X with
                    // X = Count$ThisTurnCast_Card.YouCtrl). A "spells you cast this turn" count is
                    // the per-cast relative surcharge; resolve the SVar and flag it so the cost
                    // computation adds the caster's spells-cast-this-turn count (CR 601.2f).
                    const std::string body = svar_or_literal(svars, value);
                    if (body.find("ThisTurnCast") != std::string::npos)
                        sa.raise_cost_per_spell_cast = true;
                    else
                        static_value_finding(sa, key, value);
                } else {
                    static_value_finding(sa, key, value);
                }
            } else if (key == "RaiseTo") {
                // SetCost RaiseTo$ True (Trinisphere): the Amount$ is a FLOOR — raise a sub-Amount
                // total up to Amount, never lower a cost that is already at/above it.
                if (sa.category == "SetCost") sa.set_cost_raise_to = (value == "True");
            } else if (key == "Activator") {
                // Whose spells a cost static applies to: every player's (Activator$ Player, what
                // every other reader assumes), its controller's (ReduceCost Activator$ You, Eye of
                // Ugin), or those of a player whose turn it isn't (RaiseCost Activator$
                // Player.!Active, Defense Grid).
                if (sa.category == "ReduceCost" && value == "You")
                    sa.cost_activator = StaticAbility::CostActivator::CONTROLLER;
                else if (sa.category == "RaiseCost" && value == "Player.!Active")
                    sa.cost_activator = StaticAbility::CostActivator::NOT_ACTIVE;
                else if (value != "Player")
                    static_value_finding(sa, key, value);
            } else if (key == "ValidCard") {
                // Card.NamedCard restricts the static to the source's chosen card name
                // (RaiseCost / CantBeActivated on Disruptor Flute).
                if (value.find("NamedCard") != std::string::npos)
                    sa.match_named_card = true;
                if (sa.category == "RaiseCost") {
                    if (value.find("nonCreature") != std::string::npos)
                        sa.raise_cost_filter = "nonCreature";
                    // The tax reads nothing else of the filter (active_raise_cost_for).
                    if (value != "Card" && value != "Card.nonCreature" && value != "Card.NamedCard")
                        static_value_finding(sa, key, value);
                } else if (sa.category == "ReduceCost") {
                    // Full ValidCard$ filter spec (e.g. "Eldrazi.Colorless"); matched against
                    // each spell's card characteristics when computing its cast cost. Card.Self
                    // (Mystical Dispute) reduces only the card's own cost as it is cast.
                    if (value == "Card.Self")
                        sa.reduce_cost_self = true;
                    else
                        sa.reduce_cost_filter = value;
                } else if (sa.category == "CantAttack") {
                    // The creatures the can't-attack restriction applies to (Ensnaring Bridge:
                    // "Creature.powerGTX"). A dynamic 'X' in a power/toughness qualifier references
                    // SVar X; resolve and store it for evaluation against the source's controller.
                    sa.cant_attack_filter = value;
                    if (value.find('X') != std::string::npos) {
                        auto it = svars.find("X");
                        if (it != svars.end()) sa.cant_attack_x_svar = it->second;
                    }
                } else if (sa.category == "CantBlock") {
                    // The creatures that can't block (Light of Day: "Creature.Black").
                    sa.cant_block_filter = value;
                } else if (sa.category == "CantBeActivated") {
                    // Store the full type list (e.g. "Artifact" for Null Rod, or
                    // "Artifact,Creature,Planeswalker" for Clarion Conqueror). The
                    // NamedCard variant (Disruptor Flute) is handled via match_named_card
                    // above and leaves this filter empty.
                    if (!sa.match_named_card)
                        sa.cant_activate_card_filter = value;
                } else if (sa.category == "CantBeCast") {
                    sa.cant_cast_filter = value;
                } else if (sa.category == "SetCost") {
                    // The spells the cost floor applies to (Trinisphere: ValidCard$ Card = every
                    // spell). A bare "Card" is left empty (matches all) to skip a useless filter run.
                    if (value != "Card") sa.set_cost_filter = value;
                } else if (sa.category == "ManaConvert") {
                    sa.mana_convert_card = value;
                }
            } else if (key == "NumLimitEachTurn") {
                if (!parse_int_literal(value, sa.cant_cast_limit_per_turn)) static_value_finding(sa, key, value);
            } else if (key == "Caster") {
                // CantBeCast Caster$ Opponent (Voice of Victory): the restriction applies to
                // the source controller's opponents, not the controller themselves. Caster$
                // Player is the default; no other caster restricts it.
                if (value == "Opponent") sa.cant_cast_by_opponent = true;
                else if (value != "Player") static_value_finding(sa, key, value);
            } else if (key == "OnlySorcerySpeed") {
                // CantBeCast OnlySorcerySpeed$ True (Teferi, Time Raveler): a TIMING restriction,
                // not a blanket prohibition — the affected caster may cast spells only when they
                // could cast a sorcery (CR 601.3a). Enforced in the cast-speed gate
                // (rules_mod::opponent_sorcery_speed_locked), not by cast_prohibited.
                if (sa.category == "CantBeCast") sa.only_sorcery_speed = (value == "True");
            } else if (key == "Origin") {
                // CantBeCast Origin$ Graveyard,Library (Grafdigger's Cage): restrict casting
                // spells from these zones (e.g. flashback).
                if (sa.category == "CantBeCast") {
                    if (value.find("Graveyard") != std::string::npos) sa.cant_cast_from_graveyard = true;
                    if (value.find("Library")   != std::string::npos) sa.cant_cast_from_library   = true;
                    for (const std::string &zone : split(value, ','))
                        if (zone != "Graveyard" && zone != "Library") static_value_finding(sa, key, value);
                }
            } else if (key == "cmcGT") {
                // CantBeCast cmcGT$ Land (Lavinia, Azorius Renegade): a DYNAMIC mana-value bound.
                // The spell is prohibited when its mana value exceeds the number of lands the
                // caster controls. Enforced in rules_mod::cast_prohibited on the opponent path.
                if (sa.category == "CantBeCast" && value == "Land") sa.cant_cast_cmc_gt_land = true;
                else static_value_finding(sa, key, value);
            } else if (key == "ValidCause") {
                sa.disable_triggers_cause = value;
            } else if (key == "ValidAttacker" && sa.category == "CantBlockBy") {
                sa.cant_block_attacker = value;
            } else if (key == "ValidBlocker" && sa.category == "CantBlockBy") {
                sa.cant_block_blocker = value;
            } else if (key == "IsCombat" && sa.category == "CantPreventDamage") {
                sa.cant_prevent_combat_only = (value == "True");
            } else if (key == "ValidSource" && sa.category == "CantPreventDamage") {
                sa.cant_prevent_source = value;
            } else if (key == "CharacteristicDefining") {
                sa.characteristic_defining = (value == "True");
            } else if (key == "SetPower") {
                sa.set_power_svar = svar_or_literal(svars, value);
            } else if (key == "SetToughness") {
                std::string resolved = svar_or_literal(svars, value);
                // Resolve SVar$<name>/Plus.<N> pattern at parse time
                // e.g. "SVar$X/Plus.1" → resolve X from svars, append "/Plus.1"
                if (resolved.rfind("SVar$", 0) == 0) {
                    size_t slash = resolved.find('/');
                    std::string ref_name = (slash != std::string::npos)
                        ? resolved.substr(5, slash - 5) : resolved.substr(5);
                    std::string suffix = (slash != std::string::npos)
                        ? resolved.substr(slash) : "";
                    auto ref_it = svars.find(ref_name);
                    if (ref_it != svars.end())
                        resolved = ref_it->second + suffix;
                }
                sa.set_toughness_svar = resolved;
            } else if (key == "AddType") {
                sa.add_type = value;
            } else if (key == "SetColor") {
                // Layer-5 color-changing static (Mycosynth Lattice). The colorset spec ("Colorless"
                // or a White/Blue/... list) is resolved in apply_color_statics.
                sa.set_color = value;
            } else if (key == "AddColor") {
                sa.add_color = value;
            } else if (key == "AffectedZone") {
                sa.affected_zone = value;
            } else if (key == "ExcludeZone") {
                sa.exclude_zone = value;
            } else if (key == "ValidPlayer" && sa.category == "ManaConvert" && value == "You") {
                sa.mana_convert_you = true;
            } else if (key == "ValidSA" && sa.category == "ManaConvert" && value == "Activated") {
                sa.mana_convert_activated = true;
            } else if (key == "GainsAbilitiesOf") {
                sa.gains_abilities_of = value;
            } else if (key == "GainsAbilitiesOfZones") {
                if (!Zone::from_script_name(value, sa.gains_abilities_zone)) static_value_finding(sa, key, value);
            } else if (key == "ManaConversion") {
                // ManaConvert static (Mycosynth Lattice): AnyType->AnyColor lets any mana pay any
                // colored pip. Read by any_mana_as_any_color_active during mana payment.
                sa.mana_conversion = value;
            } else if (key == "RemoveLandTypes") {
                sa.remove_land_types = (value == "True");
            } else if (key == "RemoveCardTypes") {
                // RemoveCardTypes$ True (Kaito's self type-add): drop the source's original printed
                // card types when the static turns it into a creature. The layer-4 self-animate
                // applier preserves Planeswalker (CR 306 — "that's still a planeswalker").
                sa.remove_card_types = (value == "True");
            } else if (key == "RemoveAllAbilities") {
                sa.remove_all_abilities = (value == "True");
            } else if (key == "AdjustLandPlays") {
                if (value.empty() || !std::isdigit(static_cast<unsigned char>(value[0])) ||
                    !parse_int_literal(value, sa.adjust_land_plays))
                    static_value_finding(sa, key, value);
            } else if (key == "MayLookAt" && value == "You") {
                may_look_at = true;
            } else if (key == "MayPlay") {
                may_play = (value == "True");
            } else if (key == "MayPlayWithoutManaCost") {
                sa.may_play_without_mana_cost = (value == "True");
            } else if (key == "MayPlayWithFlash") {
                sa.may_play_with_flash = (value == "True");
            } else if (key == "MayPlayDontGrantZonePermissions") {
                may_play_no_zone_grant = (value == "True");
            } else if (key == "MayPlayPlayer" && (value == "You" || value == "Opponent" || value == "Player")) {
                // Who may use the permission (Aluren: Player, any player); default its controller.
                sa.may_play_player = value == "Player"     ? StaticAbility::MayPlayPlayer::ANY
                                     : value == "Opponent" ? StaticAbility::MayPlayPlayer::OPPONENT
                                                           : StaticAbility::MayPlayPlayer::YOU;
            } else if (key == "CheckSVar") {
                sa.check_svar_expr = svar_or_literal(svars, value);
            } else if (key == "SVarCompare") {
                sa.svar_compare = value;
            } else if (key == "IsPresent") {
                // General present-count gate for a continuous static (Elvish Reclaimer:
                // +2/+2 while 3+ land cards are in your graveyard). Counted at SBA time in
                // gather_active_statics against PresentZone$/PresentCompare$.
                sa.present_filter = value;
            } else if (key == "PresentZone") {
                sa.present_zone = value;
            } else if (key == "PresentCompare") {
                sa.present_compare = value;
            } else if (key == "Target") {
                // A CantAttack with Target$ (e.g. "Target$ You" — "can't attack you") restricts
                // WHICH player can't be attacked rather than forbidding attacking outright. Only
                // the blanket form (no Target$) is implemented; flag the targeted form so it is
                // not mistaken for a global can't-attack below.
                if (sa.category == "CantAttack") cant_attack_targeted = true;
            } else if (key == "ValidTarget" && sa.category == "ReduceCost") {
                // ReduceCost ValidTarget$ Spell.Blue (Mystical Dispute: "if it targets a blue
                // spell"): the reduction applies only once the spell's targets include a match.
                sa.reduce_cost_valid_target = value;
            } else if (key == "EffectZone") {
                sa.effect_zone = value;
            } else if (key == "ValidSource" && sa.category == "ManaRestriction") {
                sa.mana_valid_source = value;
            } else if (key == "InvertValidSource" && sa.category == "ManaRestriction") {
                sa.mana_invert_valid_source = (value == "True");
            } else if (!static_param_assumed(sa.category, key, value)) {
                unread_keys.insert(key);
                static_value_finding(sa, key, value);
            }
        }
    param_pos = 0;
    while (next_param(line, param_pos, key, value))
        if (!static_mode_reads(sa.category, key) && unread_keys.insert(key).second) static_value_finding(sa, key, value);
    // AffectedDefined$ names the one object a static affects and Affected$, when present, restricts
    // it further. An Affected$ list is a form no reader restricts by.
    if (!affected_defined.empty()) {
        const ObjectSpec spec = parse_affected_defined(affected_defined);
        if (spec.is(ObjectSpec::UNREAD) || sa.affected.text().find(',') != std::string::npos) {
            parse_finding("static_param", "AffectedDefined", sa.category + " AffectedDefined$ " + affected_defined);
        } else {
            sa.affected_defined = spec;
            if (sa.affected.empty()) sa.affected = "Card";
        }
    }
    // A counters_ qualifier on anything but the source is the filter's own, read of each object.
    if (!sa.affected_defined.is(ObjectSpec::SELF) && !filter_names_token(sa.affected, "Self")) {
        sa.self_counter_type.clear();
        sa.self_counter_compare.clear();
    }
    if (!static_mode_modelled(sa.category)) parse_finding("static_mode", sa.category, "the engine applies no such static");
    if (may_play) resolve_may_play_form(sa, may_play_no_zone_grant);
    if (may_look_at) resolve_may_look_form(sa);
    if (!static_effect_zone_modelled(sa))
        parse_finding("static_param", "EffectZone", sa.category + " EffectZone$ " + sa.effect_zone);
    static_form_findings(sa, line, svars);

    // The CantAttack query treats a non-empty cant_attack_filter as a blanket "can't attack"
    // restriction; drop it for the targeted ("can't attack you") variant that isn't handled.
    if (sa.category == "CantAttack" && cant_attack_targeted) {
        sa.cant_attack_filter = FilterSpec();
        parse_finding("static_form", "CantAttack.Target", "a can't-attack restriction naming the attacked player");
    }

    return sa;
}

// A Continuous MayPlay$ True static, read as the permission it is: a free cast (MayPlayWithout-
// ManaCost$, over the hand and the zones another permission opens), or lands played from the
// graveyard. The engine has no rule for any other play permission (a zone the static would open
// itself, a cast for normal costs): the finding static_form MayPlay.<zone> for each such zone.
static void resolve_may_play_form(StaticAbility &sa, bool grants_no_zone_permission) {
    std::vector<std::string> zones;
    for (size_t b = 0; b <= sa.affected_zone.size();) {
        size_t e = sa.affected_zone.find(',', b);
        if (e == std::string::npos) e = sa.affected_zone.size();
        if (e > b) zones.push_back(sa.affected_zone.substr(b, e - b));
        b = e + 1;
    }
    if (zones.empty()) zones.push_back("Battlefield");  // a Continuous static's default zone
    if (sa.may_play_without_mana_cost) {
        // The hand needs no permission to cast from; another zone does, which the static gives
        // unless it says it grants none (Aluren).
        for (const std::string &z : zones)
            if (z != "Hand" && !grants_no_zone_permission)
                parse_finding(
                    "static_form", "MayPlay." + z, "a permission to cast from " + z + " without paying the mana cost");
        return;
    }
    if (sa.affected == "Card.Self" && zones.size() == 1 && zones[0] == "Graveyard" && sa.effect_zone == "Graveyard") {
        sa.may_cast_self_from_graveyard = true;
        return;
    }
    // "You may play lands and cast spells from your graveyard" (Gaea's Will): a card in a graveyard
    // has no controller, so "you control" is its owner there.
    if (sa.affected == "Card.YouCtrl" && zones.size() == 1 && zones[0] == "Graveyard" && !sa.may_play_with_flash) {
        sa.may_play_from_graveyard = true;
        sa.may_cast_from_graveyard = true;
        return;
    }
    const bool lands = filter_has_head(sa.affected, "Land") && sa.affected.text().find(',') == std::string::npos;
    if (lands && zones.size() == 1 && zones[0] == "Graveyard" && !sa.may_play_with_flash) {
        sa.may_play_from_graveyard = true;
        return;
    }
    if (reaches_a_library_top(sa) && !sa.may_play_with_flash) {
        sa.may_play_from_library = true;
        return;
    }
    for (const std::string &z : zones)
        parse_finding("static_form", "MayPlay." + z, "a permission to play " + sa.affected.text() + " from " + z);
}

// A static over library cards that names only top cards: the one place in a library a player can
// be allowed to look at or cast from without a search.
static bool reaches_a_library_top(const StaticAbility &sa) {
    return sa.affected_zone == "Library" && filter_every_alternative_names(sa.affected, "TopLibrary");
}

// A Continuous MayLookAt$ You static: a standing look at a library's top card, the only look of its
// kind the engine has. Over another zone it is the finding static_form MayLookAt.<zone>.
static void resolve_may_look_form(StaticAbility &sa) {
    if (!reaches_a_library_top(sa)) {
        parse_finding("static_form", "MayLookAt." + sa.affected_zone, "a standing look at " + sa.affected.text());
        return;
    }
    sa.affected = owner_relative_filter(sa.affected);
    sa.may_look_at = true;
}

static std::vector<StaticAbility> parse_static_abilities(const std::string &script, const std::map<std::string, std::string> &svars) {
    std::vector<StaticAbility> result;
    for (const auto &line : multi_values_from_script(script, "S")) {
        // Skip alt cost lines (handled separately) and garbage matches
        if (line.find("AlternativeCost") != std::string::npos) continue;
        const FindingLine finding_line("S:" + line);
        const uint32_t script_line = intern_script_line("S:" + line);
        // A Mode$ naming several modes (Light of Day's "CantAttack,CantBlock") is a static per mode,
        // each reading the line's params.
        const std::vector<std::string> modes = split(param_value(line, "Mode"), ',');
        for (size_t i = 0; i < modes.size(); ++i) {
            StaticAbility sa = parse_one_static_ability(line, svars, trim(modes[i]));
            sa.script_line = script_line;
            sa.line_mode_index = static_cast<uint8_t>(i);
            if (!sa.category.empty()) result.push_back(sa);
        }
    }
    return result;
}

// The params of a replacement line and what its ReplaceWith$ SVar says: an R: line, or an SVar an
// Effect's ReplacementEffects$ names.
struct ReplacementLine {
    std::vector<std::pair<std::string, std::string>> params;  // every key and value, in script order
    std::string event;                // Event$
    std::string draw_check_svar;      // CheckSVar$ <var>, the count gate's SVar name
    std::string draw_svar_compare;    // SVarCompare$ <cmp>, its comparator (e.g. "LE1")
    bool valid_player_you = false;    // ValidPlayer$ You: the source controller's own draws
    bool valid_player_opponent = false;       // ValidPlayer$ Opponent: their opponent's
    bool not_first_in_draw_step = false;      // NotFirstCardInDrawStep$ True
    std::string produce_valid_type;   // ValidCard$ <type> for a ProduceMana replacement ("Land")
    int produce_min_amount = 1;       // ManaAmount$ GEN, the minimum produced amount
    std::string untap_valid_subtype;  // ValidCard$ <subtype> for an Untap-prevention (Choke: Island)
    bool valid_card_self = false;
    std::string valid_sa_filter;      // ValidSA$ spec (e.g. "Spell.YouCtrl")
    std::string valid_source;         // ValidSource$ spec of a DamageDone replacement
    std::string valid_target;         // ValidTarget$ spec of a DamageDone replacement
    bool dest_is_battlefield = false;
    bool dest_is_graveyard = false;
    bool replace_with_etb_tapped = false;
    bool replace_with_exile = false;
    bool layer_cant_happen = false;
    bool untap_step_of_another = false;       // ValidStepTurnToController$ other than You
    bool active_zones_battlefield = false;
    bool active_zones_command = false;        // ActiveZones$ Command: an Effect's own
    std::string valid_card_filter;            // ValidCard$ of a card a Moved replacement watches
    bool valid_card_uncast_creature = false;  // Containment Priest: Creature.!token+!wasCast
    bool prevent_true = false;                // Prevent$ True: the event simply doesn't happen
    bool is_combat = false;                   // IsCombat$ True
    bool valid_lki_creature = false;          // ValidLKI$ Creature.*: the moving card is (last known) a creature
    bool origin_graveyard = false;            // Origin$ includes Graveyard
    bool origin_library = false;              // Origin$ includes Library
    bool origin_elsewhere = false;            // Origin$ names another zone, which no row watches
    std::string replace_with_svar;            // the SVar named by ReplaceWith$ (e.g. "Exile")
    // Spell-mastery-style gate on a self CANT_BE_COUNTERED (Exquisite Firecraft): IsPresent$
    // comma-OR filter counted in PresentZone$ against PresentCompare$ (e.g. two+ instant/
    // sorcery cards in your graveyard). Left empty for an unconditional "can't be countered".
    std::string cant_counter_present, cant_counter_zone, cant_counter_compare;
    // Does the replacement's zone-change effect attach a void counter (Dauthi Voidwalker:
    // WithCountersType$ VOID)? Leyline of the Void omits it — a plain exile. We read this
    // off the SVar named by ReplaceWith$ rather than retagging the identical R: lines.
    bool replace_with_void_counter = false;
    // Conditional "enters tapped" (Ba Sing Se): ReplaceWith$ <SVar> where the SVar is a
    // DB$ Tap | ETB$ True with a ConditionPresent$/ConditionCompare$ gate ("enters tapped
    // unless you control a basic land"). Detected here off the named SVar's body so the
    // identical R: line isn't retagged. An ETBTapped token (above) is the unconditional form.
    bool replace_with_etb_tapped_conditional = false;
    std::string tapped_cond_filter, tapped_cond_compare;
    int tapped_unless_life = 0;  // UnlessCost$ PayLife<N> — pay N life to enter untapped instead
    // ProduceMana replacement (Damping Sphere): the ReplaceWith$ SVar is a DB$ ReplaceMana
    // whose ReplaceMana$ names the single color all the produced mana is converted to.
    bool replace_with_produce_mana = false;
    Colors produce_replacement_color = COLORLESS;
    // Mox Diamond / Chrome Mox "pay-a-discard-as-it-enters-else-to-graveyard" form: the
    // ReplaceWith$ SVar chain is an optional DB$ Discard (DiscardValid$ <filter>) whose
    // subability moves the card (Defined$ ReplacedCard) to the graveyard when nothing was
    // discarded. Walk the SubAbility$ chain of named SVars to recognize all three signals
    // (an optional discard, its DiscardValid$ filter, an "else to graveyard" move) rather than
    // retagging the R: line.
    bool replace_with_discard_else_grave = false;
    std::string discard_else_filter;
    std::string replace_with_body;  // the ReplaceWith$ SVar's text
    bool replace_with_win = false;  // the ReplaceWith$ SVar is a DB$ WinsGame
    int draw_add = 0;               // the ReplaceWith$ SVar's DB$ Draw NumCards$ ReplaceCount$Number/Plus.K
    std::string draw_condition_count_expr;  // CheckSVar$ resolved to the SVar's Count$ body
};

// Reads a replacement line's params, and the ReplaceWith$ SVar it names.
static ReplacementLine read_replacement_line(const std::string &line,
                                             const std::map<std::string, std::string> &svars) {
    ReplacementLine l;
    size_t param_pos = 0;
    std::string key, value;
    while (next_param(line, param_pos, key, value)) {
        l.params.emplace_back(key, value);
        if      (key == "Event")       l.event = value;
        else if (key == "ValidPlayer" && value == "You")         l.valid_player_you        = true;
        else if (key == "ValidPlayer" && value == "Opponent")    l.valid_player_opponent   = true;
        else if (key == "NotFirstCardInDrawStep" && value == "True") l.not_first_in_draw_step = true;
        else if (key == "CheckSVar")  l.draw_check_svar          = value;
        else if (key == "SVarCompare") l.draw_svar_compare       = value;
        else if (key == "ManaAmount") {
            // ManaAmount$ GEN — applies when a source is tapped for >= N mana (Damping Sphere: GE2).
            // Any other comparison is no form the row has.
            l.produce_min_amount = 0;
            if (value.rfind("GE", 0) == 0) {
                l.produce_min_amount = 1;
                if (value.size() > 2) script_int(value.substr(2), l.produce_min_amount, key);
            }
        }
        else if (key == "ValidSA")    l.valid_sa_filter          = value;
        else if (key == "ValidSource") l.valid_source            = value;
        else if (key == "ValidTarget") l.valid_target            = value;
        else if (key == "IsCombat"    && value == "True")        l.is_combat               = true;
        else if (key == "ValidCard"   && value == "Card.Self")   l.valid_card_self         = true;
        else if (key == "ValidCard"   && value.find('.') == std::string::npos) {
            l.untap_valid_subtype = value;  // a bare subtype filter (Choke: ValidCard$ Island)
            l.produce_valid_type  = value;  // a bare type filter (Damping Sphere: ValidCard$ Land)
        }
        else if (key == "ValidCard"   && filter_has_head(value, "Card")) l.valid_card_filter = value;
        // Containment Priest: a non-token creature that wasn't cast.
        else if (key == "ValidCard"   && value == "Creature.!token+!wasCast") l.valid_card_uncast_creature = true;
        else if (key == "Destination" && value == "Battlefield") l.dest_is_battlefield     = true;
        else if (key == "Destination" && value == "Graveyard")   l.dest_is_graveyard       = true;
        else if (key == "ReplaceWith" && value == "ETBTapped")   l.replace_with_etb_tapped = true;
        else if (key == "ReplaceWith") { l.replace_with_svar = value; if (value == "Exile") l.replace_with_exile = true; }
        else if (key == "Layer"       && value == "CantHappen") l.layer_cant_happen        = true;
        else if (key == "ValidStepTurnToController") l.untap_step_of_another = value != "You";
        else if (key == "ActiveZones" && value == "Battlefield") l.active_zones_battlefield = true;
        else if (key == "ActiveZones" && value == "Command")     l.active_zones_command     = true;
        else if (key == "Prevent"     && value == "True")        l.prevent_true             = true;
        // Creature.Other: the moving card is no source of this line, which is on the battlefield.
        else if (key == "ValidLKI"    && (value == "Creature" || value == "Creature.Other"))
            l.valid_lki_creature = true;
        else if (key == "Origin") {
            for (const std::string &zone : split(value, ',')) {
                if (zone == "Graveyard") l.origin_graveyard = true;
                else if (zone == "Library") l.origin_library = true;
                else l.origin_elsewhere = true;
            }
        }
        else if (key == "IsPresent")     l.cant_counter_present = value;
        else if (key == "PresentZone")   l.cant_counter_zone    = value;
        else if (key == "PresentCompare") l.cant_counter_compare = value;
    }
    if (l.replace_with_svar.empty()) return l;

    std::string cur = l.replace_with_svar;
    bool saw_discard = false, saw_optional = false, saw_grave = false;
    for (int guard = 0; guard < 8 && !cur.empty(); guard++) {
        auto sv2 = svars.find(cur);
        if (sv2 == svars.end()) break;
        const std::string &b = sv2->second;
        if (b.find("DB$ Discard") != std::string::npos)          saw_discard = true;
        if (b.find("Optional$ True") != std::string::npos)       saw_optional = true;
        if (b.find("Destination$ Graveyard") != std::string::npos) saw_grave = true;
        std::string next_sub;
        size_t pp = 0; std::string k, v;
        while (next_param(b, pp, k, v)) {
            if (k == "DiscardValid" && l.discard_else_filter.empty()) l.discard_else_filter = v;
            else if (k == "SubAbility") next_sub = v;
        }
        cur = next_sub;
    }
    if (saw_discard && saw_optional && saw_grave) l.replace_with_discard_else_grave = true;

    auto sv = svars.find(l.replace_with_svar);
    if (sv == svars.end()) return l;
    const std::string &body = sv->second;
    l.replace_with_body = body;
    if (body.find("VOID") != std::string::npos) l.replace_with_void_counter = true;
    if (body.rfind("DB$ WinsGame", 0) == 0) l.replace_with_win = true;
    if (body.find("DB$ ReplaceMana") != std::string::npos) {
        l.replace_with_produce_mana = true;
        size_t pp = 0; std::string k, v;
        while (next_param(body, pp, k, v)) {
            if (k != "ReplaceMana" || v.empty()) continue;
            Colors color = mana_letter_color(v[0]);
            l.produce_replacement_color = (color == NO_COLOR) ? COLORLESS : color;
        }
    }
    if (body.find("DB$ Tap") != std::string::npos && body.find("ETB$ True") != std::string::npos) {
        l.replace_with_etb_tapped_conditional = true;
        // Pull ConditionPresent$ / ConditionCompare$ / UnlessCost$ out of the SVar body.
        size_t pp = 0; std::string k, v;
        while (next_param(body, pp, k, v)) {
            if (k == "ConditionPresent") {
                // Drop a "+YouCtrl" qualifier — the condition is always evaluated
                // controller-relative (the permanent's controller as it enters).
                std::string f = v;
                size_t plus = f.find("+YouCtrl");
                if (plus != std::string::npos) f.erase(plus);
                l.tapped_cond_filter = f;
            } else if (k == "ConditionCompare") {
                l.tapped_cond_compare = v;
            } else if (k == "UnlessCost") {
                // "...unless you pay N life" — the controller may pay N life as the
                // permanent enters to have it enter untapped (Witch-Blessed Meadow,
                // shock lands).
                CostPart part;
                if (read_cost_token(v, part) && part.kind == CostPart::LIFE)
                    l.tapped_unless_life = part.count;
            }
        }
    }
    if (l.event == "DrawCards" && body.find("DB$ Draw") != std::string::npos) {
        // Pull the additive count out of NumCards$ ReplaceCount$Number/Plus.K.
        size_t pp = 0; std::string k, v;
        while (next_param(body, pp, k, v)) {
            if (k != "NumCards") continue;
            size_t plus = v.find("/Plus.");
            if (plus != std::string::npos) script_int(v.substr(plus + 6), l.draw_add, k);
            break;
        }
    }
    // Resolve CheckSVar$ <var> to the SVar's Count$ body so the count gate can be evaluated
    // directly (mirrors the trigger-side CheckSVar handling). An absent CheckSVar leaves the gate
    // empty = the additive draw always applies.
    if (!l.draw_check_svar.empty()) l.draw_condition_count_expr = svar_or_literal(svars, l.draw_check_svar);
    return l;
}

static bool row_enters_tapped(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.valid_card_self || !l.dest_is_battlefield || !l.replace_with_etb_tapped) return false;
    r.kind = Effect::Replacement::ENTERS_TAPPED;
    r.applies_to_self_only = true;
    return true;
}

// Conditional "enters tapped" (Ba Sing Se): an ENTERS_TAPPED replacement whose application is
// gated on the controller's board (e.g. "unless you control a basic land").
static bool row_enters_tapped_conditional(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.valid_card_self || !l.dest_is_battlefield || !l.replace_with_etb_tapped_conditional) return false;
    r.kind = Effect::Replacement::ENTERS_TAPPED;
    r.applies_to_self_only = true;
    r.tapped_condition_filter = l.tapped_cond_filter;
    r.tapped_condition_compare = l.tapped_cond_compare;
    r.tapped_unless_life = l.tapped_unless_life;
    return true;
}

// Mox Diamond / Chrome Mox: as this card would enter, its owner may discard a matching card (an
// additional cost); if they don't, it goes to its owner's graveyard instead (614.1a
// self-replacement).
static bool row_discard_else_graveyard(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.valid_card_self || !l.dest_is_battlefield || !l.replace_with_discard_else_grave) return false;
    r.kind = Effect::Replacement::DISCARD_ELSE_GRAVEYARD;
    r.applies_to_self_only = true;
    r.discard_else_filter = l.discard_else_filter.empty() ? "Card" : l.discard_else_filter;
    return true;
}

static bool row_cant_be_countered_self(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.valid_card_self || !l.layer_cant_happen || l.valid_sa_filter != "Spell") return false;
    r.kind = Effect::Replacement::CANT_BE_COUNTERED;
    r.applies_to_self_only = true;
    // Spell-mastery gate (Exquisite Firecraft): carried onto the replacement and re-evaluated at
    // counter time. Empty = the unconditional self form.
    r.cant_counter_present = l.cant_counter_present;
    r.cant_counter_zone    = l.cant_counter_zone;
    r.cant_counter_compare = l.cant_counter_compare;
    return true;
}

// Hexing Squelcher: "Spells you control can't be countered." A continuous, battlefield-active
// (ActiveZones$ Battlefield) can't-be-countered replacement scoped by a ValidSA$ filter (e.g.
// Spell.YouCtrl) rather than the source spell itself. Consulted at counter-resolution time against
// every spell on the stack (614.13/CantHappen).
static bool row_cant_be_countered_battlefield(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.layer_cant_happen || !l.active_zones_battlefield || l.valid_card_self || l.valid_sa_filter.empty())
        return false;
    r.kind = Effect::Replacement::CANT_BE_COUNTERED;
    r.applies_to_self_only = false;
    r.from_battlefield = true;
    r.valid_sa_filter = l.valid_sa_filter;
    return true;
}

// The cards ValidCard$ names go to exile instead of a graveyard (Dauthi Voidwalker exiles an
// opponent's with a void counter; Leyline of the Void plain-exiles — distinguished by the SVar).
static bool row_exile_instead_of_graveyard(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.dest_is_graveyard || !l.replace_with_exile || l.valid_card_filter.empty() ||
        !l.active_zones_battlefield)
        return false;
    r.kind = Effect::Replacement::EXILE_INSTEAD_OF_GRAVEYARD;
    r.applies_to_self_only = false;
    r.valid_card = l.valid_card_filter;
    r.with_void_counter = l.replace_with_void_counter;
    return true;
}

// Gaea's Will's GraveToExile: an Effect's own exile-instead, the cards it watches read for its
// controller.
static bool row_effect_exile_instead_of_graveyard(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.dest_is_graveyard || !l.replace_with_exile || l.valid_card_filter.empty() || !l.active_zones_command)
        return false;
    r.kind = Effect::Replacement::EXILE_INSTEAD_OF_GRAVEYARD;
    r.valid_card = l.valid_card_filter;
    r.with_void_counter = l.replace_with_void_counter;
    return true;
}

// Containment Priest: a non-token creature that wasn't cast is exiled instead of entering the
// battlefield (614.1a). The replacement applies to any such creature entering the battlefield
// while this permanent is on the battlefield.
static bool row_exile_instead_of_etb(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.dest_is_battlefield || !l.replace_with_exile || !l.valid_card_uncast_creature ||
        !l.active_zones_battlefield)
        return false;
    r.kind = Effect::Replacement::EXILE_INSTEAD_OF_ETB;
    r.applies_to_self_only = false;
    return true;
}

// Grafdigger's Cage: creature cards in graveyards and libraries can't enter the battlefield
// (614.13). This is a prevention (Prevent$ True) — the moving card simply doesn't enter and stays
// in its origin zone, distinct from Containment Priest's exile-instead replacement above.
static bool row_prevent_etb_from_zones(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.dest_is_battlefield || !l.prevent_true || !l.valid_lki_creature || !l.active_zones_battlefield ||
        !(l.origin_graveyard || l.origin_library) || l.origin_elsewhere)
        return false;
    r.kind = Effect::Replacement::PREVENT_ETB_FROM_ZONES;
    r.applies_to_self_only = false;
    r.prevent_from_graveyard = l.origin_graveyard;
    r.prevent_from_library = l.origin_library;
    return true;
}

// Jace, Wielder of Mysteries: "If you would draw a card while your library has no cards in it, you
// win the game instead." (CR 104.3a, 121.6). The controller's own draw, from an empty library; what
// replaces it is the ReplaceWith$ body, offered with the other replacements of that draw
// (replacement::collect_draw_replacements).
static bool row_draw_empty_win(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.replace_with_win || !l.valid_player_you || !l.active_zones_battlefield) return false;
    if (l.cant_counter_present != "Card.YouOwn" || l.cant_counter_zone != "Library" || l.cant_counter_compare != "EQ0")
        return false;
    r.kind = Effect::Replacement::DRAW_REPLACED;
    r.draw_from_empty_library = true;
    return true;
}

// Hullbreacher: "If an opponent would draw a card except the first one they draw in each of their
// draw steps, instead you create a Treasure token." The body runs in place of the draw, for this
// replacement's controller (CR 121.6).
static bool row_draw_by_opponent(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.valid_player_opponent || !l.active_zones_battlefield || l.replace_with_body.empty()) return false;
    r.kind = Effect::Replacement::DRAW_REPLACED;
    r.draw_by_opponent = true;
    r.draw_not_first_in_step = l.not_first_in_draw_step;
    return true;
}

// Quantum Riddler: "As long as you have one or fewer cards in hand, if you would draw one or more
// cards, you draw that many cards plus one instead." (CR 614.1). A MODIFYING draw replacement —
// Event$ DrawCards, ValidPlayer$ You (the source controller's own draws), whose ReplaceWith$ SVar
// is a DB$ Draw with NumCards$ ReplaceCount$Number/Plus.K: the draw count is increased by K. The
// optional CheckSVar$/SVarCompare$ gate ("one or fewer cards in hand") is carried onto the
// replacement and re-evaluated for the drawing player at draw time
// (replacement::draw_count_bonus). General over any additive draw replacement.
static bool row_draw_add(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.active_zones_battlefield || !l.valid_player_you || l.replace_with_svar.empty() || l.draw_add <= 0)
        return false;
    r.kind = Effect::Replacement::DRAW_ADD;
    r.applies_to_self_only = false;
    r.draw_add = l.draw_add;
    if (!l.draw_check_svar.empty()) {
        r.draw_condition_count_expr = l.draw_condition_count_expr;
        r.draw_condition_compare = l.draw_svar_compare;
    }
    return true;
}

// Choke: matching lands don't untap during their controllers' untap steps (614.1d).
static bool row_skip_untap_subtype(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.layer_cant_happen || l.untap_valid_subtype.empty() || l.untap_step_of_another) return false;
    r.kind = Effect::Replacement::SKIP_UNTAP;
    r.applies_to_self_only = false;
    r.valid_subtype = l.untap_valid_subtype;
    return true;
}

// Damping Sphere: "If a land is tapped for two or more mana, it produces {C} instead of any other
// type and amount." A ProduceMana replacement (614.1) — when a permanent of the named type is
// tapped for >= ManaAmount mana, replace its production with that much of the ReplaceMana color.
static bool row_produce_mana(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.replace_with_produce_mana || !l.active_zones_battlefield || l.produce_valid_type.empty() ||
        l.produce_min_amount < 1)
        return false;
    r.kind = Effect::Replacement::PRODUCE_MANA;
    r.applies_to_self_only = false;
    r.produce_valid_type = l.produce_valid_type;
    r.produce_min_amount = l.produce_min_amount;
    r.produce_replacement_color = l.produce_replacement_color;
    return true;
}

// Grim Monolith: "This artifact doesn't untap during your untap step." (614.1d) — a
// self-referential untap-prevention (ValidCard$ Card.Self). ValidStepTurnToController$ You is
// implicit in a 2-player game (a permanent only untaps during its controller's untap step), so it
// needs no extra gating here.
static bool row_skip_untap_self(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.layer_cant_happen || !l.valid_card_self || !l.untap_valid_subtype.empty() || l.untap_step_of_another)
        return false;
    r.kind = Effect::Replacement::SKIP_UNTAP;
    r.applies_to_self_only = true;
    return true;
}

// Veil of Summer's AntiMagic: "Spells you control can't be countered this turn."
static bool row_effect_cant_be_countered(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.layer_cant_happen || !filter_names_token(l.valid_sa_filter, "YouCtrl")) return false;
    r.kind = Effect::Replacement::CANT_BE_COUNTERED;
    r.applies_to_self_only = false;
    r.valid_sa_filter = l.valid_sa_filter;
    return true;
}

// Theorist's Proxy's AntiMagic: the spell the Effect remembers can't be countered.
static bool row_effect_cant_counter_remembered(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.layer_cant_happen || l.valid_card_filter != "Card.IsRemembered" || l.valid_sa_filter != "Spell") return false;
    r.kind = Effect::Replacement::CANT_BE_COUNTERED;
    r.protects_remembered = true;
    return true;
}

// Maze of Ith's RPrevent1/RPrevent2: prevent all combat damage dealt by (ValidSource$) or to
// (ValidTarget$) the object the Effect remembers (CR 615).
static bool row_effect_prevent_combat_damage(const ReplacementLine &l, Effect::Replacement &r) {
    if (!l.prevent_true || !l.is_combat) return false;
    r.prevent_by_remembered = filter_names_token(l.valid_source, "IsRemembered");
    r.prevent_to_remembered = filter_names_token(l.valid_target, "IsRemembered");
    if (!r.prevent_by_remembered && !r.prevent_to_remembered) return false;
    r.kind = Effect::Replacement::PREVENT_COMBAT_DAMAGE;
    return true;
}

// Every replacement a script can express: an Event$, the host it is written on, the reader that
// says whether this line is that form and fills it in, whether it runs its ReplaceWith$ body (parsed
// like any SVar, Effect::Replacement::replace_with) rather than reading it into fields, and the
// params the row acts on, beside the Event$ every row has. A line yields each row it matches, in
// order.
static const struct {
    const char *event;
    ReplacementHost host;
    bool (*read)(const ReplacementLine &, Effect::Replacement &);
    bool runs_body;
    const char *reads;
} kReplacementRows[] = {
    {"Moved", ReplacementHost::CARD, row_enters_tapped, false, "ValidCard Destination ReplaceWith"},
    {"Moved", ReplacementHost::CARD, row_enters_tapped_conditional, false, "ValidCard Destination ReplaceWith"},
    {"Moved", ReplacementHost::CARD, row_discard_else_graveyard, false, "ValidCard Destination ReplaceWith"},
    {"Counter", ReplacementHost::CARD, row_cant_be_countered_self, false,
     "ValidCard ValidSA Layer IsPresent PresentZone PresentCompare"},
    {"Counter", ReplacementHost::CARD, row_cant_be_countered_battlefield, false, "ValidSA Layer ActiveZones"},
    {"Moved", ReplacementHost::CARD, row_exile_instead_of_graveyard, false, "ValidCard Destination ReplaceWith ActiveZones"},
    {"Moved", ReplacementHost::CARD, row_exile_instead_of_etb, false, "ValidCard Destination ReplaceWith ActiveZones"},
    {"Moved", ReplacementHost::CARD, row_prevent_etb_from_zones, false,
     "ValidLKI Origin Destination Prevent Layer ActiveZones"},
    {"Draw", ReplacementHost::CARD, row_draw_empty_win, true,
     "ValidPlayer IsPresent PresentZone PresentCompare ReplaceWith ActiveZones"},
    {"Draw", ReplacementHost::CARD, row_draw_by_opponent, true, "ValidPlayer NotFirstCardInDrawStep ReplaceWith ActiveZones"},
    {"DrawCards", ReplacementHost::CARD, row_draw_add, false, "ValidPlayer CheckSVar SVarCompare ReplaceWith ActiveZones"},
    {"Untap", ReplacementHost::CARD, row_skip_untap_subtype, false, "ValidCard ValidStepTurnToController Layer ActiveZones"},
    {"ProduceMana", ReplacementHost::CARD, row_produce_mana, false, "ValidCard ManaAmount ReplaceWith ActiveZones"},
    {"Untap", ReplacementHost::CARD, row_skip_untap_self, false, "ValidCard ValidStepTurnToController Layer"},
    {"Counter", ReplacementHost::EFFECT, row_effect_cant_be_countered, false, "ValidSA Layer"},
    {"Counter", ReplacementHost::EFFECT, row_effect_cant_counter_remembered, false, "ValidCard ValidSA Layer"},
    {"Moved", ReplacementHost::EFFECT, row_effect_exile_instead_of_graveyard, false,
     "ValidCard Destination ReplaceWith ActiveZones"},
    {"DamageDone", ReplacementHost::EFFECT, row_effect_prevent_combat_damage, false, "Prevent IsCombat ValidSource ValidTarget"},
};

// Is `key` a param no row needs to act on: the event's name, the card's text, Forge's own note on
// the event it hands on?
static bool replacement_param_prose(const std::string &key) {
    return key == "Event" || key == "Description" || key == "Secondary" || key == "ReplacementResult";
}

// Appends what the replacement line yields on `host`, returning how many it did. A param none of
// the rows it yielded acts on is a finding: a line may match on some params and say more.
static size_t read_replacement_rows(const std::string &line, const std::map<std::string, std::string> &svars,
                                    ReplacementHost host, std::vector<Effect::Replacement> &out) {
    const ReplacementLine l = read_replacement_line(line, svars);
    size_t yielded = 0;
    std::vector<std::string> read;
    for (const auto &row : kReplacementRows) {
        if (row.host != host || l.event != row.event) continue;
        Effect::Replacement r;
        if (!row.read(l, r)) continue;
        if (row.runs_body)
            r.replace_with = intern_ability_def(parse_svar_ability(l.replace_with_body, AbilityDef::TRIGGERED, svars, ""));
        out.push_back(std::move(r));
        yielded++;
        for (const std::string &key : split(row.reads, ' ')) read.push_back(key);
    }
    if (yielded == 0) return 0;
    for (const auto &param : l.params)
        if (!replacement_param_prose(param.first) && std::find(read.begin(), read.end(), param.first) == read.end())
            parse_finding("replacement_param", l.event + "." + param.first, param.first + "$ " + param.second);
    return yielded;
}

// Parses R: replacement-effect lines from a card script into the Effect::Replacement kinds they
// express; an R: line of no recognized kind yields nothing.
static std::vector<Effect::Replacement> parse_replacement_effects(const std::string& script,
                                                                   const std::map<std::string, std::string>& svars) {
    std::vector<Effect::Replacement> result;

    for (const auto& line : multi_values_from_script(script, "R")) {
        const FindingLine finding_line("R:" + line);
        const size_t line_first = result.size();  // the replacements this line yields start here
        read_replacement_rows(line, svars, ReplacementHost::CARD, result);
        for (size_t i = line_first; i < result.size(); ++i) result[i].script_line = intern_script_line("R:" + line);
        if (result.size() == line_first) parse_finding("replacement", param_value(line, "Event"), "yields no replacement");
    }

    return result;
}
// ── Parser findings (parse.h) ──────────────────────────────────────────────────────────────────

bool parse_card_findings(const std::string &path, CardData &card, std::vector<ParseFinding> &findings) {
    std::vector<ParseFinding> *saved = g_findings;
    g_findings = &findings;
    const bool ok = parse_card_file(path, card);
    g_findings = saved;
    return ok;
}

bool parse_token_findings(const std::string &script_name, Token &tok, std::vector<ParseFinding> &findings) {
    std::vector<ParseFinding> *saved = g_findings;
    g_findings = &findings;
    const bool ok = parse_token_file(script_name, tok);
    g_findings = saved;
    return ok;
}

// Records a finding against the script line in scope, while a findings parse runs.
void parse_finding(const char *kind, const std::string &name, const std::string &detail) {
    if (g_findings == nullptr) return;
    g_findings->push_back({kind, name, detail, g_finding_line});
}

bool script_int(const std::string &value, int &out, const std::string &name) {
    if (parse_int_literal(value, out)) return true;
    parse_finding("number", name, name + " " + value + " is no literal number");
    return false;
}

// True when `tok` is a run of mana symbols parse_mana_cost reads: generic amounts, the colour and
// colourless letters, snow, X, hybrid ("W/U", "2/W") and Phyrexian ("W/P", "WP") pips.
static bool is_mana_cost_token(const std::string &tok) {
    if (tok.empty()) return false;
    for (char c : tok)
        if (!std::isdigit(static_cast<unsigned char>(c)) && std::strchr("WUBRGCSXP/", c) == nullptr) return false;
    return true;
}

// The space-separated tokens of a cost string, a token's "<...>" argument kept whole (its label may
// hold spaces: "Sac<1/Creature.Other/another creature>").
static std::vector<std::string> cost_tokens(const std::string &cost_str) {
    std::vector<std::string> out;
    std::string cur;
    int depth = 0;
    for (char c : cost_str) {
        if (c == '<') depth++;
        if (c == '>' && depth > 0) depth--;
        if (c == ' ' && depth == 0) {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
            continue;
        }
        cur += c;
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

// True for a mana token every cost parser pays: a generic amount or one colour or colourless
// letter. Only a printed ManaCost: keeps a hybrid or Phyrexian pip as what it is.
static bool is_plain_mana_token(const std::string &tok) {
    if (tok.size() == 1 && std::strchr("WUBRGC", tok[0]) != nullptr) return true;
    return !tok.empty() && std::all_of(tok.begin(), tok.end(), [](unsigned char c) { return std::isdigit(c); });
}

// The name of the cost: finding for token `tok`: a token's own name ("Sac<2/Land>" → "Sac"), or
// what kind of mana symbol it is.
static std::string cost_finding_name(const std::string &tok) {
    if (is_plain_mana_token(tok)) return "Mana";
    if (tok == "X") return tok;
    if (!is_mana_cost_token(tok)) return tok.substr(0, tok.find('<'));
    if (tok.find('P') != std::string::npos) return "Phyrexian";
    return tok.find('S') != std::string::npos ? "Snow" : "Hybrid";
}

// The '/'-separated parts of cost token <name><...> ("Sac<1/Creature/a creature>" → "1", "Creature",
// "a creature"); false when `tok` is no such token.
static bool cost_token_arg(const std::string &tok, const char *name, std::vector<std::string> &parts) {
    const std::string open = std::string(name) + "<";
    if (tok.rfind(open, 0) != 0 || tok.back() != '>') return false;
    parts = split(tok.substr(open.size(), tok.size() - open.size() - 1), '/');
    return true;
}

// Reads a literal count; false for an empty or non-numeric one (X, an SVar name).
static bool read_cost_count(const std::string &text, int &count) {
    if (text.empty() || text[0] == '-') return false;
    return parse_int_literal(text, count);
}

// The plain keywords (a K: line no kKeywordTable entry parses) some rule of the engine reads from
// a keyword list: combat (action_processor.cpp), damage (components/damage.cpp), targeting,
// keyword-triggered abilities (keyword_triggered_ability, state_manager_statics.cpp), day/night,
// the city's blessing. A keyword missing here is a name nothing acts on.
static bool plain_keyword_modelled(const std::string &keyword) {
    static const char *const kExact[] = {"Flying", "Reach", "First Strike", "Double Strike", "Deathtouch",
        "Lifelink", "Trample", "Vigilance", "Menace", "Haste", "Indestructible", "Hexproof", "Shroud", "Flash",
        "Shadow", "Infect", "Wither", "Exalted", "Daybound", "Nightbound", "Ascend", kCantBlockKeyword};
    static const char *const kPrefix[] = {"Mobilize:", "Protection from ", "Protection:"};
    for (const char *k : kExact)
        if (keyword == k) return true;
    for (const char *k : kPrefix)
        if (keyword.rfind(k, 0) == 0) return true;
    return false;
}

// A plain keyword's name without its arguments ("Bushido:1" → "Bushido", "Protection from blue" →
// "Protection").
static std::string keyword_finding_name(const std::string &keyword) {
    std::string name = keyword.substr(0, keyword.find(':'));
    if (name.rfind("Protection from", 0) == 0) return "Protection";
    if (name.rfind("Hexproof from", 0) == 0) return "Hexproof from";
    return name;
}

// An AlternativeCost param whose value is what the cast path assumes anyway: its own card, cast by
// its controller, from any zone the card can be cast from.
static bool alt_cost_param_assumed(const std::string &key, const std::string &value) {
    if (key == "Mode" || key == "Cost" || key == "Description" || key == "Secondary") return true;
    if (key == "ValidSA") return value == "Spell" || value == "Spell.Self";
    if (key == "ValidCard") return value == "Card.Self";
    if (key == "ValidPlayer") return value == "You";
    return key == "EffectZone" && value == "All";
}

// The S: modes the engine applies (state_manager_statics.cpp, rules_modifying.cpp; EtbCounter is the
// etbCounter keyword's own). AlternativeCost lines are parsed apart (parse_card_face_body).
static bool static_mode_modelled(const std::string &mode) {
    static const char *const kModes[] = {"Continuous", "CantBeActivated", "CantBeCast", "RaiseCost", "ReduceCost",
        "SetCost", "MustAttack", "ManaConvert", "ManaRestriction", "DisableTriggers", "CantAttack", "CantBlock",
        "CantBlockBy", "CantPreventDamage", "EtbCounter"};
    for (const char *m : kModes)
        if (mode == m) return true;
    return false;
}

// The params the reader of each S: mode acts on: the mode's own, and with `gated` the gate of
// ActiveStatic::condition_met, which that mode's reader checks. Any other param on the mode reads
// as nothing, whichever branch of parse_one_static_ability consumes it.
static bool static_mode_reads(const std::string &mode, const std::string &key) {
    static const struct {
        const char *mode;
        bool gated;
        const char *keys;
    } kModeKeys[] = {
        {"Continuous", true,
         "Affected AffectedDefined AffectedZone ExcludeZone AddPower AddToughness AddKeyword AddHiddenKeyword AddAbility "
         "AddTrigger AddSVar "
         "AddType GainsAbilitiesOf GainsAbilitiesOfZones "
         "SetPower SetToughness SetColor AddColor SetMaxHandSize RemoveLandTypes RemoveCardTypes RemoveAllAbilities "
         "AdjustLandPlays MayLookAt MayPlay MayPlayWithoutManaCost MayPlayWithFlash MayPlayDontGrantZonePermissions MayPlayPlayer "
         "CharacteristicDefining"},
        {"RaiseCost", false, "Amount Type Relative Activator ValidCard"},
        {"ReduceCost", false, "Amount Type Activator ValidCard ValidTarget"},
        {"SetCost", true, "Amount Type RaiseTo ValidCard"},
        {"CantBeCast", true, "ValidCard Caster NumLimitEachTurn OnlySorcerySpeed Origin cmcGT"},
        {"CantBeActivated", false, "ValidCard ValidSA AffectedZone Activator"},
        {"CantAttack", true, "ValidCard Target"},
        {"CantBlock", true, "ValidCard"},
        {"CantBlockBy", true, "ValidAttacker ValidBlocker"},
        {"CantPreventDamage", true, "IsCombat ValidSource"},
        {"MustAttack", true, "ValidCreature"},
        {"DisableTriggers", false, "ValidCause ValidMode Destination"},
        {"ManaConvert", false, "ManaConversion ValidPlayer ValidCard ValidSA"},
        {"ManaRestriction", false, "ValidSource InvertValidSource"},
    };
    if (key == "Mode" || key == "Description" || key == "Secondary" || key == "EffectZone") return true;
    for (const auto &row : kModeKeys) {
        if (mode != row.mode) continue;
        if (row.gated)
            for (const char *gate : {"Condition", "CheckSVar", "SVarCompare", "IsPresent", "PresentZone", "PresentCompare"})
                if (key == gate) return true;
        const std::vector<std::string> keys = split(row.keys, ' ');
        return std::find(keys.begin(), keys.end(), key) != keys.end();
    }
    return true;  // a mode the engine doesn't apply is its own finding (static_mode)
}

// A static param read as nothing: the param of `sa` with this value has no effect.
static void static_value_finding(const StaticAbility &sa, const std::string &key, const std::string &value) {
    parse_finding("static_param", key, sa.category + " " + key + "$ " + value);
}

// A static's AddPower$ / AddToughness$: a literal integer is `literal`; any other value is an SVar
// reference kept in `expr` as the expression evaluate_svar reads while the static applies. A leading
// '-' negates the reference (Death's Shadow's "-X": minus X's value), read as the expression with a
// /Negative step. A Count$Compare takes no steps of its own, so its negation is a finding, as is a
// value naming no SVar that the evaluator cannot read.
static void read_static_pt_change(const StaticAbility &sa, const std::string &key, const std::string &value,
                                  const std::map<std::string, std::string> &svars, int &literal,
                                  std::string &expr) {
    if (value.empty() || parse_int_literal(value, literal)) return;
    const bool negated = value[0] == '-';
    const std::string name = negated ? value.substr(1) : value;
    const std::string body = svar_or_literal(svars, name);
    if (negated && body.rfind("Count$Compare ", 0) == 0) {
        static_value_finding(sa, key, value);
        return;
    }
    if (svars.find(name) == svars.end() && !svar_expr_recognized(body)) {
        static_value_finding(sa, key, value);
        return;
    }
    expr = negated ? body + "/Negative" : body;
}

// The forms of a whole static line its reader does not honour, each named for what is ignored.
static void static_form_findings(const StaticAbility &sa, const std::string &line,
                                 const std::map<std::string, std::string> &svars) {
    // The gates ActiveStatic::condition_met evaluates by name.
    if (!sa.condition.empty() && !static_condition_row(sa.condition))
        static_value_finding(sa, "Condition", sa.condition);
    // gather_active_statics reads a counters_ qualifier of Affected$ as a gate on the source itself.
    if (sa.category == "Continuous") {
        // The layer appliers act on the battlefield; only a play permission and a colour reach past
        // it (affected_zone_matches).
        const bool layered = sa.add_power != 0 || sa.add_toughness != 0 || !sa.add_power_svar.empty() ||
                             !sa.add_toughness_svar.empty() || !sa.add_keyword.empty() || !sa.add_type.empty() ||
                             !sa.set_power_svar.empty() || !sa.set_toughness_svar.empty() || sa.remove_all_abilities;
        if (layered && !sa.affected_zone.empty() && sa.affected_zone != "Battlefield")
            static_value_finding(sa, "AffectedZone", sa.affected_zone);
        // A hand size or land drop belongs to the static's controller (state_manager.cpp,
        // rules_modifying.cpp).
        if ((sa.set_max_hand_size != 0 || sa.adjust_land_plays != 0) && sa.affected != "You")
            static_value_finding(sa, "Affected", sa.affected);
    } else if (sa.category == "CantBeCast") {
        // cast_prohibited takes the first form that matches: the Origin$ zones, the opponent lock
        // (a blanket one unless it is Lavinia's bound, its ValidCard$ then read by mv_land_bound),
        // the per-turn limit (on noncreature spells), or the ValidCard$ filter; only the opponent
        // forms read the gate.
        const bool origin = sa.cant_cast_from_graveyard || sa.cant_cast_from_library;
        const bool opponent_filter_read = sa.cant_cast_cmc_gt_land;
        if (!sa.cant_cast_filter.empty() && sa.cant_cast_filter != "Card" &&
            (origin || (sa.cant_cast_by_opponent && !opponent_filter_read)))
            static_value_finding(sa, "ValidCard", sa.cant_cast_filter);
        if (sa.cant_cast_limit_per_turn > 0 && sa.cant_cast_filter != "Card.nonCreature")
            static_value_finding(sa, "NumLimitEachTurn", std::to_string(sa.cant_cast_limit_per_turn));
        if (sa.cant_cast_cmc_gt_land && !sa.cant_cast_by_opponent) static_value_finding(sa, "cmcGT", "Land");
        if (sa.only_sorcery_speed && !sa.cant_cast_by_opponent) static_value_finding(sa, "OnlySorcerySpeed", "True");
        if (!sa.cant_cast_by_opponent && (!sa.condition.empty() || !sa.check_svar_expr.empty() || !sa.present_filter.empty()))
            parse_finding("static_param", "Condition", "CantBeCast reads its gate on Caster$ Opponent only: " + line);
    } else if (sa.category == "CantBeActivated") {
        // The chosen-name form leaves mana abilities usable and every other form stops them
        // (rules_mod::activation_prohibited), whatever ValidSA$ says.
        const std::string valid_sa = param_value(line, "ValidSA");
        if (valid_sa != (sa.match_named_card ? "Activated.!ManaAbility" : "Activated"))
            static_value_finding(sa, "ValidSA", valid_sa);
        const std::string zone = param_value(line, "AffectedZone");
        if (!zone.empty() && zone != "Battlefield") static_value_finding(sa, "AffectedZone", zone);
    } else if (sa.category == "ManaConvert") {
        if (sa.mana_conversion != "AnyType->AnyColor") static_value_finding(sa, "ManaConversion", sa.mana_conversion);
    } else if (sa.category == "SetCost") {
        if (!sa.set_cost_raise_to) parse_finding("static_form", "SetCost", "only a floor (RaiseTo$ True) is applied");
    }
    // A granted ability or trigger is parsed where it is granted, with no SVars but the one AddSVar$
    // names (parse_ability_body, parse_granted_trigger): parsed the same way here for its findings.
    if (g_findings == nullptr) return;
    const std::string add_ability = param_value(line, "AddAbility");
    if (!add_ability.empty() && svars.find(add_ability) == svars.end())
        parse_finding("svar_missing", add_ability, "AddAbility$ names no SVar");
    if (!sa.add_ability.empty()) parse_svar_ability(sa.add_ability, AbilityDef::ACTIVATED, {}, "");
    if (!sa.add_trigger.empty()) {
        std::map<std::string, std::string> trigger_svars;
        if (!sa.add_trigger_svar_name.empty()) trigger_svars[sa.add_trigger_svar_name] = sa.add_trigger_svar;
        parse_one_trigger(sa.add_trigger, trigger_svars, "");
    }
}

// Each keyword of an AddKeyword$ / KW$ list ("Trample & Haste") nothing reads is a keyword finding.
static void granted_keyword_findings(const std::string &spec) {
    for (const std::string &kw : split_keyword_list(spec))
        if (!granted_keyword_modelled(kw)) parse_finding("keyword", keyword_finding_name(kw), "granted: " + spec);
}

// A keyword a static or effect grants that some rule reads: a plain one or a Ward with a cost
// parse_ward_cost reads.
static bool granted_keyword_modelled(const std::string &keyword) {
    return plain_keyword_modelled(keyword) || keyword == "Ward" || keyword.rfind("Ward:", 0) == 0;
}

// Does the engine apply static `sa` from the zones its EffectZone$ names (CR 113.6b)? The
// battlefield (the default) for every static; a ReduceCost of the card's own cost (ValidCard$
// Card.Self) also from the stack, where it functions as its card is cast (CR 113.6d).
static bool static_effect_zone_modelled(const StaticAbility &sa) {
    return sa.effect_zone.empty() || sa.effect_zone == "Battlefield" || sa.self_reduction_functions() ||
           sa.may_cast_self_from_graveyard || (sa.category == "ManaRestriction" && sa.effect_zone == "All");
}

// A static param no branch of parse_one_static_ability reads, whose value is what the engine
// assumes anyway (a cosmetic description, a cost change applying to spells).
static bool static_param_assumed(const std::string &mode, const std::string &key, const std::string &value) {
    if (key == "Description" || key == "Secondary") return true;
    if (key == "Type") return (mode == "RaiseCost" || mode == "ReduceCost" || mode == "SetCost") && value == "Spell";
    // Damping Sphere's "for each other spell": read off its Amount$ SVar (raise_cost_per_spell_cast).
    if (key == "Relative") return mode == "RaiseCost" && value == "True";
    // A type-filtered CantBeActivated stops every activated ability (mana abilities too); the
    // chosen-name form leaves mana abilities usable (rules_mod::activation_prohibited).
    if (key == "ValidSA") return mode == "CantBeActivated" && (value == "Activated" || value == "Activated.!ManaAbility");
    // MustAttack applies to the static's own creature (apply_rules_modifying_effects).
    if (key == "ValidCreature") return mode == "MustAttack" && value == "Card.Self";
    // DisableTriggers suppresses the triggers of objects entering the battlefield (etb_triggers_suppressed).
    if (key == "ValidMode") return mode == "DisableTriggers" && (value == "ChangesZone,ChangesZoneAll" || value == "ChangesZone");
    if (key == "Destination") return mode == "DisableTriggers" && value == "Battlefield";
    return false;
}

// A trigger param no branch of read_trigger_line reads, that needs none: its description, the
// Execute$ parse_one_trigger reads, the battlefield as the zone it functions from.
static bool trigger_param_assumed(const std::string &key, const std::string &value) {
    (void)value;
    return key == "TriggerDescription" || key == "Execute" || key == "Secondary";
}

// The keys read_trigger_line has a branch for (it reports any other itself).
static bool read_by_trigger_branch(const std::string &key) {
    static const char *const kKeys[] = {"ValidSource", "ValidTarget", "Activator", "AttackingPlayer", "Phase",
        "ValidPlayer", "ValidActivatingPlayer", "ValidSA", "Origin", "Destination", "ValidCard", "ValidCards",
        "FirstCardInDrawStep", "Number", "Attacked", "CombatDamage", "ActivatorThisTurnCast"};
    for (const char *k : kKeys)
        if (key == k) return true;
    return false;
}

// Does a param of a key `mode` reads have a value its reader honours? `floating`: the trigger sits
// on an Effect (TriggerZones$ Command).
static bool trigger_value_read(const TriggerMode &mode, const TriggerLine &t, const std::string &key,
                               const std::string &value, bool floating) {
    if (key == "ValidCard" || key == "ValidCards") return mode.card_read && mode.card_read(value, floating);
    if (key == "ValidSource") return mode.source_read && mode.source_read(value);
    if (key == "ValidTarget") {
        if (!mode.valid_target) return false;
        const std::vector<std::string> values = split(mode.valid_target, ' ');
        return std::find(values.begin(), values.end(), value) != values.end();
    }
    if (key == "ValidPlayer") return value == "You" || value == "Player";
    if (key == "ValidActivatingPlayer") return value == "You" || value == "Player" || value == "Opponent";
    if (key == "ValidSA") return value == "Spell" || value == "Spell.ManaFromCard.StrictlySelf" || value.rfind("Spell.ManaSpent ", 0) == 0;
    if (key == "Activator" || key == "AttackingPlayer") return value == "You" || value == "Player";
    if (key == "Attacked") return value == "You,Planeswalker.YouCtrl";
    if (key == "CombatDamage") return value == "True";
    if (key == "FirstCardInDrawStep") return value == "False";
    if (key == "Number") return t.draw_number_eq > 0;
    if (key == "ActivatorThisTurnCast") return t.cast_count_eq > 0;
    return true;
}

// Reports the params of a bound trigger line that its mode's reader does not honour: a key the mode
// does not read, or a value of one it does. Every mode reads the gates and optionality of
// bind_trigger_line.
static void trigger_form_findings(const std::string &line, const TriggerLine &t) {
    static const char *const kEveryMode[] = {"Mode", "Execute", "TriggerDescription", "Secondary", "TriggerZones",
        "OptionalDecider", "IsPresent", "PresentCompare", "CheckSVar", "SVarCompare", "Revolt", "ResolvedLimit",
        "ActivationLimit", "NoResolvingCheck", "Static"};
    const TriggerMode &mode = *trigger_mode_named(t.mode);
    const std::string zones = param_value(line, "TriggerZones");
    const bool floating = zones.find("Command") != std::string::npos;
    size_t pos = 0;
    std::string key, value;
    while (next_param(line, pos, key, value)) {
        bool every_mode = false;
        for (const char *k : kEveryMode) every_mode = every_mode || key == k;
        if (every_mode || !read_by_trigger_branch(key)) continue;
        if (trigger_mode_reads_key(mode, key) && trigger_value_read(mode, t, key, value, floating)) continue;
        if (key == "ValidCard" || key == "ValidCards")
            parse_finding("trigger_form", t.mode + ".ValidCard", key + "$ " + value);
        else
            parse_finding("trigger_param", key, t.mode + " " + key + "$ " + value);
    }
}
