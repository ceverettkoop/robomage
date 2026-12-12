#ifndef ORDERER_H
#define ORDERER_H

#include "../ecs/system.h"
#include "../ecs/entity.h"
#include "../components/cast_option.h"
#include "../components/zone.h"
#include "../object_ref.h"
#include <vector>
#include <memory>

struct Deck;
struct Ability;

class Orderer : public System, public std::enable_shared_from_this<Orderer>{

public:
    static void init();
    // exile_face_down (CR 708): when true and destination is EXILE, the card is exiled FACE DOWN —
    // its Zone::is_face_down flag is set (its identity stays hidden from the opponent until an
    // effect turns it face up).
    void add_to_zone(bool on_bottom, Entity target, Zone::ZoneValue destination, bool exile_face_down = false);

    // CR 708.3: `card` is turned face down as `how` says (a face-down row of kSpellOverlayRows) and
    // put onto the battlefield, and true. What would enter is that face, so a rule or effect that
    // keeps it off the battlefield leaves the card as it was, where it was, and false (CR 701.58f).
    bool put_onto_battlefield_face_down(Entity card, SpellOverlay how);
    // Place a freshly-created entity directly on top of the stack (CR 707.10: a spell copy is
    // *created* on the stack, it does not move there from another zone). Adds a STACK Zone owned
    // by `controller`, sets it as the new top (distance_from_top 0, shifting the rest down), and
    // marks it publicly revealed — but fires NO CARD_CHANGED_ZONE event and NO MOVE_TO_ZONE
    // replacement, so an Origin$ Hand / leaves-a-zone trigger or move replacement can't mis-match
    // an object that was never in that zone. Use for copies/tokens that come into existence on the
    // stack rather than add_to_zone (which models a genuine zone transition).
    void place_created_on_stack(Entity target, Zone::Ownership controller);
    // The same for an object that comes into existence in `owner`'s exile (CR 722.3c).
    void place_created_in_exile(Entity target, Zone::Ownership owner);
    // An object that was no card ceases to exist where it is (CR 704.5e).
    void remove_created_object(Entity target);
    // Take a spell or ability off the stack without resolving it: countered (CR 701.5a), exiled
    // from the stack (Mindbreak Trap), or removed as it fails to resolve (CR 608.3b). A card goes
    // to `destination`, or to exile when it was cast with flashback (CR 702.34a). A copy of a
    // spell (CR 707.10a) or an activated/triggered ability has no card, so it ceases to exist
    // without a zone change. A Saga chapter ability leaving this way releases its Saga's
    // sacrifice gate (CR 714.4). Returns true when a card moved into a zone (its landing zone may
    // differ from `destination` under a replacement effect).
    bool remove_from_stack(Entity target, Zone::ZoneValue destination);
    // The three stages of the card's move while it is cast (CR 601.2a / 601.2i / 733.1). The
    // card moves when the proposal begins, but its zone change becomes an EVENT only once the
    // spell becomes cast, so a proposal that is reversed leaves no trace behind.
    //   begin_cast_move: CR 601.2a — move `card` from its hand, graveyard, exile or library to the top of
    //     the stack, controlled by `caster`, as a new object (CR 400.7) whose identity is public.
    //     Returns the card's Zone as it was, for complete_cast_move / rewind_cast_move.
    //   complete_cast_move: CR 601.2i — the spell became cast: the move's CARD_CHANGED_ZONE event
    //     fires, and what the card carried in its old zone ends (a void counter in exile, the
    //     last-known information of its old battlefield object).
    //   rewind_cast_move: CR 601.5 / 733.1 — the proposal was reversed: the card returns to the
    //     zone and position `origin` records, as the same object it was, with no zone-change
    //     event. Its identity stays known to both players (it was revealed on the stack).
    Zone begin_cast_move(Entity card, Zone::Ownership caster, SpellOverlay overlay);
    void complete_cast_move(Entity card, const Zone &origin);
    void rewind_cast_move(Entity card, const Zone &origin);
    // Create a standalone ability entity and place it on the stack. `ability` must
    // already have source/controller/target populated. Returns the new entity.
    Entity push_ability_onto_stack(const Ability &ability, Zone::Ownership controller);
    // Replace the Ability of the stack object `ability_entity` (made by push_ability_onto_stack)
    // with `ability`, controlled by `controller` — how an activated ability put on the stack as its
    // activation began (CR 602.2a) takes its final choices once it becomes activated (CR 602.2b,
    // 601.2i).
    void set_stack_ability(Entity ability_entity, const Ability &ability,
                           Zone::Ownership controller);
    std::vector<Entity> get_library_contents(Zone::Ownership owner);
    // The top `n` cards of `owner`'s library, ordered so result[0] is the actual top card
    // (sorted by Zone::distance_from_top ascending); fewer than `n` if the library is smaller.
    // The single top-of-library accessor for scry/dig/surveil/rearrange/peek — get_library_contents
    // returns cards in arbitrary entity order, so reading the top must go through here rather than
    // re-sorting inline at each call site.
    std::vector<Entity> get_library_top(Zone::Ownership owner, size_t n);
    std::vector<Entity> get_hand(Zone::Ownership owner);
    // Puts `card` on its owner's library `depth` cards from the top (0 = the top), under the
    // cards already there: a top placement through add_to_zone (the same zone-change semantics)
    // that then sinks below the `depth` cards above it. A depth past the library's end leaves it
    // on the bottom.
    void put_in_library_at_depth(Entity card, size_t depth);
    // Shuffles `owner`'s library with the game generator, then as the random script's next outcome
    // says (random_script.h). `leaving` are cards about to leave it (a search's find), never one of
    // the script's named top cards.
    void shuffle_library(Zone::Ownership owner, const std::vector<Entity> &leaving = {});
    void generate_libraries(const Deck &deck_a, const Deck &deck_b);
    void draw_hands();
    // fire_draw_event=false suppresses the PLAYER_DREW_CARD trigger event (used for
    // opening-hand and mulligan draws, which are not "draws" that trigger abilities).
    void draw(Zone::Ownership player, size_t ct, bool fire_draw_event = true);
    // The post-replacement half of a single draw: move the top library card to hand
    // (or set the decked-out loss on an empty library), with the draw logs and the
    // PLAYER_DREW_CARD event. Called by the suspendable draw loops
    // (resume_pending_draws, effects::draw_n_with_replacements) once the replacement
    // question is settled.
    void perform_draw(Zone::Ownership player, bool fire_draw_event = true);
    // Apply a chosen dredge (CR 702.52a): mill `mill_ct`, return `source` from the
    // graveyard to hand, and log — the replaced draw's outcome.
    void apply_dredge(Zone::Ownership player, Entity source, int mill_ct);
    // Move the top `ct` cards of a player's library to their graveyard. Returns the
    // milled entities in mill order (top first).
    std::vector<Entity> mill(Zone::Ownership player, size_t ct);
    std::vector<Entity> get_graveyard(Zone::Ownership owner);
    std::vector<Entity> get_stack();
    // NOTE: the London mulligan and CR 103.6b opening-hand decision loops live in
    // game_driver.cpp's pregame gate (run_pregame_step) — loop-top, snapshot-safe
    // decisions driven by PregameState. Only the zone operations they use
    // (get_hand / add_to_zone / shuffle_library / draw) belong to the Orderer.
    // `how` is a face-down row of kSpellOverlayRows for cards that start face down (CR 708.3).
    std::vector<Entity> place_on_battlefield(const std::vector<std::string> &card_names,
                                             Zone::Ownership owner, SpellOverlay how = SpellOverlay::NONE);
    // Test-harness helper: start cards already in a player's graveyard (mirrors
    // place_on_battlefield) so graveyard-functioning cards can be exercised in isolation.
    std::vector<Entity> place_in_graveyard(const std::vector<std::string> &card_names,
                                           Zone::Ownership owner);
    // Test-harness helper: start cards already in a non-battlefield zone owned by a
    // player (graveyard/exile/sideboard) so zone-change effects that pull from those
    // zones (e.g. Karn's "from exile or outside the game") can be exercised in isolation.
    // No Permanent/Creature components are attached.
    std::vector<Entity> place_in_zone(const std::vector<std::string> &card_names,
                                      Zone::Ownership owner, Zone::ZoneValue zone);

    // Close the gap `target` leaves in its ordered zone (library, stack, graveyard, exile) as it
    // leaves, shifting the objects beneath it up one.
    void close_zone_gap(Entity target);

private:
    // How move_object reports and finishes a move: `library_depth` sinks a card put on top of a
    // library below that many cards (put_in_library_at_depth); `draw` reports it as a draw, an
    // opening-hand or mulligan draw when `opening_draw` (perform_draw); `face_down` turns it over as
    // it goes (put_onto_battlefield_face_down).
    struct MoveOptions {
            size_t library_depth = 0;
            bool draw = false;
            bool opening_draw = false;
            SpellOverlay face_down = SpellOverlay::NONE;
    };
    // The one zone move behind add_to_zone, put_in_library_at_depth and perform_draw (see
    // add_to_zone), reported as an observation event (state_format/events.h).
    void move_object(
        bool on_bottom, Entity target, Zone::ZoneValue destination, bool exile_face_down, const MoveOptions &opts);
    // CR 610.3: `host` has just left the battlefield, so the second one-shot effect of each "until"
    // exile waiting on it happens, all before anything else does (610.3d).
    void end_until_exiles(const ObjectRef &host);
};

#endif /* ORDERER_H */
