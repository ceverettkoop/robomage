#include "episode_browser.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "imgui.h"
#include "imgui_internal.h"
#include "modal.h"
#include "start_data.h"
#include "theme.h"
#include "tool_widgets.h"
#include "widgets.h"

namespace {

const char *const WINDOW = "Episodes###rmwork.episodes";

struct Column {
        const char *title;
        rmwork::IndexSort sort;
        float weight;  // > 0: stretches by it; else fixed, -chars wide
};

const Column COLUMNS[] = {
    {"Match", rmwork::IndexSort::NAME, 3.2f},
    {"Deck A", rmwork::IndexSort::DECK_A, 1.8f},
    {"Deck B", rmwork::IndexSort::DECK_B, 1.8f},
    {"Agents", rmwork::IndexSort::AGENTS, 1.6f},
    {"Result", rmwork::IndexSort::RESULT, -8.0f},
    {"Games", rmwork::IndexSort::GAMES, -7.0f},
    {"Decisions", rmwork::IndexSort::DECISIONS, -11.0f},
    {"Versions", rmwork::IndexSort::VERSIONS, -8.0f},
    {"Seed", rmwork::IndexSort::SEED, -9.0f},
};
const int COLUMN_COUNT = static_cast<int>(sizeof COLUMNS / sizeof COLUMNS[0]);

}  // namespace

static std::string count_text(long long n);
static std::string percent(double share);
static std::string seat_pair(const std::string &a, const std::string &b);
static std::string games_text(const rmwork::IndexedMatch &m);
static std::string match_tooltip(const rmwork::IndexedMatch &m);
static ImU32 result_color(const rmwork::IndexedMatch &m);
static void cell_text(const std::string &text, ImU32 color);

// "2,125".
static std::string count_text(long long n) {
    std::string digits = std::to_string(n < 0 ? -n : n), out;
    for (size_t i = 0; i < digits.size(); ++i) {
        if (i && (digits.size() - i) % 3 == 0) out += ',';
        out += digits[i];
    }
    return n < 0 ? "-" + out : out;
}

// "52.3%".
static std::string percent(double share) {
    char buf[16];
    std::snprintf(buf, sizeof buf, "%.1f%%", share * 100);
    return buf;
}

// The two seats' values as one cell: the value when both have it, else "a / b".
static std::string seat_pair(const std::string &a, const std::string &b) {
    if (a == b) return a;
    return (a.empty() ? "\xE2\x80\x94" : a) + " / " + (b.empty() ? "\xE2\x80\x94" : b);
}

// "3 ABA": the games with an episode and a letter each (A, B, = a draw, c the cap, q a quit, - never
// started).
static std::string games_text(const rmwork::IndexedMatch &m) {
    std::string out = std::to_string(m.games.size()) + " ";
    for (const rmwork::IndexedGame &g : m.games) {
        if (!g.played)
            out += '-';
        else if (g.winner >= 0)
            out += g.winner == 0 ? 'A' : 'B';
        else
            out += g.end_reason == "draw" ? '=' : g.end_reason == "cap" ? 'c' : 'q';
    }
    return out;
}

static std::string match_tooltip(const rmwork::IndexedMatch &m) {
    std::string out = m.log.empty() ? "No decision log found: the match cannot be opened in Replay" : m.log;
    out += "\n" + m.format + " \xC2\xB7 engine seed " + std::to_string(m.engine_seed) +
           (m.game_seed >= 0 ? " \xC2\xB7 game seed " + std::to_string(m.game_seed) : "");
    for (int s = 0; s < 2; ++s)
        out += std::string("\n") + (s == 0 ? "A  " : "B  ") + m.decks[static_cast<size_t>(s)] + "  " +
               m.agents[static_cast<size_t>(s)];
    for (const rmwork::IndexedGame &g : m.games) {
        out += "\nGame " + std::to_string(g.game) + ": ";
        if (!g.played)
            out += "never started (" + g.end_reason + ")";
        else
            out += (g.winner == 0      ? "A won"
                       : g.winner == 1 ? "B won"
                                       : "no winner") +
                   std::string(" (") + g.end_reason + "), " + g.first + " first, " + std::to_string(g.game_decisions) +
                   " decisions";
        out += ", " + std::to_string(g.steps) + " steps";
        if (g.plan_steps) out += " (" + std::to_string(g.plan_steps) + " plan steps)";
    }
    if (!m.log.empty()) out += "\nA double click opens it in Replay";
    return out;
}

static ImU32 result_color(const rmwork::IndexedMatch &m) {
    if (m.draws > 0 || m.capped > 0) return rmwork::tok().BAD;
    return m.winner >= 0 ? rmwork::tok().TEXT : rmwork::tok().DIM;
}

static void cell_text(const std::string &text, ImU32 color) {
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::TextUnformatted(text.c_str());
    ImGui::PopStyleColor();
}

namespace rmwork {

void EpisodeBrowser::open(const std::string &dir, const std::string &engine_workdir) {
    dir_ = dir;
    index_ = EpisodeIndex();
    stale_ = true;
    selected_ = -1;
    scan_.start(dir, engine_workdir);
    show();
}

void EpisodeBrowser::show() {
    open_ = true;
    appearing_ = true;
}

bool EpisodeBrowser::poll() {
    EpisodeIndex done;
    if (!scan_.take(&done)) return false;
    index_ = std::move(done);
    stale_ = true;
    selected_ = -1;
    return true;
}

void EpisodeBrowser::refresh() {
    if (!stale_) return;
    rows_ = index_rows(index_, filter_, sort_, descending_);
    stats_ = index_stats(index_, rows_);
    if (selected_ >= static_cast<int>(rows_.size())) selected_ = -1;
    stale_ = false;
}

const std::vector<size_t> &EpisodeBrowser::rows() {
    refresh();
    return rows_;
}

const IndexStats &EpisodeBrowser::stats() {
    refresh();
    return stats_;
}

void EpisodeBrowser::set_filter(const IndexFilter &f) {
    filter_ = f;
    std::snprintf(filter_text_, sizeof filter_text_, "%s", f.text.c_str());
    filter_.text = filter_text_;
    stale_ = true;
    selected_ = -1;
}

void EpisodeBrowser::set_sort(IndexSort sort, bool descending) {
    sort_ = sort;
    descending_ = descending;
    push_sort_ = true;
    stale_ = true;
    selected_ = -1;
}

EpisodeBrowserRequest EpisodeBrowser::activate(int row) {
    EpisodeBrowserRequest req;
    refresh();
    if (row < 0 || row >= static_cast<int>(rows_.size())) return req;
    const IndexedMatch &m = index_.matches[rows_[static_cast<size_t>(row)]];
    selected_ = row;
    req.kind = m.log.empty() ? EpisodeBrowserRequest::Kind::NO_LOG : EpisodeBrowserRequest::Kind::OPEN_MATCH;
    req.path = m.log.empty() ? m.name : m.log;
    return req;
}

std::string EpisodeBrowser::neighbour(const std::string &log, int step) {
    refresh();
    if (log.empty() || step == 0) return "";
    const int n = static_cast<int>(rows_.size());
    int at = -1;
    for (int i = 0; i < n && at < 0; ++i)
        if (index_.matches[rows_[static_cast<size_t>(i)]].log == log) at = i;
    if (at < 0) return "";
    const int dir = step > 0 ? 1 : -1;
    int left = step > 0 ? step : -step;
    for (int i = at + dir; i >= 0 && i < n; i += dir) {
        const std::string &next = index_.matches[rows_[static_cast<size_t>(i)]].log;
        if (next.empty()) continue;
        if (--left == 0) return next;
    }
    return "";
}

std::vector<std::string> EpisodeBrowser::summary_lines() {
    refresh();
    const IndexStats &st = stats_;
    std::vector<std::string> out;
    out.push_back(count_text(static_cast<long long>(st.matches)) + (st.matches == 1 ? " match" : " matches") +
                  " \xC2\xB7 " + count_text(static_cast<long long>(st.games)) + (st.games == 1 ? " game" : " games") +
                  " \xC2\xB7 " + count_text(static_cast<long long>(st.episodes)) +
                  (st.episodes == 1 ? " episode" : " episodes"));
    char mean[32];
    std::snprintf(mean, sizeof mean, "%.1f", st.mean_decisions());
    out.push_back(std::string("Decisions per game: mean ") + mean + ", longest " + count_text(st.max_decisions));
    out.push_back("Capped games " + count_text(static_cast<long long>(st.capped)) + " \xC2\xB7 drawn games " +
                  count_text(static_cast<long long>(st.draws)));
    const double games = st.games ? static_cast<double>(st.games) : 1.0;
    out.push_back("Games won: seat A " + count_text(static_cast<long long>(st.seat_wins[0])) + " (" +
                  percent(static_cast<double>(st.seat_wins[0]) / games) + "), seat B " +
                  count_text(static_cast<long long>(st.seat_wins[1])) + " (" +
                  percent(static_cast<double>(st.seat_wins[1]) / games) + ")");
    out.push_back("Matches won: seat A " + count_text(static_cast<long long>(st.match_wins[0])) + ", seat B " +
                  count_text(static_cast<long long>(st.match_wins[1])));
    if (st.plan_steps > 0) out.push_back("Plan steps " + count_text(st.plan_steps));
    return out;
}

std::string EpisodeBrowser::problems_text(size_t max) const {
    std::string out;
    for (size_t i = 0; i < index_.problems.size() && i < max; ++i)
        out += index_.problems[i].path + ": " + index_.problems[i].what + "\n";
    if (index_.problems.size() > max)
        out += "\xE2\x80\xA6 and " + std::to_string(index_.problems.size() - max) + " more\n";
    return out;
}

EpisodeBrowserRequest EpisodeBrowser::draw(const std::string &opened_log) {
    EpisodeBrowserRequest req;
    if (!open_) return req;
    if (appearing_) {
        const ImGuiViewport *vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x / 2, vp->WorkPos.y + vp->WorkSize.y / 2),
            ImGuiCond_Always, ImVec2(0.5f, 0.5f));
        const float k = em_scale();
        ImGui::SetNextWindowSize(
            ImVec2(std::min(1500 * k, vp->WorkSize.x - 40), std::min(820 * k, vp->WorkSize.y - 40)), ImGuiCond_Always);
        ImGui::SetNextWindowFocus();
        appearing_ = false;
    }
    if (ImGui::Begin(WINDOW, &open_,
            ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoCollapse)) {
        refresh();
        draw_header(opened_log, &req);
        if (scan_.busy()) {
            std::string phase;
            double fraction = -1;
            scan_.progress(&phase, &fraction);
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram, tok().ACCENT);
            // An unknown fraction (the listing) is drawn as a bar that moves.
            const float shown = fraction < 0 ? -static_cast<float>(ImGui::GetTime()) : static_cast<float>(fraction);
            ImGui::ProgressBar(shown, ImVec2(-10 * char_width(), 0), phase.c_str());
            ImGui::PopStyleColor();
            ImGui::SameLine();
            if (right_aligned_button("Cancel")) scan_.cancel();
        } else if (!has_directory()) {
            ImGui::Spacing();
            note("No directory open: Open Folder\xE2\x80\xA6 indexes the episodes under one.");
        } else if (index_.cancelled) {
            ImGui::Spacing();
            note("The scan was cancelled: Rescan reads the directory again.");
        } else if (index_.matches.empty()) {
            ImGui::Spacing();
            colored_note("No trajectory episodes (*.rmtraj) under this directory.", tok().BAD);
        } else {
            draw_filter();
            const float gap = ImGui::GetStyle().ItemSpacing.x;
            const float avail = ImGui::GetContentRegionAvail().x;
            const float stats_w = std::min(68 * char_width(), avail * 0.42f);
            ImGui::BeginChild("##episodes_matches", ImVec2(avail - stats_w - gap, 0));
            draw_matches(opened_log, &req);
            ImGui::EndChild();
            ImGui::SameLine();
            ImGui::BeginChild("##episodes_stats", ImVec2(0, 0));
            draw_stats();
            ImGui::EndChild();
            handle_keys(&req);
        }
    }
    ImGui::End();
    return req;
}

// The directory, Open Folder…, Rescan, the previous / next match, what the scan found.
void EpisodeBrowser::draw_header(const std::string &opened_log, EpisodeBrowserRequest *req) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(has_directory() ? display_path(dir_).c_str() : "(no directory)");
    if (has_directory()) ImGui::SetItemTooltip("%s", dir_.c_str());
    ImGui::SameLine();
    if (ImGui::Button("Open Folder\xE2\x80\xA6")) req->kind = EpisodeBrowserRequest::Kind::PICK;
    ImGui::SetItemTooltip("A directory of recorded matches: every episode under it, at any depth");
    ImGui::SameLine();
    ImGui::BeginDisabled(!has_directory() || scan_.busy());
    if (ImGui::Button("Rescan")) req->kind = EpisodeBrowserRequest::Kind::RESCAN;
    ImGui::EndDisabled();
    const std::string prev = neighbour(opened_log, -1), next = neighbour(opened_log, 1);
    ImGui::SameLine();
    if (icon_button("##episodes_prev", Icon::PREV, "Open the match before the open one in this list", !prev.empty())) {
        req->kind = EpisodeBrowserRequest::Kind::OPEN_MATCH;
        req->path = prev;
    }
    ImGui::SameLine(0, 2);
    if (icon_button("##episodes_next", Icon::NEXT, "Open the match after the open one in this list", !next.empty())) {
        req->kind = EpisodeBrowserRequest::Kind::OPEN_MATCH;
        req->path = next;
    }
    if (scan_.busy() || !has_directory() || index_.cancelled) return;
    char took[32];
    std::snprintf(took, sizeof took, "%.2f s", index_.seconds);
    const std::string found = count_text(static_cast<long long>(index_.matches.size())) + " matches, " +
                              count_text(static_cast<long long>(index_.episodes)) + " episodes indexed in " + took +
                              " (" + byte_size_text(index_.bytes_read) + " read)";
    ImGui::SameLine();
    ImGui::TextDisabled("%s", found.c_str());
    if (index_.problems.empty()) return;
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Text, tok().BAD);
    const std::string skipped = count_text(static_cast<long long>(index_.problems.size())) +
                                (index_.problems.size() == 1 ? " file left out" : " files left out") +
                                "###episodes_problems";
    if (ImGui::SmallButton(skipped.c_str())) req->kind = EpisodeBrowserRequest::Kind::PROBLEMS;
    ImGui::PopStyleColor();
    ImGui::SetItemTooltip("%s", problems_text(12).c_str());
}

void EpisodeBrowser::draw_filter() {
    field_label("Filter", 8 * char_width());
    ImGui::SetNextItemWidth(36 * char_width());
    if (ImGui::InputTextWithHint("##episodes_filter", "deck, agent, name, result", filter_text_, sizeof filter_text_)) {
        filter_.text = filter_text_;
        stale_ = true;
        selected_ = -1;
    }
    struct Toggle {
            const char *label;
            bool *value;
            const char *tooltip;
    };
    const Toggle toggles[] = {
        {"Draws", &filter_.draws_only, "Only the matches with a drawn game"},
        {"Capped", &filter_.capped_only, "Only the matches with a game the decision cap ended"},
        {"Plans", &filter_.plans_only, "Only the matches with a plan step (the plan input)"},
    };
    for (const Toggle &t : toggles) {
        ImGui::SameLine();
        if (ImGui::Checkbox(t.label, t.value)) {
            stale_ = true;
            selected_ = -1;
        }
        ImGui::SetItemTooltip("%s", t.tooltip);
    }
    refresh();
    ImGui::SameLine(0, 3 * char_width());
    ImGui::TextDisabled("%s of %s matches", count_text(static_cast<long long>(rows_.size())).c_str(),
        count_text(static_cast<long long>(index_.matches.size())).c_str());
}

void EpisodeBrowser::draw_matches(const std::string &opened_log, EpisodeBrowserRequest *req) {
    if (!begin_grid("##episodes_table", COLUMN_COUNT, ImVec2(0, ImGui::GetContentRegionAvail().y), true,
            ImGuiTableFlags_Sortable))
        return;
    ImGui::TableSetupScrollFreeze(0, 1);
    const float cw = char_width();
    for (int c = 0; c < COLUMN_COUNT; ++c) {
        const Column &col = COLUMNS[c];
        ImGuiTableColumnFlags flags =
            col.weight > 0 ? ImGuiTableColumnFlags_WidthStretch : ImGuiTableColumnFlags_WidthFixed;
        if (col.sort == IndexSort::NAME) flags |= ImGuiTableColumnFlags_DefaultSort;
        if (col.sort == IndexSort::GAMES || col.sort == IndexSort::DECISIONS)
            flags |= ImGuiTableColumnFlags_PreferSortDescending;
        ImGui::TableSetupColumn(
            col.title, flags, col.weight > 0 ? col.weight : -col.weight * cw, static_cast<ImGuiID>(col.sort));
    }
    ImGui::TableHeadersRow();
    // After the header row, which lays the columns out: a column takes a direction only then.
    if (push_sort_) {
        for (int c = 0; c < COLUMN_COUNT; ++c)
            if (COLUMNS[c].sort == sort_)
                ImGui::TableSetColumnSortDirection(
                    c, descending_ ? ImGuiSortDirection_Descending : ImGuiSortDirection_Ascending, false);
        push_sort_ = false;
    }
    if (ImGuiTableSortSpecs *specs = ImGui::TableGetSortSpecs()) {
        if (specs->SpecsDirty && specs->SpecsCount > 0) {
            const IndexSort sort = static_cast<IndexSort>(specs->Specs[0].ColumnUserID);
            const bool descending = specs->Specs[0].SortDirection == ImGuiSortDirection_Descending;
            if (sort != sort_ || descending != descending_) {
                sort_ = sort;
                descending_ = descending;
                stale_ = true;
                selected_ = -1;
                refresh();
            }
        }
        specs->SpecsDirty = false;
    }
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(rows_.size()));
    if (scroll_to_selected_ && selected_ >= 0) clipper.IncludeItemByIndex(selected_);
    while (clipper.Step()) {
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
            const IndexedMatch &m = index_.matches[rows_[static_cast<size_t>(i)]];
            const bool opened = !opened_log.empty() && m.log == opened_log;
            ImGui::TableNextRow();
            ImGui::PushID(i);
            ImGui::TableNextColumn();
            // The open match in the accent colour, which does not read on a selected row's background.
            const bool accent = opened && selected_ != i;
            ImGui::PushStyleColor(ImGuiCol_Text, accent ? tok().ACCENT : m.log.empty() ? tok().DIM : tok().TEXT);
            const bool clicked = ImGui::Selectable(m.name.c_str(), selected_ == i,
                ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowDoubleClick);
            ImGui::PopStyleColor();
            if (clicked) {
                selected_ = i;
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) *req = activate(i);
            }
            if (scroll_to_selected_ && selected_ == i) {
                ImGui::SetScrollHereY(0.5f);
                scroll_to_selected_ = false;
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) ImGui::SetTooltip("%s", match_tooltip(m).c_str());
            for (int s = 0; s < 2; ++s) {
                ImGui::TableNextColumn();
                cell_text(m.decks[static_cast<size_t>(s)], m.winner == s ? tok().GOOD : tok().TEXT);
            }
            ImGui::TableNextColumn();
            cell_text(seat_pair(agent_short(m.agents[0]), agent_short(m.agents[1])), tok().TEXT);
            ImGui::TableNextColumn();
            cell_text(m.result, result_color(m));
            ImGui::TableNextColumn();
            cell_text(games_text(m), tok().TEXT);
            ImGui::TableNextColumn();
            cell_text(count_text(m.decisions), tok().TEXT);
            ImGui::TableNextColumn();
            cell_text(seat_pair(m.versions[0], m.versions[1]), tok().DIM);
            ImGui::TableNextColumn();
            cell_text(std::to_string(m.seed()), tok().DIM);
            ImGui::PopID();
        }
    }
    ImGui::EndTable();
}

// The statistics of the rows shown, and the decks' table.
void EpisodeBrowser::draw_stats() {
    const std::vector<std::string> lines = summary_lines();
    for (size_t i = 0; i < lines.size(); ++i) cell_text(lines[i], i == 0 ? tok().TEXT : tok().DIM);
    ImGui::Spacing();
    if (!begin_grid("##episodes_decks", 5, ImVec2(0, ImGui::GetContentRegionAvail().y), true)) return;
    ImGui::TableSetupScrollFreeze(0, 1);
    const float cw = char_width();
    ImGui::TableSetupColumn("Deck", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("Games", ImGuiTableColumnFlags_WidthFixed, 6 * cw);
    ImGui::TableSetupColumn("Won", ImGuiTableColumnFlags_WidthFixed, 6 * cw);
    ImGui::TableSetupColumn("As A", ImGuiTableColumnFlags_WidthFixed, 12 * cw);
    ImGui::TableSetupColumn("As B", ImGuiTableColumnFlags_WidthFixed, 12 * cw);
    ImGui::TableHeadersRow();
    for (size_t i = 0; i < stats_.decks.size(); ++i) {
        const DeckStats &d = stats_.decks[i];
        ImGui::TableNextRow();
        ImGui::PushID(static_cast<int>(i));
        ImGui::TableNextColumn();
        if (ImGui::Selectable(d.deck.c_str(), false, ImGuiSelectableFlags_SpanAllColumns)) {
            IndexFilter f = filter_;
            f.text = d.deck;
            set_filter(f);
        }
        ImGui::SetItemTooltip("%d of %d games won\nA click filters the matches by this deck", d.wins, d.games);
        ImGui::TableNextColumn();
        cell_text(count_text(d.games), tok().TEXT);
        ImGui::TableNextColumn();
        cell_text(percent(d.win_rate()), signed_color(d.win_rate() - 0.5));
        for (size_t s = 0; s < 2; ++s) {
            ImGui::TableNextColumn();
            if (d.seat_games[s] == 0) {
                cell_text("\xE2\x80\x94", tok().DIM);
            } else {
                cell_text(percent(static_cast<double>(d.seat_wins[s]) / d.seat_games[s]) + " of " +
                              std::to_string(d.seat_games[s]),
                    tok().DIM);
            }
        }
        ImGui::PopID();
    }
    ImGui::EndTable();
}

// The up and down arrows move the selection, Enter opens it, while the window has the focus and no
// field is being typed in.
void EpisodeBrowser::handle_keys(EpisodeBrowserRequest *req) {
    if (!ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows) || ImGui::GetIO().WantTextInput) return;
    const int n = static_cast<int>(rows_.size());
    if (n == 0) return;
    const int before = selected_;
    if (ImGui::IsKeyPressed(ImGuiKey_DownArrow, true)) selected_ = std::min(n - 1, selected_ + 1);
    if (ImGui::IsKeyPressed(ImGuiKey_UpArrow, true)) selected_ = std::max(0, selected_ - 1);
    if (selected_ != before) scroll_to_selected_ = true;
    if (selected_ >= 0 &&
        (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)))
        *req = activate(selected_);
}

}  // namespace rmwork
