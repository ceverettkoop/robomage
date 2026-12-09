#include "plan_view.h"

#include <cstdio>

#include "evaluations.h"
#include "imgui.h"
#include "theme.h"
#include "tool_widgets.h"

static std::string number(double v, int decimals);

static std::string number(double v, int decimals) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.*f", decimals, v);
    return buf;
}

namespace rmwork {

void draw_plan_step(const DecisionPlanView &v, const char *id) {
    if (!v.step && !v.point) return;
    const size_t n = v.step_rows.size();
    const std::vector<const featurize::PolicyEvalRecord *> &recs = v.records;
    const bool mu = v.episode && v.episode->has_mu && v.episode->mu.size() == n;
    ImGui::PushStyleColor(ImGuiCol_Text, tok().GOOD);
    ImGui::Text("%s \xC2\xB7 %s", v.step ? "Plan step" : "Plan point", v.seat == 1 ? "Player B" : "Player A");
    ImGui::PopStyleColor();
    if (!v.step) {
        ImGui::SameLine(0, 10);
        ImGui::TextDisabled("(no plan step was taken here: what the evaluated policies would plan)");
    } else if (!v.episode) {
        ImGui::SameLine(0, 10);
        ImGui::TextDisabled("(the decision log's annotation; no episode)");
    }
    const int columns = 2 + static_cast<int>(recs.size()) + (mu ? 1 : 0);
    if (!begin_grid(id, columns)) return;
    ImGui::TableSetupColumn("#", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("\xE2\x96\xBA 00").x);
    ImGui::TableSetupColumn("Plan", ImGuiTableColumnFlags_WidthStretch);
    std::vector<std::vector<double>> pis;
    const float other = ImGui::CalcTextSize("\xE2\x96\xBA 00").x + (mu ? ImGui::CalcTextSize("0.000").x + 4 : 0);
    const float bar = policy_bar_width(static_cast<int>(recs.size()), other, ImGui::CalcTextSize("Reserve Force of Will").x);
    for (const featurize::PolicyEvalRecord *r : recs) {
        const std::string h = "\xCF\x80 " + policy_label(r->id, r->version);
        ImGui::TableSetupColumn(h.c_str(), ImGuiTableColumnFlags_WidthFixed, bar + 4 + ImGui::CalcTextSize(" 0.00").x);
        pis.push_back(policy_pi(*r));
    }
    if (mu) ImGui::TableSetupColumn("\xCE\xBC", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("0.000").x + 4);
    ImGui::TableHeadersRow();
    for (size_t r = 0; r < n; ++r) {
        const bool chosen = v.step && static_cast<int64_t>(r) == v.step->row;
        ImGui::TableNextRow();
        if (chosen) ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg1, tok().SEL);
        ImGui::TableNextColumn();
        ImGui::Text("%s%d", chosen ? "\xE2\x96\xBA " : "  ", static_cast<int>(r));
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(v.step_rows[r].c_str());
        for (const std::vector<double> &pi : pis) {
            ImGui::TableNextColumn();
            policy_cell(pi[r], bar, tok().GOOD);
        }
        if (mu) {
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(number(v.episode->mu[r], 3).c_str());
        }
    }
    ImGui::EndTable();
    ImGui::Spacing();
}

void draw_plan_in_force(const DecisionPlanView &v) {
    for (int s = 0; s < 2; ++s) {
        const std::string &t = v.in_force[static_cast<size_t>(s)];
        if (t.empty()) continue;
        ImGui::PushStyleColor(ImGuiCol_Text, tok().GOOD);
        ImGui::TextWrapped("%s \xC2\xB7 %s", s == 1 ? "Player B" : "Player A", t.c_str());
        ImGui::PopStyleColor();
    }
}

void draw_margin_cell(const DecisionPlanView &v, size_t row) {
    if (row >= v.spend.size() || v.spend[row] == 0 || row >= v.margins.size()) {
        ImGui::TextDisabled("\xE2\x80\x94");
        return;
    }
    const int32_t m = v.margins[row];
    ImGui::PushStyleColor(ImGuiCol_Text, m < 0 ? tok().BAD : tok().TEXT);
    ImGui::TextUnformatted(margin_text(m).c_str());
    ImGui::PopStyleColor();
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Reserve margin: mana left after this row (%u) less the reserved card's cost%s",
            v.spend[row], m < 0 ? ": it breaks the plan" : "");
}

}  // namespace rmwork
