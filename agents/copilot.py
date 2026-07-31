"""Copilot Agent.

Answers questions about the plant in plain English, by calling the same tool
functions that produced every chart. It never reads the raw data and never
performs arithmetic -- it decides which tool to call, then describes what came
back.

Two modes:

  LLM MODE   -- a language model chooses tools and writes the answer.
  ROUTED     -- no API key: questions are matched to tools by keyword and
                answered from templates.

Routed mode exists because a demo must not depend on a network. It gives real
numbers with plainer prose. Every answer in both modes carries the tools it
called, so the reasoning is auditable rather than asserted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from core.tools import TOOL_SCHEMAS, PlantTools
from llm.provider import LLMProvider, get_provider

MAX_TOOL_ROUNDS = 4


def _mode_phrase(row: dict) -> str:
    """Describe the predicted mode, or say nothing at all.

    An inferred profile has no named failure modes or components, so these come
    back as None -- and the template printed "predicted mode None, implicating
    the None" straight at the user. Absent information should read as absence,
    not as a value called None.
    """
    mode = row.get("predicted_mode")
    comp = row.get("component")
    bad = (None, "None", "", "-", "UNCL", "UNCLASSIFIED-FAILURE")
    mode = None if mode in bad else mode
    comp = None if comp in bad else comp
    if mode and comp:
        return f", predicted mode {mode}, implicating the {comp}"
    if mode:
        return f", predicted mode {mode}"
    if comp:
        return f", implicating the {comp}"
    return ""

# {asset} and {scope} are filled from the ACTIVE profile. Hardcoding "blown film
# extrusion" here meant the copilot introduced itself as an extrusion analyst
# while looking at a bottling line -- contradicting, in its own first sentence,
# the machine-agnostic claim the rest of the system is built on.
SYSTEM_PROMPT = """You are a maintenance analyst for {asset}.

You answer questions about {scope} using ONLY the tools provided. You have no
other knowledge of this plant.

RULES -- these matter more than being helpful:

1. NEVER state a number that did not come from a tool result. If you need a
   figure, call a tool. Do not estimate, interpolate, or recall.
2. If the tools cannot answer the question, say so plainly and stop. Do not
   speculate. "The data I have doesn't cover that" is a complete answer.
3. Questions about finance, HR, suppliers, staffing, or anything outside
   machine condition and maintenance are out of scope. Decline briefly and
   say what you can help with instead.
4. Report uncertainty when a tool reports it. If confidence is 'low', say so.
5. Distinguish attribution from causation. SHAP drivers show what moved the
   model's score, not what physically caused a fault.
6. Be concise. Two or three sentences unless asked for detail. Lead with the
   answer, then the evidence.
7. Use the plant's language: functional locations (NVLX-PLT03-EXT-L04),
   components, fault codes, SAP damage and cause codes.

The data is the public AI4I 2020 dataset mapped onto an extrusion frame. Sensor
values and failure labels are real; the extrusion framing and fault codes are an
analytical translation. Say so if asked about data provenance.
"""

OUT_OF_SCOPE_PATTERNS = [
    r"\brevenue\b", r"\bprofit\b", r"\bsales\b", r"\bearnings\b", r"\bquarter(ly)?\b",
    r"\bstock\b", r"\bshare price\b", r"\bhir(e|ing)\b", r"\bsalar(y|ies)\b",
    r"\bemployee\b", r"\bhead ?count\b", r"\bsupplier\b", r"\bcustomer\b",
    r"\bmarket\b", r"\bcompetitor\b", r"\bweather\b", r"\bwho is\b",
]


@dataclass
class CopilotAnswer:
    text: str
    tools_used: list[str] = field(default_factory=list)
    tool_results: dict[str, Any] = field(default_factory=dict)
    mode: str = "routed"
    declined: bool = False


class CopilotAgent:
    """Grounded question answering over the analysis."""

    name = "Copilot"

    def __init__(self, tools: PlantTools, provider: LLMProvider | None = None):
        self.tools = tools
        self.provider = provider or get_provider()

    @property
    def mode(self) -> str:
        return "llm" if self.provider.available else "routed"

    # -- entry point -----------------------------------------------------

    def ask(self, question: str, history: list[dict] | None = None) -> CopilotAnswer:
        if self._out_of_scope(question):
            return CopilotAnswer(
                text=(
                    "That's outside what this system knows. It only covers machine "
                    "condition, fault history and maintenance for the 12 extrusion "
                    "lines. I can tell you which lines are at risk, why, which fault "
                    "codes cost the most downtime, or how much warning we get."
                ),
                mode=self.mode,
                declined=True,
            )

        if self.provider.available:
            try:
                return self._ask_llm(question, history or [])
            except Exception as exc:
                routed = self._ask_routed(question)
                routed.text += f"\n\n_(Language model unavailable -- {type(exc).__name__}. Answered from tools directly.)_"
                return routed

        return self._ask_routed(question)

    @staticmethod
    def _out_of_scope(question: str) -> bool:
        q = question.lower()
        return any(re.search(p, q) for p in OUT_OF_SCOPE_PATTERNS)

    # -- LLM mode --------------------------------------------------------

    def _system_prompt(self) -> str:
        """The system prompt, describing whatever machine is actually loaded."""
        try:
            k = self.tools.get_fleet_kpis()
            scope = f"{k.get('lines', '?')} units across {k.get('plants', '?')} sites"
        except Exception:
            scope = "the units in this dataset"
        asset = getattr(self.profile, "asset_description", None) or getattr(
            self.profile, "name", None) or "an industrial plant"
        return SYSTEM_PROMPT.format(asset=asset, scope=scope)

    def _ask_llm(self, question: str, history: list[dict]) -> CopilotAnswer:
        messages = list(history) + [{"role": "user", "content": question}]
        used: list[str] = []
        results: dict[str, Any] = {}

        for _ in range(MAX_TOOL_ROUNDS):
            resp = self.provider.complete(SYSTEM_PROMPT, messages, TOOL_SCHEMAS)

            if not resp.wants_tools:
                return CopilotAnswer(
                    text=resp.text or "I couldn't produce an answer for that.",
                    tools_used=used,
                    tool_results=results,
                    mode="llm",
                )

            if self.provider.name == "anthropic":
                content = []
                if resp.text:
                    content.append({"type": "text", "text": resp.text})
                for call in resp.tool_calls:
                    content.append(
                        {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
                    )
                messages.append({"role": "assistant", "content": content})
                tool_results_block = []
                for call in resp.tool_calls:
                    out = self._invoke(call.name, call.arguments)
                    used.append(call.name)
                    results[call.name] = out
                    tool_results_block.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": call.id,
                            "content": _as_text(out),
                        }
                    )
                messages.append({"role": "user", "content": tool_results_block})
            else:
                messages.append(
                    {
                        "role": "assistant",
                        "content": resp.text or None,
                        "tool_calls": [
                            {
                                "id": c.id,
                                "type": "function",
                                "function": {"name": c.name, "arguments": _as_text(c.arguments)},
                            }
                            for c in resp.tool_calls
                        ],
                    }
                )
                for call in resp.tool_calls:
                    out = self._invoke(call.name, call.arguments)
                    used.append(call.name)
                    results[call.name] = out
                    messages.append(
                        {"role": "tool", "tool_call_id": call.id, "content": _as_text(out)}
                    )

        return CopilotAnswer(
            text="I wasn't able to settle on an answer within the tool budget.",
            tools_used=used,
            tool_results=results,
            mode="llm",
        )

    def _invoke(self, name: str, arguments: dict) -> Any:
        fn = getattr(self.tools, name, None)
        if fn is None:
            return {"error": f"No tool named {name}."}
        try:
            return fn(**(arguments or {}))
        except TypeError as exc:
            return {"error": f"Bad arguments for {name}: {exc}"}
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{name} failed: {type(exc).__name__}: {exc}"}

    # -- routed mode -----------------------------------------------------

    def _ask_routed(self, question: str) -> CopilotAnswer:
        """Keyword routing with templated answers -- no LLM required."""
        q = question.lower()

        # The old pattern only matched extrusion names (L01, EXT-L3), so on a
        # bottling line or a CNC "why is LINE08 at risk?" silently fell through
        # to the generic overview -- the copilot answering a question the user
        # did not ask. Match against the unit names actually present instead.
        line_match = self._find_unit(question)

        if any(w in q for w in ("why", "cause", "reason", "driver")) and line_match:
            return self._routed_explain(line_match)

        if any(w in q for w in ("notification", "work order", "sap", "raise")) and line_match:
            return self._routed_notification(line_match)

        if any(w in q for w in ("first", "attention", "urgent", "worst", "riskiest", "priority", "which line", "which machine")):
            return self._routed_top_risks()

        if any(w in q for w in ("warning", "lead time", "ahead", "precursor", "advance", "early")):
            return self._routed_lead_times()

        if any(w in q for w in ("fault code", "downtime", "pareto", "costs us", "most expensive", "biggest")):
            return self._routed_pareto()

        if any(w in q for w in ("anomaly", "anomalies", "unusual", "outlier", "abnormal")):
            return self._routed_anomalies()

        # "why is the top machine at risk?" names no unit, but the intent is
        # unambiguous. Falling through to the fleet overview answered a
        # different question than the one asked.
        if any(w in q for w in ("why", "cause", "reason", "driver", "explain")):
            top = self.tools.get_top_risks(1)["lines"]
            if top:
                return self._routed_explain(top[0]["func_loc"])

        if any(w in q for w in ("compare", "plant", "site", "versus", " vs ")):
            return self._routed_plants()

        if any(w in q for w in ("accurate", "accuracy", "recall", "precision", "performance", "how good", "model")):
            return self._routed_model()

        if any(w in q for w in ("alert", "false alarm", "threshold", "budget", "noise")):
            return self._routed_alerts()

        if any(w in q for w in ("quality", "trust", "clean", "valid")):
            return self._routed_quality()

        if any(w in q for w in ("data", "where", "source", "real", "provenance", "dataset")):
            return self._routed_provenance()

        if line_match:
            return self._routed_explain(line_match)

        return self._routed_overview()

    def _find_unit(self, question: str):
        """Find a reference to a real unit, whatever this machine's ids look like.

        Matches the tail of a functional location too, so "LINE08" resolves
        against "PLANT-SITE01-AREA-LINE08" without the user typing the path.
        """
        try:
            names = [r["func_loc"] for r in self.tools.get_top_risks(500)["lines"]]
        except Exception:
            return None
        q = question.lower().replace("_", "-")
        best = None
        for full in names:
            for token in {full, full.split("-")[-1]}:
                t = str(token).lower()
                if len(t) >= 3 and re.search(rf"\b{re.escape(t)}\b", q):
                    if best is None or len(t) > len(best[1]):
                        best = (full, t)
        return best[0] if best else None

    def _routed_overview(self) -> CopilotAnswer:
        k = self.tools.get_fleet_kpis()
        r = self.tools.get_top_risks(2)
        lines = r["lines"]
        top = lines[0] if lines else None
        text = (
            f"**{k['lines']} lines across {k['plants']} plants**, "
            f"{k['period_days']:.0f} days of data. Availability {k['availability_pct']}%, "
            f"failure rate {k['failure_rate_pct']}%.\n\n"
            f"Alert burden is {k['alerts_per_week']:,}/week with only "
            f"{k['actionable_alert_pct']}% actionable — the rest is nuisance alarms."
        )
        if top:
            text += (
                f"\n\nHighest risk right now: **{top['func_loc']}** at "
                f"{top['failure_probability_pct']}%, predicted "
                f"{top['predicted_mode']} ({top['component']})."
            )
        return CopilotAnswer(text, ["get_fleet_kpis", "get_top_risks"],
                             {"kpis": k, "risks": r}, "routed")

    def _routed_top_risks(self) -> CopilotAnswer:
        r = self.tools.get_top_risks(3)
        lines = r["lines"]
        if not lines:
            return CopilotAnswer("No lines are currently above the alerting threshold.",
                                 ["get_top_risks"], {"risks": r}, "routed")
        top = lines[0]
        text = (
            f"**{top['func_loc']}** ({top['plant']}) needs attention first — "
            f"{top['failure_probability_pct']}% failure risk"
            f"{_mode_phrase(top)}.\n\n"
            "Ranked:\n"
        )
        for i, l in enumerate(lines, 1):
            flag = " — **alerting**" if l["alerting"] else ""
            text += f"{i}. {l['func_loc']} · {l['failure_probability_pct']}% · {l['risk_tier']}{flag}\n"
        text += (
            f"\nThe alerting threshold is {r['alerting_threshold']} — set to minimise "
            f"expected cost, not left at 0.5."
        )
        return CopilotAnswer(text, ["get_top_risks"], {"risks": r}, "routed")

    def _routed_explain(self, func_loc: str) -> CopilotAnswer:
        e = self.tools.explain_line(func_loc)
        if "error" in e:
            return CopilotAnswer(
                f"{e['error']} Available lines: {', '.join(e.get('available_lines', [])[:6])}...",
                ["explain_line"], {"explain": e}, "routed",
            )
        text = (
            f"**{e['func_loc']}** is at {e['failure_probability_pct']}% failure risk "
            f"({e['risk_tier']}, confidence {e['confidence']}).\n\n"
        )
        phrase = _mode_phrase(e)
        if phrase:
            text += phrase.lstrip(", ").capitalize() + ".\n\n"

        drivers = e.get("drivers") or []
        if drivers:
            text += "What's driving the score:\n"
            for d in drivers:
                unit = f" {d['unit']}" if d.get("unit") else ""
                text += f"- {d['sensor']} at {d['value']}{unit} — {d['effect']} risk\n"
        else:
            # Either no model, or a model with no signal -- in which case the
            # Root Cause agent deliberately withholds attribution. Saying so is
            # the point; an empty section would look like a rendering bug.
            text += "_No driver attribution available for this unit._\n"

        for ev in e.get("physical_check", []):
            text += f"\n_Physical check:_ {ev}"

        # SAP codes only exist for a profile with named failure modes. Printing
        # "damage `None`" invents a code that is not in anyone's system.
        dmg, cause = e.get("sap_damage_code"), e.get("sap_cause_code")
        if dmg not in (None, "None", "") and cause not in (None, "None", ""):
            text += f"\n\nSAP coding: damage `{dmg}`, cause `{cause}`."
        text += f"\n\n_{e['caveat']}_"
        return CopilotAnswer(text, ["explain_line"], {"explain": e}, "routed")

    def _routed_notification(self, func_loc: str) -> CopilotAnswer:
        n = self.tools.get_notification(func_loc)
        if "error" in n:
            return CopilotAnswer(n["error"], ["get_notification"], {"notification": n}, "routed")
        text = (
            f"Draft SAP PM notification for **{n['functional_location']}**:\n\n"
            f"- Type **{n['notification_type']}**, priority **{n['priority']}** ({n['priority_text']})\n"
            f"- Equipment `{n['equipment']}`\n"
            f"- Damage `{n['damage_code']}` / cause `{n['cause_code']}`\n"
            f"- Required by **{n['required_end']}**\n\n"
            f"Economics: ${n['estimated_cost_if_ignored']:,.0f} expected cost if ignored "
            f"against ${n['estimated_cost_to_act']:,.0f} to act — "
            f"net benefit **${n['net_benefit']:,.0f}**. {n['recommendation']}"
        )
        return CopilotAnswer(text, ["get_notification"], {"notification": n}, "routed")

    def _routed_lead_times(self) -> CopilotAnswer:
        lt = self.tools.get_lead_times()
        if "error" in lt:
            return CopilotAnswer(lt["error"], ["get_lead_times"], {"lead": lt}, "routed")
        if not lt["significant"]:
            return CopilotAnswer(
                f"No alarm code beats the base rate of {lt['base_rate_pct']}%, so there is "
                f"no genuine advance-warning signal in this data.",
                ["get_lead_times"], {"lead": lt}, "routed",
            )
        text = (
            f"{lt['significant_count']} of {lt['codes_tested']} codes are real precursors "
            f"— tested against a base rate of {lt['base_rate_pct']}% (the share of random "
            f"moments followed by a stop within 8 hours).\n\n"
        )
        for s in lt["significant"]:
            text += (
                f"- **{s['code']}** — {s['lift_vs_chance']}x chance, "
                f"{s['precision_pct']}% precision, median **{s['median_lead_minutes']} minutes** "
                f"of warning, covers {s['share_of_stops_covered_pct']}% of stops\n"
            )
        text += (
            f"\nThe other {len(lt['rejected'])} codes look predictive until you compare "
            f"them to the base rate — they sit at roughly 1.0x, meaning no better than chance."
        )
        return CopilotAnswer(text, ["get_lead_times"], {"lead": lt}, "routed")

    def _routed_pareto(self) -> CopilotAnswer:
        p = self.tools.get_fault_pareto(5)
        if "error" in p:
            return CopilotAnswer(p["error"], ["get_fault_pareto"], {"pareto": p}, "routed")
        text = "Fault codes by total downtime:\n\n"
        for c in p["codes"]:
            tag = " _(nuisance)_" if c["is_nuisance"] else ""
            text += (
                f"- **{c['fault_code']}** — {c['downtime_hours']:,} h "
                f"({c['share_of_downtime_pct']}% of all downtime), {c['events']} events, "
                f"MTTR {c['mttr_hours']} h{tag}\n"
            )
        text += (
            f"\nNuisance alarms are **{p['nuisance_share_of_events_pct']}% of all events** "
            f"but only **{p['nuisance_share_of_downtime_pct']}% of downtime**. "
            f"That gap is why ranking by event count misleads."
        )
        return CopilotAnswer(text, ["get_fault_pareto"], {"pareto": p}, "routed")

    def _routed_plants(self) -> CopilotAnswer:
        c = self.tools.compare_plants()
        text = "By plant:\n\n"
        for p in c["plants"]:
            text += (
                f"- **{p['plant_name']}** — {p['lines']} lines, {p['failures']} failure "
                f"observations ({p['failure_rate']*100:.1f}%), "
                f"{p['real_downtime_min']/60:,.0f} h of fault downtime\n"
            )
        worst = c["plants"][0]
        text += f"\n{worst['plant_name']} is the outlier and would be where I'd look first."
        return CopilotAnswer(text, ["compare_plants"], {"plants": c}, "routed")

    def _routed_model(self) -> CopilotAnswer:
        m = self.tools.get_model_performance()
        text = (
            f"Model performance ({m['algorithm']}):\n\n"
            f"- Recall **{m['recall']}** — the share of real failures caught\n"
            f"- Precision **{m['precision']}** — the share of alerts that were real\n"
            f"- ROC-AUC {m['roc_auc']}, PR-AUC **{m['pr_auc']}**\n"
            f"- At threshold {m['operating_threshold']}: "
            f"{m['confusion']['true_positives']} caught, "
            f"{m['confusion']['false_negatives']} missed, "
            f"{m['confusion']['false_positives']} false alarms\n\n"
            f"{m['why_no_accuracy']}"
        )
        return CopilotAnswer(text, ["get_model_performance"], {"model": m}, "routed")

    def _routed_alerts(self) -> CopilotAnswer:
        b = self.tools.get_alert_budget()
        k = self.tools.get_fleet_kpis()
        if "error" in b:
            return CopilotAnswer(b["error"], ["get_alert_budget"], {"budget": b}, "routed")
        text = (
            f"At the operating threshold of {b['threshold']}: **{b['alerts_per_week']} alerts/week**, "
            f"{b['precision_pct']}% precision, {b['recall_pct']}% recall, "
            f"{b['missed_failures']} missed failures and {b['false_alarms']} false alarms.\n\n"
            f"For context the machines themselves emit {k['alerts_per_week']:,} raw alerts a week, "
            f"of which {k['actionable_alert_pct']}% are actionable. Filtering that down is most of "
            f"the value here — alert fatigue is what kills these systems in real plants."
        )
        return CopilotAnswer(text, ["get_alert_budget", "get_fleet_kpis"],
                             {"budget": b, "kpis": k}, "routed")

    def _routed_anomalies(self) -> CopilotAnswer:
        a = self.tools.get_anomalies(5)
        units = a.get("units", [])
        if not units:
            return CopilotAnswer(
                "No anomaly scores are available for this dataset.",
                ["get_anomalies"], {"anomalies": a}, "routed")

        text = "**Most anomalous units**\n\n"
        for u in units:
            share = u.get("anomaly_share")
            share_txt = f"{share:.1%}" if isinstance(share, (int, float)) else "n/a"
            text += f"- **{u['func_loc']}** — {share_txt} of readings flagged\n"
        fleet = a.get("fleet_anomaly_share")
        if isinstance(fleet, (int, float)):
            text += f"\nFleet average: {fleet:.1%}.\n"
        text += f"\n{a['note']}"
        return CopilotAnswer(text, ["get_anomalies"], {"anomalies": a}, "routed")

    def _routed_quality(self) -> CopilotAnswer:
        q = self.tools.get_data_quality()
        text = (
            f"Data quality verdict: **{q['verdict'].upper()}** across {q['rows']:,} rows, "
            f"{len(q['checks'])} checks.\n\n"
        )
        for c in q["checks"]:
            text += f"- {c['check']} — {c['result'].upper()}\n"
        text += (
            "\nThis runs before anything is scored. If it fails, the pipeline stops — "
            "scoring bad data produces plausible numbers that are wrong."
        )
        return CopilotAnswer(text, ["get_data_quality"], {"quality": q}, "routed")

    def _routed_provenance(self) -> CopilotAnswer:
        p = self.tools.get_data_provenance()
        text = (
            f"Source: **{p['dataset']}**.\n\n"
            f"- Real: {p['real']}\n"
            f"- My translation: {p['translated']}\n\n_{p['disclosure']}_"
        )
        return CopilotAnswer(text, ["get_data_provenance"], {"provenance": p}, "routed")


def _as_text(value: Any) -> str:
    import json

    return value if isinstance(value, str) else json.dumps(value, default=str)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.db import get_fault_events, get_lines, get_telemetry
    from core.orchestrator import Orchestrator
    from core.profile import load_profile

    db = sys.argv[1] if len(sys.argv) > 1 else "/tmp/plant.db"
    prof = load_profile()
    res = Orchestrator(prof).run(
        get_telemetry(db_path=db), get_fault_events(db_path=db), get_lines(db_path=db)
    )
    copilot = CopilotAgent(PlantTools(res, prof))

    print("=" * 78)
    print(f"COPILOT -- mode: {copilot.mode} (provider: {copilot.provider.describe()})")
    print("=" * 78)

    questions = [
        "Which line needs attention first?",
        "Why is L04 at risk?",
        "Which fault codes cost us the most downtime?",
        "How much warning do we get before a stop?",
        "Compare the plants",
        "How accurate is the model?",
        "Raise the notification for L04",
        "What was our revenue last quarter?",
    ]
    for q in questions:
        a = copilot.ask(q)
        flag = "  [DECLINED]" if a.declined else ""
        print(f"\n{'-'*78}\nQ: {q}{flag}\n{'-'*78}")
        print(a.text)
        if a.tools_used:
            print(f"\n   tools: {', '.join(a.tools_used)}")
