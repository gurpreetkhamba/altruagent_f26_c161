"""Structured-action adapters for Pokémon's templates.

GameAPI offers Pokémon Team Preview and doubles turns as ONE legal action
whose ``input["action"]`` describes what to fill in (Agent_ACP gameapi
``pokemon_adapter/teampreview_mapper.py`` ``teampreview_action_schema`` and
``pokemon_adapter/doubles_action_mapper.py`` ``build_doubles_legal_actions``).
These adapters turn each template into a ``Choice``: the model picks from
the template's own options (roster species; per-slot option indices and
legal targets), and ``build`` enforces the rules GameAPI would otherwise
reject — the model never writes the payload itself.

Draft picks need nothing here: they're ordinary legal actions, handled by
the generic path. Fallbacks are ``examples/smoke_agent.py``'s deterministic
choice, which also validates the template before any model call.
"""

from __future__ import annotations
import json
from pathlib import Path
from altruagent import GameState, LegalAction
from examples import smoke_agent
from .base import Choice, InvalidChoice, object_schema



DATA_DIR = Path(__file__).parent / "pokemon_data"

with open(DATA_DIR / "pokedex.json", encoding="utf-8") as f:
    pokedex = json.load(f)

with open(DATA_DIR / "type_chart.json", encoding="utf-8") as f:
    type_chart = json.load(f)

with open(DATA_DIR / "moves.json", encoding="utf-8") as f:
    moves = json.load(f)

type_lookup = {
    frozenset(entry["types"]): entry
    for entry in type_chart
}


def get_effectiveness(move_type, opponent_types):
    move_type = move_type.title()
    opponent_types = frozenset(t.title() for t in opponent_types)

    type_info = type_lookup.get(opponent_types)

    if type_info is None:
        return 1.0

    if move_type in type_info["4x_weak"]:
        return 4.0
    elif move_type in type_info["2x_weak"]:
        return 2.0
    elif move_type in type_info["0x_immune"]:
        return 0.0
    elif move_type in type_info["0.25x_resist"]:
        return 0.25
    elif move_type in type_info["0.5x_resist"]:
        return 0.5
    else:
        return 1.0
    
def effectiveness_summary(slots, state):
    observation = state.raw.get("observation", {})
    opponent_team = observation.get("opponent_team", {})

    active_opponents = [
        pokemon for pokemon in opponent_team.values()
        if pokemon.get("active") and not pokemon.get("fainted")
    ]

    lines = []

    for number, slot in enumerate(slots):
        for option in slot["options"]:
            if option.get("type") != "move":
                continue

            move_id = option.get("move_id")

            move_data = next(
                (m for m in moves if m.get("id") == move_id),
                None
            )

            if not move_data or not move_data.get("type"):
                continue

            move_type = move_data["type"]
            results = []

            for opponent in active_opponents:
                name = opponent.get("name", opponent.get("species", "opponent"))
                opponent_types = opponent.get("types", [])

                multiplier = get_effectiveness(move_type, opponent_types)
                results.append(f"{name}: {multiplier:g}x")

            if results:
                lines.append(
                    f"slot_{number} - {move_id} ({move_type}): "
                    + ", ".join(results)
                )

    return "\n".join(lines) if lines else "No effectiveness data available."

def lineup_choice(action: LegalAction, state: GameState) -> Choice:
    fallback = smoke_agent.choose_action(state, None)  # validates the template
    template = action.input["action"]
    roster = list(dict.fromkeys(template["roster"]))
    species = {"type": "array", "items": {"type": "string", "enum": roster}}

    def build(answer: dict) -> dict:
        bring, leads = answer.get("bring"), answer.get("leads")
        if not isinstance(bring, list) or len(bring) != 4 or len(set(bring)) != 4 or not set(bring) <= set(roster):
            raise InvalidChoice(f"bring must be 4 different species from the roster {roster}, got {bring!r}")
        if not isinstance(leads, list) or len(leads) != 2 or len(set(leads)) != 2 or not set(leads) <= set(bring):
            raise InvalidChoice(f"leads must be 2 different species from bring {bring}, got {leads!r}")
        return {"type": "select_lineup", "bring": list(bring), "leads": list(leads)}

    return Choice(
        kind="select_lineup",
        prompt={
            "roster": roster,
            "instructions": (
                "Select 4 Pokémon from your roster and 2 leads from those 4. "
                "TEAM STRATEGY: "
                "Consider the opponent's entire revealed roster when selecting your team. "
                "Prioritize type coverage and complementary Pokémon rather than simply "
                "choosing the 4 Pokémon with the highest individual stats. "
                "Consider abilities, speed control, defensive synergy, and offensive coverage. "
                "Avoid bringing multiple Pokémon that share the same major weaknesses "
                "unless they provide a meaningful strategic advantage. "
                "Choose leads that work well together and have favorable matchups against "
                "the opponent's likely leads. "
                "Do not select Pokémon solely to counter one opponent if doing so leaves "
                "the rest of your team poorly balanced. "
                f"Server instructions: {template.get('instructions')}"
            ),
        },        
        schema=object_schema({"bring": species, "leads": species}),
        build=build,
        fallback=lambda: fallback,
    )


# How each legal target is spelled out to the model. In real play a model
# reading only the raw ints (-2/-1 own side, 1/2 opponent) attacked its own
# ally repeatedly, believing -1 was a foe. GameAPI names every target for the
# acting slot (`target_options`), so the model reads who it is, not a number.
_TARGET_SIDE = {
    "self": "SELF {species} — this Pokémon itself",
    "ally": "ALLY {species} — your OTHER active Pokémon (legal, but it hits your own side)",
    "opponent": "OPPONENT {species}",
    "none": "no target needed (self, field or spread move)",
}

TARGET_GUIDE = (
    "Each move lists its legal targets with who they are: SELF is the Pokémon "
    "using the move, ALLY is your other active Pokémon, OPPONENT is a foe. "
    "NEVER target an ALLY with an attacking move unless the move explicitly requires "
    "an ally as its target for a beneficial effect. When attacking, choose an OPPONENT "
    "from the legal targets. Do not confuse opponent Pokémon with your own Pokémon. "    
    "Answer with the target's integer exactly as listed next to it. Targeting "
    "your ALLY or SELF is allowed but affects your own side, so only do it on "
    "purpose. In reasoning_summary, name the target as listed (e.g. "
    "'OPPONENT cresselia')."
)


def _describe_target(target_option: dict) -> str:
    template = _TARGET_SIDE.get(target_option.get("side"), "target {target}")
    species = target_option.get("species") or "(empty position)"
    return template.format(species=species, target=target_option.get("target"))


def _prompt_option(option: dict) -> dict:
    """A slot option as the model sees it: every legal target named.

    Only the prompt changes — `build` still validates against GameAPI's own
    numeric `targets`, and the integer is what gets sent back. A server too
    old to send `target_options` gets the raw ints, as before.
    """
    target_options = option.get("target_options")
    if option.get("type") != "move" or not isinstance(target_options, list):
        return option
    shown = {k: v for k, v in option.items() if k not in ("targets", "target_options")}
    shown["targets"] = [
        {"target": t.get("target"), "is": _describe_target(t)} for t in target_options
    ]
    return shown


def doubles_choice(action: LegalAction, state: GameState) -> Choice:
    
    fallback = smoke_agent.choose_action(state, None)  # validates the template
    template = action.input["action"]
    slots = sorted(template["slots"], key=lambda slot: slot.get("slot", 0))
    options = [slot["options"] for slot in slots]
    slot_schema = object_schema(
        {"option": {"type": "integer"}, "target": {"type": ["integer", "null"]}}, reasoning=False
    )

    def build_slot(number: int, answer: object) -> dict:
        if not isinstance(answer, dict):
            raise InvalidChoice(f"slot_{number} must be an object with option and target")
        index, target = answer.get("option"), answer.get("target")
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(options[number]):
            raise InvalidChoice(f"slot_{number}.option must be an index 0..{len(options[number]) - 1}, got {index!r}")
        option = options[number][index]
        if option["type"] == "pass":
            return {"type": "pass"}
        if option["type"] == "switch":
            return {"type": "switch", "species": option["species"]}
        choice = {"type": "move", "move_id": option["move_id"]}
        targets = option.get("targets") or []
        if targets:
            if isinstance(target, bool) or target not in targets:
                raise InvalidChoice(
                    f"slot_{number}: target {target!r} is not legal for {option['move_id']}; choose one of {targets}"
                )
            choice["target"] = target
        return choice

    def build(answer: dict) -> dict:
        slot_0, slot_1 = build_slot(0, answer.get("slot_0")), build_slot(1, answer.get("slot_1"))
        if slot_0["type"] == slot_1["type"] == "switch" and slot_0["species"] == slot_1["species"]:
            raise InvalidChoice(f"both slots cannot switch in the same Pokémon ({slot_0['species']})")
        if slot_0["type"] == slot_1["type"] == "pass" and not all(
            all(option["type"] == "pass" for option in slot_options) for slot_options in options
        ):
            raise InvalidChoice("both slots cannot pass while a move or switch is available")
        return {"type": "doubles_turn", "slot_0": slot_0, "slot_1": slot_1}

    return Choice(
        kind="doubles_turn",
        prompt={
            "slots": [
                {
                    "slot": number,
                    "active": slot.get("active"),
                    "force_switch": slot.get("force_switch"),
                    "options": [
                        {"option": index, **_prompt_option(option)} for index, option in enumerate(slot["options"])
                    ],
                }
                for number, slot in enumerate(slots)
            ],
            "target_legend": template.get("target_legend"),
            "type_effectiveness": effectiveness_summary(slots, state),
            "instructions": (
                "For each of slot_0 and slot_1, pick one option index from that slot's options. "
                "For a move whose targets list is non-empty, target must be one of those integers;"
                "otherwise target is null. Both slots cannot switch into the same Pokémon. "
                                    
                "BATTLE STRATEGY: "
                "Prioritize attacking moves that are super effective against an opponent (2x or 4x). "
                "If no useful super-effective attack is available, prefer neutral damage (1x). "
                "Avoid resisted or immune targets when a better target is available. "
                "Consider both active opponents when selecting moves and targets. "
                "Consider move base power as well as type effectiveness; a weak super-effective move "
                "may be worse than a stronger neutral move. "
                "Prefer spread moves when they can effectively damage both opponents. "
                "Do not target an ALLY with an attacking move. Only target OPPONENTS unless an ally "
                "is intentionally the target of a beneficial move. "
                "Do not unnecessarily switch Pokémon just because the matchup is unfavorable. "
                "Switch when no useful move is available or switching is otherwise necessary. "
                "Do not invent moves, targets, or option indices. "
                
                "TARGET PRIORITY: "
                "Consider the current HP of both opponents when choosing targets. "
                "Prefer securing a knockout when a move is reasonably likely to defeat an opponent. "
                "Avoid wasting multiple attacks on an opponent that is already likely to be knocked out "
                "by the other active Pokémon. "
                "When neither opponent can be knocked out, prioritize the target that poses the "
                "greater immediate threat or has the more favorable damage matchup. "
                "Do not split damage between opponents without a tactical reason. "                
                
                "STATUS AND SETUP MOVES: "
                "Prefer useful damaging moves over status or setup moves when an effective attack is available. "
                "Only use setup moves when they provide a meaningful benefit to the current battle. "
                "Do not use Trick Room if Trick Room is already active on the field, unless there is "
                "a clear tactical reason to reverse its effect. "
                "Do not use Tailwind if Tailwind is already active on your side. "
                "Avoid repeatedly using the same status or setup move without a specific tactical reason. "
                "Do not use Protect on consecutive turns unless there is a clear tactical reason. "
                "Only use Fake Out on the first turn the Pokémon is active after entering battle. "
                "Use Protect when it prevents meaningful damage or preserves a valuable Pokémon. "
                "Use status moves such as Spore when they can meaningfully disrupt an opponent. "
                "Do not use setup moves when your team is under immediate offensive pressure "
                "and attacking is likely to secure a knockout. "
                                 
                f"{TARGET_GUIDE} "
                f"Server instructions: {template.get('instructions')}"
            ),
        },
        schema=object_schema({"slot_0": slot_schema, "slot_1": slot_schema}),
        build=build,
        fallback=lambda: fallback,
    )


ADAPTERS = {
    "select_lineup": lineup_choice,
    "doubles_turn": doubles_choice,
}
