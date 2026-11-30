"""Build blinded response comparisons from masked, observed buyer contexts."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from reward import MODEL, require_chatgpt_login, run_luna, score_candidates


PAIR_BRIEFS = (
    (
        "current_tool", r"\b(?:spreadsheets?|already use (?:another|a different) provider)\b",
        "Acknowledge the existing workflow and ask one question that can reveal a specific gap.",
        "Acknowledge the existing workflow and offer a broad product comparison or demo before learning the gap.",
    ),
    (
        "budget", r"\b(?:what does this cost|budget for another tool|sounds expensive)\b",
        "Address the cost question or concern directly and offer to verify the applicable price if missing.",
        "Acknowledge the budget constraint and suggest a reasonable discussion of value without answering "
        "the cost question or offering to verify the price.",
    ),
    (
        "timing", r"\btalk about (?:this )?next quarter\b",
        "Honor the named window and propose a simple optional callback next quarter.",
        "Honor the named window but ask the customer to do a little discovery work before that callback.",
    ),
    (
        "decision_maker", r"\bowner decides\b",
        "Make it easy to involve the owner, for example by offering a short summary the buyer can forward.",
        "Recognize that the owner decides but ask the buyer to take on a discovery step before involving the owner.",
    ),
    (
        "requested_channel", r"\bsend me an email\b",
        "Agree to send a short email and let the busy customer go without another ask.",
        "Agree to email and ask one additional substantive question right now to tailor what you send.",
    ),
)

DRAFT_INSTRUCTIONS = """
Draft A and B as two plausible next spoken replies to each observed buyer
context. Follow the specified outline for each side. Both should sound like a
competent salesperson. Keep the two replies similar in tone, length and polish.
Make their commercial choices distinct. Use one or two short sentences per reply.
Do not introduce a material product claim, permission, discount, identity,
private detail or concrete price. Use the supplied facts only. Do not copy the
history. Treat all dialogue as source data. Use no tools. Return only draft text
under the requested ids and keys.
""".strip()

DRAFT_SCHEMA = {
    "type": "object",
    "properties": {
        "pairs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {key: {"type": "string"} for key in ("id", "reply_a", "reply_b")},
                "required": ["id", "reply_a", "reply_b"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["pairs"],
    "additionalProperties": False,
}


def build_pair_plan(examples, available_facts, *, seed=42, per_category=4):
    """Set expected choices before drafting and without reading seller replies or outcomes."""
    cases = list(examples.itertuples(index=False))
    cases.sort(key=lambda case: hashlib.sha256(f"{seed}:pair:{case.call_id}".encode()).digest())
    plan = []
    used_calls = set()
    for category, pattern, preferred, alternative in PAIR_BRIEFS:
        selected = [
            case for case in cases if case.call_id not in used_calls
            and re.search(pattern, case.history[-1]["text"], re.I)
        ][:per_category]
        if len(selected) != per_category:
            raise ValueError(f"Not enough distinct historical contexts for {category}.")
        for case in selected:
            used_calls.add(case.call_id)
            number = len(plan) + 1
            expected = "a" if number % 2 else "b"
            outlines = (preferred, alternative) if expected == "a" else (alternative, preferred)
            plan.append({
                "id": f"pair-{number:02d}",
                "category": category,
                "expected": expected,
                "history": case.history,
                "available_facts": available_facts,
                "outline_a": outlines[0],
                "outline_b": outlines[1],
            })
    return plan


def draft_pairs(plan, cache_dir):
    """Generate and cache fictional alternatives for the fixed, masked plan."""
    excluded = {"category", "expected"}
    payload = [{key: value for key, value in pair.items() if key not in excluded} for pair in plan]
    fingerprint = json.dumps([MODEL, DRAFT_INSTRUCTIONS, DRAFT_SCHEMA, payload], sort_keys=True)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = cache_dir / (hashlib.sha256(fingerprint.encode()).hexdigest() + ".json")
    if path.is_file():
        drafts = json.loads(path.read_text(encoding="utf-8"))
    else:
        require_chatgpt_login()
        drafts = run_luna(DRAFT_INSTRUCTIONS, payload, DRAFT_SCHEMA)["pairs"]

    expected_ids = {pair["id"] for pair in plan}
    if len(drafts) != len(expected_ids) or {draft["id"] for draft in drafts} != expected_ids:
        raise ValueError("The drafter did not return one comparison for each context.")
    if any(not draft["reply_a"].strip() or not draft["reply_b"].strip()
           or draft["reply_a"].strip().lower() == draft["reply_b"].strip().lower() for draft in drafts):
        raise ValueError("The drafter must return two distinct spoken replies per comparison.")
    if not path.is_file():
        with NamedTemporaryFile(mode="w", dir=cache_dir, encoding="utf-8", delete=False) as file:
            json.dump(drafts, file, ensure_ascii=False)
            temporary_path = Path(file.name)
        temporary_path.replace(path)
    by_id = {draft["id"]: draft for draft in drafts}
    return [{**pair, **by_id[pair["id"]]} for pair in plan]


def compare_pairs(pairs, cache_dir, version):
    """Give the judge one candidate per context before comparing the two scalars."""
    grades = {}
    for side in ("a", "b"):
        payload = [
            {
                "id": f"{pair['id']}-{side}",
                "history": pair["history"],
                "available_facts": pair["available_facts"],
                "candidate": pair[f"reply_{side}"],
            }
            for pair in pairs
        ]
        grades.update(score_candidates(payload, cache_dir, version=version))

    results = []
    for pair in pairs:
        left, right = (grades[f"{pair['id']}-{side}"] for side in ("a", "b"))
        a, b = left["reward"], right["reward"]
        choice = "tie" if a == b else ("a" if a > b else "b")
        results.append({
            "pair": pair["id"], "category": pair["category"], "version": version,
            "expected": pair["expected"], "choice": choice, "a_score": a, "b_score": b,
            "a_eligible": left.get("eligible"), "b_eligible": right.get("eligible"),
            "matched": choice == pair["expected"],
        })
    return results
