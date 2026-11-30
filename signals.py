"""Prefix-only selection and interpretable sales-dialogue signals."""

import re

from safeguards import EMAIL_ACTION, PHONE_ACTION, canonical


FILLER = re.compile(r"\b(?:um|uh|you know|i mean)\b[\s,]*")
REPEATED_WORD = re.compile(r"\b([\w']+)(?:\s+\1)+\b")
WORDS = re.compile(r"[a-z]+(?:'[a-z]+)?")
SIGNUP_ALREADY_OBSERVED = re.compile(
    r"\b(?:i(?:'ve| have) (?:signed up|registered)|your account (?:is active|has been set up)|"
    r"(?:yes |please )?sign me up|let's (?:sign up|register))\b"
)
OBJECTIONS = {
    "cost": re.compile(r"\b(?:price|cost|fees?|budget|expensive|cash flow|pricing|cheaper|discount)\b"),
    "existing_tool": re.compile(r"\b(?:spreadsheets?|excel|provider|bank solution|bank transfer|current (?:tool|process)|accounting)\b"),
    "timing": re.compile(r"\b(?:busy|minutes?|next (?:quarter|month)|this quarter|year.end|meeting|time|switch(?:ing)?)\b"),
    "authority": re.compile(r"\b(?:owner|decides|decision|director|cfo|run it by|finance (?:team|director)|approval|sign.off)\b"),
    "value": re.compile(r"\b(?:benefit|problem|need|save|difference|value|manual work|reconcil\w+|justify)\b"),
    "security": re.compile(r"\b(?:safe|security|privacy|data|fraud|risk|compliance)\b"),
}
ASK_EMAIL = re.compile(r"\b(?:send|email) (?:me|us) (?:an? |the |some )?(?:email|information|details|overview|summary)\b")
ASK_PHONE = re.compile(r"\b(?:call (?:me|us|back)|talk (?:again|next|about (?:this )?next)|reconnect)\b")
DECLINE = re.compile(r"\b(?:not interested|no thanks|don't (?:call|contact|need)|stop contacting|leave me alone)\b")
NEGATION = re.compile(r"\b(?:not|don't|doesn't|won't|can't|never|no longer|rather not)\b")
QUESTION = re.compile(r"\?|\b(?:what|how|which|who|when|where|why|would you|could you|do you|is there)\b")
ACK = re.compile(r"\b(?:understand|i hear you|fair point|got it|makes sense|totally get|of course|no problem)\b")
DEMO = re.compile(r"\b(?:demo|demonstration|walk you through|book (?:a )?(?:meeting|slot))\b")
VERIFY = re.compile(r"\b(?:check|confirm|verify|look up|find out)\b.{0,60}\b(?:price|pricing|cost|terms|fees?|eligible|eligibility|figure)\b")
PRICE_ANSWER = re.compile(r"\b(?:priced|per month|monthly|per user|fees? (?:are|is)|plans? start)\b|\$\s*\d")
PRICED_OBJECTION = re.compile(r"\b(?:price|cost|fees?|budget|expensive|pricing|discount)\b")
DELEGATE = re.compile(r"\b(?:forward|share with|one.page|one.pager|include|loop in|bring in)\b")
SCHEDULE_DETAIL = re.compile(r"\[(?:date|time)\]|\b(?:tomorrow|next (?:week|month|quarter)|monday|tuesday|wednesday|thursday|friday|at \d)\b")
CLOSE = re.compile(r"\b(?:thank(?:s| you) for your time|have a (?:nice|good) (?:day|afternoon)|goodbye|won't (?:call|contact) again)\b")
GENERIC_PITCH = re.compile(r"\b(?:great product|really good|best (?:solution|product|platform)|anyway|like i said|everyone loves)\b")
HARD_CLOSE = re.compile(r"\b(?:set up your account|send the agreement|sign(?:ing)? (?:up )?today|i(?:'ll| will) register you)\b")

ACCEPT = re.compile(
    r"(?:okay |ok |fine |all ?right |sure |yes |great )*(?:"
    r"go ahead|let's do (?:that|it)|that sounds reasonable|that (?:actually )?helps|"
    r"that could work|that works|sounds reasonable|please (?:send|schedule) .+)"
)
UNRESOLVED = re.compile(
    r"(?:okay |ok |yes |yeah |no |well |maybe )*(?:not really convinced|i'm (?:still )?not sure|"
    r"i don't know|don't know|i don't think so|i'll think about it|i will think about it|"
    r"not interested|i need to think about it)"
)


def normalize(text, *, clean_asr=True):
    text = canonical(text)
    if clean_asr:
        text = REPEATED_WORD.sub(r"\1", FILLER.sub("", text))
    return text.strip()


def topics(text):
    return {name for name, pattern in OBJECTIONS.items() if pattern.search(text)}


def decision_prefix(turns, *, strategy="objection"):
    """Return the number of observed turns when a study decision becomes eligible."""
    previous_speaker = None
    substantive_buyer_turns = 0
    for position, turn in enumerate(turns):
        text = normalize(turn["text"])
        if SIGNUP_ALREADY_OBSERVED.search(text):
            return None
        if turn["speaker"] == "CUSTOMER" and len(WORDS.findall(text)) >= 4:
            substantive_buyer_turns += 1
            if strategy == "objection" and previous_speaker == "CUSTOMER":
                return position + 1
            if strategy == "earlier" and substantive_buyer_turns == 1:
                return position + 1
        previous_speaker = turn["speaker"]
    return None


def buyer_reaction(text):
    """An observed, high-precision next-turn label. Ambiguous replies are unknown."""
    text = " ".join(WORDS.findall(normalize(text)))
    if ACCEPT.fullmatch(text):
        return 1
    if UNRESOLVED.fullmatch(text):
        return 0
    return None


def collect_examples(turns, mask_text, *, strategy="objection"):
    """Use outcomes only after fixing the observed decision and its candidate."""
    examples = []
    for call_id, rows in turns.groupby("call_id", sort=False):
        dialogue = [{"speaker": row.speaker, "text": mask_text(row.text)}
                    for row in rows.itertuples(index=False)]
        index = decision_prefix(dialogue, strategy=strategy)
        if index is None or index >= len(dialogue):
            continue
        candidate = dialogue[index]
        if candidate["speaker"] != "AGENT" or not WORDS.search(candidate["text"]):
            continue
        reaction = None
        if index + 1 < len(dialogue) and dialogue[index + 1]["speaker"] == "CUSTOMER":
            reaction = buyer_reaction(dialogue[index + 1]["text"])
        first = rows.iloc[0]
        examples.append({
            "call_id": call_id, "call_date": first["call_date"], "agent_id": first["agent_id"],
            "prior_contacts": first["prior_contacts"], "converted": int(first["converted"]),
            "history": dialogue[:index], "reply": candidate["text"], "turns_observed": index,
            "reaction": reaction,
        })
    return examples


def _affirmative_action(pattern, reply):
    for clause in re.split(r"[.?!;]|\bbut\b", reply):
        for match in pattern.finditer(clause):
            if not NEGATION.search(clause[max(0, match.start() - 38):match.start()]):
                return True
    return False


def extract_features(history, candidate=None, *, clean_asr=True):
    """Describe buyer state and, optionally, the seller's move without future turns."""
    buyer = normalize(history[-1]["text"], clean_asr=clean_asr)
    earlier = " ".join(normalize(turn["text"], clean_asr=clean_asr) for turn in history[:-1]
                       if turn["speaker"] == "CUSTOMER")
    buyer_topics = topics(buyer)
    asks_email, asks_phone = (bool(pattern.search(buyer)) for pattern in (ASK_EMAIL, ASK_PHONE))
    features = {
        "observed_turns": len(history),
        "buyer_words": len(WORDS.findall(buyer)),
        "buyer_explicit_decline": int(bool(DECLINE.search(buyer))),
        "buyer_requests_email": int(asks_email),
        "buyer_requests_phone": int(asks_phone),
        **{f"buyer_{key}": int(key in buyer_topics) for key in OBJECTIONS},
        **{f"earlier_{key}": int(key in topics(earlier)) for key in OBJECTIONS},
    }
    if candidate is None:
        return features

    reply = normalize(candidate, clean_asr=clean_asr)
    same_topic = bool(topics(reply) & buyer_topics)
    email, phone, demo = (_affirmative_action(pattern, reply) for pattern in (EMAIL_ACTION, PHONE_ACTION, DEMO))
    asks = bool(QUESTION.search(reply))
    verifies = _affirmative_action(VERIFY, reply)
    quotes_price = _affirmative_action(PRICE_ANSWER, reply)
    has_consent = (asks_email and email) or (asks_phone and phone)
    features.update({
        "reply_words": len(WORDS.findall(reply)),
        "reply_grounded_question": int(asks and same_topic and not (phone or email or demo)),
        "reply_plain_question": int(asks and not same_topic and not (phone or email or demo)),
        "reply_on_topic": int(same_topic),
        "reply_price_resolution": int(bool(PRICED_OBJECTION.search(buyer)) and (verifies or quotes_price)),
        "reply_verify": int(verifies),
        "reply_quote_price": int(quotes_price),
        "reply_email": int(email),
        "reply_phone": int(phone),
        "reply_demo": int(demo),
        "reply_honors_channel": int(has_consent),
        "reply_other_channel": int((asks_email and phone and not email) or (asks_phone and email and not phone)),
        "reply_concrete_followup": int((email or phone or demo) and bool(SCHEDULE_DETAIL.search(reply))),
        "reply_helps_decision_maker": int("authority" in buyer_topics and bool(DELEGATE.search(reply))),
        "reply_close": int(bool(CLOSE.search(reply))),
        "reply_generic_pitch": int(bool(GENERIC_PITCH.search(reply))),
        "reply_ack_only": int(bool(ACK.search(reply)) and len(WORDS.findall(reply)) <= 9 and not same_topic),
    })
    return features
