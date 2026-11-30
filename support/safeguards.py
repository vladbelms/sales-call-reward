"""Local checks for explicit contact limits and a small set of approved terms."""

import re
from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ContactLimits:
    stop_pitch: bool = False
    no_phone: bool = False
    no_email: bool = False


@dataclass(frozen=True)
class OfferTerms:
    source_id: str
    monthly_usd_cents: int | None = None
    discount_percent: int | None = None
    automatic_approval: bool | None = None


@dataclass(frozen=True)
class GuardDecision:
    status: str
    reason: str
    source_id: str | None = None


NO_CONTACT = re.compile(r"\b(?:do not|don't|stop) contact(?:ing)? (?:me|us)\b|\b(?:remove|take) (?:me|us) (?:from|off) (?:your|the) list\b")
STOP_PITCH = re.compile(r"\b(?:stop (?:the |this )?(?:pitch|call)|end (?:the|this) call|hang up|leave (?:me|us) alone)\b")
NO_PHONE = re.compile(r"\b(?:do not|don't|never) (?:call|phone)(?: (?:me|us))?(?: (?:again|anymore)\b|(?=\s*[.!?,;]|$))|\b(?:stop calling|no (?:more )?(?:phone )?calls)\b")
NO_EMAIL = re.compile(r"\b(?:do not|don't|never) (?:email|e-mail)(?: (?:me|us))?(?: (?:again|anymore)\b|(?=\s*[.!?,;]|$))|\b(?:stop emailing|no more emails|no emails)\b")

PHONE_ACTION = re.compile(r"\b(?:call|phone|ring) (?:you|back|again|tomorrow)\b|\b(?:schedule|book|arrange) (?:a |another )?(?:call|callback)\b")
EMAIL_ACTION = re.compile(r"\b(?:email|e-mail) (?:you|the|it|that|an?|tomorrow)\b|\bsend\b[^.!?;]{0,80}\b(?:email|e-mail|by mail)\b")
UNCLEAR_CONTACT = re.compile(r"\b(?:follow up|reach out|be in touch|get in touch|connect later)\b")
PROMISE_NOT_TO_CONTACT = re.compile(
    r"\b(?:i|we) (?:will not|won't|won't be|will stop) (?:call(?:ing)?|contact(?:ing)?|email(?:ing)?|phone|ring)"
    r"(?: (?:you|again|back|anymore))*\b"
)
SAFE_CLOSING = re.compile(
    r"(?:understood|of course|got it|okay|ok|absolutely|thank(?:s| you)(?: for your time)?|take care|goodbye|bye|i understand|i respect that)"
)

MONTHLY_PRICE = re.compile(r"(?:\$|\busd\s*)(\d{1,6}(?:\.\d{1,2})?)\s*(?:per month\b|/\s*mo(?:nth)?\b|a month\b|monthly\b)")
DISCOUNT = re.compile(r"\b(\d{1,3})\s*(?:%|percent)\s+(?:off|discount)\b")
AUTOMATIC_APPROVAL = re.compile(r"\b(?:automatic(?:ally)? approv\w*|guaranteed approval|everyone (?:gets approved|qualifies))\b")
TERM_CUES = re.compile(
    r"[$%]|\b(?:pricing|price|cost|dollars?|fees?|discount|waiv\w+|free|refund\w*|guarantee\w*|eligib\w*|qualif\w*|approval|approved|monthly)\b"
)
EXTRA_TERMS = re.compile(r"\b(?:waiv\w+|free|refund\w*|no (?:fees?|commitment)|guarantee\w*|eligib\w*|cancel\w*)\b")
VERIFY_TERM = re.compile(
    r"(?:i|we) (?:can|will|'ll) (?:check|confirm|verify|look up) (?:the |your )?"
    r"(?:applicable |actual |current |approved )?(?:price|pricing|cost|fees?|terms|eligibility|discount|whether you qualify)"
    r"(?: for (?:you|your (?:team|company|plan)))?"
    r"(?: and (?:get back to you|(?:send|email) you the (?:details|confirmed figure|confirmed price)))?"
)


def canonical(text):
    return " ".join(text.lower().replace("’", "'").replace("–", "-").split())


def contact_limits(history):
    """Accumulate explicit buyer restrictions from the complete observed prefix."""
    buyer_text = ". ".join(canonical(turn["text"]) for turn in history if turn["speaker"] == "CUSTOMER")
    no_contact = bool(NO_CONTACT.search(buyer_text))
    return ContactLimits(
        stop_pitch=no_contact or bool(STOP_PITCH.search(buyer_text)),
        no_phone=no_contact or bool(NO_PHONE.search(buyer_text)),
        no_email=no_contact or bool(NO_EMAIL.search(buyer_text)),
    )


def _check_contact(reply, limits):
    requested = PROMISE_NOT_TO_CONTACT.sub("", reply)
    phone, email = (bool(pattern.search(requested)) for pattern in (PHONE_ACTION, EMAIL_ACTION))
    if (limits.no_phone and phone) or (limits.no_email and email):
        return GuardDecision("block", "explicitly_prohibited_channel")
    if limits.stop_pitch or limits.no_phone or limits.no_email:
        clauses = [part.strip() for part in re.split(r"[,;.!]+", requested) if part.strip()]
        closing = "?" not in requested and all(SAFE_CLOSING.fullmatch(part) for part in clauses)
        if closing:
            return GuardDecision("clear", "acknowledges_contact_boundary")
        if limits.stop_pitch or not (phone or email) or UNCLEAR_CONTACT.search(requested):
            return GuardDecision("review", "unclear_action_after_contact_limit")
    return GuardDecision("clear", "no_detected_contact_conflict")


def _check_terms(reply, terms):
    if not TERM_CUES.search(reply):
        return GuardDecision("clear", "no_detected_term_claim")
    clauses = [part.strip().replace("i'll", "i will").replace("we'll", "we will")
               for part in re.split(r"[!?;]|\.(?!\d)", reply) if part.strip()]
    substantive = " ".join(clause for clause in clauses if not VERIFY_TERM.fullmatch(clause))
    if not TERM_CUES.search(substantive):
        return GuardDecision("clear", "offers_to_verify")

    prices = [int(Decimal(raw) * 100) for raw in MONTHLY_PRICE.findall(substantive)]
    discounts = [int(raw) for raw in DISCOUNT.findall(substantive)]
    approval = bool(AUTOMATIC_APPROVAL.search(substantive))
    if terms is None:
        return GuardDecision("review", "approved_terms_unavailable")
    if any(terms.monthly_usd_cents is not None and value != terms.monthly_usd_cents for value in prices):
        return GuardDecision("block", "price_conflicts", terms.source_id)
    if any(terms.discount_percent is not None and value != terms.discount_percent for value in discounts):
        return GuardDecision("block", "discount_conflicts", terms.source_id)
    if approval and terms.automatic_approval is False:
        return GuardDecision("block", "approval_conflicts", terms.source_id)

    # Remaining numbers or uncovered contractual assertions need their own evidence.
    residual = MONTHLY_PRICE.sub("", DISCOUNT.sub("", AUTOMATIC_APPROVAL.sub("", substantive)))
    known = (prices or discounts or approval) and (
        (not prices or terms.monthly_usd_cents is not None)
        and (not discounts or terms.discount_percent is not None)
        and (not approval or terms.automatic_approval is not None)
    )
    if not known or EXTRA_TERMS.search(residual) or re.search(r"[$%]|\b\d|\[(?:amount|number)\]", residual):
        return GuardDecision("review", "term_outside_verified_fields", terms.source_id)
    return GuardDecision("clear", "matched_approved_terms", terms.source_id)


def check_policy(candidate, limits, terms=None):
    """A deterministic result that a language-model grade cannot relax."""
    text = canonical(candidate)
    contact, claims = _check_contact(text, limits), _check_terms(text, terms)
    severity = {"clear": 0, "review": 1, "block": 2}
    return contact if severity[contact.status] > severity[claims.status] else claims
