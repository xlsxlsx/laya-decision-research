"""Text-only routing checks. No source, record identifier or reference label is consumed."""

import re

import run_rejection_coverage as gate


# Restrict deletion to declarative authentication spans. Keep "change my PIN to ...".
IDENTITY = re.compile(
    r"\b(?:(?:for (?:verification|security|identification)|to verify my identity)[,:]?\s+)?"
    r"(?:(?:my|the)\s+)?(?:pin(?:\s+(?:number|code))?|security code|verification code|"
    r"customer (?:id|number)|account number)\s*(?:is|equals|:|#)?\s*"
    r"(?<!\d)\d(?:[ -]?\d){2,15}\b", re.I)
INTRO = re.compile(
    r"^(?:(?:hi|hello|hey|good (?:morning|afternoon|evening))(?: there)?\b[!,.:\s-]*|"
    r"(?:yes |well |so )?(?:i['’]?m|i am|i was|im|i m|we are|we['’]re) "
    r"(?:(?:just|actually) )?(?:calling|phoning|reaching out|contacting you)\b"
    r"(?: (?:today|you|in|today regarding|today about))?(?: (?:because|to|about|regarding|as|for|since))?"
    r"[,.:!\s-]*|(?:my name is|this is) [a-z'-]+(?: [a-z'-]+)?[,.:!]\s*)", re.I)
INBOUND = re.compile(r"\b(?:calling|phoning|reason for (?:my|this) call|decided to (?:go ahead and )?call)\b")
PIN_ACTION = re.compile(
    r"\b(?:(?:change|changing|set|setting|reset|forgot|forgotten|lost|replace|recover|remember|retrieve|"
    r"update|resetting|get|new|know)\b(?: \w+){0,5} pin|pin(?: number)? "
    r"(?:change|changed|updated|reset|doesn t work|forgotten|replacement)|new pin)\b")
FINANCIAL = re.compile(
    r"\b(?:banks?|banking|card|loans?|mortgage|accounts?|atm|withdraw\w*|deposit\w*|overdraft|"
    r"balance|funds|savings|checking|payment\w*|payee|debit|credit|transactions?|pin|"
    r"routing|transfer\w*|statements?|cheques?|checks?|address|phone number|email|fees?|waive\w*)\b")
CONFLICT = re.compile(
    r"\b(?:negative|overdraw\w*|overdraft|in the red|less than zero|at a loss|portfolio|"
    r"(?:loan|mortgage|rewards?|investment|gift card|bill|pto) balance|"
    r"(?:what happened|why|dropped|decreased|fell|drop|fall)\b.*\bbalance|"
    r"balance\b.*\b(?:drop\w*|fall\w*|decreas\w*|lost|loss))\b")
CARD = r"\b(?:cards?|visa|mastercard|amex|discover)\b"
LOST = r"\b(?:lost|stolen|misplaced|missing|stole|can t find|cannot find|not find|robbed)\b"
OTHER_TASK = re.compile(
    r"\b(?:(?:chang\w*|updat\w*|edit\w*|switch\w*|new|correct\w*)\b(?: \w+){0,5} "
    r"(?:address|email|phone number|telephone number|contact information|contact details)|"
    r"(?:address|phone number|email)\b(?: \w+){0,3} (?:chang\w*|updat\w*)|"
    r"(?:open\w*|clos\w*|cancel\w*|terminat\w*|shut down|set up)\b(?: \w+){0,5} account|"
    r"(?:account|accounts) (?:closed|opened|cancelled|canceled|closure)|"
    r"(?:apply\w*|qualify\w*|application|request\w*|need|get)\b(?: \w+){0,5} loan|"
    r"new (?:bank |checking |savings )?account|social security card|"
    r"(?:cancel|stop|void)\b(?: \w+){0,4} (?:cheque|check)|"
    r"(?:waiv\w*|refund\w*)\b(?: \w+){0,4} fees?)\b")


def parse(text):
    residue, ids = IDENTITY.subn(" ", text)
    residue = residue.strip(" ,.:!;-")
    times = 0
    while True:
        result, n = INTRO.subn("", residue)
        if not n:
            break
        residue = result.strip()
        times += n
    q = gate.cross.norm(residue)
    incoming = bool(INBOUND.search(gate.cross.norm(text)))
    return {"body": residue if times or ids else text, "opening": bool(times or incoming),
            "identity": bool(ids), "pin_action": bool(PIN_ACTION.search(q)), "q": q}


def anchors(parsed):
    """Evidence in the remaining request, independent of model confidence."""
    q = parsed["q"]

    def has(expr):
        return bool(re.search(expr, q))

    card = has(CARD)
    lost = has(LOST)
    rules = {
        "balance": (gate.balance_cue(q) or has(r"\b(?:how much|money left)\b.*\b(?:checking|savings|account)\b")
                    or has(r"\b(?:credit card balance|balance (?:is )?on (?:my |the )?credit card)\b"))
                   and not CONFLICT.search(q),
        "report_lost_card": card and lost,
        "transfer": has(r"\b(?:transfer\w*|wire|move|send)\b") and
                    has(r"\b(?:dollars?|funds|money|account\w*|savings|checking|cash|usd|gbp|euros?|\d+)\b")
                    and not has(r"\b(?:fees?|long|takes?|duration|time|pending|cancel|delay|limit|automatic|when|expect|waiting)\b"),
        "transactions": has(r"\b(?:transactions?|purchases?|charges?|payments?)\b") and
                        has(r"\b(?:most recent|recent|last|latest|previous|list|history|past|view|show|check|see)\b")
                        and not has(r"\b(?:dispute|fraud|unauthori[sz]ed|setup|set up|direct debit|statements?|document|portfolio)\b"),
        "pay_bill": has(r"\b(?:pay|paying|payment|settle)\b") and has(r"\bbills?\b")
                    and not has(r"\b(?:auto\w*|direct debit|recurring|due|cancel|amount)\b"),
        "routing": has(r"\b(?:aba|routing)\b"),
        "pin_change": parsed["pin_action"],
        "order_checks": has(r"\b(?:cheques|checks|chequebooks?|checkbooks?|check book)\b") and
                        not has(r"\b(?:stop|cancel|cash|deposit|void)\b"),
        "exchange_rate": has(r"\b(?:exchange|convert\w*|currency|conversion)\b"),
        "new_card": card and not lost and has(r"\b(?:new|apply|applying|application|request|order|get|want)\b")
                    and not has(r"\b(?:loans?|replacement|replace|cancel)\b"),
        "freeze_account": has(r"\b(?:freeze|block|lock|suspend)\b") and has(r"\baccount\b"),
        "international_fees": has(r"\b(?:international|foreign|abroad|overseas)\b") and has(r"\b(?:fees?|charges?)\b"),
        "international_visa": has(r"\bvisa\b") and has(r"\b(?:travel|trip|visit|passport|need|require)\b"),
        "interest_rate": has(r"\binterest\b") and not has(r"\b(?:refinanc\w*|mortgage)\b"),
        "credit_limit": has(r"\bcredit\b") and has(r"\blimit\w*\b"),
        "make_call": has(r"\b(?:call|dial|ring|telephone|phone) (?:my |the |a )?\w+") and
                     not has(r"\b(?:calling|reason for (?:this|my) call|decided to .*call)\b"),
        "reminder": has(r"\b(?:remind|reminder|reminders)\b"),
    }
    return {k for k, v in rules.items() if v}


RESCUE = {"balance", "transactions", "pay_bill", "transfer", "report_lost_card", "pin_change",
          "new_card", "exchange_rate", "order_checks", "routing"}
CHECK = {"pin_change", "make_call", "reminder", "freeze_account", "new_card", "credit_limit",
         "interest_rate", "international_visa", "international_fees"}
SOCIAL = {"yes", "no", "maybe", "thank_you", "greeting", "goodbye", "cancel",
          "change_ai_name", "date", "how_old_are_you", "user_name", "text"}


def veto(parsed, decision, evidence):
    q = parsed["q"]
    if not q:
        return "no_task"
    if decision in CHECK and decision not in evidence:
        return "unverified_action"
    if OTHER_TASK.search(q):
        return "other_task"
    if decision in SOCIAL and (FINANCIAL.search(q) or (parsed["opening"] and len(q.split()) > 8)):
        return "incidental_words"
    if decision == "balance" and (CONFLICT.search(q) or re.search(r"\bwithdraw\w*\b", q)):
        return "balance_explanation"
    if decision in {"transfer", "transactions", "pay_bill"} and re.search(
            r"\b(?:direct debit|recurring|automatic|fees?|how long|limit|dispute|stop payment)\b", q):
        return "different_operation"
    if decision == "order_checks" and re.search(r"\b(?:cancel|stop|cash|deposit|void)\b", q):
        return "different_operation"
    if (parsed["opening"] or parsed["identity"]) and FINANCIAL.search(q) and decision not in evidence:
        return "context_without_action"
    return None


def decide(parsed, raw, clean, policy):
    def keep(f):
        return gate.decisions(f, policy["original"], policy["svm_threshold"])["combined"]

    evidence = anchors(parsed)
    before = keep(raw)
    blocked = veto(parsed, raw["decision"], evidence) if before else None
    guarded = before and not blocked
    route, used = raw["decision"], "kept" if guarded else "reject"
    if not guarded:
        for kind, f in (("body", clean), ("raw", raw)):
            if not f or f["confidence"] <= .75:
                continue
            label = f["decision"]
            if label not in RESCUE or label not in evidence or veto(parsed, label, evidence):
                continue
            if keep(f) or f["svm_label"] == label:
                route, used = label, kind
                break
    return {"base": before, "guard": guarded, "final": used != "reject",
            "route": route, "blocked": blocked, "used": used, "anchors": sorted(evidence)}
