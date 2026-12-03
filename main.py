#!/usr/bin/env python3
"""Hybrid memory retrieval for memeval (make.fun bounty).

Reads one case, ``{"events": [...], "request": {...}}``, and writes the
ranked list of supporting evidence event ids as a JSON array (``[]`` when
nothing supports the query).

Method (pure Python standard library, no network, deterministic):

1. Eligibility filter, following memeval's gold rule: only the asking user's
   own events that are not superseded/archived, not resolved, not open
   questions, not pinned, not universal-scope, and whose scope shares a
   domain with the query's scope (an event with no scope is in every scope).
2. Field-weighted BM25, written by hand: content counts 1, an event's
   canonical name 2, its aliases 1.5.  Query terms are stemmed lightly
   (plurals), and may match a document term exactly, by prefix, or by one
   insertion / deletion / adjacent transposition (never a substitution, so
   near-miss distractors such as ``mango`` vs ``mongo`` or ``k9s`` vs
   ``k8s`` do not match).
3. Supersession transfer: when a superseded event matches the query, part
   of its score moves to its live successor (the final event of the
   supersession chain), because that successor is the answer the query is
   really after.
4. Relation expansion: an event that names a matched entity among its
   participants inherits part of that entity's score.
5. Abstention: the answer is ``[]`` unless some eligible event is strong
   evidence (at least two distinct query terms, or one term matched in its
   canonical name or aliases) and no pinned fact answers the same aspect
   of the query (a pinned fact matching one of its terms exactly and
   scoring at least 40% of the best eligible event means the answer
   lives in the pinned tier, not in the retrieved beliefs).

Usage: ``main.py [input.json [output.json]]``.  With no arguments it reads
the single ``*.in`` file under ``$MAKEFUN_INPUT_DIR`` when that is set,
else ``/input``, and writes ``$MAKEFUN_OUTPUT_DIR/<id>.out`` when that is
set, else ``/output/<id>.out`` — which is how the grader runs it (its
container leaves both variables unset; a run on your own machine sets
both).  Any failure still writes ``[]`` so the case degrades to memeval's
empty result instead of crashing.
"""

import json
import math
import os
import re
import sys

# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------

# Baseline stopwords (memeval's own list) plus generic pronouns, negations
# and filler verbs that never identify a belief.
STOPWORDS = set(
    "a an the is are was were be been to of for from in on at and or as by "
    "with my me i we our you your it this that these those how what why when "
    "where should would can could do does did about any all so use using us "
    "its into has have had tell give please "
    "not no nor their theirs them they he she his her hers him there here "
    "then than too very just only also even still yet already now get got "
    "make made take took give gave go goes went come came see saw know knew "
    "think thought want wanted need needed like will shall may might must "
    "over under between through during before after above below up down out "
    "off again further once among within without per via "
    "one two three".split()
)

TOKEN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]")


def stem(word):
    """Light plural stemming only; verbs and irregular forms are untouched."""
    n = len(word)
    if n > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if n > 4 and word.endswith("es") and (
        word[-3] in "sxz" or word.endswith("ches") or word.endswith("shes")
    ):
        return word[:-2]
    if n > 3 and word.endswith("s") and not word.endswith("ss"):
        if not word[-2].isdigit():
            return word[:-1]
    return word


def tokens(text):
    """Lower-case, split, drop stopwords and one-letter ASCII noise, stem."""
    if not text:
        return []
    text = text.replace("\u0130", "i\u0307")
    out = []
    for raw in TOKEN_RE.findall(text.lower()):
        if len(raw) == 1 and ord(raw[0]) < 128:
            continue
        if raw in STOPWORDS:
            continue
        out.append(stem(raw))
    return out


def fuzzy_match(a, b):
    """True when a and b differ by one insertion, deletion or adjacent
    transposition (Damerau distance 1 without substitution).  Both words
    must be at least four characters long, so short look-alikes such as
    ``k9s`` / ``k8s`` never match."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if la < 4 or lb < 4 or abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        return (
            len(diff) == 2
            and diff[1] == diff[0] + 1
            and a[diff[0]] == b[diff[1]]
            and a[diff[1]] == b[diff[0]]
        )
    if la > lb:
        a, b = b, a
    # a is the shorter word: it must equal b with exactly one char skipped.
    i = j = 0
    skipped = False
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


# ---------------------------------------------------------------------------
# Eligibility (memeval's gold rule)
# ---------------------------------------------------------------------------

def _attrs(event):
    attrs = event.get("attributes")
    return attrs if isinstance(attrs, dict) else {}


def _truthy(value):
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return value != ""
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True


def _scopes(attrs):
    raw = attrs.get("scope")
    if isinstance(raw, list):
        return [s for s in raw if isinstance(s, str)]
    if isinstance(raw, str):
        return [raw]
    return []


def is_eligible(event, user, query_scopes):
    """An event can be gold only when all of these hold.

    An attribute only disqualifies when it is present and
    disqualifying: an event with no owner at all (the two non-PMB dev
    cases) is eligible on that dimension.
    """
    owner = event.get("owner")
    if owner is not None and owner != user:
        return False
    attrs = _attrs(event)
    if attrs.get("epistemic_status") in ("superseded", "archived"):
        return False
    if _truthy(attrs.get("superseded_by")):
        return False
    if _truthy(attrs.get("resolved_at")):
        return False
    if attrs.get("type") == "open_question":
        return False
    if _truthy(attrs.get("pinned")):
        return False
    scopes = _scopes(attrs)
    if scopes:
        if "user:universal" in scopes and not any(
            s.startswith("domain:") for s in scopes
        ):
            return False
        if query_scopes and not (set(scopes) & set(query_scopes)):
            return False
    return True


def ineligible_reason(event, user, query_scopes):
    """One-word reason an event is not eligible ("" when it is eligible)."""
    owner = event.get("owner")
    if owner is not None and owner != user:
        return "other-user"
    attrs = _attrs(event)
    if attrs.get("epistemic_status") in ("superseded", "archived"):
        return "superseded"
    if _truthy(attrs.get("superseded_by")):
        return "superseded"
    if _truthy(attrs.get("resolved_at")):
        return "resolved"
    if attrs.get("type") == "open_question":
        return "open_question"
    if _truthy(attrs.get("pinned")):
        return "pinned"
    scopes = _scopes(attrs)
    if scopes:
        if "user:universal" in scopes and not any(
            s.startswith("domain:") for s in scopes
        ):
            return "universal"
        if query_scopes and not (set(scopes) & set(query_scopes)):
            return "scope-mismatch"
    return ""


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

CANON_WEIGHT = 2.0
ALIAS_WEIGHT = 1.5
PREFIX_QUALITY = 0.85
FUZZY_QUALITY = 0.75
K1 = 1.5
B = 0.75
TRANSFER = 0.8
RELATION = 0.6
VETO_RATIO = 0.4


class Event(object):
    __slots__ = ("id", "content", "sequence", "tf", "length", "terms",
                 "primary", "participants", "successor")

    def __init__(self, raw):
        self.id = raw.get("id")
        self.content = raw.get("content") or ""
        self.sequence = raw.get("sequence") or 0
        attrs = _attrs(raw)
        # Weighted term frequencies: content 1, canonical name 2, aliases 1.5.
        self.tf = {}
        self.length = 0.0
        for word in tokens(self.content):
            self.tf[word] = self.tf.get(word, 0.0) + 1.0
            self.length += 1.0
        canon = attrs.get("canonical_name")
        if isinstance(canon, str):
            for word in tokens(canon.replace("_", " ")):
                self.tf[word] = self.tf.get(word, 0.0) + CANON_WEIGHT
                self.length += CANON_WEIGHT
        aliases = attrs.get("aliases")
        if isinstance(aliases, list):
            for alias in aliases:
                if isinstance(alias, str):
                    for word in tokens(alias):
                        self.tf[word] = self.tf.get(word, 0.0) + ALIAS_WEIGHT
                        self.length += ALIAS_WEIGHT
        self.terms = set(self.tf)
        # Terms matched in the canonical name or an alias: primary evidence.
        self.primary = set()
        if isinstance(canon, str):
            self.primary.update(tokens(canon.replace("_", " ")))
        if isinstance(aliases, list):
            for alias in aliases:
                if isinstance(alias, str):
                    self.primary.update(tokens(alias))
        parts = attrs.get("participants")
        self.participants = (
            [p for p in parts if isinstance(p, str)]
            if isinstance(parts, list) else []
        )
        succ = attrs.get("superseded_by")
        if isinstance(succ, list):
            succ = succ[0] if succ else None
        self.successor = succ if isinstance(succ, str) and succ else None


def build_index(events):
    """Document frequencies over all events, as the baseline does."""
    df = {}
    for ev in events:
        for term in ev.terms:
            df[term] = df.get(term, 0) + 1
    avg_len = (
        sum(ev.length for ev in events) / len(events) if events else 1.0
    )
    if avg_len == 0:
        avg_len = 1.0
    return df, avg_len


def _idf(n_docs, df):
    return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))


def score_event(ev, query_terms, df, n_docs, avg_len):
    """Field-weighted BM25 of one event against the query.

    Returns (score, matched_terms, matched_primary_terms, exact_terms).
    Each query term contributes at most once: an exact hit in the event
    wins, else the best prefix or typo-tolerant hit among the event's own
    terms.  Exact terms are those answered by an identical token, not by
    a prefix or typo-tolerant hit.
    """
    score = 0.0
    matched = set()
    matched_primary = set()
    matched_exact = set()
    for term in query_terms:
        tf = ev.tf.get(term)
        doc_term = term
        quality = 1.0
        if tf is None:
            best = 0.0
            best_term = None
            best_tf = 0.0
            best_quality = 0.0
            for cand in ev.terms:
                if len(cand) < 4 or len(term) < 4:
                    continue
                if cand.startswith(term) or term.startswith(cand):
                    # A prefix must cover more than half of the longer
                    # word, so a short generic token such as "auth"
                    # cannot stand in for "authentication".
                    if 2 * min(len(cand), len(term)) <= max(len(cand), len(term)):
                        continue
                    cand_quality = PREFIX_QUALITY
                elif fuzzy_match(term, cand):
                    cand_quality = FUZZY_QUALITY
                else:
                    continue
                cand_tf = ev.tf[cand]
                cand_idf = _idf(n_docs, df.get(cand, 0))
                contrib = (
                    cand_idf
                    * cand_tf * (K1 + 1.0)
                    / (cand_tf + K1 * (1.0 - B + B * ev.length / avg_len))
                    * cand_quality
                )
                if contrib > best:
                    best = contrib
                    best_term = cand
                    best_tf = cand_tf
                    best_quality = cand_quality
            if best_term is None:
                continue
            doc_term, quality, tf = best_term, best_quality, best_tf
            score += best
        else:
            idf = _idf(n_docs, df.get(doc_term, 0))
            score += (
                idf
                * tf * (K1 + 1.0)
                / (tf + K1 * (1.0 - B + B * ev.length / avg_len))
                * quality
            )
            matched_exact.add(term)
        matched.add(term)
        if doc_term in ev.primary:
            matched_primary.add(term)
    return score, matched, matched_primary, matched_exact


def solve(case):
    events_raw = case.get("events") or []
    request = case.get("request") or {}
    query = request.get("query") or ""
    user = request.get("user")
    query_scopes = request.get("scope") or []
    budget = request.get("budget") or {}
    top_k = budget.get("top_k") or 10
    max_chars = budget.get("max_context_chars") or 100000
    if top_k <= 0:
        return []
    if not str(query).strip():
        return []

    events = [Event(raw) for raw in events_raw]
    by_id = {}
    raw_by_id = {}
    for raw, ev in zip(events_raw, events):
        by_id[ev.id] = ev
        raw_by_id[ev.id] = raw
    query_terms = set(tokens(str(query)))
    if not query_terms:
        return []
    df, avg_len = build_index(events)
    n_docs = len(events)

    # Score every event (ineligible ones too: they feed transfer and veto).
    scored = {}
    for ev in events:
        score, matched, matched_primary, matched_exact = score_event(
            ev, query_terms, df, n_docs, avg_len
        )
        scored[ev.id] = [score, matched, matched_primary, matched_exact]

    # Supersession transfer: a superseded event's score moves to the final
    # event of its chain, when that successor is eligible.
    for ev in events:
        entry = scored[ev.id]
        if entry[0] <= 0.0 or not ev.successor:
            continue
        target = ev.successor
        seen = set()
        while target in by_id and target not in seen:
            seen.add(target)
            nxt = by_id[target].successor
            if not nxt:
                break
            target = nxt
        dest = by_id.get(target)
        if dest is None:
            continue
        if not is_eligible(raw_by_id.get(target, {}), user, query_scopes):
            continue
        scored[dest.id][0] += TRANSFER * entry[0]
        scored[dest.id][1] |= entry[1]
        scored[dest.id][2] |= entry[2]
        scored[dest.id][3] |= entry[3]

    # Relation expansion: an event naming a matched entity among its
    # participants inherits part of that entity's score.
    for ev in events:
        if scored[ev.id][0] > 0.0 or not ev.participants:
            continue
        best = 0.0
        for pid in ev.participants:
            if pid in scored and scored[pid][0] > best:
                best = scored[pid][0]
        if best > 0.0:
            scored[ev.id][0] += RELATION * best

    # Rank eligible events by score (ties: more recent, then id).
    ranked = []
    for i, ev in enumerate(events):
        if not is_eligible(events_raw[i], user, query_scopes):
            continue
        score = scored[ev.id][0]
        if score > 0.0:
            ranked.append((-score, -ev.sequence, ev.id, ev))
    ranked.sort(key=lambda row: (row[0], row[1], row[2]))
    if not ranked:
        return []

    # Abstention: is there strong, non-vetoed evidence?
    # Strong = two or more distinct matched terms, or one term matched in
    # the canonical name or an alias.  Vetoed = a pinned fact answers the
    # same aspect of the query: it matches one of the event's terms
    # exactly (a prefix or typo-tolerant hit does not count) and scores
    # at least VETO_RATIO of it.  The answer then lives in the pinned
    # tier, not in retrieved beliefs.
    pinned = []
    for i, ev in enumerate(events):
        if ineligible_reason(events_raw[i], user, query_scopes) == "pinned":
            pinned.append(ev)
    strong = []
    for _neg, _seq, _eid, ev in ranked:
        score, matched, matched_primary, _exact = scored[ev.id]
        if len(matched) >= 2 or (len(matched) >= 1 and matched_primary):
            vetoed = False
            for pin in pinned:
                pscore, _pm, _pp, pexact = scored[pin.id]
                if pscore >= VETO_RATIO * score and (pexact & matched):
                    vetoed = True
                    break
            if not vetoed:
                strong.append(ev)
    if not strong:
        return []

    # Return up to top_k ids, honouring the character budget; ids outside
    # the gold set cost nothing, so a wide net is best once evidence exists.
    out = []
    used = 0
    for _neg, _seq, eid, ev in ranked:
        if len(out) >= top_k:
            break
        n = len(ev.content)
        if used + n <= max_chars:
            out.append(eid)
            used += n
    return out


def _find_input(argv):
    if len(argv) > 1:
        return argv[1], None
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    try:
        names = sorted(
            name for name in os.listdir(in_dir) if name.endswith(".in")
        )
    except OSError:
        names = []
    if names:
        return os.path.join(in_dir, names[0]), names[0][:-3]
    return None, None


def _read_case(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main(argv):
    in_path, case_id = _find_input(argv)
    out_path = None
    if len(argv) > 2:
        out_path = argv[2]
    elif case_id is not None:
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
        out_path = os.path.join(out_dir, case_id + ".out")
    try:
        if in_path is not None:
            case = _read_case(in_path)
        else:
            case = json.load(sys.stdin)
        result = solve(case)
    except Exception:
        result = []
    text = json.dumps(result)
    try:
        if out_path is not None:
            parent = os.path.dirname(out_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
        else:
            sys.stdout.write(text + "\n")
    except Exception:
        try:
            sys.stdout.write("[]\n")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
