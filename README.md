# Memory Systems Challenge — Hybrid Retrieval for memeval

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-7c3aed)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A memory-retrieval system for the [memeval](https://github.com/bqx619/memory-eval)
harness, built for the make.fun bounty
[Memory Systems Challenge: Beat the Baselines on memeval](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7).

Given a case of memory events plus one retrieval query, it returns a ranked
list of up to 10 supporting evidence event ids — or `[]` when nothing in the
memory supports the query.

## Method

Pure Python standard library, no network, deterministic, ~0.04 s per case.

1. **Eligibility filter**, following memeval's gold rule: only the asking
   user's own events that are not superseded/archived, not resolved, not
   open questions, not pinned, not universal-scope, and whose scope shares
   a domain with the query's scope (an event with no scope is in every
   scope).
2. **Field-weighted BM25, written by hand**: content counts 1, an event's
   canonical name 2, its aliases 1.5. Query terms are stemmed lightly
   (plurals) and may match a document term exactly, by prefix, or by one
   insertion / deletion / adjacent transposition — never a substitution,
   so near-miss distractors such as `mango` vs `mongo` or `k9s` vs `k8s`
   do not match.
3. **Supersession transfer**: when a superseded event matches the query,
   part of its score moves to its live successor (the final event of the
   supersession chain), because that successor is the answer the query is
   really after.
4. **Relation expansion**: an event naming a matched entity among its
   participants inherits part of that entity's score.
5. **Abstention**: the answer is `[]` unless some eligible event is strong
   evidence (at least two distinct query terms, or one term matched in its
   canonical name or aliases) and no pinned fact answers the same aspect
   of the query (a pinned fact matching one of its terms exactly and
   scoring at least 40% of the best eligible event means the answer lives
   in the pinned tier, not in the retrieved beliefs).

## Results on the public dev set (77 cases)

Final-style score (`73 × hit@10 + 27 × empty-correct`, the hidden suite's
formula applied to the public set):

| system | hit@10 (44) | empty-correct (33) | final-style |
| --- | --- | --- | --- |
| null | 0/44 | 33/33 | 27.0 |
| recent | 11/44 | 1/33 | 19.1 |
| **bm25 (strongest baseline)** | 40/44 | 15/33 | **78.6** |
| fullcontext | — | — | 27.8 |
| **this system** | **43/44** | **31/33** | **96.7** |

The three misses are cases whose evidence is indistinguishable from a gold
case by any general rule (a chapter-opening question answered only by a
point-of-view belief, a repository-layer error question, and a city question
with zero lexical overlap) — no dev-specific tuning was added for them.

## Usage

```sh
# the grader's mode: reads the single *.in under /input, writes /output/<id>.out
python3 main.py

# explicit files
python3 main.py input.json output.json

# stdin -> stdout
cat case.json | python3 main.py
```

Any failure still writes `[]`, so a case degrades to memeval's empty result
instead of crashing.

## Files

- `main.py` — the whole system (stdlib only)
- `LICENSE` — MIT
