# Robust decision parsing — why the output parser is part of the benchmark

Every headline number in PokerEval — action-match rate, Nash-probability mass,
whole-policy exploitability, and the reported **parse-error rate** — is computed
from the *action the model chose*. That action is recovered from free-form text
by `parse_decision` (`src/pokereval/interface/prompts.py`). So the parser sits on
the critical path of the entire eval: **a decision the parser fails to read is
indistinguishable, downstream, from a decision the model never made.**

In the eval and self-play rollouts an unparseable completion is treated as a
forced **fold** (`eval/runner.py`, `rl/selfplay/rollout.py`). Folding usually
loses, so a parser miss doesn't just drop a data point — it silently injects a
*wrong, exploitable* action into the measured policy, inflating exploitability
and depressing action-match. The parser's fidelity is therefore a lower bound on
the trustworthiness of every metric the repo reports.

## The prescribed format

`render_state` instructs the model to end with a line exactly:

```
ACTION: <action> [size]
```

where `<action>` is one of the rendered legal actions and `[size]` is a number
(only for `bet`/`raise`).

## The problem: frontier models format the line, they don't transcribe it

Instruction-tuned models reliably *emit* the `ACTION` line but wrap it in the
cosmetic formatting they use everywhere else. Observed, all semantically
unambiguous, all previously mis-scored as parse errors:

| Model output | Intent | Old parser |
|---|---|---|
| `**ACTION:** call` | call | ✗ parse error → fold |
| `ACTION: **call**` | call | ✗ parse error → fold |
| `ACTION - call` | call | ✗ parse error → fold |
| `### ACTION: fold` | fold | ✗ parse error → fold |
| `ACTION: raise $4` | raise 4 | ⚠ size dropped |

The old regex (`ACTION:\s*([a-zA-Z]+)\s*([0-9.]+)?`) required a bare `ACTION:`
immediately followed by the action word, so markdown emphasis, a heading `#`,
an alternate separator, or a currency symbol before the size all broke it.

## The contract

The parser now tolerates *cosmetic* variation while preserving the *meaning* of
a genuine failure:

- **Marker still required.** An `ACTION` marker (word-boundary anchored, so
  `reaction` doesn't match) must be present. Prose with no marker
  (`"I think I'll fold"`) remains a parse error — the model failed to follow the
  output contract, and the parse-error metric should keep counting that.
- **Emphasis and quotes are stripped** around the marker and the action word:
  markdown `*`/`_`, inline-code backticks, and straight/smart quotes.
- **Separator is flexible**: `:`, `-`, en/em dash, `=`, or plain whitespace.
- **Illegal or unknown actions still raise.** `ACTION: yolo`, or an action not
  in the node's legal set, is a genuine error, not silently coerced.
- **Size is recovered through padding** — a `$` prefix, a `bb` suffix, a `to`
  before the amount — but only for `bet`/`raise`, and only from the marker's own
  line, so an incidental number in reasoning (`check (pot is 4)`) or on a later
  line is never mistaken for a bet size.
- **Last marker wins**, so a model that reconsiders (`ACTION: call … ACTION:
  fold`) is scored on its final answer.

The line the parser draws is deliberate: **recover intent from formatting,
reject genuine format failures.** That keeps the parse-error rate meaningful (it
measures models that didn't produce a legal `ACTION` line, not models that
bolded it) while ensuring the action-match and exploitability numbers reflect
what the model actually decided.

## Tests

`tests/interface/test_prompts.py` locks the contract down: a parametrized matrix
of markdown/emphasis/separator variants, size recovery through padding, the
end-of-line size boundary, last-marker precedence, and the negative cases
(no marker, unknown verb, illegal action) that must still raise.
