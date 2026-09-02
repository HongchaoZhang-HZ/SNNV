# Supervision ledger

This ledger separates model-produced work from Codex acceptance and live MI-server execution. Claude had no SSH authority. Codex froze the campaign charter, controlled remote execution, reviewed the implementations, and validated the retained artifacts.

| Work unit | Model and run | Model artifact | Codex acceptance |
| --- | --- | --- | --- |
| Independent experiment design | `claude-fable-5`, xhigh, `20260814-004323-52e26e04` | `fable5-experiment-design.md`, SHA-256 `ad35f0658e64370f00419d245532b9fcbf9699caa1dc437bc0744052cf61b18a` | PASS after correcting the staged-context omission of retained 17D+3L evidence and rejecting unsupported aggregate runtime claims. |
| Independent experiment design | `claude-opus-5`, xhigh, `20260814-004324-5a690eed` | `opus5-experiment-design.md`, SHA-256 `bcf0d45b48366b965fcba55fa862a346284c3dbc1ab48b02af7f7108382aab82` | PASS after the same full-evidence correction. |
| Canonical rebuttal merger | `claude-fable-5`, xhigh, `20260814-011355-46d7fb14` | `experiments/aggregate_rebuttal_results.py` and focused tests | Initial implementation required a retained-schema field-alias correction. Corrected code passed 22 focused tests and reproduced all three retained canonical artifacts byte-for-byte. Claude exhausted the structured correction-report recovery; this report failure is retained and is not presented as a successful Claude handoff. |
| Bounded attempt runner | `claude-opus-5`, xhigh, `20260814-011355-4549dc1b` | `experiments/run_bounded_attempt.py` and focused tests | Model code passed 14 focused tests. Codex added a stale-artifact precondition and test, yielding 15 runner tests. Claude exhausted the structured report recovery; the implementation was accepted only after independent code review and local validation. |

## Independent validation

- Integrated focused suite: 37 passed.
- Full local suite after integration: 331 passed, 2 skipped, 2 xfailed.
- Canonical 19D+1L epsilon 0.20 reproduction: SHA-256 `2d14092096124e65b29cb8a0617e489cc9fbfd5fe1175b0720fcf59d3c62b513`.
- Canonical 17D+3L epsilon 0.05 reproduction: SHA-256 `ef141dc695adeb30debf1bbdda2af7fdc1d21cc9dae19729bb39cb65334ee5eb`.
- Canonical 17D+3L epsilon 0.10 reproduction: SHA-256 `8715b1fe321630d2244942efcdd0dfe528a4d689b651cf3ec8653f5b9e606713`.

The exact Fable5 and Opus5 designs were produced from a deliberately bounded staged context. The retained campaign report therefore treats their proposals as independent design evidence, not as authoritative interpretations of artifacts they could not see. Codex's frozen charter and canonical artifacts define the accepted campaign.
