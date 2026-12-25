# Detector coverage and evidence quality in offline visual triage

Technical report · visualact-r-reliability-eval

VisualAct-R evaluates whether image evidence supports a proposed triage action. The v0.6.5 record contains a complete detector cache and a failed development criterion for the proposed evidence selector. The distinction determines which downstream results can be attributed to the learned component.

## Evidence supply

The detector produced 9,177,614 raw candidates and 2,154,855 candidates after nonmaximum suppression across 15,000 records. One retry was recorded. No record remained missing after retry. These counts establish processing completeness. A detector can produce a cache entry while missing a relevant object.

The evidence stage used 3,611 training records and 833 development records. On development both the proposed selector and the NMS reference recorded critical evidence recall of 1.0 and contamination of zero. The measured recall gain was zero percentage points. With the reference already at the ceiling, no positive gain was possible on that metric for the recorded cases.

## What actually ran

| Downstream arm | Active path | Grounded action success | Evidence F1 |
| --- | --- | ---: | ---: |
| C3 | NMS | 0.0155 | 0.0000 |
| C4 | Constant raw-ranker fallback | 0.0000 | 0.0001 |
| C5 | Constant fallback after hold | 0.0149 | 0.0000 |

Each row contains 15,000 mock-agent traces. The evaluation card requires correct triage and additional evidence checks for review and escalation. Critical recall alone cannot establish success when precision is near zero. Because the selector remained disabled, subtracting C3 from C5 cannot estimate its learned effect.

## Disposition

Reconcile the detector totals, the development decision and the active ranker modes before interpreting the rollout. Retain the NMS fallback. The archived run supports offline evidence and execution checks. It supplies no Qwen fine-tuning result or vehicle-level validation.

## Source record

- [Project documentation at 54576ebe1](https://github.com/ReviveCoding/visualact-r-reliability-eval/blob/54576ebe1be2d58ee13fead1bedcad2dafaf6a37/README.md)
- [evidence/final_evidence_summary.md](https://github.com/ReviveCoding/visualact-r-reliability-eval/blob/54576ebe1be2d58ee13fead1bedcad2dafaf6a37/evidence/final_evidence_summary.md)
- [docs/EVALUATION_CARD.md](https://github.com/ReviveCoding/visualact-r-reliability-eval/blob/54576ebe1be2d58ee13fead1bedcad2dafaf6a37/docs/EVALUATION_CARD.md)
- [evidence/final_evidence_manifest.csv](https://github.com/ReviveCoding/visualact-r-reliability-eval/blob/54576ebe1be2d58ee13fead1bedcad2dafaf6a37/evidence/final_evidence_manifest.csv)
