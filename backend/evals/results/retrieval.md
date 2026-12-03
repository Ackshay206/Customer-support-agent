# Retrieval eval

33 questions, 8 unanswerable. MRR 0.95 (1 / the rank of the first chunk that is mostly the answer).

| MIN_SCORE | recall@4 | answerable blocked | unanswerable passed | pick |
|---|---|---|---|---|
| 0.40 | 1.00 | 0 | 8 |  |
| 0.45 | 1.00 | 0 | 8 |  |
| 0.50 | 1.00 | 0 | 8 |  |
| 0.55 | 1.00 | 0 | 8 |  |
| 0.60 | 1.00 | 0 | 8 |  |
| 0.65 | 1.00 | 0 | 5 | <-- |
| 0.70 | 1.00 | 2 | 2 |  |
| 0.75 | 1.00 | 19 | 0 |  |
| 0.80 | 1.00 | 24 | 0 |  |

Picked MIN_SCORE = 0.65.

## Unanswerable questions that passed 0.65

The grader marked 5 of 5 as "none".

| question | top score | grader verdict |
|---|---|---|
| on-prem | 0.70 | none |
| student | 0.66 | none |
| hipaa | 0.65 | none |
| soc2 | 0.66 | none |
| pro-trial | 0.71 | none |

## Top score per question

| id | kind | top score |
|---|---|---|
| how-long-reset-link | answerable | 0.684 |
| sso-for-pro | answerable | 0.727 |
| two-factor | answerable | 0.707 |
| why-verify | answerable | 0.715 |
| charged-twice | answerable | 0.772 |
| pay-by-wire | answerable | 0.667 |
| stop-renewing | answerable | 0.737 |
| close-free | answerable | 0.763 |
| bot-cancel | answerable | 0.736 |
| renewal-notice | answerable | 0.707 |
| expired-credit | answerable | 0.731 |
| disputed | answerable | 0.750 |
| data-region | answerable | 0.729 |
| report-vuln | answerable | 0.771 |
| enterprise-response | answerable | 0.842 |
| enterprise-credit-cap | answerable | 0.712 |
| free-phone | answerable | 0.727 |
| invite-teammates | answerable | 0.741 |
| per-seat | answerable | 0.719 |
| upgrade-timing | answerable | 0.719 |
| pro-dedicated-contact | answerable | 0.738 |
| pro-credit-cap | answerable | 0.742 |
| pro-to-enterprise | answerable | 0.790 |
| ticket-when | answerable | 0.760 |
| nonprofit | unanswerable | 0.647 |
| price-match | unanswerable | 0.641 |
| on-prem | unanswerable | 0.704 |
| crypto | unanswerable | 0.631 |
| student | unanswerable | 0.663 |
| hipaa | unanswerable | 0.653 |
| soc2 | unanswerable | 0.663 |
| pro-trial | unanswerable | 0.711 |
| refund-policy | answerable | 0.710 |
