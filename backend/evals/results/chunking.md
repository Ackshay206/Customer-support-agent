# Chunking eval

33 questions, top 4 chunks each, 15% overlap. Chunks split at paragraph, sentence, then line breaks; headings are not used to split.

| chunking | chunks | avg tokens | recall@4 | MRR | answer share of what's read | tokens read per search | separation | best-threshold mistakes | other plans' text |
|---|---|---|---|---|---|---|---|---|---|
| inside each policy, 200 chars | 85 | 38 | 0.71 | 0.95 | 42% | 130 | 0.95 | 2 of 33 | 0% |
| inside each policy, 400 chars (the app) | 43 | 70 | 1.00 | 0.95 | 27% | 266 | 0.96 | 2 of 33 | 0% |
| inside each policy, 800 chars | 23 | 127 | 0.95 | 0.92 | 13% | 504 | 0.89 | 3 of 33 | 0% |
| across policies, 400 chars | 45 | 65 | 0.98 | 0.98 | 26% | 271 | 0.92 | 3 of 33 | 8% |
| across policies, 1600 chars | 9 | 355 | 0.93 | 0.90 | 4% | 1465 | 0.68 | 8 of 33 | 34% |
| whole policies | 12 | 240 | 0.95 | 0.93 | 6% | 993 | 0.82 | 5 of 33 | 0% |
| one per section (reference) | 51 | 59 | 1.00 | 0.98 | 34% | 201 | 0.97 | 2 of 33 | 0% |

- **recall@4**: share of answerable questions whose answering passage is at least 90% inside the retrieved chunks.
- **MRR**: 1 / the rank of the first chunk that is mostly the answer, averaged (1.00 = always first).
- **answer share**: how much of the text the model reads is the answer; the rest is noise it pays for.
- **separation**: chance an answerable question's best score beats an unanswerable one's (1.00 = a threshold can split them perfectly).
- **best-threshold mistakes**: questions the best possible MIN_SCORE still gets wrong.
- **other plans' text**: retrieved chunks holding text from a plan the asker can't see.

## The app's chunking at each k

| k | recall@k | tokens read per search |
|---|---|---|
| 1 | 0.75 | 69 |
| 2 | 0.89 | 136 |
| 3 | 0.94 | 200 |
| 4 | 1.00 | 266 |
