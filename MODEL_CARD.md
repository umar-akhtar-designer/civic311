# Model Card — Civic311

## Overview
| | |
|---|---|
| Model type | TF-IDF (word 1–2, char 2–5) + civic lexicon → multinomial logistic regression |
| Task 1 | 10-class report category → owning department + SLA |
| Task 2 | Binary urgency (same-day safety risk vs routine) |
| Training data | 2,179 synthetic-but-realistic Cupertino report texts from 260 hand-written templates |
| Parameters | ~30k sparse weights |
| Size / latency | ~1 MB / ~3 ms CPU |
| Runs offline | Yes |

## Intended use
- Suggest a routing department for a free-text 311 report, with a human able to override.
- Prioritise reports that mention immediate safety risk.
- Surface likely duplicate reports already in the queue.
- Pilot behind an existing intake form; not an autonomous dispatch system.

## Out-of-scope use
- Deciding whether a report is *true* or whether a resident is credible.
- Enforcement, fines, or any decision affecting a named individual.
- Coverage outside Cupertino / Santa Clara County vocabulary.
- Languages other than English.
- Injury-risk estimation or emergency dispatch (call 911, not this).

## Data
Synthetic text generated from 260 human-written templates using real public Cupertino street and landmark names. **No real resident reports, names, addresses, or personal data.** Split grouped by template and stratified by category; test templates never appear in training.

## Metrics (held-out templates)
- Category accuracy 0.844, macro-F1 0.845
- Urgency accuracy 0.832, macro-F1 0.792
- ≥0.80 confidence: 87% coverage at 91.4% accuracy

## Known failure modes
- **Vocabulary shift.** Phrasing genuinely unlike the templates (e.g. heavy slang, non-native English constructions) will be less accurate. Mitigated by the civic lexicon and character n-grams, not eliminated.
- **Semantic neighbours.** Water-on-road ↔ street damage; park water fountain ↔ water/drain.
- **Mixed reports.** One report describing two problems gets a single primary category.
- **Urgency is keyword-shaped.** It does not know time of day, injury history, or proximity to a school beyond the words used.
- **Duplicates are textual.** Same pothole described differently may not match; two different potholes on the same street may match.

## Fairness / ethical notes
The model never sees neighbourhood income, demographics, or reporter identity, so it cannot route by neighbourhood. The biggest risk is *silent* misrouting, which is why the app abstains and shows top-3 alternatives and the driving terms rather than one confident answer.

## Retraining
`python src/train.py` — under a minute end-to-end. Replace `data/reports.csv` with real (consented, de-identified) tickets and keep the template-grouped split logic to preserve honest evaluation.
