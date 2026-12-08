# Civic311 — One-Page Report

**Problem.** Cupertino residents report potholes, illegal dumping, dark streetlights and blocked crosswalks through 311 in free text. A staff member must read every report, decide which department owns it, judge whether it is a safety emergency, and notice when it duplicates a report already in the queue. That manual step is slow, inconsistent between staff, and directly costs residents response time. The city's own published priorities — safer routes to school, cleaner streets, easier access to city services — all depend on this triage happening well.

**Data.** There is no public bulk feed of Cupertino 311 report text, and scraping resident reports would raise privacy issues for a student project. We therefore hand-wrote **260 report templates** modelled on how residents actually write — terse, informal, sometimes panicked — and filled them with **24 real Cupertino streets and 17 real landmarks**, producing **2,179 labelled reports** across **10 categories**. Templates carry an urgency label (immediate safety risk vs routine). We inject realistic noise: 30% get a typo, 10% a greeting, 12% a trailing "please help", 5% lose capitalisation.

**Critical evaluation design.** The train/validation/test split is **grouped by template**: a template used in training never appears in any surface form in the test set, and the split is stratified by category. This is the difference between measuring generalisation and measuring memorisation — a row-wise random split scores 99% here and is meaningless.

**Models.** Features are word TF-IDF (1–2 grams) + character TF-IDF (2–5 grams, which absorbs typos) + 10 dense features from an explicit hand-written civic lexicon (e.g. *pothole, curb ramp, spray paint, storm drain, abandoned, playground*). The lexicon exists because pure n-grams memorise wording: change "pothole" to "hole in the road" and an n-gram-only model collapses. We compared four classifiers on validation (Table 1), tuned regularisation `C ∈ {1,3,10,30,100}` by 5-fold CV, and deployed class-balanced multinomial logistic regression — within 1.4 F1 points of the best model, and the only one that gives calibrated probabilities (required for abstention) and signed coefficients (required for explanations). Urgency is a second binary logistic regression on the same features.

**Table 1 — validation macro-F1.** LogisticRegression 0.892 · LinearSVC 0.882 · SGD (log-loss) 0.810 · ComplementNB 0.742.

**Results (test set, 321 reports / 39 unseen templates).**

| Metric | Value |
|---|---|
| Category accuracy | **0.844** |
| Category macro-F1 | **0.845** |
| Urgency accuracy / macro-F1 | 0.832 / 0.792 |
| Auto-routed at ≥0.80 confidence | **87%** of reports |
| Accuracy on auto-routed | **91.4%** |

**Abstention.** Because a wrong auto-route is worse than a human glance, the app routes to a human below 0.55 confidence and exposes the full trade-off (0.6 → 93% coverage / 89.0% accuracy; 0.8 → 87% / 91.4%; 0.9 → 85% / 92.0%). This is the number a city actually needs to make a deployment decision.

**Error analysis.** Confusions are semantically close, not random: water leaking through a road surface is routed to street damage, and a water fountain in a park is routed to water/drains. These are the cases where abstention and the duplicate view add the most value.

**Integration.** A Streamlit app serves both audiences: residents get a routing card with department, SLA, urgency, confidence and the words that drove the decision; the city gets model health, the confusion matrix, a live queue and duplicate-merging suggestions. Inference is ~3 ms on CPU, fully offline, ~1 MB.

**Limitations.** Training text is templated, so live accuracy will be lower until the city contributes real seed tickets. Urgency is coarse. Duplicate detection compares wording, not geography. English only.

**Impact and feasibility.** No new hardware, no vendor contract, no resident data leaving city premises. The model could sit behind the existing 311 intake form as a routing suggestion that staff can override — the lowest-risk possible pilot — and the same pipeline retrains on real tickets in under a minute once a seed set exists.
