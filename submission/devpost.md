# Devpost submission copy

## Project name
**Civic311**

## Elevator pitch (≤200 chars)
Cupertino residents report problems in plain language. Civic311 routes each report to the right city department in 3 ms, flags safety emergencies, catches duplicates — and abstains when it isn't sure.

## Thumbnail
`submission/thumbnail.png` (1200×800, 3:2)

---

## Inspiration
Cupertino keeps telling residents to report problems through 311 — and residents do. But a report like *"huge pothole on De Anza, bent my rim"* still has to be read by a person, matched to a department, judged for urgency, and checked against the dozen similar reports already in the queue. That gap is invisible in every "smart city" dashboard, and it's exactly where response time is lost. We wanted to fix the city's side of the promise, not the resident's side.

## What it does
A resident types a problem the way they'd tell a neighbour — typos, caps, panic and all. Civic311:

1. **Routes** it to one of 10 public-works categories and the department that actually owns it, with a realistic first-response SLA.
2. **Scores urgency**, so a blocked crosswalk at a school outranks a flickering lamp.
3. **Explains itself** — it shows the exact words that drove the decision (*pothole*, *rim*, *huge*), so staff can trust or override it.
4. **Detects duplicates** against the live queue, so the city merges reports instead of dispatching two crews.
5. **Abstains.** Below 55% confidence it refuses to guess and hands the ticket to a human with its top-3 candidates. A wrong auto-route costs more than a two-second glance.

The city view adds model health, the confusion matrix, the live queue, and the full coverage-vs-accuracy trade-off, so a deployment decision can be made on numbers rather than vibes.

## How we built it
- **Data.** No public bulk feed of Cupertino 311 text exists, and scraping resident reports would be a privacy problem for a student project. So we hand-wrote **260 report templates** in the phrasing residents actually use, filled them with **24 real Cupertino streets and 17 real landmarks**, and generated **2,179 labelled reports** across 10 categories, with injected typos, greetings and trailing thanks.
- **Evaluation design.** The train/test split is **grouped by template and stratified by category**: no test sentence shares a template with training. This is the single most important decision in the project — a row-wise split scores 99% and measures nothing. Ours measures generalisation to new phrasing.
- **Features.** Word TF-IDF (1–2 grams) + character TF-IDF (2–5 grams, which absorbs typos) + 10 dense features from a hand-written civic lexicon, because pure n-grams memorise wording: swap "pothole" for "hole in the road" and an n-gram model collapses.
- **Models.** We benchmarked LogisticRegression, LinearSVC, ComplementNB and SGD, tuned `C` by 5-fold CV, and deployed class-balanced multinomial logistic regression — within 1.4 F1 points of the best model on validation, and the only one that gives calibrated probabilities (needed for abstention) and signed coefficients (needed for explanations). Urgency is a second binary model on the same features.
- **App.** Streamlit, two views (resident + city), fully offline, ~3 ms per report.

## Results
Held-out test: **84.4% accuracy, 84.5% macro-F1**, urgency 83.2%. At an 80% confidence cut-off the system auto-routes **87% of reports at 91.4% accuracy**. Errors are semantically sensible — water leaking through asphalt gets read as road damage — which is precisely where abstention earns its keep.

## Challenges we ran into
- **Our first model looked great and was a lie.** It hit 93% on validation and 56% on the template-held-out test. That gap taught us more about evaluation than any tutorial: the n-grams had memorised templates. Adding the civic lexicon and switching to a stratified, template-grouped split is what actually made it generalise.
- **Making abstention usable.** A confidence score is useless if you can't show the trade-off to a non-ML audience. Plotting coverage against accuracy on auto-routed tickets turned "84% accuracy" into a decision a city can actually make.

## What we learned
Evaluation design is the project. Anyone can fit a classifier; the difference between a demo and something a city could pilot is knowing exactly what your number measures, and being willing to publish the number that makes your model look worse.

## What's next
- Retrain on a consented, de-identified seed set of real Cupertino tickets (under a minute of compute).
- Add location features so "duplicate" means the same pothole, not the same wording.
- Spanish and Mandarin intake, since a third of Cupertino households speak a language other than English at home.
- A staff override loop that feeds corrections back into training.

## Built with
`python` · `scikit-learn` · `streamlit` · `pandas` · `numpy` · `matplotlib` · `tf-idf` · `logistic-regression`

---

## Judge cheat-sheet (keep for Q&A, don't paste into Devpost)
- **Why not an LLM?** Resident text can't leave city premises without a data agreement; a black box can't be audited; a service counter can't rely on an API. This is 1 MB, 3 ms, offline, and explainable.
- **Is 84% good?** It's 84% on *unseen templates*. Include the row-wise-split 99% as the contrast that shows we understand why 84% is the honest number.
- **Biggest weakness?** Training text is templated, not real tickets. Say it before they ask, then say retraining takes under a minute.
- **Is it feasible?** It's a routing *suggestion* behind the existing intake form, with human override — the lowest-risk possible pilot.
