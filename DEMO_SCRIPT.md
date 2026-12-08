# 90-Second Demo Script

Record at 1280×720 or higher. Have `streamlit run app.py` open before you hit record.
Speak slightly faster than feels natural — judges watch a lot of these.

---

### 0:00–0:12 — Hook (screen: the report box, empty)
> "Every week, Cupertino residents type things like *'huge pothole on De Anza, bent my rim'* into 311. Somebody at the city has to read that, figure out which department owns it, and decide whether it's an emergency. That's the part I automated."

### 0:12–0:22 — What it is
> "This is Civic311. You write the problem like you'd tell a neighbour. Two models I trained myself route it, score how urgent it is, and show exactly why."

### 0:22–0:45 — Live demo (paste example 1, click **Triage**)
> "Pothole on De Anza — routed to Public Works Streets, five-day target, flagged urgent because of the wheel damage. Confidence 99%. And here are the exact words that drove it: *pothole*, *rim*, *huge*."
> *(Pause two seconds so the explanation chips are readable.)*

### 0:45–0:58 — The honest part (try a vague one)
> "Now a vague one: *'it's dark and I don't feel safe walking here.'* Watch — 33% confidence, so it does **not** guess. It says needs human review and shows three candidates. A wrong auto-route costs the city more than a two-second glance, so abstaining is a feature."

### 0:58–1:10 — Duplicates (submit two similar reports)
> "Submit a second similar report and it flags the duplicate — the city merges it instead of sending two crews to the same pothole."

### 1:10–1:24 — The numbers (click **City dashboard**)
> "Held-out test, and I mean held out: no test sentence shares its template with training. 84% accuracy, 85% macro-F1. At 80% confidence it auto-routes 87% of reports at **91%** accuracy. Confusions are things humans also confuse — water leaking through asphalt versus road damage."

### 1:24–1:34 — Why this is buildable by the city
> "It's a one-megabyte model, three milliseconds on CPU, fully offline — resident text never leaves city premises. No API contract, no vendor. And it retrains on real 311 tickets in under a minute."

### 1:34–1:40 — Close
> "Cupertino already tells residents to report problems through 311. Civic311 makes the city's side of that promise faster. Thank you."

---

## Checklist before uploading
- [ ] Video shows the **abstention case**, not just the confident one (this is what separates you).
- [ ] Say the words "held-out", "macro-F1" and "abstain" out loud.
- [ ] Show the confusion matrix on screen for ≥3 seconds.
- [ ] No dead air at the start; trim the first second.
- [ ] Upload unlisted to YouTube, paste the link into Devpost.
