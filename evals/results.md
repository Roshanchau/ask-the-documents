# Evaluation results

- **Date:** 2026-12-14 08:59 UTC
- **LLM:** openai/gpt-oss-20b (reasoning effort: low)
- **Embeddings:** intfloat/multilingual-e5-small (384 dimensions)
- **Retrieval:** BM25 + cosine, RRF, top 8
- **Questions:** questions.json

## Summary

| Metric | Score |
|---|---|
| retrieval | 5/5 |
| source | 6/6 |
| answer | 5/5 |
| answerable | 6/6 |
| language | 6/6 |
| **all checks** | **6/6** |

## Per question

| ID | Lang | Question | Answer | Sources | Retrieval rank | retrieval | source | answer | answerable | language | Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| q1 | en | How much does standard delivery cost, and from what order value is it free? | Standard delivery costs 25 NIS and is free for orders above 349 NIS. | en_02_shipping_policy.md | 2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| q2 | en | I am a Summit Club member. How many days do I have to return an item? | You have 30 days to return an item as a Summit Club member. | en_03_returns_and_refunds.md | 1 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| q3 | he | מה שעות הפתיחה של הסניף בבאר שבע ביום שלישי? | באר שבע פותח בימים ראשון עד חמישי בין 9:30 ל‑19:00. | he_01_branches_and_pickup.md | 1 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| q4 | he | כמה עולה להשכיר אוהל זוגי ליום, ומה תקופת ההשכרה המינימלית? | 60 ₪ ליום, ומינימום של 2 ימים. | he_04_gear_rental.md | 1 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| q5 | en | How much does it cost to replace a zipper at the repair lab? | It costs 90 ₪ to replace a zipper at the repair lab. | he_03_repair_lab.md | 6 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| q6 | en | What is the purchase price of the Ridgeline Aravah 2 tent? | The documents do not contain the answer to this question. | — | — | n/a | ✅ | n/a | ✅ | ✅ | ✅ |
