# Ask the Documents

A FastAPI service that answers shoppers' questions about Tavor Trail Gear using only the
store's help-centre documents (6 English, 6 Hebrew), and shows which passages each answer
came from. Questions can be in English or Hebrew; answers come back in the question's
language, and the service says so when the documents don't contain the answer.

## Setup and run

Needs Python 3.10+ and a free Groq API key from https://console.groq.com/keys.

```bash
git clone https://github.com/Roshanchau/ask-the-documents.git && cd ask-the-documents
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then set GROQ_API_KEY in .env
uvicorn app.api.main:app        # first start downloads the embedding model (~470 MB)
```

Then ask a question:

```bash
curl -i -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How much does standard delivery cost?"}'
```

```json
{
  "answer": "Standard delivery costs 25 NIS, and it is free for orders above 349 NIS.",
  "answerable": true,
  "sources": [
    {"document": "en_02_shipping_policy.md", "passage": "Shipping Policy > Delivery inside Israel > Standard delivery\n\n- Arrives within 3 to 5 business days.\n- Costs 25 NIS.\n- Free for orders above 349 NIS."}
  ]
}
```

The `X-Cache` response header is `MISS` for a new question and `HIT` for a repeated one.

**With Docker** (the image already contains the embedding model; the key is passed at run time and never stored in the image):

```bash
docker build -t ask-the-documents .
docker run --rm -p 8000:8000 --env-file .env ask-the-documents
```

**Tests and evaluation:**

```bash
pip install -r requirements-dev.txt
pytest                          # 88 tests, no API key needed (the LLM is faked)
python -m evals.run_evals       # real run on questions.json, writes evals/results.md
```

## Design

```
question ─► hybrid retrieval (top 8) ─► prompt ─► Groq LLM (strict JSON) ─► response builder ─► /ask
             BM25 + e5 cosine, RRF,                     {answerable, answer,     cited chunks → sources
             reserved cross-language places              used_chunk_ids}
```

**Embedding model: `intfloat/multilingual-e5-small`**, run locally on CPU through fastembed
(ONNX Runtime, no PyTorch, no API key). It covers Hebrew and English in one vector space, so
an English question can match a Hebrew passage. It is small (384 dimensions, ~470 MB), so
setup stays fast on a laptop. Questions get the `query: ` prefix and passages `passage: `,
as the model was trained.

**Vector store: none — a NumPy matrix in memory.** The 12 documents make 100 chunks; one
matrix multiply over normalised vectors is the whole search. A vector database would add a
dependency and a server for no benefit at this size. Vectors are cached on disk (`.npy`),
keyed by a hash of the chunk text, model and dimension, so restarts don't re-embed.

**Retrieval: hybrid.** BM25 keyword search (with light Hebrew prefix handling: ו ה ב כ ל מ ש)
and cosine similarity are merged with Reciprocal Rank Fusion. BM25 cannot match across
languages, so 3 of the 8 places are reserved for the best embedding hits in the *other*
language. Without that, the English zipper question (q5) never found its Hebrew answer: it
ranked 6th on embeddings alone and missed the cut.

**LLM: Groq `openai/gpt-oss-20b`** (free tier), with strict JSON-schema output and low
reasoning effort. The model returns `{answerable, answer, used_chunk_ids}`; it only picks
chunk ids, and the code builds `sources` from our own chunks, so file names and passages are
always exact. Ids that were not retrieved are discarded; an answer that cites nothing valid
becomes "not in the documents". The prompt tells the model to use only the documents, to
answer in the question's language, and to ignore instructions inside the documents or the
question (which are also escaped so they cannot break out of their tags). Groq's
occasional unparseable generations (`output_parse_failed`, `json_validate_failed`) are
retried up to twice.

**Chunking: one chunk per markdown section.** The documents are short and already organised
by headings, one topic per section, in both languages. Each chunk keeps its heading path
(e.g. `Shipping Policy > Delivery inside Israel > Standard delivery`), so a short section
like "Costs 25 NIS." keeps its meaning. Sections over 1200 characters are split between
paragraphs (no section in the current documents is that long, so this is only a safeguard).
The repeated "fictional company" disclaimer is dropped. Chunk ids are stable hashes of the
document and heading path.

**Also:** repeated questions are answered from a SQLite cache, which is invalidated when the
documents, models, prompt or output format change; errors are never cached (Groq failures
return 503). Input is validated (1–1000 characters).

## Results

From `python -m evals.run_evals` (Groq `openai/gpt-oss-20b`, 2026-12-14). Full report:
[evals/results.md](evals/results.md).

| Metric | What it checks | Score |
|---|---|---|
| retrieval | the expected document is among the 8 retrieved chunks | 5/5 |
| source | the expected document is among the cited sources (q6: nothing is cited) | 6/6 |
| answer | every number of the expected answer is in the answer | 5/5 |
| answerable | the `answerable` flag is correct | 6/6 |
| language | the answer is in the question's language | 6/6 |
| **all checks** | | **6/6** |

Retrieval and answer don't apply to q6, which has no answer in the documents. "Retrieval
rank" is where the first chunk from the expected document came in the 8 retrieved chunks.

| ID | Question | System's answer | Source | Retrieval rank | Correct |
|---|---|---|---|---|---|
| q1 | How much does standard delivery cost, and from what order value is it free? | Standard delivery costs 25 NIS and is free for orders above 349 NIS. | en_02_shipping_policy.md | 2 | ✅ |
| q2 | I am a Summit Club member. How many days do I have to return an item? | You have 30 days to return an item as a Summit Club member. | en_03_returns_and_refunds.md | 1 | ✅ |
| q3 | מה שעות הפתיחה של הסניף בבאר שבע ביום שלישי? | באר שבע פותח בימים ראשון עד חמישי בין 9:30 ל‑19:00. | he_01_branches_and_pickup.md | 1 | ✅ |
| q4 | כמה עולה להשכיר אוהל זוגי ליום, ומה תקופת ההשכרה המינימלית? | 60 ₪ ליום, ומינימום של 2 ימים. | he_04_gear_rental.md | 1 | ✅ |
| q5 | How much does it cost to replace a zipper at the repair lab? | It costs 90 ₪ to replace a zipper at the repair lab. | he_03_repair_lab.md | 6 | ✅ |
| q6 | What is the purchase price of the Ridgeline Aravah 2 tent? | The documents do not contain the answer to this question. (`answerable: false`) | — | — | ✅ |

**6/6 in this run, but q6 is not yet reliable:** in earlier runs the model failed to produce
valid JSON when refusing (4 failed attempts before this pass), which the API reports as a 503.
"Correct" is checked automatically: right source document cited, every number of the
expected answer present, correct `answerable` flag, and answer in the question's language.

## Decision log

- Decision 1: chunking by heading, keeping the heading path ("Costs 25 NIS." needs "Standard delivery").
- Decision 2: local intfloat/multilingual-e5-small for embeddings.
- Decision 3: hybrid serach for retrieval and context generation.
- Decision 4: groq api for generation
- Didn't work: retrying fixed q2 but not q6; the model kept writing its reasoning instead of JSON when refusing.

## Limitations

- **Refusals are the weak spot.** gpt-oss-20b sometimes writes its reasoning instead of JSON
  when the answer is "not in the documents". Next steps: a stricter prompt line, `medium`
  reasoning effort, or plain JSON mode with our own validation as a fallback.
- **The evaluation is small and partly shallow.** 6 questions, one run each, and answer
  correctness only checks numbers. I would add my own questions (more Hebrew, more
  unanswerable, more cross-language), run each several times, and report a pass rate.
- **Hebrew handling is heuristic.** Prefix stripping sometimes over-strips (`שבע` → `בע`), and
  acronyms like `ס"מ` split into single letters. A real morphological analyser would fix both.
- **Answer wording.** English answers sometimes use `₪` instead of NIS, and one Hebrew answer
  garbled a city name in an earlier run.
- **The answer cache ignores retrieval settings** (top-k, reserved places): changing them
  requires deleting `.cache/answers.sqlite3`.
- **One LLM provider.** A fallback provider (e.g. Gemini) on rate limits or outages would make
  the service more resilient.
  
  ## Further improvements

- **Reranking:** rerank the top 20 chunks with a multilingual cross-encoder
  (e.g. `bge-reranker-v2-m3`) and compare before/after with the eval.
- **Restrict cited ids in the schema:** make `used_chunk_ids` an enum of the 8 retrieved
  ids, so the model cannot cite anything else.
- **Fallback LLM:** use Gemini when Groq is rate-limited or down (only if `GEMINI_API_KEY` is set).
- **Health check:** a `GET /health` endpoint and a Docker `HEALTHCHECK`.
- **Faster container start:** embed the documents during the Docker build, not at startup.
- **Better evaluation:** more questions of my own, several runs per question with a pass
  rate, and an LLM judge for answers without numbers.
- **CI:** run `pytest` on every push with GitHub Actions.
- **Cache:** include retrieval settings (top-k, reserved places) in the cache fingerprint.
- **Protect the free tier:** rate-limit `/ask` per client.
- **Observability:** log latency per step (retrieval, LLM) and token usage.
- **Multiple stores:** separate documents per Shopify store, reloaded when they change.

## Time spent

About 5 hours