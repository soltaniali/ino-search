# جست‌وجوی کالا و پست | Product and post search

جست‌وجو با فارسی، فینگلیش، انگلیسی یا ترکیبی از آن‌ها انجام می‌شود. برای مثال، هر چهار عبارت زیر یک مدل کفش را در رتبهٔ اول پیدا می‌کنند. برای تعیین سقف قیمت یا نمایش فقط کالاهای موجود، از فیلترهای درخواست استفاده کنید.

| Query | First result in the sample catalog |
|---|---|
| کفش پیاده‌روی ضدآب | کفش پیاده‌روی کلاد واک |
| `kafsh zede ab baraye piade ravi` | کفش پیاده‌روی کلاد واک |
| کفش walking ضدآب | کفش پیاده‌روی کلاد واک |
| `comfortable waterproof shoes for walking` | Cloud Walk |

The same FastAPI endpoint handles all four forms. Persian and recognized Finglish queries use the supplied Persian display text. English uses the original title or caption. IDs, brand, category and attributes stay stable across scripts.

Try `hendzefri meshkii` for هندزفری مشکی. Neither spelling needs an entry in the alias table. The service builds a phonetic index from the Persian catalog at startup. When the evidence is strong it ranks lexical matches and relevant linked products without running the encoder. Weak evidence falls back to the hybrid. See [measurements and failure cases](evaluation/REPORT.md).

## Where to find everything

| Topic / Assignment Question | Document |
|---|---|
| Setup, API contract, data format & verification commands | This [README.md](README.md) |
| C4 architecture diagrams (Container & Component) | [TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md#1-how-the-system-works) |
| Baseline vs. improvements (BM25, hybrid & social-commerce additions) | [TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md#2-baseline-vs-improvements) |
| Why no LLMs in default path (and where a small LLM helps) | [TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md#3-why-we-did-not-use-llms-and-where-a-small-llm-would-help) |
| Scaling to millions, user behavior, stale data/wrong links & monitoring | [TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md#4-discussion-topics-from-assignment-page-5) |
| Why NumPy instead of FAISS (and 1,000+ item dataset caveat) | [TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md#5-why-we-did-not-use-faiss-and-dataset-size-trade-off) |
| Flat 128-token text trade-off, visual/multimodal gap & failure modes | [TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md#6-known-limitations-missing-modalities--failure-modes) |
| What to optimize & replace next (E5/CLIP/SigLIP, OCR/ASR, LTR, ANN) | [TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md#7-what-to-optimize--replace-next) |
| Detailed ranking math, normalization & scaling notes | [DESIGN.md](DESIGN.md) |
| Evaluation metrics, abstention probes, error analysis & local benchmarks | [evaluation/REPORT.md](evaluation/REPORT.md) |
| Concise PDF summary & submission overview | [TECHNICAL_NOTE.pdf](TECHNICAL_NOTE.pdf) · [SUBMISSION.md](SUBMISSION.md) |

## Run

From `ino-search/` with Python 3.12 and [uv](https://docs.astral.sh/uv/guides/projects/), run

```sh
uv sync --locked
uv run --locked python -m search.model
uv run --locked uvicorn search.api:create_app --factory --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) and try **POST /search**. Startup builds both indexes from JSON. Restart after catalog or model changes. The warning about `s23` is intentional. Its linked product has been retired.

The model command checks SHA-256 for the pinned [multilingual MiniLM files](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42). The tokenizer and quantized AVX2 weights total about 128 MB in `.model/multilingual/`. Tested on Windows x64 with CPython 3.12.14 and uv 0.12.10. No keys, GPU or remote inference.

Skip the model command for offline BM25 after installing dependencies. Alternatively copy both verified files from another machine. Missing or invalid weights trigger lexical fallback. A native runtime error with valid files fails startup.

## API

Send UTF-8 JSON with `Content-Type: application/json` to `http://127.0.0.1:8000/search`.

```json
{
  "query": "کتونی Nike Air Force ۱ سفید سایز ۴۲",
  "limit": 5,
  "filters": {"category": "کفش", "max_price": "۵٬۰۰۰٬۰۰۰", "available": true}
}
```

A creator-led example in PowerShell

```powershell
$body = @{ query = "تست وارونه گرفتن روی لپ‌تاپ تو پست بائو"; limit = 2 } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/search -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body)) | ConvertTo-Json -Depth 6
```

The first hit is Bao's demonstration `s17`. The next hit is the mug `p27` with `via_post: "s17"`. For the English contract, try

```sh
curl -sS http://127.0.0.1:8000/search -H 'Content-Type: application/json' -d '{"query":"comfortable waterproof shoes for walking","limit":10,"filters":{"category":"shoes","max_price":5000000}}'
```

| Input | Meaning |
|---|---|
| `query` | Required string, 1–256 trimmed characters including a letter or digit. No language flag required. |
| `limit` | Integer 1–50, default 10. |
| `filters.category` | Exact category after normalization and explicit aliases. Examples include `کفش`, `kafsh`, `shoes` and `کیف`, `kif`, `bags`. |
| `filters.max_price` | Inclusive nonnegative integer or string of Persian, Arabic or ASCII digits. Strings allow properly grouped thousands. No currency conversion. |
| `filters.available` | Boolean. True requires known stock. False requires known unavailability. |

Filters are optional. A post needs one trusted linked product satisfying every active condition. Only qualifying links are exposed. Unlinked posts remain searchable without filters. Free text can trigger checks for conflicting attributes, missing measurements and simple negation. Use explicit filters for guarantees.

Responses include the original trimmed query, mode, engine latency in milliseconds and ordered results. Each item has `id`, `type`, `title`, `score`, `matched_signals` and `score_breakdown` (per-stage numeric contributions summing to `score`). Products can include a `snippet` (from the description), price, stock, brand, category, attributes and a supporting post (`via_post`). Posts include creator or seller, source, eligible product IDs and the catalog's `negative_review` flag. Unknown optional fields are omitted. Scores order one response and can exceed 1. A direct `partial_match` indicates weak evidence supported by both channels.

- `GET /health` returns the active mode, model-loaded flag and catalog counts. `GET /ready` returns 503 when the default server has fallen back to BM25. Search remains usable.
- `mode` identifies the active policy. `lexical_first: true` means the request took the Finglish shortcut. The default policy can report `mode: "hybrid"` and skip the encoder on that request.
- HTTP 422 includes validation details. Empty results return HTTP 200 without relaxing filters. Requests log mode, route, count and engine time without query text.

## Data and code

The 43 [product rows](data/products.json) and 26 [posts](data/posts.json) are synthetic, including prices, inventory and creator examples. Both files are UTF-8 JSON arrays. Duplicate removal leaves 42 products and 25 posts for indexing. Duplicate IDs or invalid types fail startup.

- Products require `id` and `title`. Optional fields include `title_fa`, `description_fa`, `brand`, `category`, `description`, string-valued `attributes`, integer `price` and boolean `available`.
- Posts require `id` and `caption`. They can include `caption_fa`, `creator`, `seller`, `product_ids`, `verified`, `negative_review` and a string map in `source`. The feed supplies trust and negative flags. Both default to false. Source never affects rank.
- Primary text can itself be Persian. If a translation is missing, display falls back to the original. [Finglish matching](search/finglish.py) extends the existing [exact aliases](search/text.py) for free text. New Persian names become searchable on rebuild. Short or ambiguous spellings can still miss.

`search/catalog.py` validates the snapshot. `model.py` handles explicit downloads. `retrieval.py` builds BM25 and vector indexes. `ranking.py` enforces eligibility, fuses scores and removes duplicates. `config.py` holds settings. `engine.py` and `api.py` serve the request.

## Verify

The commands below regenerate results locally. The main set contains 20 intents in four language forms. Separate sets cover alternative spellings, filters, English checks and 16 additional intents.

```sh
uv run --locked python -m pytest -q
uv run --locked python -m evaluation.run --output local-results.json
uv run --locked python -m evaluation.run --split check
uv run --locked python -m evaluation.run --split filtered
uv run --locked python -m evaluation.run --split spellings
uv run --locked python -m evaluation.run --split fresh
uv run --locked python -m evaluation.calibrate
uv run --locked python -m evaluation.abstention
uv run --locked python -m evaluation.benchmark --output local-benchmark.json
```

The suite skips model-only tests when weights are absent. Full experiments require the verified model. The benchmark starts temporary loopback servers. The [report](evaluation/REPORT.md) explains why the default hybrid sometimes returns fewer results than an unrestricted search.
