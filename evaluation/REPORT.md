# Which ranker to use

I would pilot the hybrid for Persian-first discovery. It put useful products and posts earlier than BM25 overall and rejected most unrelated searches. I would keep BM25 as the fallback and test a lexical-first policy for Finglish on new traffic. The current alias list works better on short product phrases than full conversations.

## Protocol

Run the [README commands](../README.md#verify) after fetching the model. The [20 original intents](queries.json) each have Persian, Finglish and mixed [parallel queries](languages.json), in that order. Each variant inherits the original filters and grades. These are **80 requests covering 20 intents**. The four scripts/styles are equally weighted, regardless of actual traffic. The separate [eight English checks](check.json) retain the original labels. [Twelve additional filtered requests](filtered.json) test explicit stock, price and category conditions.

Grade 2 means a direct answer, including a remembered demonstration or its product. Grade 1 is useful support or a partial alternative. An accessory does not answer a request for the device. A negative review may still help evaluate a product. Unlisted IDs score zero. Equivalent reposts can be penalized if a different ID wins.

[Recall@5](metrics.py) counts distinct positive IDs in the first five divided by all positives. nDCG@10 divides the sum of `(2^grade − 1) / log2(rank + 1)` at ranks 1–10 by the ideal sum. Duplicates earn no additional gain. Average per request, including zeros for abstentions on answerable inputs. Neither metric penalizes unrelated results after all positives. No-answer tests are separate.

The catalog, aliases and judgments were authored together. I inspected primary failures before revising the original field rules and added the partial-match path after observing multilingual misses. This makes the numbers diagnostic. The checks are also synthetic and no longer blind. Independent Persian-speaking assessors and a new query sample would be needed for launch.

## Ranking results

Each pair is Recall@5 / nDCG@10. The JSON files contain every ranked ID list.

| Mode | [80 parallel requests](results.json) | [8 checks](check-results.json) | [12 filtered](filtered-results.json) |
|---|---:|---:|---:|
| BM25 | .8054 / .8119 | .6250 / .7487 | .9583 / .9163 |
| Multilingual MiniLM | .7140 / .7545 | .8125 / .8199 | 1.000 / .9358 |
| Reciprocal rank fusion | .7852 / .8189 | .7500 / .8274 | .9583 / .9289 |
| Equal-weight score fusion | .7712 / .8133 | .8125 / .8046 | .9583 / .9289 |
| Fusion + post transfer | .8102 / .8439 | .8125 / .8046 | .9583 / .9289 |
| Fusion + direct rules | .7775 / .8294 | .7500 / .8497 | .9583 / .9289 |
| Full hybrid without abstention | .8365 / .8911 | .8125 / .8841 | 1.000 / .9434 |
| Hybrid with strict abstention | .7865 / .8161 | .7500 / .8497 | .8333 / .7936 |
| **Default hybrid** | **.8165 / .8581** | **.7500 / .8497** | **.9583 / .9289** |

The default gained .0110 recall and .0462 nDCG over BM25. RRF beat plain score fusion by .0056 nDCG, but plain score fusion did better on Persian (.8675 versus .8295). I kept score fusion to preserve match margins. With the same gate, transfer added .0287 nDCG over direct rules alone. Direct rules added .0142 over transfer alone, but reduced recall by .0625 on the eight checks. The experiment does not compare a reranked RRF variant.

| 20 requests each | BM25 nDCG | Semantic nDCG | Hybrid nDCG | Hybrid Recall@5 | Answered |
|---|---:|---:|---:|---:|---:|
| Persian | .8181 | .7777 | .8968 | .8258 | 19 |
| Finglish | .8068 | .6679 | .7607 | .7283 | 18 |
| Mixed | .8330 | .7777 | .8918 | .8358 | 20 |
| English | .7897 | .7948 | .8833 | .8758 | 19 |

On the same English intents the initial English-only version scored .9153 nDCG and .7667 recall. The revision gains .1092 recall but gives up .0320 nDCG. This is a whole-system comparison. The model, text, abstention and ordering rules all changed.

| Query style | BM25 nDCG | Semantic nDCG | Hybrid nDCG | Hybrid Recall@5 |
|---|---:|---:|---:|---:|
| Exact | .8461 | .6508 | .9152 | .8750 |
| Attribute-led | .9394 | .8877 | .9369 | .9333 |
| Need-based | .5849 | .6870 | .6281 | .5450 |
| Content-inspired | .8772 | .7926 | .9522 | .9125 |

## When to return nothing

[Calibration](calibration.json) has 16 answerable and 16 absent probes, including the four original development requests. Run `python -m evaluation.calibrate` in the locked environment. The grid tries three lexical minima and four cosine minima, accepting if either is met. At .20 / .60 the strict gate accepted 15 of 16 positives and zero absent probes. The .30 / .60 pair tied. I chose the more permissive lexical threshold. At .20 / .50 it accepted seven absent probes. Recalibrate after replacing the model or changing the catalog.

Run `python -m evaluation.abstention` on [separate negatives](negatives.json). An answer means at least one result, irrespective of relevance.

| Policy | Answered / 80 positives | False answers / 12 unrelated | False answers / 4 impossible filters |
|---|---:|---:|---:|
| BM25 | 79 | 4 | 0 |
| MiniLM or ungated hybrid | 80 | 12 | 0 |
| Strict | 72 | 1 | 0 |
| Hybrid with partial matches | 76 | 1 | 0 |

The partial rule rescued four requests including the Persian hospital shift and the Finglish spill test. An office chair query in Finglish still returned a loafer. The ungated variant scores higher on answerable queries but responds to every unrelated one. A larger negative set should include unsupported models sharing a known brand or color.

## Queries worth inspecting

- **fa-E1** returns the white size 42 variant first despite the nearby size 41 and laces. Persian numerals and brand spelling resolve to catalog tokens.
- **fa-C2** locates Bao's post and ranks the mug second through transfer. Without transfer, an unrelated bag and jacket follow the post.
- **A3** now ranks the black earbuds first and their demo fifth. The old fixed product and color bonuses pushed that demo out of the top ten. The revised percentage lift cannot give a weak match a large absolute score.
- **fa-A3** still puts black sneakers second, above the useful demo. Color overlap and multilingual similarity can overwhelm the product noun. Test category-aware reranking on new color-heavy queries.
- **N2** returns nothing in Persian, English and Finglish for reducing subway chatter. The gate rejects weak scores. Compare query-level uncertainty on a larger sample of paraphrases.
- **finglish-N3** leads with studio headphones while the Persian version finds the hospital shift. Partial transliteration leaves too much Latin context. Collect natural spelling variants and compare transliteration to BM25 before routing traffic.

## Performance

[Measured on Windows 11](benchmark.json), Intel Core i9-14900HX, 32 logical processors, 31.7 GiB reported memory, Python 3.12.14. One process per mode, single Uvicorn worker, one intra-op thread for CPU ONNX. The multilingual model and tokenizer total 127,535,388 bytes. Two views of 69 items use 211,968 bytes in float32 vectors.

| Mode | Build ms | First query ms | RSS MiB | Serial HTTP p50 / p95 ms | Four clients p50 / p95 ms | Four-client req/s |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 5 | .28 | 48 | .93 / 1.25 | 3.62 / 4.79 | 1,079 |
| MiniLM | 1,875 | 4.95 | 465 | 6.03 / 8.04 | 8.33 / 12.66 | 448 |
| Hybrid | 1,891 | 7.37 | 465 | 6.87 / 11.40 | 10.32 / 13.34 | 381 |

The [benchmark](benchmark.py) warms up once, then replays 80 requests three times per path. Loopback HTTP timing covers sending prepared JSON through reading the complete response. Four persistent clients share one engine. The run fails if ranked IDs diverge from serial results. No mismatches occurred. Percentiles use nearest rank. Startup includes lazy imports, checksums and indexing, excluding model download and interpreter launch. RSS is a snapshot after the first engine query. Each startup was sampled once.

Hybrid warm engine p50 was 5.77 ms, including 5.00 ms retrieval and .70 ms ranking medians from separate samples. A separate CPU loop implies about 5.92 CPU-seconds per thousand hybrid queries, versus .24 for BM25. At R per CPU-hour, engine compute alone is roughly `5.92 × R / 3600` per thousand, one thousandth of that per query. No hosted inference charge. This small, local run excludes hosting, idle capacity and production traffic.
