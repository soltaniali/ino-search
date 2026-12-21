# Which ranker to use

I would pilot lexical-first ranking for confident Finglish requests and keep the multilingual hybrid for everything else. On the original 20 Finglish queries, Recall@5 rose from .7283 to .8533. The other 60 requests kept the same ordered IDs. The main risk is losing semantic evidence that distinguishes products from accessories.

## Protocol

Run the [README commands](../README.md#verify) after fetching the model. The [20 original intents](queries.json) each have Persian, Finglish and mixed [parallel queries](languages.json), in that order. Each variant inherits the original filters and grades. These are **80 requests covering 20 intents**. The four scripts/styles are equally weighted, regardless of actual traffic. The separate [eight English checks](check.json) retain the original labels. [Twelve additional filtered requests](filtered.json) test explicit stock, price and category conditions.

Grade 2 means a direct answer, including a remembered demonstration or its product. Grade 1 is useful support or a partial alternative. An accessory does not answer a request for the device. A negative review may still help evaluate a product. Unlisted IDs score zero. Equivalent reposts can be penalized if a different ID wins.

[Recall@5](metrics.py) counts distinct positive IDs in the first five divided by all positives. nDCG@10 divides the sum of `(2^grade − 1) / log2(rank + 1)` at ranks 1–10 by the ideal sum. Duplicates earn no additional gain. Average per request, including zeros for abstentions on answerable inputs. Neither metric penalizes unrelated results after all positives. No-answer tests are separate.

The catalog, aliases and judgments were authored together. I inspected primary failures before revising the original field rules and added the partial-match path after observing multilingual misses. This makes the numbers diagnostic. The checks are also synthetic and no longer blind. Independent Persian-speaking assessors and a new query sample would be needed for launch.

## Finglish comparison

The [alternate spellings](spellings.json) were written before implementing the phonetic index. They reuse all 20 intents, labels and filters. Some terms still match existing aliases. These are spelling stress tests on known intents, with manual inspection during development. They do not measure performance on new users.

| Policy | Original Recall@5 | Original nDCG@10 | Alternate Recall@5 | Alternate nDCG@10 |
|---|---:|---:|---:|---:|
| Plain BM25 | .8217 | .8068 | .6592 | .7081 |
| Previous hybrid | .7283 | .7607 | .5883 | .6569 |
| Lexical first with existing aliases | .7783 | .7890 | .6633 | .6987 |
| **Lexical first with phonetic matching** | **.8533** | **.8617** | **.8133** | **.8221** |

Run `python -m evaluation.run` and repeat with `--split spellings` in the locked environment. The [primary](results.json) and [alternate](spelling-results.json) files include ordered IDs, grades-based metrics and a per-request `lexical_first` flag for the two routing policies.

- `previous` reproduces the pre-routing hybrid. Its results match the saved baseline on the main, check and filtered sets. `aliases_first` uses existing content aliases to identify Finglish and keeps field boosts and link transfer. `hybrid` adds [catalog-derived phonetic matching](../search/finglish.py). No entries were added to the alias table.
- The new path skipped the encoder on 18 original and 17 alternate queries. One early version accepted two weak matches on different items. That let subway bags and audio gear jointly qualify a vague noise request. The final rule requires one eligible record to match both terms when the best BM25 score is below .20.
- Of the 20 original Finglish requests, eight improved in nDCG, eight tied and four declined. The declines were E2, E3, A1 and N1. For E2, the headphone case `p24` displaced the headphones `p23`. On the alternate set ten improved, seven tied and three declined. The separate filtered F9 sunscreen request also lost .1082 nDCG when a post displaced the matte product.
- The 60 other primary requests, eight English checks and ten non-Finglish filtered requests kept identical top-ten lists, including empty responses. Tests compare complete hits against `previous`. English and Finglish share an alphabet, so this check cannot rule out false routing of unfamiliar names.

## Can semantic reranking recover the four losses?

**Keep the current lexical-first policy.** The 50/50 blend recovered three losses and improved the fourth. It also hurt seven other original queries. A relative boost preserved recall but its small nDCG gain on the original queries reversed on alternate spellings.

Run `uv run --locked python -m evaluation.rerank` to reproduce the [comparison](rerank-results.json). The [experiment](rerank.py) uses the same resolved text, eligibility, BM25 candidates, field rules, trusted links and deduplication. Only requests already accepted by the Finglish route get an extra MiniLM encoding. The blend averages normalized BM25 and positive cosine. The exploratory relative boost multiplies BM25 by one plus positive cosine. Both apply before field boosts and link transfer. No weights were fitted. These are bi-encoder scores. Neither method can introduce a new semantic candidate.

| Original Finglish nDCG@10 | Pre-routing hybrid | Current | 50/50 blend | Relative boost |
|---|---:|---:|---:|---:|
| E2 · headphones | .9639 | .6590 | .9639 | .9639 |
| E3 · red mug | .9448 | .9328 | .9448 | .9328 |
| A1 · waterproof running shoes | .9609 | .8344 | .9609 | .8344 |
| N1 · lightweight backpack | .4767 | .4099 | .4366 | .4644 |

The blend puts the headset ahead of its case, the mug demonstration fourth and the second relevant running shoe ahead of a jacket. For N1 it moves backpack `p15` from sixth to fourth. Relevant post `s08` was tenth before routing and has no lexical match, so reranking alone cannot restore it. On N5, the blend moves the tea spill demo from first to third and drops the mug out of the top ten.

| Recall@5 / nDCG@10 | Current | 50/50 blend | Relative boost |
|---|---:|---:|---:|
| 20 original | .8533 / .8617 | .7867 / .8259 | .8533 / .8695 |
| 20 alternate spellings | .8133 / .8221 | .7717 / .7853 | .8133 / .8109 |
| 12 filtered | .9583 / .9199 | .9583 / .9289 | .9583 / .9289 |

Both variants restored filtered F9. The 78 Persian, English and mixed-script lists and all 16 negative probes were unchanged. The two spelling sets share judgments. The relative boost was tried after seeing the blend results. Independent queries are needed before selecting a policy. The serving benchmark below excludes both experiments.

## Multilingual cross-encoder

The default remains lexical-first for confident Finglish requests. The [offline experiment](challenge.py) scores up to ten query–item pairs jointly with [multilingual mMARCO MiniLM](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/tree/1427fd652930e4ba29e8149678df786c240d8825). Run these commands after the standard model setup. The first downloads and verifies an additional 136 MB of files for the CPU experiment.

```sh
uv run --locked python -m evaluation.cross_encoder
uv run --locked python -m evaluation.challenge --output local-challenge.json
uv run --locked python -m evaluation.challenge --query "see my face better in online meetings"
```

[Results by query](challenge-results.json) use Recall@5 / nDCG@10. The [16 additional synthetic intents](fresh.json) were written before running the comparisons. They include four requests per language form, six with filters. Many use distinctive names or descriptions. They share the catalog author and were visible during analysis.

| Policy | Main 80 | Spelling 20 | Filtered 12 | Check 8 | Additional 16 |
|---|---:|---:|---:|---:|---:|
| Current | .8477 / .8834 | .8133 / .8221 | .9583 / .9199 | .7500 / .8497 | 1.000 / .9873 |
| Language rules | .8373 / .8765 | .8133 / .8180 | .9583 / .9199 | .7500 / .8497 | 1.000 / .9873 |
| Cross-encoder | .7592 / .8493 | .6300 / .7487 | .9583 / .9596 | .8750 / .8452 | .9688 / .9930 |
| Cross-encoder gate | .6748 / .7739 | .5383 / .6421 | .7500 / .7410 | .7500 / .7202 | .6875 / .6852 |
| Guarded alternative | .8640 / .9013 | .8133 / .8221 | .9583 / .9199 | .8750 / .9357 | 1.000 / .9873 |

- **Language rules** try unique catalog-backed English inflections and Persian suffix removal, promote matching creators and demote conflicting categories. They fix the Persian earbuds example but damage two bicycle commute searches. A word in a title can describe an incidental object.
- **Cross-encoder** keeps the current IDs and sorts by raw pair logit. Each pair uses the resolved query and both item texts, truncated at 192 tokens. On the same Windows CPU, 136 batches took a median 188 ms and p95 226 ms for tokenization and inference with one ONNX thread. These timings exclude retrieval, model startup and HTTP. Alternate spellings lost .1833 recall.
- **Cross-encoder gate** also scores the ungated shortlist when the API abstains. On the balanced 32 development probes, the best integer cutoff from −12 to 12 was zero, with 11 positive and one absent query accepted. On separate negatives it rejects the office-chair request but accepts dinner plates. All policies except the guarded alternative give one false answer in 12. None violates the four impossible filters.
- **Guarded alternative** was designed after inspecting failures. Keep the current ranking and demote attribute matches without a title match when a different category is unambiguous. For returned lists with no lexical signal, abstain if every pair falls below the development cutoff. For an empty list, require the top dense item and the highest scoring pair on the ungated shortlist to agree on a nonnegative post with trusted eligible links. Return that post and its eligible products. This last rule accepts relative agreement even if absolute scores are low.

The guarded alternative placed the earbud demo second on fa-A3, rejected the office-chair request and recovered the subway demo in English and Persian. The Finglish subway request still failed. X6 returned the desk setup, phone stand and ring light. The phone stand illustrates the cost of following every link. The models share a shortlist, so agreement alone is weak evidence. The alternative had zero false answers on this small sample. It remains experimental pending independent review.

## Independent assessment

Generate a shuffled catalog and a blank form outside the repository. Ask a separate Persian-speaking assessor to write new requests before inspecting the catalog and grade without seeing rankings. Keep returned files private. No human judgments are included in these scores.

```sh
uv run --locked python -m evaluation.blind --export ../review-packet.zip
uv run --locked python -m evaluation.blind --score ../judgments.json
uv run --locked python -m evaluation.blind --score ../judgments.json --challengers
```

The [scorer](blind.py) rejects reused normalized queries, duplicate IDs and ineligible grades. It measures false answers separately from retrieval quality. An empty grades object means an explicitly unsupported request. Collect another independent set before changing thresholds based on this one.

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
| Previous hybrid | .8165 / .8581 | .7500 / .8497 | .9583 / .9289 |
| Lexical first with existing aliases | .8290 / .8652 | .7500 / .8497 | .9583 / .9199 |
| **Default hybrid** | **.8477 / .8834** | **.7500 / .8497** | **.9583 / .9199** |

The default gained .0423 recall and .0715 nDCG over BM25. The first eight comparisons keep routing off. RRF beat plain score fusion by .0056 nDCG, but plain score fusion did better on Persian (.8675 versus .8295). I kept score fusion to preserve match margins. With the same gate, transfer added .0287 nDCG over direct rules alone. Direct rules added .0142 over transfer alone, but reduced recall by .0625 on the eight checks. The experiment does not compare a reranked RRF variant.

| 20 requests each | BM25 nDCG | Semantic nDCG | Hybrid nDCG | Hybrid Recall@5 | Answered |
|---|---:|---:|---:|---:|---:|
| Persian | .8181 | .7777 | .8968 | .8258 | 19 |
| Finglish | .8068 | .6679 | .8617 | .8533 | 19 |
| Mixed | .8330 | .7777 | .8918 | .8358 | 20 |
| English | .7897 | .7948 | .8833 | .8758 | 19 |

On the same English intents the initial English-only version scored .9153 nDCG and .7667 recall. The revision gains .1092 recall but gives up .0320 nDCG. This is a whole-system comparison. The model, text, abstention and ordering rules all changed.

| Query style | BM25 nDCG | Semantic nDCG | Hybrid nDCG | Hybrid Recall@5 |
|---|---:|---:|---:|---:|
| Exact | .8461 | .6508 | .9095 | .8750 |
| Attribute-led | .9394 | .8877 | .9328 | .9333 |
| Need-based | .5849 | .6870 | .7110 | .6200 |
| Content-inspired | .8772 | .7926 | .9802 | .9625 |

## When to return nothing

[Calibration](calibration.json) has 16 answerable and 16 absent probes, including the four original development requests. Run `python -m evaluation.calibrate` in the locked environment. The grid tries three lexical minima and four cosine minima, accepting if either is met. At .20 / .60 the strict gate accepted 15 of 16 positives and zero absent probes. The .30 / .60 pair tied. I chose the more permissive lexical threshold. At .20 / .50 it accepted seven absent probes. Recalibrate after replacing the model or changing the catalog.

Run `python -m evaluation.abstention` on [separate negatives](negatives.json). An answer means at least one result, irrespective of relevance.

| Policy | Answered / 80 positives | False answers / 12 unrelated | False answers / 4 impossible filters |
|---|---:|---:|---:|
| BM25 | 79 | 4 | 0 |
| MiniLM or ungated hybrid | 80 | 12 | 0 |
| Strict | 72 | 1 | 0 |
| Previous hybrid with partial matches | 76 | 1 | 0 |
| Default hybrid | 77 | 1 | 0 |

The partial rule rescued four requests including the Persian hospital shift and the Finglish spill test. An office chair query in Finglish still returned a loafer. The ungated variant scores higher on answerable queries but responds to every unrelated one. A larger negative set should include unsupported models sharing a known brand or color.

## Queries worth inspecting

- **fa-E1** returns the white size 42 variant first despite the nearby size 41 and laces. Persian numerals and brand spelling resolve to catalog tokens.
- **fa-C2** locates Bao's post and ranks the mug second through transfer. Without transfer, an unrelated bag and jacket follow the post.
- **A3** now ranks the black earbuds first and their demo fifth. The old fixed product and color bonuses pushed that demo out of the top ten. The revised percentage lift cannot give a weak match a large absolute score.
- **fa-A3** still puts black sneakers second, above the useful demo. Color overlap and multilingual similarity can overwhelm the product noun. Test category-aware reranking on new color-heavy queries.
- **N2** returns nothing in Persian, English and Finglish for reducing subway chatter. The gate rejects weak scores. Compare query-level uncertainty on a larger sample of paraphrases.
- **finglish-N3** now leads with the hospital shift post and its linked work shoe. The phonetic match for `toolani` adds طولانی to the lexical evidence. The previous hybrid led with studio headphones.
- **finglish-N5** now retrieves the tea spill demonstration and mug. Its alternate spelling still returns nothing. This index needs a recognizable form of a word in the catalog and cannot translate arbitrary paraphrases.

## Performance

[Measured on Windows 11](benchmark.json), Intel Core i9-14900HX, 32 logical processors, 31.7 GiB reported memory, Python 3.12.14. One process per mode, single Uvicorn worker, one intra-op thread for CPU ONNX. The multilingual model and tokenizer total 127,535,388 bytes. Two views of 69 items use 211,968 bytes in float32 vectors.

| Mode | Build ms | First query ms | RSS MiB | Serial HTTP p50 / p95 ms | Four clients p50 / p95 ms | Four-client req/s |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 8 | .31 | 49 | .97 / 1.25 | 3.75 / 5.04 | 1,027 |
| MiniLM | 2,062 | 5.59 | 467 | 5.77 / 7.12 | 7.60 / 9.64 | 507 |
| Previous hybrid | 1,915 | 6.39 | 465 | 5.85 / 7.18 | 9.71 / 11.06 | 408 |
| Default hybrid | 1,913 | 5.98 | 467 | 5.68 / 7.19 | 8.78 / 10.70 | 434 |

The [benchmark](benchmark.py) warms up once, then replays 80 requests three times per path. Loopback HTTP timing covers sending prepared JSON through reading the complete response. Four persistent clients share one engine. The run fails if ranked IDs diverge from serial results. No mismatches occurred. Percentiles use nearest rank. Startup includes lazy imports, checksums and indexing, excluding model download and interpreter launch. RSS is a snapshot after the first engine query. Each startup was sampled once.

Default hybrid warm engine p50 was 4.87 ms. Retrieval and ranking medians were 4.13 ms and .54 ms from separate samples. A CPU loop implies about 4.23 CPU-seconds per thousand queries, versus 4.88 for the previous hybrid and .23 for BM25. At R per CPU-hour, engine compute alone is roughly `4.23 × R / 3600` per thousand, one thousandth of that per query. No hosted inference charge. This small, local run excludes hosting, idle capacity and production traffic. Both hybrid runs build the same indexes. The share of routed requests will depend on the language mix.
