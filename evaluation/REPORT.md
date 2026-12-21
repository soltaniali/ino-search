# Retrieval results

The hybrid ranked useful results earlier on the main set. On the filtered set, semantic search had the highest recall and nDCG. I would keep the hybrid for general discovery and collect more filtered requests before changing that path.

## Method

The [20 intents](queries.json) each have four [language forms](languages.json). All forms share grades and filters. A direct answer earns 2, supporting evidence earns 1 and other IDs earn 0. Unjudged results can include useful alternatives or equivalent reposts. The same author supplied the synthetic catalog, example vocabulary and labels. Cases informed development, so these results describe this sample. There are no independent human labels.

[Recall@5](metrics.py) counts the share of distinct positive IDs retrieved in five positions. nDCG@10 uses gain `2^grade − 1`, logarithmic discount and an ideal ranking for each query. Empty responses on answerable requests score zero. Both metrics are averaged per request.

| Requests | Lexical R@5 / nDCG | Semantic R@5 / nDCG | Hybrid R@5 / nDCG |
|---|---:|---:|---:|
| 80 main | 79.0 / 82.5 | 75.4 / 75.2 | **84.7 / 90.5** |
| 20 [alternate spellings](spellings.json) | 76.9 / 81.8 | 55.4 / 52.3 | **78.2 / 83.2** |
| 12 [filtered](filtered.json) | 95.8 / 92.3 | **100 / 93.7** | 95.8 / 91.7 |
| 8 [English checks](check.json) | 62.5 / 74.9 | 81.2 / 81.0 | 75.0 / 84.9 |
| 16 [additional intents](fresh.json) | 100 / 96.4 | 84.4 / 73.8 | **100 / 98.5** |

Figures are percentages. [Run the comparisons](../README.md#verify) to see all results. Use `--output local-results.json` for ranked IDs. The main hybrid scores by language were Persian 83.8 / 89.9, mixed 86.6 / 92.4, English 87.6 / 90.7 and Finglish 80.9 / 89.1. The lexical-first path skipped the encoder on 18 main searches.

The [paired bootstrap](run.py) resamples 20 intents with replacement 5,000 times, keeping translations together. The central 95% of hybrid gains over lexical were +0.4 to +12.5 percentage points for recall and +3.4 to +13.3 for nDCG. On alternate spellings the nDCG interval spans −4.4 to +7.1 points. These intervals reflect sampling variation within this set. They cannot correct for shared authorship, vocabulary overlap or inspecting failures during development.

## When search should decline

The [development grid](calibration.json) at .20 BM25 or .60 cosine accepted 14 of 16 positives and zero of 16 absent probes before partial matches and shopping checks. The [full pipeline](abstention.py) returned a result on 77 of 80 main requests. The subway conversation request failed in Persian, English and Finglish.

| False answers | Lexical | Semantic | Hybrid |
|---|---:|---:|---:|
| [Shopping](hard-negatives.json) | 2/12 | 12/12 | 2/12 |
| [General](negatives.json) | 2/12 | 12/12 | 1/12 |
| Impossible filters | 0/4 | 0/4 | 0/4 |

The shopping set includes deliberate regression probes. An unknown qualifier alongside a category and color can signal an unsupported brand. The hybrid rejects `adidas shoes white`, `هدفون سونی مشکی`, `white shirt` and `waterproof camera`. It still offers adult hiking boots for a child and a smaller laptop bag for a 19-inch request. A chair request in Finglish returns a loafer. A complete variant catalog and normalized compatibility fields would help.

## Examples to inspect

- The in-stock white size 42 Air Force 1 leads its on-foot review. For an explicit stock filter, one verified product must satisfy all constraints before a post qualifies.
- The Persian black-earbuds query returns the earbuds and fit demo first. A shared color alone provides weak product evidence.
- Bao’s spill test leads to the mug through a verified post. A failed leak test stays visible without promoting the failed item.
- `chrome laptop bag` and `shale grey jacket` keep English titles. A laceless shoe query excludes shoelaces. Local negation cannot prove a missing attribute.
- `kafsh baraye varzesh` abstains. The inferred activity occurs in audio, with no explicit footwear match. A real feed should distinguish activity, product type and fit. The English online-meeting lighting request also receives no answer.

## Local operating cost

[Benchmark](benchmark.py) on Windows 11, i9-14900HX, CPython 3.12.14, one Uvicorn worker and one ONNX intra-op thread. The index contains 42 products and 25 posts after deduplication. Each path replays 240 warmed requests. Four concurrent clients produced the same ordered IDs as one client.

| Mode | Index ms | RSS MiB | Serial HTTP p50 / p95 ms | Four clients p50 / p95 ms |
|---|---:|---:|---:|---:|
| Lexical | 20 | 49 | 1.0 / 1.4 | 4.0 / 5.3 |
| Semantic | 1,876 | 466 | 6.0 / 9.2 | 8.2 / 12.0 |
| Hybrid | 1,862 | 468 | 6.0 / 8.8 | 8.9 / 13.3 |

The hybrid used about 4.5 CPU-seconds per thousand requests. At R per CPU-hour, the engine-only estimate is `4.5 × R / 3600` per thousand. Index construction excludes downloads. RSS was sampled after the first query. Network transit, idle time and larger inventories would change these costs.
