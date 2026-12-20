# Retrieval experiments

**Decision.** Use hybrid for a discovery pilot where placing the best destination early matters. Keep BM25 for offline operation. Choose plain fusion if the objective is finding more judged items in the first five. Before rollout, require independent judgments and a stock-aware product policy. This report describes one synthetic English snapshot.

## Protocol

From the repository root, after the [setup commands](../README.md), run

```sh
uv run --locked python -m evaluation.run --output local-results.json
uv run --locked python -m evaluation.run --split check --output local-check.json
uv run --locked python -m evaluation.benchmark --output local-benchmark.json
```

[Primary judgments](queries.json) contain five queries per style, including examples from the brief. I wrote the graded IDs and rationales before comparing outputs. Four [development probes](dev.json) and a few missing-item probes informed the semantic cutoff. They are excluded from both reports. After examining the initial primary results I corrected two general field-matching problems. This makes the primary set a **diagnostic set**. I defined [eight further queries](check.json) before applying the correction and scored them only after the revision. No weights or judgments changed in response to that check.

All sets share an author and catalog. The extra set is a check on the change, not independent validation. The synthetic associations favor link propagation, and real captions may be less literal. Some items have multiple useful interpretations. With five primary queries per style one miss can swing a slice substantially. No statistical significance or business lift is claimed.

**Judgments.** Grade 2 means a direct answer, such as a matching variant, the requested clip, a demonstrated solution or the featured product in a remembered scene. Grade 1 means useful support or a credible partial substitute. A matching post can merit 1 on an exact purchase query and 2 when the demonstration itself is requested. Unlisted IDs score zero, including wrong variants and accessories. The labels use representative IDs for duplicate listings and reposts. Scoring uses literal IDs, so a different copy winning can be penalized. The runner validates that positive IDs exist and satisfy the requested filters. Retrieval imports no judgments or evaluation code.

**Metrics.** [Implementation](metrics.py) and [hand-calculated examples](../tests/test_metrics.py) use distinct positive IDs in ranks 1–5 divided by all positive IDs for Recall@5. Both grades count equally. nDCG@10 sums `(2^grade − 1) / log2(rank + 1)` at one-based ranks 1–10 and divides by the ideal sum for the same judgments. Repeated IDs gain no additional credit. Empty denominators return zero. Macro-average per query with equal weight. These metrics do not penalize unrelated results *after* all positives. They also do not score whether the engine should abstain. Add judged no-answer queries before optimizing confidence.

## Results

All modes share representations, eligibility, deduplication and tie-breaking. See [the score formula](../DESIGN.md) and the raw [primary](results.json) and [additional](check-results.json) rankings.

| Mode | Primary Recall@5 | Primary nDCG@10 | Check Recall@5 | Check nDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.7325 | 0.7800 | 0.6250 | 0.6926 |
| MiniLM | 0.7442 | 0.8228 | 0.6875 | 0.7112 |
| Equal-weight fusion | **0.7900** | 0.8435 | **0.7500** | 0.7626 |
| Fusion + direct rules | 0.7150 | 0.8665 | 0.6250 | 0.7723 |
| Hybrid including transfer | 0.7667 | **0.9153** | 0.6875 | **0.8207** |

Primary results by style, shown as Recall@5 / nDCG@10

| Style | BM25 | MiniLM | Fusion | Hybrid |
|---|---|---|---|---|
| Exact | .800 / .833 | .700 / .766 | .800 / .807 | .700 / .906 |
| Attribute | .933 / .917 | .900 / .937 | .933 / .904 | .733 / .918 |
| Need | .347 / .480 | .527 / .708 | .577 / .770 | .683 / .858 |
| Content | .850 / .891 | .850 / .880 | .850 / .893 | .950 / .979 |

**Absolute changes on the primary set**, computed before rounding

| Hybrid minus | Recall@5 | nDCG@10 | nDCG wins / ties / losses |
|---|---:|---:|---:|
| BM25 | +0.0342 | +0.1352 | 10 / 6 / 4 |
| MiniLM | +0.0225 | +0.0925 | 8 / 10 / 2 |
| Fusion | −0.0233 | +0.0718 | 8 / 8 / 4 |
| Direct rules without transfer | +0.0517 | +0.0488 | 5 / 15 / 0 |

A grade-2 result led on 19 of 20 hybrid queries, versus 17 for fusion and 15 for BM25. This descriptive count uses the first ID in each saved ranking and its primary grade. Links improved five nDCG scores with no measured losses against the same direct rules. This is the most defensible extra step for the social use case. Direct boosts are less certain. Relative to fusion, the navy outfit post in E4 and walking tour in A2 fell from the first five to ranks 7 and 6. The earbud demo in A3 dropped out of the top ten. The exact and attribute slices lose recall while need and content gain. The small check also favors fusion on recall by 0.0625 and hybrid on nDCG by about 0.058.

**Revision history.** The first hybrid granted one bonus for any matching attribute and ignored category as a structured soft signal. It ranked size 41 first on E1 and a jacket first on A1. I added separate field credit with the existing weight and capped attribute matches at two. Synthetic tie tests failed before and passed after the change. The original 20 judgments were unchanged. Primary nDCG rose from 0.8893 to 0.9153, while recall fell from 0.7917 to 0.7667. The cost was losing the A2 supporting post at five. The saved JSON and runnable implementation describe the revised system.

## Inspect the results

| Success | Observed behavior | Why it worked |
|---|---|---|
| E1 · Nike Air Force 1 white, size 42 | Correct variant `p01` first, supporting post `s01` fifth | The title helps all three variants. Two attribute values distinguish the requested one. |
| N2 · Drown out conversations on the subway | BM25 returned nothing. Hybrid placed `p23`, `s15`, `p25` first through third. | Cosine recovered headphones and a train demo. The linked earbuds were added through the demo. Two weaker judgments remained missing. |
| C2 · Bao's upside down laptop spill test | `s17` then `p27`. nDCG rose from .613 without transfer to 1.000. | The creator and scene identify the post. Its trusted link recovers the actual mug. |

| Failure | Root cause | Next experiment |
|---|---|---|
| N1 · Lightweight backpack for a 3-day trip | The 12 L daypack led. The 35 L option ranked eighth. “Lightweight” matches, but the engine never reasons about duration or capacity. | Label feasible trip/load pairs with several reviewers. Test a soft capacity feature while preserving uncertainty about packing habits. |
| A3 · Black noise cancelling earbuds | The correct buds led, but generic black products displaced the linked demo. Hybrid nDCG fell from BM25's .964 to .826. | Test a smaller prior or limited product-to-post expansion for highly specific products. Monitor clutter on exact queries. |
| X6 · See my face better in online meetings | The only hybrid result was moisturizer `p32`. “Face” survived lexical matching and the video light missed the cosine threshold. | Add unrelated and ambiguous probes. Test lexical coverage gating and richer product use cases before lowering the dense floor. |

The unfiltered A1 winner is unavailable. The labels measure matching models, including ones out of stock. Set `available=true` to enforce buyability. A different evaluation would be needed for purchase completion. C1 also ranks a navy-jacket post second because “beige” describes the pants. Filters govern linked products but cannot resolve which garment a caption describes.

## Performance and cost

[Recorded measurements](benchmark.json) on Windows 11 build 26200, Intel Core i9-14900HX, 32 logical processors, 31.7 GiB reported memory, Python 3.12.14. One process per mode, one worker, CPU ONNX with one intra-op thread. Each mode read 43 products and 26 posts. Semantic mode also constructs the shared lexical index at startup but does not score it. Each path warms up once over the primary set, then runs 10 ordered repetitions, 200 samples. There is no result cache.

| Mode | JSON validation ms | Build ms | First engine ms | Process RSS MiB | Serial HTTP requests/s |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.87 | 1.17 | 0.14 | 47.29 | 856 |
| MiniLM | 0.84 | 732.42 | 3.70 | 183.95 | 217 |
| Hybrid | 0.74 | 663.90 | 3.85 | 183.80 | 217 |

Build includes lazy numerical imports, checksum verification, model loading and item encoding when applicable. It excludes download, interpreter start and common imports. RSS is a snapshot after the first engine query. One startup sample per mode, with no attempt to flush OS caches. Both dense modes build the same indexes, so their startup difference should be treated as run variation.

Warm p50 / p95 in milliseconds, nearest rank

| Mode | Eligibility | Retrieval | Ranking | Engine | HTTP |
|---|---|---|---|---|---|
| BM25 | .013 / .029 | .010 / .014 | .052 / .091 | .077 / .124 | 1.155 / 1.609 |
| MiniLM | .021 / .039 | 3.142 / 3.768 | .073 / .147 | 3.257 / 3.871 | 4.523 / 5.874 |
| Hybrid | .020 / .036 | 3.254 / 3.926 | .158 / .251 | 3.435 / 4.114 | 4.533 / 6.036 |

HTTP is a separate serial loopback run against Uvicorn, one persistent connection, prepared request bytes through reading the complete response, access and info logs suppressed. Includes server validation and serialization. Throughput is the reciprocal of mean HTTP latency under those conditions. No concurrency, WAN or production capacity claim. Percentiles from separate stages cannot be summed.

**Measured resources.** The model and tokenizer occupy 90,871,461 bytes on disk. The 69 × 384 float32 matrix occupies 105,984 bytes. The dominant warm cost is retrieval. Hybrid HTTP p95 adds about 4.43 ms versus BM25. The rules add little next to embedding inference.

**Derived cost.** A separate engine loop of at least one second measured process CPU of about 0.080 ms/query for BM25 and 3.33 ms/query for either dense mode. That implies about 0.080 and 3.33 CPU-seconds per 1,000 queries respectively. At an assumed rate of R currency units per CPU-hour, hybrid compute alone is roughly `3.33 × R / 3600` per thousand, one thousandth of that per query. No external inference fee. This omits HTTP, idle capacity, memory, rebuilds and hosting. No actual provider price is assumed.

**Projection.** One million vectors at the same width would take about 1.43 GiB before ANN overhead, text and metadata. No latency extrapolation is justified. See [operational next steps](../DESIGN.md) for indexing, freshness and monitoring.
