# How ranking works

The same person might remember the shoe model, the discomfort of standing all day or a seller's rain test. A single ranked list lets the exact item lead in the first case and the demonstration lead in the last. A post can also supply evidence for a product whose own text is silent. Every returned identifier comes from the current snapshot.

## From query to hits

1. **Eligibility.** Check each product against all explicit constraints. Unknown values fail active constraints. Intersect trusted links with eligible products. Under any filter, drop posts whose intersection is empty. Preserve this boundary in both retrieval channels and when transferring relevance.
2. **Representation.** Products concatenate brand, title, category, attribute values and description. Posts combine creator, seller and caption. Neither side borrows text at indexing time. This keeps the two baselines independent of link quality. Price and stock are structured data. Source never affects scoring.
3. **BM25.** Apply Unicode NFKC, case folding, word splitting and a short English stop list. Preserve numbers. Use distinct query terms, global document frequencies and precomputed postings. With term count `f`, document length `dl` and corpus mean `avgdl`, each matched term contributes

   `idf × f × (k1 + 1) / (f + k1 × (1 − b + b × dl / avgdl))`

   where `idf = ln(1 + (N − df + 0.5) / (df + 0.5))`. The [standard defaults](https://www.elastic.co/docs/reference/elasticsearch/index-settings/similarity) give k1 = 1.2 and b = 0.75. Divide the sum by `(k1 + 1) × sum(idf)` over in-vocabulary query terms. This bound preserves lexical order and avoids rescaling when a filter removes a strong result. A single common word among unknown terms can still receive too much weight.
4. **Dense.** Use [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) with the pinned [ONNX export](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx). Encode original text, truncate to 256 word pieces, mean-pool one unpadded sequence at a time and L2-normalize. The dot product with all 384-dimensional item vectors gives cosine. Only eligible IDs with cosine at least 0.36 enter the semantic pool. A development probe for an absent electric toothbrush reached 0.356 against a mug. The cutoff rejects that false match, but also rejects a useful phone stand at 0.261. This is a rough abstention rule. Stop-word-only queries skip both channels.
5. **Combination.** Take every eligible hit in the union. Missing channel scores are zero. At this size an exhaustive scan avoids approximation and top-k truncation errors. The service uses the hybrid row below. Sort by descending score then ascending ID, and fill up to the requested limit after diversity checks.

| Mode | Scoring and reported evidence |
|---|---|
| `lexical` | Normalized BM25 only. `lexical` requires positive overlap. |
| `semantic` | Retained cosine only. `semantic` requires the cutoff. |
| `fusion` | 0.5 × lexical + 0.5 × semantic. Equal coefficients are an explicit starting assumption, though score distributions still differ. |
| `no_links` | Fusion plus the direct rules below. Post eligibility and diversity still use the same validated links. |
| `hybrid` | Maximum of direct score and best transferred score. If transfer wins, show only `linked_post` and its `via_post` ID. |

### Direct evidence and transfer

Apply these rules only to retrieved candidates. Values in [config](search/config.py) are heuristics. The small label set cannot identify optimal weights.

- **Identity.** A complete title phrase earns 0.20. A matching category and up to two distinct matching attribute values earn 0.12 each. Match contiguous tokens after normalization. Two variant details together can outweigh one title match. The cap limits the advantage of verbose listings. Missing attributes earn nothing. An isolated number can still be mistaken for a size.
- **Intent.** Cue words such as “video”, “review” and “outfit” give posts 0.08 (`content_intent`). Otherwise products receive 0.08 (`product_prior`). This prior is weaker than one field. It can miss implicit references and demote good demonstration posts.
- **Transfer.** Each eligible product can inherit `0.70 × post score / number of known trusted products on that post`. Count before query filtering to preserve ambiguity. Take the maximum, so repeat posts can never add votes. This makes the indirect path weaker than the source and lets a product surface without lexical overlap. There is no reverse expansion, recursion or transfer from untrusted links. The discount is a starting point for testing, not a measured trust level.
- **Diversity.** Keep one normalized brand, title, category and attributes combination when brand and attributes exist. Otherwise use ID to avoid collapsing sparse variants. Suppress posts with caption token-set Jaccard similarity at least 0.85 to any selected post. Keep at most two posts per nonempty eligible product group. The high threshold targets reposts with small edits and the cap leaves room for a second perspective. Similar short captions can collide and missing attributes can leave duplicates.

## Choices and alternatives

Only the five modes above were benchmarked here. Published results motivate comparisons and cannot establish quality on this catalog. [BEIR](https://arxiv.org/abs/2104.08663) supports testing a strong sparse baseline and weighing reranking cost. [Shopping Queries / ESCI](https://arxiv.org/abs/2206.06588) illustrates why a related accessory deserves different treatment from the requested product.

| Selected approach | Alternative and trade-off | Change the decision when… |
|---|---|---|
| BM25 postings on CPU | TF-IDF is simple but lacks BM25's explicit term saturation and length controls for mixed short captions and descriptions. Both miss paraphrases. Global statistics drift with updates. | A larger catalog needs persistent postings or typo and field analysis. Compare a managed or self-hosted text index. |
| Local English MiniLM, Apache-2.0, FP32 export about 90 MB | [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) is an MIT-licensed retrieval alternative. [Quantized MiniLM exports](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/main/onnx) are about 23 MB with different CPU targets. Neither was measured. A hosted encoder adds network latency, fees, availability and version risks. | Paraphrase misses persist, multilingual traffic arrives, or memory is tight. Recheck cosine distributions and rebuild vectors for any model change. |
| Equal-weight score fusion and small transparent rules | Reciprocal rank fusion avoids score alignment but discards match margins and can promote a weak list leader. [Bruch et al.](https://arxiv.org/abs/2210.11934) compare both and discuss parameter sensitivity. Rules here sacrifice some post recall. | Independent judgments support testing RRF, learning weights or removing the product prior. |
| Single encoder pass per query, no extra model | A [MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (Apache-2.0) can score interactions, but needs a joint forward pass per candidate pair, even when batched. It cannot rescue missing candidates. An LLM adds output validation and failure handling. | Candidate recall is strong and pairwise ordering errors justify measured p95, memory and throughput costs. |
| Flat CPU vectors, JSON and one process | Simple rebuilds and exact search. Linear eligibility checks and scans, full ranking sort and one model per worker. ANN saves search work at scale but adds tuning and filtered recall risk. | Profiled scan time or RAM breaks the service budget. Compare filtered ANN recall to exact samples before switching. |

## Product checks before a rollout

| Need and policy | Benefit | Main risk | Measure next |
|---|---|---|---|
| Known item or variant leads on model queries | Shorter route to a purchase | Accessory or wrong size near the top | Exact variant top-1 rate, wrong-variant reports |
| Need-based and vague searches use both channels | Semantic coverage plus lexical anchors | One misleading word can dominate | Slice nDCG, query reformulation, judged no-answer precision |
| Remembered clips can lead to a verified listing | Discovery continues to a product | Incorrect association or multi-item ambiguity | Post-to-product opens, link audit precision and mismatch reports |
| Filters apply to one qualifying listing | Budget and stock decisions remain actionable | Unknown data reduces coverage | Constraint violation rate, filtered empty rate, stale stock clicks |
| Deduplicate and avoid popularity features | Space for distinct options and new inventory | Lost variant or excessive cold-start exposure | Unique relevant items at five, exposure by age and seller |
| Allow fewer or zero results | No invented inventory or relaxed budget | Abandonment on vocabulary gaps | Empty rate with judgments, retries and successful reformulations |

At millions of items, maintain versioned, incrementally updated records and embeddings. Use filtered lexical and ANN candidate generation, a bounded rerank and a final live price/stock check. Invalidate broken links on deletes. Quarantine disputed associations and monitor orphan rate, update lag and age of the last successful feed. Update metadata without embedding unchanged text. Re-embed changed text, and build a parallel index for encoder changes. Replay frozen judgments and recent hard cases, shadow traffic, canary and retain rollback.

Log impressions with position, then compare product opens, saves and purchases against exposure. Reserve a small randomized exploration sample, estimate position effects and cap popularity features. Track new-item exposure alongside conversion, reformulation, latency, fallback rate and per-intent quality. Investigate slice drift and fresh human judgments before replacing a model. These are rollout proposals, outside the local implementation.
