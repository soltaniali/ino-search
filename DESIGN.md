# How search works

A shopper can ask for a model, describe a problem or remember a creator's video. A single list lets a useful post lead and still gives the shopper a path to the product. The search service reads only the current catalog. No interaction history is required.

## Language and eligibility

[Text normalization](search/text.py) folds case, normalizes Unicode, maps Arabic ي and ك to Persian ی and ک, converts both local digit sets, removes common diacritics and treats half-spaces as boundaries. Known Finglish words are rewritten individually so Latin model names can remain inside Persian phrases. The lexical path also joins common compounds, maps selected terms across languages, normalizes singulars and separates numeric units. For example, `۵۰۰ میلی‌لیتر`, `500 ml` and `500ml` share tokens.

Filters run before candidate selection. One product must meet every active condition. Unknown fields fail the relevant constraint. A post survives filters only if at least one trusted link remains. A multi-product caption may mention other products too. Source is provenance only. An unavailable item can rank first without an availability filter.

## Lexical-first Finglish

The [phonetic index](search/finglish.py) grows with the catalog. At startup, group Persian words by a shared sound key. For example, `meshkii` and مشکی both give `mSki`. Treat digraphs such as `sh` as one sound, fold repeated letters and common vowel spellings, and drop short Latin vowels. Keep a unique exact key first. For longer keys, precompute single deletions and wildcard substitutions so a lookup can tolerate one inserted, missing or replaced sound without scanning the vocabulary. Ties stay unresolved. The index covers keys of length 3–32 and edit lookup requires a query key of at least five sounds.

Queries containing Persian script keep the existing pipeline. For Latin input, the detector looks for a recognized content alias or convincing catalog evidence. It leaves numbers, alphanumeric codes and literal catalog words out of fuzzy matching. English function words block inference in the absence of an alias. Shorter keys need extra evidence such as another match or a distinctive spelling. This heuristic can still confuse names, English and Finglish.

Run BM25 on the resolved text after filtering. If the best score reaches 0.20 or a single eligible item matches two distinct terms, skip MiniLM and apply the usual field, link and diversity rules to lexical candidates. Otherwise retry the original query through the ordinary pipeline below. With no weights, the fallback stays lexical. The API echoes the original query. The phonetic index never rewrites filters or stored items.

## Candidate generation and scoring

1. **Lexical.** Concatenate each item's original and optional Persian text for BM25. Products index brand, title, category, attribute values and description. Posts index creator or seller and caption. Use distinct query terms and global frequencies. With [standard BM25 parameters](https://www.elastic.co/docs/reference/elasticsearch/index-settings/similarity) k1 = 1.2 and b = 0.75, a matched term contributes

   `idf × f × (k1 + 1) / (f + k1 × (1 − b + b × length / mean_length))`

   where `idf = ln(1 + (N − df + 0.5) / (df + 0.5))`. Divide the sum by `(k1 + 1) × sum(query idf)`. Unknown terms have df = 0 in that denominator and no posting in the numerator. The normalization leaves lexical ordering unchanged but reduces the influence of a lone overlap in a long request. Duplicate translations can affect term frequency.

2. **Semantic.** [Multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/blob/main/README.md) lists Persian and English. The Apache-2.0 [quantized ONNX export](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/main/onnx) runs locally on CPU. Apply the same spelling rewrite on both sides. Encode each language separately, truncate at 128 word pieces, mean-pool each unpadded sequence and L2-normalize. Use the higher cosine across an item's two views. This keeps one ID per item, though bilingual items have more opportunities to score well. The semantic baseline returns the ten nearest eligible positive matches before deduplication.

3. **Whether to answer.** On the ordinary hybrid path, accept a query if its best eligible normalized BM25 reaches 0.20 or cosine reaches 0.60. Below both, keep only items in the semantic top ten matching two distinct query tokens. Mark direct hits as partial. These cutoffs come from a small [development grid](evaluation/calibrate.py). The partial rule was added after observing misses on longer queries. It can still reject real needs. The raw lexical and semantic baselines have no such gate.

4. **Fusion.** Combine lexical hits and semantic candidates. Use equal weights on normalized BM25 and positive cosine. Keep cosine evidence on lexical hits even outside the semantic top ten. Missing values contribute zero. This preserves strength differences. For comparison, [reciprocal rank fusion](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion) sums `1 / (60 + rank)` over the lexical and top-ten semantic lists. RRF avoids score alignment but loses match margins. [Bruch et al.](https://arxiv.org/abs/2210.11934) motivated measuring both.

5. **Fields and posts.** Multiply direct scores by `1 + lift`. Full title phrases add 12% of the base score. Category and up to two distinct attribute values each add 6%. Two variant details can therefore equal a title. The maximum product uplift is 30%. A content cue such as “test” or “ویدیو” gives posts 4%. There is no blanket product bonus. These are bounded heuristics, evaluated with and without links. A number can still match the wrong field.

6. **Trusted links.** Take the maximum of direct evidence and `0.70 × post score / known trusted links before filtering`. Removing four of five links for price cannot turn an ambiguous outfit into a single-item endorsement. Reposts cannot stack votes. A transfer winner exposes only `linked_post` and `via_post`. Equal transfers use ascending post ID. A flagged negative review remains searchable as evidence of a problem but cannot promote its product. Direct retrieval can still surface that product. Unmarked criticism and incorrect links are feed-quality risks.

7. **Diversity.** Sort by descending score then ID. Collapse products sharing normalized brand, title, category and attributes when brand and attributes exist. Suppress captions at token-set Jaccard overlap ≥ 0.85 and cap posts at two per nonempty eligible product group. The high threshold aims at reposts. Sparse records can evade it and similar captions can hide distinct viewpoints.

## Decisions to revisit

| Choice | Benefit and cost | Evidence that would change it |
|---|---|---|
| Local multilingual encoder plus BM25 | Preserves model numbers and reaches Persian paraphrases. More memory and lower English nDCG than the first version. | Try another encoder or transliteration model on independent mixed-language labels, tracking per-language recall, false answers and latency. |
| Skip the encoder on confident Finglish requests | Avoids noisy cross-script cosine scores and saves a model call. An accessory can outrank its product. | Check product versus accessory ordering, English false routes and abstentions on new traffic. Benchmark a multilingual pair scorer if relevant items are often misplaced. |
| Exact vectors and snapshot rebuild | Simple, reproducible updates at 69 rows. Eligibility and similarity scans grow linearly. | At scale measure filtered ANN recall against exact samples. One million bilingual 384-D float32 items need about 2.86 GiB for vectors alone. |
| Text-only cold start | New items compete immediately. No popularity signal to help resolve ambiguity. | Use randomized exposure and position-adjusted clicks, saves and purchases. Track new-seller visibility alongside reformulations and product opens. |

In production, check current prices and stock before display. Monitor constraint violations, broken links, stale clicks, fallback rate and query-language quality. Quarantine disputed associations. Update metadata without re-embedding unchanged text, rebuild changed text incrementally and shadow a versioned index before swapping encoders. Keep rollback available.
