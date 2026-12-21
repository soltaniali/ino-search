# Search design

## What qualifies

Validate the snapshot once at startup. Collapse offers with the same brand, title, category, attributes, price, stock and indexed text. Canonicalize trusted links. Within a creator or seller and link group, collapse captions with at least 85% token Jaccard overlap in either language, ignoring empty comparisons. This happens before document frequency and vector indexing. Result-time deduplication also catches similar posts across creators and caps repeated product groups at two posts.

[Eligibility](search/ranking.py) is evaluated before scoring. A single trusted product must satisfy all active filters. Unknown price or stock fails that filter. A post may still be useful without a link when there are no filters. For a failed demonstration, retain the review and disable the transfer.

## Language and intent

Normalize Arabic and Persian letter variants, numerals, half-spaces, units and selected bilingual terms. Keep the original display strings. [Finglish](search/finglish.py) uses existing aliases plus phonetic keys from catalog words. It folds long vowels, repeated letters and digraphs. Exact keys take priority over edit candidates. Shared documents with other terms break ties. Unresolved collisions remain unmatched. An isolated fuzzy form needs additional spelling evidence. This reduces English false positives but cannot identify every name.

[Shopping checks](search/intent.py) screen short attribute-only matches, unsupported numeric specifications and unknown modifiers beside category terms. These are conservative vocabulary checks. An advertised size on a different item can still give false confidence. Local negation blocks explicit matches for the excluded term and removes disallowed links. Missing metadata cannot establish that an item lacks the feature.

## Ranking

1. **Lexical** uses distinct query terms. For each document use the maximum term count across its text views. Set k1 to 1.2 and b to .75. For each query term compute `idf = ln(1 + (N − df + .5)/(df + .5))`. The contribution is `idf × f × (k1 + 1)/(f + k1 × (1 − b + b × length / mean_length))`. Divide the sum by `(k1 + 1) × sum(query idf)`. Terms absent from the index use df zero and contribute only to the denominator.
2. **Semantic** uses [multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) locally. Mean-pool unpadded sequences truncated to 128 tokens. Normalize each view and normalize their sum. Each item contributes one cosine to the scan. The shared fields in translated products preserve brand, category and attributes. Averaging can dilute evidence specific to one language.
3. **Hybrid** first tries BM25 for recognized Finglish. Skip the encoder for a score of .20 or two distinct matches on one eligible item. Otherwise combine BM25 and positive cosine equally. Include lexical candidates and the ten nearest positive semantic hits. Below both .20 BM25 and .60 cosine, keep only top semantic hits sharing two terms. These are query-level gates. Lexical fallback uses the same path as the lexical baseline and readiness returns 503.
4. **Ordering** lifts products for title, category and up to two attributes by 12%, 6% and 6% each. Content cues lift posts by 4%. A product can inherit the strongest eligible post score times .70 divided by the original trusted-link count. Preserve direct signals, expose the source post and use lexical alignment to break transfer ties. A full product match can earn an additional 25%. A conflicting attribute match can lose half its score. Without a stock filter an unavailable variant loses 15% when a stocked alternative shares its title.

## Scaling decisions

BM25 normalization bounds scores, but a value of .20 does not have a fixed interpretation. If df grows proportionally with N, IDF approaches a constant. For an unseen term it grows as ln(2N + 2). A known match alongside several unseen terms can therefore fall below the gate as the index grows. Recheck score distributions by language and query length, and fit calibration on separate judgments before changing the blend.

At larger scale, cap phonetic candidate lists and rank alternatives by edit likelihood, frequency and context. Measure collisions and English false routes on natural search logs. Replace pairwise repost checks with indexed fingerprints. Compare filtered approximate vector search to exact samples. One million 384-dimensional float32 vectors require about 1.43 GiB before index overhead. Update changed items incrementally, recheck price and inventory before display and version model and index together.

MiniLM fits the local CPU budget. A retrieval-trained encoder such as [multilingual E5](https://huggingface.co/intfloat/multilingual-e5-small) is a useful next comparison with separate query and passage formatting, rebuilt vectors and fresh calibration. Track query reformulation, saves and product opens by language, including exposure of new sellers. Use randomized exposure to separate position bias from relevance.
