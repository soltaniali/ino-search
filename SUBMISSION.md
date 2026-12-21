# Submission note

The [README](README.md) starts a local FastAPI service for Persian, English, mixed-script and common Finglish searches. The package includes a bilingual synthetic catalog, locked dependencies, tests, a two-page technical note and reproducible comparisons. Model weights download separately. BM25 remains available offline after dependency installation.

The [evaluation](evaluation/REPORT.md) compares lexical and semantic retrieval, rank and score fusion, direct field signals, post links and abstention. A catalog-derived phonetic index improves Finglish retrieval in two spelling sets. Four of the original 20 Finglish queries lose ranking quality. The judgments are synthetic and share the catalog author.

The scope ends at ranked discovery. There is no frontend, authentication, deployment, checkout, autonomous agent, model training, hosted inference or live inventory pipeline.
