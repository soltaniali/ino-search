# Submission note

This ZIP contains a local Python 3.12 and FastAPI search service, synthetic catalog, locked environment, tests and reproducible experiments. The [README](README.md) has three startup commands. Model weights download separately. BM25 works without them after dependency installation.

I compared lexical, semantic and hybrid retrieval, then isolated the contribution of field ranking and trusted post links. The strongest reason to keep the links was a remembered demonstration that retrieved its product without matching the listing directly. The strongest caution was lower top-five recall than plain fusion. The [report](evaluation/REPORT.md) includes both results and failure examples.

The scope ends at ranked discovery. It excludes a frontend, accounts, checkout, an autonomous agent, model training, hosted inference, live inventory sync and distributed deployment. The data and relevance judgments are synthetic. Real traffic and independent labels would be needed for a launch decision.
