from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL = ROOT / ".model" / "multilingual"

# Conventional BM25 term saturation and length normalization.
K1, B = 1.2, 0.75
# Query-level abstention for this model and catalog. See evaluation/calibrate.py.
MIN_LEXICAL, MIN_COSINE = 0.20, 0.60
DENSE_DEPTH = 10
RRF_K = 60
LEXICAL_WEIGHT = 0.5
TITLE_BONUS = 0.12
FIELD_BONUS = 0.06
MAX_ATTRIBUTE_MATCHES = 2
INTENT_BONUS = 0.04
LINK_DISCOUNT = 0.70
REPOST_OVERLAP = 0.85
POSTS_PER_LINK_SET = 2
CONTENT_CUES = frozenset(
    [
        "video",
        "clip",
        "post",
        "outfit",
        "tutorial",
        "reel",
        "review",
        "demo",
        "tour",
        "test",
    ]
)
