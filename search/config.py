from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL = ROOT / ".model" / "multilingual"

# Conventional BM25 term saturation and length normalization.
K1, B = 1.2, 0.75
# Cosine is a similarity, not a probability. Suppress weak semantic-only tails.
COSINE_FLOOR = 0.36
LEXICAL_WEIGHT = 0.5
TITLE_BONUS = 0.20
FIELD_BONUS = 0.12
MAX_ATTRIBUTE_MATCHES = 2
INTENT_BONUS = 0.08
LINK_DISCOUNT = 0.70
REPOST_OVERLAP = 0.85
POSTS_PER_LINK_SET = 2
CONTENT_CUES = frozenset(
    ["video", "clip", "post", "outfit", "tutorial", "reel", "review", "demo", "tour"]
)
