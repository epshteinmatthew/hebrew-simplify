"""Every tunable number and fixed name in the pipeline, in one place.

Other modules import constants from here instead of writing numbers inline,
so a threshold can be changed in one spot and its reason is next to it.

Example:
    from hebsimp.config import MIN_SIMILARITY
    MIN_SIMILARITY  ->  0.75

Values marked "revisit at Step N" are first guesses from PLAN.md that the
named step is meant to check.
"""

from pathlib import Path

# --- Reproducibility --------------------------------------------------------

# Seed for every random choice (shuffles, samples). Never change it, or
# earlier outputs can no longer be reproduced.
RANDOM_SEED = 42

# --- Paths ------------------------------------------------------------------

# Repository root: src/hebsimp/config.py -> three levels up.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DOCS_DIR = REPO_ROOT / "docs"
PROMPTS_DIR = REPO_ROOT / "prompts"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"

# --- Hugging Face models (pinned) --------------------------------------------

# Hebrew analyzer: gives each word its lemma, part of speech and features.
# See docs/GLOSSARY.md for those terms.
ANALYZER_MODEL = "dicta-il/dictabert-joint"
# Commit hash on the Hugging Face Hub. The model needs trust_remote_code=True,
# so this pin also fixes which remote Python code runs. Recorded 2026-11-20
# (the Hub's latest commit, dated 2026-09-30).
ANALYZER_REVISION = "7b1256fc0846e22d1af431eae299e2dcecee2778"

# The analyzer writes this string as the lemma when it cannot choose one.
# Found in the model's remote code (pick_lex_by_letters), revision above.
ANALYZER_BLANK_LEMMA = "[BLANK]"

# Sentence-embedding model for the meaning check in the validator (Step 1).
SIMILARITY_MODEL = "sentence-transformers/LaBSE"
# Commit hash on the Hub, recorded 2026-11-20 (latest commit, 2025-03-06).
SIMILARITY_REVISION = "836121a0533e5664b21c7aacc5d22951f2b8b25b"

# Sentences per analyzer forward pass (count). 32 keeps memory under ~2 GB on
# CPU for 40-word sentences; raise it on a GPU. Revisit at Step 1.
ANALYZER_BATCH_SIZE = 32

# --- Source data -------------------------------------------------------------

WIKIPEDIA_DATASET = "wikimedia/wikipedia"
WIKIPEDIA_CONFIG = "20231101.he"

# --- Step 1: whitelist -------------------------------------------------------

# Sentences analyzed to count lemma frequencies (count). The plan asks for
# 200,000 on a GPU and 50,000 on CPU; Step 1 picks one by device.
WHITELIST_SAMPLE_SENTENCES_GPU = 200_000
WHITELIST_SAMPLE_SENTENCES_CPU = 50_000

# Number of most frequent content lemmas that count as "simple" (count).
# Revisit at the Step 1 report by looking at the words near the cutoff.
WHITELIST_SIZE = 3_000

# --- Step 2: source sentences ------------------------------------------------

# Allowed source sentence length (words). Shorter sentences rarely need
# simplifying; longer ones are often list-like Wikipedia fragments.
SOURCE_MIN_WORDS = 8
SOURCE_MAX_WORDS = 40

# Minimum share of letters that must be Hebrew (fraction, 0-1). Filters out
# sentences that are mostly Latin names, code or formulas.
MIN_HEBREW_LETTER_RATIO = 0.7

# Most sentences taken from one article (count), for topic variety.
MAX_SENTENCES_PER_ARTICLE = 3

# Word-count ranges for stratifying sources (inclusive, words).
LENGTH_BUCKETS = ((8, 15), (16, 25), (26, 40))

# Sources collected per length bucket (count). 3 buckets x 10,000 = 30,000.
SOURCES_PER_BUCKET = 10_000

# Added to RANDOM_SEED for the Step 2 shuffle, so Step 2 does not reuse the
# sentences that Step 1 sampled for the whitelist (integer offset).
SOURCES_SEED_OFFSET = 1

# --- What counts as simple output (validator) --------------------------------

# Longest allowed sentence in a simplification (words). Revisit at Step 3.
SIMPLE_MAX_WORDS_PER_SENTENCE = 20

# Most sentences a simplification may be split into (count). Revisit at Step 3.
SIMPLE_MAX_SENTENCES = 3

# Lowest LaBSE cosine similarity between source and output (0-1) before the
# output is judged to have changed the meaning. Revisit at Step 3.
MIN_SIMILARITY = 0.75

# --- Steps 3-4: generation ---------------------------------------------------

# Output token cap per request (tokens). A 40-word Hebrew sentence split in
# three is well under 200 tokens; 400 leaves room. Revisit at Step 3.
GENERATION_MAX_TOKENS = 400

# Requests per Message Batch (count). The API allows 100,000; smaller chunks
# limit the damage if one batch goes wrong.
BATCH_CHUNK_SIZE = 10_000

# --- Step 5: filter and audit ------------------------------------------------

# Largest allowed output/source word-count ratio (ratio). A simplification
# that is much longer than its source has probably added content.
MAX_LENGTH_RATIO = 1.3

# Highest acceptable error rate in the human audit (fraction, 0-1).
MAX_AUDIT_ERROR_RATE = 0.10
