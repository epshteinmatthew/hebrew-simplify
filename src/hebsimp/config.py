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
# Review reports a person reads to judge each step (committed to git).
REPORTS_DIR = REPO_ROOT / "reports"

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
# Dataset commit hash on the Hub, recorded 2026-11-20. The 20231101 dump is
# fixed, but the pin also guards against the repository being reorganized.
WIKIPEDIA_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"

# Abbreviations after which a period does not end a sentence, one per line.
ABBREVIATIONS_PATH = FIXTURES_DIR / "hebrew_abbreviations.txt"

# Gregorian and Hebrew-calendar month names, one per line. The analyzer tags
# them as proper nouns, but a rewrite may restate a date without them
# ("14 May" -> "14.5"), so the name check does not require them.
MONTH_NAMES_PATH = FIXTURES_DIR / "hebrew_month_names.txt"

# --- Step 1: whitelist -------------------------------------------------------

# Part-of-speech tags that mark content words (see docs/GLOSSARY.md). Only
# these are counted for the whitelist and checked against it.
CONTENT_WORD_TAGS = frozenset({"NOUN", "VERB", "ADJ", "ADV"})

# Sentences analyzed per saved chunk when building the whitelist (count).
# After each chunk the analysis is appended to the cache, so an interrupted
# run loses at most this many sentences of work (about 2 minutes on CPU).
ANALYSIS_CHUNK_SIZE = 1_000

# Sentences analyzed to count lemma frequencies (count). The plan asks for
# 200,000 on a GPU and 50,000 on CPU; Step 1 picks one by device.
WHITELIST_SAMPLE_SENTENCES_GPU = 200_000
WHITELIST_SAMPLE_SENTENCES_CPU = 50_000

# Seed offset for the Step 1 Wikipedia shuffle (integer, added to RANDOM_SEED).
WHITELIST_SEED_OFFSET = 0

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

# Most sentences taken from one article (count), for topic variety. Used
# for both the Step 1 whitelist sample and the Step 2 sources.
MAX_SENTENCES_PER_ARTICLE = 3

# Word-count ranges for stratifying sources (inclusive, words).
LENGTH_BUCKETS = ((8, 15), (16, 25), (26, 40))

# Sources collected per length bucket (count). 3 buckets x 10,000 = 30,000.
SOURCES_PER_BUCKET = 10_000

# Added to RANDOM_SEED for the Step 2 shuffle, so Step 2 does not reuse the
# sentences that Step 1 sampled for the whitelist (integer offset).
SOURCES_SEED_OFFSET = 1

# Records per length bucket in data/sources_review.csv (count), for reading
# by hand: 3 buckets x 10 = 30 rows.
SOURCES_REVIEW_PER_BUCKET = 10

# --- What counts as simple output (validator) --------------------------------

# Longest allowed sentence in a simplification (words). Revisit at Step 3.
SIMPLE_MAX_WORDS_PER_SENTENCE = 20

# Most sentences a simplification may be split into (count). Revisit at Step 3.
SIMPLE_MAX_SENTENCES = 3

# Lowest LaBSE cosine similarity between source and output (0-1) before the
# output is judged to have changed the meaning. Revisit at Step 3.
MIN_SIMILARITY = 0.75

# --- Steps 3-4: generation ---------------------------------------------------

# Output token cap per request (tokens). The plan's 400 assumed no thinking,
# but thinking cannot be turned off on claude-opus-5-5 and its tokens count
# toward this cap. A 40-word Hebrew sentence split in three is under 200
# tokens, so 2,000 leaves room for low-effort thinking. Revisit at Step 3.
GENERATION_MAX_TOKENS = 2_000

# Thinking effort for every generation request. Simplifying one sentence is
# a simple task, and effort is the only control over thinking spend on
# claude-opus-5-5 (whose default is "medium").
GENERATION_EFFORT = "low"

# Cache lifetime for the system prompt. The batch docs recommend 1 hour,
# because batch requests are processed over a longer window than 5 minutes.
PROMPT_CACHE_TTL = "1h"

# The two models compared in the pilot (API model ids, checked against the
# models page on 2026-11-21).
PILOT_MODELS = ("claude-sonnet-5-5", "claude-opus-5-5")

# The two user-message variants compared in the pilot (see prompt.py).
PROMPT_VARIANTS = ("plain", "with_hints")

# Sources in the pilot (count), spread as evenly as possible over buckets.
# Cut from the plan's 200 to keep the pilot near $5 of a $100 budget.
PILOT_SAMPLE_SIZE = 100

# Pilot rounds allowed (count), and the one 03_pilot.py runs by default.
# Round 2 uses the prompt revised after round 1, on the same sources.
MAX_PILOT_ROUNDS = 2
PILOT_ROUND = 2

# Lowest best pilot pass rate at which paid generation may go on (fraction,
# 0-1). Below it after the last round, paid work stops (PLAN_FINAL).
MIN_PILOT_PASS_RATE = 0.5

# Added to RANDOM_SEED when sampling pilot sources (integer offset).
PILOT_SEED_OFFSET = 2

# Concurrent API calls in the pilot (count).
PILOT_THREADS = 4

# Pilot pass rates closer than this to the best count as a tie: the
# cheaper model wins, then the plain variant (fraction, 0-1; PLAN_FINAL's
# 3 percentage points).
PASS_RATE_TIE = 0.03

# Output tokens per call assumed by the pilot's cost estimate before any
# call is made (tokens): about 150 of Hebrew plus low-effort thinking.
ESTIMATE_OUTPUT_TOKENS = 400

# US dollars per million tokens, standard (non-batch) prices on 2026-11-21:
# (input, output, cache read, cache write with 1-hour lifetime). A 1-hour
# cache write costs 2x the input price.
MODEL_PRICES_PER_MTOK = {
    "claude-sonnet-5-5": (2.00, 10.00, 0.20, 4.00),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 8.00),
}

# Batch requests cost this fraction of standard prices (fraction, 0-1).
BATCH_PRICE_FACTOR = 0.5

# The model and user-message variant chosen from the Step 3 pilot (100
# sources, after the name-check fix): sonnet/with_hints passed 39%, opus/
# with_hints 40% (a tie) at under half the cost; with_hints beat plain by
# 6-7 points on both models.
GENERATION_MODEL = "claude-sonnet-5-5"
GENERATION_VARIANT = "with_hints"

# All API spending, pilot and batches together, must stay under this (US
# dollars): the account has $100 of credit, and estimates can be off by a
# few percent, so 10% is held back.
SPEND_LIMIT_USD = 90.0

# The first batch is priced as if no cache read hits (fraction of pending
# sources, 0-1). Later batches are priced from what that batch really cost.
FIRST_BATCH_FRACTION = 0.2

# Added to RANDOM_SEED when choosing which sources to submit (integer
# offset), so a partial run still covers every length bucket.
BATCH_SEED_OFFSET = 4

# Requests per Message Batch (count). The API allows 100,000; smaller chunks
# limit the damage if one batch goes wrong.
BATCH_CHUNK_SIZE = 10_000

# --- Step 5: filter and audit ------------------------------------------------

# Largest allowed output/source word-count ratio (ratio). A simplification
# that is much longer than its source has probably added content.
MAX_LENGTH_RATIO = 1.3

# Highest acceptable error rate in the human audit (fraction, 0-1).
MAX_AUDIT_ERROR_RATE = 0.10

# Valid pairs in data/audit_sample.csv for hand-checking (count). 300 gives
# a 95% confidence interval of about +-3.4 points around a 10% error rate.
AUDIT_SAMPLE_SIZE = 300

# Valid pairs the dataset aims for (count). Fewer is reported in
# DATASET.md with the number of extra sources needed at the observed rate.
MIN_VALID_PAIRS = 20_000

# Test-split sources written to data/gold_sources.csv for a hand-written
# gold set (count), and the seed offset used to choose them.
GOLD_SET_SIZE = 200
GOLD_SEED_OFFSET = 5

# Added to RANDOM_SEED when drawing the audit sample (integer offset).
AUDIT_SEED_OFFSET = 3

# z value for a two-sided 95% confidence interval (standard deviations).
CONFIDENCE_Z = 1.96

# Share of articles in each split, out of 100 hash buckets (percent). By
# article, so no article's sentences appear in two splits.
SPLIT_PERCENTS = (("train", 90), ("dev", 5), ("test", 5))
