"""Every tunable number and fixed name in the pipeline, in one place.

Other modules import constants from here instead of writing numbers inline,
so a threshold can be changed in one spot and its reason is next to it.

Example:
    from hebsimp.config import MIN_SIMILARITY
    MIN_SIMILARITY  ->  0.75

Values marked "revisit at Step N" are first guesses from PLAN.md that the
named step is meant to check.
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

# --- Reproducibility --------------------------------------------------------

# Seed for every random choice (shuffles, samples). Never change it, or
# earlier outputs can no longer be reproduced.
RANDOM_SEED = 42

# --- Run mode: full or rehearsal ---------------------------------------------

# Rehearsal mode runs the real code on tiny inputs, with fake Claude and fake
# models where those cost money or need a GPU, reading and writing under
# rehearsal/ instead of data/, models/ and reports/. It is switched on by the
# --rehearsal flag of any script, or by HEBSIMP_REHEARSAL=1 (which
# scripts/rehearse.py sets for the scripts it runs). It is decided here, at
# import time, so that every path below already points to the right place.
REHEARSAL_FLAG = "--rehearsal"
REHEARSAL_ENV_VAR = "HEBSIMP_REHEARSAL"
REHEARSAL = REHEARSAL_FLAG in sys.argv or os.environ.get(REHEARSAL_ENV_VAR) == "1"

# --- Paths ------------------------------------------------------------------

# Repository root: src/hebsimp/config.py -> three levels up.
REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"
PROMPTS_DIR = REPO_ROOT / "prompts"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
# Everything a run writes lives under RUN_ROOT: the repository itself in full
# mode, rehearsal/ in rehearsal mode.
REHEARSAL_ROOT = REPO_ROOT / "rehearsal"
RUN_ROOT = REHEARSAL_ROOT if REHEARSAL else REPO_ROOT
DATA_DIR = RUN_ROOT / "data"
MODELS_DIR = RUN_ROOT / "models"
LOGS_DIR = RUN_ROOT / "logs"
# Review reports a person reads to judge each step (committed to git).
REPORTS_DIR = RUN_ROOT / "reports"
# The few-shot examples. Rehearsal uses a small placeholder file under
# rehearsal/prompts/ that scripts/rehearse.py writes.
FEWSHOT_PATH = RUN_ROOT / "prompts" / "fewshot.jsonl"


@dataclass(frozen=True)
class Sizes:
    """The sizes that differ between a full run and a rehearsal (counts)."""

    whitelist_sample_sentences_gpu: int
    whitelist_sample_sentences_cpu: int
    whitelist_size: int
    sources_per_bucket: int
    pilot_sample_size: int
    speed_sample_sentences: int
    checkpoint_eval_size: int
    fallback_eval_size: int
    human_rating_sources: int
    audit_sample_size: int
    gold_set_size: int
    substitute_top_k: int
    eval_sources_per_split: int


FULL = Sizes(
    whitelist_sample_sentences_gpu=200_000,
    whitelist_sample_sentences_cpu=50_000,
    whitelist_size=3_000,
    sources_per_bucket=10_000,
    pilot_sample_size=100,
    speed_sample_sentences=200,
    checkpoint_eval_size=500,
    fallback_eval_size=500,
    human_rating_sources=60,
    audit_sample_size=300,
    gold_set_size=200,
    substitute_top_k=30,
    eval_sources_per_split=500,
)

# Small enough that the whole pipeline runs on CPU in well under an hour.
# The whitelist is smaller because 2,000 sentences have far fewer distinct
# lemmas; with 3,000 almost nothing would need simplifying.
REHEARSAL_SIZES = Sizes(
    whitelist_sample_sentences_gpu=2_000,
    whitelist_sample_sentences_cpu=2_000,
    whitelist_size=1_000,
    sources_per_bucket=100,
    pilot_sample_size=20,
    speed_sample_sentences=20,
    checkpoint_eval_size=20,
    fallback_eval_size=20,
    human_rating_sources=10,
    audit_sample_size=20,
    gold_set_size=10,
    # Fewer fallback candidates, because the fake teacher runs the fallback
    # on every rehearsal source.
    substitute_top_k=10,
    eval_sources_per_split=10,
)

SIZES = REHEARSAL_SIZES if REHEARSAL else FULL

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
WHITELIST_SAMPLE_SENTENCES_GPU = SIZES.whitelist_sample_sentences_gpu
WHITELIST_SAMPLE_SENTENCES_CPU = SIZES.whitelist_sample_sentences_cpu

# Seed offset for the Step 1 Wikipedia shuffle (integer, added to RANDOM_SEED).
WHITELIST_SEED_OFFSET = 0

# Number of most frequent content lemmas that count as "simple" (count).
# Revisit at the Step 1 report by looking at the words near the cutoff.
WHITELIST_SIZE = SIZES.whitelist_size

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
SOURCES_PER_BUCKET = SIZES.sources_per_bucket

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
PILOT_SAMPLE_SIZE = SIZES.pilot_sample_size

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
AUDIT_SAMPLE_SIZE = SIZES.audit_sample_size

# Valid pairs the dataset aims for (count). Fewer is reported in
# DATASET.md with the number of extra sources needed at the observed rate.
MIN_VALID_PAIRS = 20_000

# Test-split sources written to data/gold_sources.csv for a hand-written
# gold set (count), and the seed offset used to choose them.
GOLD_SET_SIZE = SIZES.gold_set_size
GOLD_SEED_OFFSET = 5

# Added to RANDOM_SEED when drawing the audit sample (integer offset).
AUDIT_SEED_OFFSET = 3

# z value for a two-sided 95% confidence interval (standard deviations).
CONFIDENCE_Z = 1.96

# Share of articles in each split, out of 100 hash buckets (percent). By
# article, so no article's sentences appear in two splits.
SPLIT_PERCENTS = (("train", 90), ("dev", 5), ("test", 5))

# Alias with the plan's name for the total budget (US dollars).
MAX_TOTAL_SPEND_USD = SPEND_LIMIT_USD

# --- Analyzer disk cache -----------------------------------------------------

# Every analyzed sentence is stored here, keyed by a hash of the analyzer
# revision and the text, so no sentence is analyzed twice across steps.
ANALYZER_CACHE_PATH = DATA_DIR / "analyzer_cache.jsonl"

# --- B6: the fallback (substitutor) ------------------------------------------

# Masked language model that proposes replacement words (dicta-il/dictabert
# is a BertForMaskedLM; check item 2, verified with fill-mask 2026-11-21).
MASKED_LM_MODEL = "dicta-il/dictabert"
# Commit hash on the Hub, recorded 2026-11-21 (latest commit, 2023-12-28).
MASKED_LM_REVISION = "8884c6db002aba4002ee638fe4070c92e9ffbbf1"

# Candidates asked from the masked language model per hard word (count).
SUBSTITUTE_TOP_K = SIZES.substitute_top_k

# Lowest LaBSE similarity between a hard word and its replacement, each
# compared alone (0-1). Without it the fallback swapped in plausible but
# different words (genetics -> astronomy). Chosen 2026-11-22 on 41
# hand-labelled real replacements (40 dev sentences): 0.80 kept 5 of 8 good
# swaps and 1 of 30 bad ones. No threshold separates them cleanly (a good
# swap scored 0.75, a bad one 0.87), so this is the conservative side
# (DECISIONS 37). There is no held-out estimate of its error rate.
MIN_WORD_SIMILARITY = 0.80

# Morphological features that a replacement must share with the original
# word, where the original has them. They carry agreement with the words
# around it (see docs/GLOSSARY.md).
AGREEMENT_FEATURES = ("Gender", "Number", "Person", "Tense")

# --- B6: generators ------------------------------------------------------------

# Beams searched by the trained model, and candidates kept from them (count).
NUM_BEAMS = 5
NUM_CANDIDATES = 4

# The off-the-shelf Hebrew instruct model (check item 3, read from the Hub on
# 2026-11-21): the newest instruct-tuned DictaLM. 12.3B parameters in BF16
# (about 25 GB of weights), NVIDIA Open Model License, not gated, needs
# trust_remote_code (a hybrid Mamba/attention model).
LOCAL_LLM_MODEL = "dicta-il/DictaLM-3.0-Nemotron-12B-Instruct"
LOCAL_LLM_REVISION = "d08cd8264b74595dc38aa046b0ab9639240f6570"
# GPU memory the model needs (GB): weights plus about 20% for activations.
LOCAL_LLM_MEMORY_GB_FULL = 30
LOCAL_LLM_MEMORY_GB_4BIT = 9

# Output cap for the local LLM (tokens). It does not think before answering,
# so the plan's 400 applies here, unlike the Claude cap above.
LOCAL_LLM_MAX_NEW_TOKENS = 400

# --- B7: training ----------------------------------------------------------------

SEQ2SEQ_MODEL_NAME = "google/mt5-base"
# Commit hashes on the Hub, recorded 2026-11-21.
SEQ2SEQ_MODEL_REVISION = "2eb15465c5dd7f72a8f7984306ad05ebc3dd1e1f"
# The much smaller model used by rehearsal training.
REHEARSAL_SEQ2SEQ_MODEL_NAME = "google/mt5-small"
REHEARSAL_SEQ2SEQ_MODEL_REVISION = "73fb5dbe4756edadc8fbe8c769b0a109493acf7a"

# Longest source and target kept for training (tokens of the mT5 tokenizer).
# Longer pairs are dropped, never truncated. Set in D10 (2026-11-21) to the
# 99th percentile of the real training set (95 and 101 tokens), rounded up
# to a multiple of 8; about 1% of pairs are dropped.
MAX_SOURCE_TOKENS = 96
MAX_TARGET_TOKENS = 104
# Above this share of dropped pairs, loading prints a warning (fraction).
MAX_DROPPED_SHARE = 0.01

# Optimizer step size (AdamW). 3e-4 is a common starting point for mT5.
LEARNING_RATE = 3e-4
# Pairs per training step (count) on one GPU.
TRAIN_BATCH_SIZE = 16
# Passes over the training set at most (count); early stopping usually ends
# training sooner.
MAX_EPOCHS = 10
# Epochs without a lower dev loss before training stops (count).
EARLY_STOPPING_PATIENCE = 2

# Sanity run: pairs, epochs, and the highest final loss that counts as the
# model having learned them (cross-entropy per token).
SANITY_PAIRS = 100
SANITY_EPOCHS = 50
SANITY_MAX_LOSS = 0.5

# Training steps after which the total training time is projected (count).
TIME_PROJECTION_STEPS = 100

# Rehearsal training: pairs and optimizer steps (counts). Only proves the
# code path runs; the model learns nothing.
REHEARSAL_TRAIN_PAIRS = 20
REHEARSAL_TRAIN_STEPS = 2

# --- B8: evaluation ----------------------------------------------------------------

# Dev sources scored per checkpoint by gpu_3_pick_checkpoint.py (count).
CHECKPOINT_EVAL_SIZE = SIZES.checkpoint_eval_size
# Dev and test sources each system is run on in gpu_5_evaluate.py (count).
EVAL_SOURCES_PER_SPLIT = SIZES.eval_sources_per_split
# Dev sources the fallback is evaluated on (count).
FALLBACK_EVAL_SIZE = SIZES.fallback_eval_size
# Before/after pairs in reports/fallback_review.csv (count).
FALLBACK_REVIEW_SIZE = 50
# Test sources in the blind human rating sheet (count).
HUMAN_RATING_SOURCES = SIZES.human_rating_sources
# Real dev sources the fallback is tried on in D10 (count).
FALLBACK_CPU_SAMPLE_SIZE = 20
# Self-audit size in D9 (count).
SELF_AUDIT_SIZE = 100
# Added to RANDOM_SEED for the evaluation samples (integer offsets).
EVAL_SEED_OFFSET = 6
RATING_SEED_OFFSET = 7
SELF_AUDIT_SEED_OFFSET = 8

# Examples where systems disagree, in reports/SUMMARY.md (count).
SUMMARY_DISAGREEMENT_EXAMPLES = 10

# --- B9: GPU machine checks -----------------------------------------------------

# Disk one mT5-base checkpoint takes (GB): 580M parameters in fp32. The newest
# checkpoint also keeps the optimizer state, about twice as much again.
CHECKPOINT_GB = 2.3
OPTIMIZER_STATE_GB = 4.6
# Models downloaded on the GPU machine (GB): mT5-base, the analyzer, the masked
# language model and LaBSE; the local LLM separately.
MODEL_DOWNLOADS_GB = 7.0
LOCAL_LLM_DOWNLOAD_GB = 25.0
# Recommended GPU memory for training mT5-base at TRAIN_BATCH_SIZE with
# 128-token inputs (GB, an estimate; G3 confirms it).
TRAINING_GPU_MEMORY_GB = 16

# --- Learner rungs & anti-omission validation profiles -----------------------

BEGINNER_WHITELIST_SIZE = 2_500
NEWS_WHITELIST_SIZE = 5_000
BEGINNER_MAX_WORDS = 15
INTERMEDIATE_MAX_WORDS = 20
LIGHT_MAX_WORDS = 35
RUNG_NAMES = ("strict", "beginner", "intermediate", "light")
CASCADE_RUNG_NAMES = ("beginner", "intermediate", "light")

# Graded A1-C1 proficiency ladder (A2 targets ~1-yr uni Hebrew on politics/news).
A1_WHITELIST_SIZE = 1_000
A2_WHITELIST_SIZE = 2_000
B1_WHITELIST_SIZE = 4_000
B2_WHITELIST_SIZE = 7_500
C1_WHITELIST_SIZE = 12_000
A1_MAX_WORDS = 12
A2_MAX_WORDS = 16
B1_MAX_WORDS = 20
B2_MAX_WORDS = 30
C1_MAX_WORDS = 40
A1_C1_RUNG_NAMES = ("a1", "a2", "b1", "b2", "c1")
NEWS_TRAINING_LEVELS = ("a1", "a2", "b1", "b2")
CIRCUMLOCUTION_LEVEL_NAMES = ("a1", "a2", "b1", "b2", "c1")

# --- Track 2: open-weight Hebrew news simplification pipeline ----------------

NEWS_RAW_DIR = DATA_DIR / "news_raw"
NEWS_SOURCES_PATH = DATA_DIR / "news_sources.jsonl"
SUBTITLES_FREQ_PATH = DATA_DIR / "he_subtitles_50k.txt"
# Spoken (OpenSubtitles), news, and Wikipedia Zipf-log blend for learner ranks.
LEMMA_BLEND_WEIGHTS = (0.55, 0.25, 0.20)
NEWS_RAW_PAIRS_PATH = DATA_DIR / "news_raw_pairs.jsonl"
NEWS_C1_SOURCES_PATH = DATA_DIR / "news_c1_sources.jsonl"
NEWS_C1_RAW_PAIRS_PATH = DATA_DIR / "news_c1_raw_pairs.jsonl"
WIKTIONARY_XML_PATH = DATA_DIR / "hewiktionary-latest-pages-articles.xml.bz2"
WIKTIONARY_INDEX_PATH = DATA_DIR / "wiktionary_he.jsonl"
CIRC_WORD_SOURCES_PATH = DATA_DIR / "circ_word_sources.jsonl"
CIRC_WORD_RAW_PAIRS_PATH = DATA_DIR / "circ_word_raw_pairs.jsonl"
CIRC_UNPACK_SOURCES_PATH = DATA_DIR / "circ_unpack_sources.jsonl"
CIRC_UNPACK_RAW_PAIRS_PATH = DATA_DIR / "circ_unpack_raw_pairs.jsonl"
NEWS_DATASETS = ("biunlp/HeSum", "imvladikon/hebrew_news")
NEWS_STUDENT_MODEL = "dicta-il/DictaLM-3.0-1.7B-Instruct"
NEWS_STUDENT_OUTPUT_DIR = MODELS_DIR / "news_student"
NEWS_STUDENT_META_PATH = NEWS_STUDENT_OUTPUT_DIR / "model_meta.json"
NEWS_GGUF_DEFAULT_PATH = MODELS_DIR / "news_student" / "hebsimp-news-q4_k_m.gguf"
CIRCUMLOCUTION_GGUF_REPO = "dicta-il/dictalm2.0-instruct-GGUF"
CIRCUMLOCUTION_GGUF_FILENAME = "dictalm2.0-instruct.Q4_K_M.gguf"
CIRCUMLOCUTION_GGUF_DEFAULT_PATH = (
    MODELS_DIR / "circumlocution" / CIRCUMLOCUTION_GGUF_FILENAME
)
CIRCUMLOCUTION_MAX_NEW_TOKENS = 160
FACTUALITY_NLI_DIR = MODELS_DIR / "factuality_nli"
SERVE_CACHE_PATH = DATA_DIR / "serve_cache.sqlite"
HF_MODELS_REPO = "epshteinmatthew/hebrew-simplify"
