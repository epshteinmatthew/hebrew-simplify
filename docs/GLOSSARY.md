# Glossary

Terms used in the code, defined for a reader with no linguistics
background. Modules link here instead of re-explaining.

**Token.** One whitespace-separated word as written, including any prefix
letters attached to it. Punctuation marks are separate tokens.

**Prefix.** In Hebrew, short words such as "the", "and", "in", "to", "from"
and "that" are written as a single letter glued to the front of the next
word. So one written token can be two or three words. The analyzer splits
them off (the `seg` field) and lists their types (`morph.prefixes`, e.g.
`DET` for "the", `ADP` for "in/to/from", `CCONJ` for "and", `SCONJ` for
"that").

**Lemma.** The dictionary form of a word: the form you would look up.
"Children" and "child" share the lemma "child"; "went" has the lemma "go".
The whitelist is a list of lemmas, so all forms of an allowed word are
allowed. In the analyzer's raw output it is the `lex` field.

**Part of speech (POS).** The word's grammatical category, written as a
[Universal Dependencies](https://universaldependencies.org/u/pos/) tag:
`NOUN`, `VERB`, `ADJ` (adjective), `ADV` (adverb), `PROPN` (proper noun),
`ADP` (preposition), `PRON` (pronoun), `CCONJ`/`SCONJ` (conjunctions),
`DET` (determiner), `NUM` (number), `PUNCT` (punctuation).

**Content word.** A word that carries meaning on its own: a noun, verb,
adjective or adverb. These are the words a learner may not know, so only
they are checked against the whitelist.

**Function word.** A word that mainly does grammar: prepositions, pronouns,
conjunctions, determiners. There are few of them and every learner knows
them, so they are never checked against the whitelist.

**Proper noun.** A name of a specific person, place or organization. Names
cannot be simplified, so they are exempt from the whitelist and must be
kept in the output.

**Morphological features.** Grammatical properties of a word form, such as
gender (`Masc`/`Fem`), number (`Sing`/`Plur`), person (`1`/`2`/`3`) and
tense (`Past`, ...). The `morph.feats` field.

**Construct chain (smichut).** Hebrew's way of saying "X of Y" by putting
two nouns side by side, with the first noun often changing form ("the
government of Israel" is literally "government-of Israel"). Long chains of
three or more nouns are hard for learners. The simpler alternative uses the
separate word `shel` ("of").

**Niqqud.** The optional dots and dashes written under and over Hebrew
letters to mark vowels. Everyday Hebrew is written without them, so the
pipeline removes them before comparing texts and asks the model not to
produce them.

**Whitelist.** A list of frequent content-word lemmas (`data/whitelist.txt`, 3,000 default Track 1 lemmas, or 1,000–12,000 ranked lemmas across the `A1`–`N1` learner profiles). A simple sentence uses only content words on it (names excepted).

**Hard word.** A content word in a sentence whose lemma is not on the
whitelist, and which is not a name. The fallback tries to replace these;
`needs_simplifying` is true for a sentence with at least one (or one
longer than 20 words).

**Length bucket.** One of three ranges of sentence length in words (8–15,
16–25, 26–40). Sources are collected evenly from each, and results are
reported per bucket, because long sentences are much harder.

**Agreement.** Hebrew adjectives and verbs change form to match the
gender, number and person of the noun they go with. Replacing a word with
one of a different gender or number breaks this, which is why the
fallback requires the same features.

**Masked language model.** A model trained to guess a hidden word from the
words around it (`dicta-il/dictabert`). The fallback hides a hard word
and asks it for likely words in that spot.

**LaBSE similarity.** A number from -1 to 1 saying how close in meaning
two sentences are, computed by the `sentence-transformers/LaBSE` model.
The validator requires at least 0.75 between a source and its rewrite.

**Validator.** The set of checks (`validator.py`) that decides whether a
rewrite is acceptable: Hebrew, changed, only whitelisted words, short
sentences, every number and name kept, and similar in meaning.

**Decision ladder.** The policy of the final simplifier
(`simplifier.py`): try the model's candidates, then the fallback, and
return the first output the validator accepts, or the original.

**Beam search.** A way for a sequence-to-sequence model to produce several
likely outputs at once, keeping the best few partial outputs at every
step. It is deterministic: the same input gives the same outputs.

**Checkpoint.** A saved copy of the model during training (one per epoch
here). The best one is chosen by validator pass rate, not by loss.

**SARI.** A standard simplification score (0–100) that compares the
output with the source and a hand-written reference, rewarding words
correctly kept, added and deleted. It needs the hand-written gold set.
