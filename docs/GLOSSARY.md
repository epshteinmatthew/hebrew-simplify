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
