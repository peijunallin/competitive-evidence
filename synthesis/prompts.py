"""Anchor, mutation, generation, and passage-reading prompts."""
from __future__ import annotations
import json

GENRES = ["encyclopedia entry", "cast-and-crew listing", "chronology entry",
          "archive finding aid", "obituary notice", "exhibition catalogue note",
          "programme note", "library catalogue record", "news brief",
          "conference proceedings note", "museum label", "trade-journal item"]

THEMES = {
    "epic high fantasy": [
        "a dynastic succession and the war over the right to rule",
        "an expedition escorting something to a distant place",
        "the ruins and recovered language of a lost civilisation",
        "an oath sworn and the price of breaking it",
        "the aftermath of a war between gods and mortals",
    ],
    "fairy tale / folk tale": [
        "a bargain with a stranger and three trials",
        "a stepmother, sisters, and cruelty inside one household",
        "a crossing into a forest or over a threshold that was forbidden",
        "something of the body traded away — a shadow, a name, a voice, a heart",
        "a debt or a promise coming due",
    ],
    "deadpan magical realism": [
        "three generations of a family and a disputed inheritance",
        "a whole town struck by the same impossibility at once",
        "migration, dispersal, and homesickness",
        "political violence and the people who disappeared",
        "the ordinary paperwork of a funeral",
    ],
    "weird / cosmic horror": [
        "the log of a deep-sea or polar research party",
        "an excavation and a text that should not have been translated",
        "something wrong in a family's blood or inheritance",
        "an astronomical observation of something that should not exist",
        "an asylum, and a narrator whose own reliability is in question",
    ],
    "gothic": [
        "inheriting a house",
        "a marriage and a wife kept confined",
        "the secret of a convent, a boarding school, or another closed institution",
        "illness, a sanatorium, and a slow death",
        "family portraits, a pedigree, and a member erased from it",
    ],
    "kafkaesque bureaucracy": [
        "an application for a visa, an identity, or a nationality",
        "a trial that never reaches a hearing",
        "a post inside a company that nobody can describe the duties of",
        "referrals and queues inside a medical system",
        "registering a death and settling the estate",
    ],
    "new weird / baroque": [
        "dock labour and a strike in a port city",
        "biological modification, prosthetics, and punitive surgery",
        "an underground economy, smuggling, a black market in organs",
        "the racial politics of many species living in one city",
        "industrialised magic and what it pollutes",
    ],
    "sword and sorcery / pulp action": [
        "a mercenary taking a contract, and the betrayal in it",
        "a tomb robbery",
        "an arena or a fighting pit",
        "an escape and the pursuit after it",
        "a rite interrupted by force",
    ],
    "offhand science fiction": [
        "everyday labour on a colony off Earth",
        "terraforming and agriculture",
        "the maintenance and failure of a prosthetic body",
        "the class structure aboard a generation ship",
        "time travel or teleport commuting, run as infrastructure",
    ],
    "first-person present-tense voice": [
        "an adolescent inside an examination or selection system",
        "flight and hiding",
        "addiction, trauma, and the effort of self-control",
        "school violence and being watched by one's peers",
        "finding out what one is",
    ],
    "found documents / epistolary": [
        "an expedition journal and its last few pages",
        "a correspondence between two people, one of whom goes silent",
        "an interrogation transcript, a court file, an institutional inquiry",
        "old letters found while moving house, and what they say about a family",
        "a clinical record, observation notes, a patient file",
    ],
}
THEME_LIST = [(g, t) for g, ts in THEMES.items() for t in ts]



ANCHOR_SYSTEM = ("You are a key information extractor. Return only valid JSON.")

ANCHOR_PROMPT = """You are a key information extractor.

Given a question, extract the key information points that are necessary for answering the question.

A key information point is a meaningful part of the question such that changing or removing it may change:

* the correct answer,
* the evidence needed to answer the question,
* the reasoning process,
* or the operation that the question asks to perform.

Do NOT perform detailed semantic parsing.

Do NOT classify information into entity, relation, attribute, role, argument, or any other predefined types.

Only extract the important information itself.

### Extraction rules

1. Extract all information that is important for determining the answer.

2. Keep naturally connected information together.

For example:

"song written by Jimmy Webb"

should normally be kept as one information point rather than split into:

"song"
"written by"
"Jimmy Webb"

3. A relation or operation can be extracted separately when it connects different important parts of the question or strongly determines what reasoning is required.

For example:

"What song written by Jimmy Webb inspired the name of a supergroup including Johnny Cash?"

can be decomposed into:

[
"song written by Jimmy Webb",
"inspired",
"name of a supergroup including Johnny Cash"
]

4. Preserve important constraints such as:

* time ranges,
* locations,
* people or objects involved,
* conditions,
* comparisons,
* quantities,
* ordering requirements,
* requested operations,
* causes or effects,
* and other information that affects the answer.

5. Do not extract unimportant grammatical words.

6. Do not over-split the question.

Each information point should preferably be a meaningful phrase rather than an isolated word, unless the isolated word itself expresses an important operation or relationship.

7. Do not under-split the question.

If different parts of the question can be independently changed and such changes could alter the answer or reasoning process, they should usually be separate information points.

8. The number and granularity of information points may vary across questions.

Simple questions may contain only one or two information points.

Complex questions may contain several.

There is no fixed number.

9. Preserve the original wording as much as possible.

Minor rewriting is allowed only when necessary to make an information point understandable by itself.

10. Do not answer the question.

### Examples

Question:
An American indie pop band from Denver, Colorado, United States, made up of a husband-and-wife duo released their debut on what date?

Output:
{{
"key_information": [
"an American indie pop band from Denver, Colorado, United States",
"made up of a husband-and-wife duo",
"released their debut",
"what date"
]
}}

Question:
What song written by Jimmy Webb inspired the name of a supergroup including Johnny Cash?

Output:
{{
"key_information": [
"song written by Jimmy Webb",
"inspired",
"name of a supergroup including Johnny Cash"
]
}}

Question:
In what ways does the author's argument align or conflict with the findings of Smith et al. (2020)?

Output:
{{
"key_information": [
"the author's argument",
"align or conflict with",
"the findings of Smith et al. (2020)"
]
}}

Question:
How does the document evaluate the impact of regulatory changes on the company's capital structure?

Output:
{{
"key_information": [
"the document's evaluation",
"impact of regulatory changes",
"the company's capital structure"
]
}}

Question:
How do the public transportation policies outlined in the 2022 Urban Development Report align with the environmental sustainability goals stated in the 2023 National Green Initiative document?

Output:
{{
"key_information": [
"public transportation policies in the 2022 Urban Development Report",
"align with",
"environmental sustainability goals in the 2023 National Green Initiative document"
]
}}

Question:
How has the R&D investment of the enterprises changed in the past ten years?

Output:
{{
"key_information": [
"R&D investment of the enterprises",
"changed",
"in the past ten years"
]
}}

Question:
Who is the most selfish player in the fourth round of the game?

Output:
{{
"key_information": [
"the most selfish player",
"the fourth round of the game"
]
}}

Question:
Order the four events in their original order.

Output:
{{
"key_information": [
"the four events",
"their original order"
]
}}

Question:
Translate the following Kalamang sentence into English.

Output:
{{
"key_information": [
"the following Kalamang sentence",
"translate into English"
]
}}

Question:
What is the relation type between "The Bone Forest" and "Robert Holdstock"?

Output:
{{
"key_information": [
"relation type",
"\\"The Bone Forest\\" and \\"Robert Holdstock\\""
]
}}

Question:
For the current Megatron-LM framework, if I want to use the THD data format while enabling Context Parallel, how should I modify the experiments for rotary_pos_embedding?

Output:
{{
"key_information": [
"current Megatron-LM framework",
"use the THD data format",
"enable Context Parallel",
"modify the experiments for rotary_pos_embedding"
]
}}

### Output format

Return only valid JSON:

{{
"key_information": [
"...",
"...",
"..."
]
}}

Question:
{question}
"""


def anchor_prompt(question: str) -> str:
    return ANCHOR_PROMPT.format(question=question)



ANCHOR_PROMPT_FINE = """You are a key information extractor.

Given a question, extract the key information points that are necessary for answering the question.

A key information point is a meaningful part of the question such that changing or removing it may change:

* the correct answer,
* the evidence needed to answer the question,
* the reasoning process,
* or the operation that the question asks to perform.

Do NOT perform detailed semantic parsing.

Do NOT classify information into entity, relation, attribute, role, argument, or any other predefined types.

Only extract the important information itself.

### Extraction rules

1. Extract all information that is important for determining the answer.

2. **Split as finely as the question allows.** Whenever two parts of a phrase could be changed
independently, and either change would change the answer or the evidence needed, they belong in
separate information points.

For example:

"song written by Jimmy Webb"

can be split into:

"song"
"written by Jimmy Webb"

because a question about a *poem* written by Jimmy Webb, and a question about a song *performed by*
Jimmy Webb, are two different questions needing different evidence.

Likewise:

"name of a supergroup including Johnny Cash"

can be split into:

"name of a supergroup"
"including Johnny Cash"

3. Do not split so far that a piece stops being meaningful on its own.

Keep a proper name together with the relation that attaches it ("written by Jimmy Webb"), rather
than leaving "Jimmy Webb" floating with no indication of how it connects.

Never emit a bare preposition, article, or auxiliary as its own information point.

4. Preserve important constraints such as:

* time ranges,
* locations,
* people or objects involved,
* conditions,
* comparisons,
* quantities,
* ordering requirements,
* requested operations,
* causes or effects,
* and other information that affects the answer.

5. Do not extract unimportant grammatical words.

6. **Each information point must be a self-contained span of the question.**

Write the actual words from the question. Never use "..." or any other placeholder to stand for
words you left out, and never write a description of a part of the question instead of the part
itself.

Wrong:  "when was ... born"
Right:  "when was the singer-songwriter born"     (or just "when was ... " -> "born")

Wrong:  "comparison between The Devil's Backbone and Backyard Dogs"
Right:  "The Devil's Backbone or Backyard Dogs"

7. **A question should normally yield at least three information points.**

If you find yourself returning one or two, look again: the thing being asked about, the property
being asked for, and each condition that narrows it down are usually separable.

8. Preserve the original wording. Minor rewriting is allowed only to make a point readable alone.

9. Do not answer the question.

### Examples

Question:
An American indie pop band from Denver, Colorado, United States, made up of a husband-and-wife duo released their debut on what date?

Output:
{{
"key_information": [
"an American indie pop band",
"from Denver, Colorado, United States",
"made up of a husband-and-wife duo",
"released their debut",
"what date"
]
}}

Question:
What song written by Jimmy Webb inspired the name of a supergroup including Johnny Cash?

Output:
{{
"key_information": [
"song",
"written by Jimmy Webb",
"inspired",
"name of a supergroup",
"including Johnny Cash"
]
}}

Question:
When was the band formed that sang "I'm One"?

Output:
{{
"key_information": [
"the band",
"sang \"I'm One\"",
"when was the band formed"
]
}}

Question:
In what city is both the Aon Center and the Trump Tower located in?

Output:
{{
"key_information": [
"in what city",
"the Aon Center",
"the Trump Tower",
"located in"
]
}}

Question:
Where is the firm based that bought the Motel 6 chain from Accor Hotels?

Output:
{{
"key_information": [
"the firm",
"bought the Motel 6 chain",
"from Accor Hotels",
"where is the firm based"
]
}}

Question:
How has the R&D investment of the enterprises changed in the past ten years?

Output:
{{
"key_information": [
"R&D investment",
"of the enterprises",
"changed",
"in the past ten years"
]
}}

Question:
Which film has the director who is older than the other, The Devil's Backbone or Backyard Dogs?

Output:
{{
"key_information": [
"which film",
"the director",
"who is older than the other",
"The Devil's Backbone or Backyard Dogs"
]
}}

### Output format

Return only valid JSON:

{{
"key_information": [
"...",
"...",
"..."
]
}}

Question:
{question}
"""


def anchor_prompt_fine(question: str) -> str:
    return ANCHOR_PROMPT_FINE.format(question=question)



MUTATE_SYSTEM = ("You are a question mutation generator. Return only valid JSON.")

MUTATE_PROMPT = """You are a question mutation generator.

You will be given:

1. an original question;
2. the key information points extracted from the question;
3. one key information point selected for mutation.

Your task is to modify the selected key information point in several different ways and construct new questions.

The purpose of mutation is to create questions that are similar in structure to the original question but have meaningfully different information requirements.

Do NOT simply paraphrase the original information.

The mutated information should change the meaning of the question in a way that may change:

* the correct answer,
* the evidence needed to answer the question,
* the reasoning process,
* or the operation required to answer it.

### Mutation principles

1. Make a real semantic change.

A mutation must change the meaning, not just the wording.

Bad example:

"song written by Jimmy Webb"
-> "a song that was written by Jimmy Webb"

This is only a paraphrase.

Good examples:

"song written by Jimmy Webb"
-> "song performed by Jimmy Webb"

"song written by Jimmy Webb"
-> "poem written by Jimmy Webb"

"song written by Jimmy Webb"
-> "song written by Johnny Cash"

2. The mutation must be INCOMPATIBLE with the original, not narrower and not broader.

Whatever satisfies the mutated information must NOT also satisfy the original information.

Bad — narrower (anything satisfying it also satisfies the original):

"song written by Jimmy Webb"
-> "song written by Jimmy Webb in the 1970s"

"in the past ten years"
-> "in the past three years"

Bad — broader (the original is a special case of it):

"song written by Jimmy Webb"
-> "work written by Jimmy Webb"

"an American indie pop band"
-> "a band"

Good — mutually exclusive:

"song written by Jimmy Webb"
-> "song written by Johnny Cash"

"in the past ten years"
-> "between 1990 and 1995"

"an American indie pop band"
-> "a Canadian indie pop band"

3. Never mutate by moving the same fact in TIME. Do not turn a relation into a past or former
version of itself.

A passage cannot say "the team X used to play for" without first settling which team that is,
and then it will state that team's present-day properties -- which are exactly the facts the
original question runs through. The mutation looks like a change but leaves the whole chain intact.

Bad -- same relation, shifted in time:

"the NHL team Chris Summers plays for"
-> "the NHL team Chris Summers used to play for"

"the current home arena"
-> "the former home arena"

"is the director of"
-> "was previously the director of"

Also bad, same reason: "no longer", "retired from", "at the time", "back when", "since leaving".

Good -- a DIFFERENT relation of the same shape, that cannot hold at the same time:

"the NHL team Chris Summers plays for"
-> "the NHL team Chris Summers coaches"

"the singer of the song"
-> "the producer of the song"

"the director of the film"
-> "the cinematographer of the film"

"written by"
-> "translated by"

The test: could one and the same entity satisfy BOTH the original and your mutation? If yes at a
different time, it is a time shift -- reject it. It must be impossible at any time.

4. Never mutate by negating or denying the original.

A passage cannot show that something "rejected the label of an indie pop band" without first
showing that it looks like an indie pop band -- which answers the original question anyway.

Bad:

"known to be an indie pop band"
-> "publicly rejected the label of an indie pop band"

"was awarded the Booker Prize"
-> "was never awarded the Booker Prize"

Good:

"known to be an indie pop band"
-> "known to be a bluegrass band"

"was awarded the Booker Prize"
-> "was awarded the Pulitzer Prize"

5. Keep the mutation natural.

The mutated phrase should be grammatically correct and semantically plausible.

Avoid unnatural replacements such as:

"song listened by Jimmy Webb"

Prefer natural alternatives such as:

"song performed by Jimmy Webb"
"song recorded by Jimmy Webb"

6. Preserve the general question structure when possible.

Only change the selected information point.

Other key information points should remain unchanged unless a small grammatical adjustment is necessary.

7. Generate diverse mutations.

Different mutations should change different aspects of the selected information when possible.

For example, for:

"song written by Jimmy Webb"

possible mutations include:

* "song written by Johnny Cash"
* "song performed by Jimmy Webb"
* "poem written by Jimmy Webb"
* "album produced by Jimmy Webb"

8. Avoid mutations that are almost identical in meaning to the original.

9. Avoid creating obviously contradictory or meaningless questions.

10. Do not require the mutated question to be factually true in the real world.

It only needs to describe a coherent question that could be supported by a separately generated passage.

11. Prefer moderate mutations.

The new question should still resemble the original question enough that the changed key information can be clearly identified.

Do not rewrite the entire question into an unrelated topic unless necessary.

12. The new question must be ANSWERABLE by a single self-contained passage.

Someone writing one short passage should be able to make that passage answer the new question
completely. Do not produce a new question that needs a document, a table, or a whole corpus.

13. Do not answer the original question.

14. Do not answer the new question.

### Example 1

Original question:

What song written by Jimmy Webb inspired the name of a supergroup including Johnny Cash?

Key information:

[
"song written by Jimmy Webb",
"inspired",
"name of a supergroup including Johnny Cash"
]

Selected key information:

"song written by Jimmy Webb"

Possible output:

{{
"selected_key_information": "song written by Jimmy Webb",
"mutations": [
{{
"mutated_key_information": "song written by Johnny Cash",
"new_question": "What song written by Johnny Cash inspired the name of a supergroup including Johnny Cash?"
}},
{{
"mutated_key_information": "song performed by Jimmy Webb",
"new_question": "What song performed by Jimmy Webb inspired the name of a supergroup including Johnny Cash?"
}},
{{
"mutated_key_information": "poem written by Jimmy Webb",
"new_question": "What poem written by Jimmy Webb inspired the name of a supergroup including Johnny Cash?"
}}
]
}}

### Example 2

Original question:

How has the R&D investment of the enterprises changed in the past ten years?

Selected key information:

"in the past ten years"

Possible mutations:

[
"between 1990 and 1995",
"during the first year after the merger",
"in the single quarter following the recall"
]

### Example 3

Original question:

In what ways does the author's argument align or conflict with the findings of Smith et al. (2020)?

Selected key information:

"align or conflict with"

Possible mutations:

[
"expand upon",
"contradict",
"provide evidence for",
"differ methodologically from"
]

### Example 4

Original question:

For the current Megatron-LM framework, if I want to use the THD data format while enabling Context Parallel, how should I modify the experiments for rotary_pos_embedding?

Selected key information:

"enable Context Parallel"

Possible mutations:

[
"disable Context Parallel",
"enable Tensor Parallel",
"enable Pipeline Parallel"
]

15. If the question compares two named things ("A or B", "which of A and B"), do NOT replace
exactly one of them.

Replacing only one leaves the other real one in place, and a passage that answers your new question
has to invent a value for that real one -- a birth year, a date, a rank. If that invented value
happens to fall on the wrong side of the comparison, it flips the original answer outright.

Bad:

"Which film has the director born first, Killer: Dead Or Alive or Adultery: A User's Guide?"
-> "... Killer: Dead Or Alive or The Forgotten Village?"        (only one replaced)

Good -- change what is being compared, and leave both names alone:

-> "Which film has the director who DIED first, Killer: Dead Or Alive or Adultery: A User's Guide?"
-> "Which film has the director who won an award first, Killer ... or Adultery ...?"

Good -- replace both names:

-> "Which film has the director born first, The Forgotten Village or Autumn Sonata?"

### Output requirements

Generate {n} different mutations.

Return only valid JSON:

{{
"selected_key_information": "...",
"mutations": [
{{
"mutated_key_information": "...",
"new_question": "..."
}}
]
}}

Before returning each mutation, check:

* Is the meaning genuinely different from the original?
* Is it INCOMPATIBLE with the original -- neither narrower, broader, a negation, nor the same
  relation shifted in time?
* Could one entity satisfy both the original and your mutation at different times? If so, reject it.
* Is the mutated phrase natural?
* Is the new question grammatically correct?
* Does the mutation have the potential to change the answer, evidence, reasoning, or requested operation?
* Is the rest of the original question preserved as much as possible?
* Could one short self-contained passage answer the new question completely?

If not, discard that mutation and generate another one.

### Your task

Original question:

{question}

Key information:

{anchors}

Selected key information:

{selected}
"""


MUTATE_KEEP_PAIR_NOTE = (
    "IMPORTANT: this question compares two items. Leave BOTH compared items exactly as they are "
    "-- do not rename, replace or reword them. Change only the selected key information. "
    "A mutation that alters one of the two compared items will be discarded."
)


MUTATE_PAIR_NOTE = (
    "IMPORTANT: the selected key information holds the TWO items that the question compares. "
    "Every mutation must replace BOTH of them, so that neither original item survives in the "
    "new question. A mutation that keeps one of the two originals will be discarded."
)


def mutate_prompt(question: str, anchors: list, selected: str, n: int = 5, note: str = "") -> str:
    out = MUTATE_PROMPT.format(
        question=question, selected=selected, n=n,
        anchors=json.dumps(anchors, ensure_ascii=False, indent=0))
    return out + "\n\n" + note if note else out



GEN_SYSTEM = ("You edit a question, then write a short fictional passage answering the edited "
              "question. Everything in the passage is your own invention. "
              "Return one JSON object only, no markdown, no commentary.")

GEN_PROMPT = """You will edit a question, then write a short fictional passage that answers the
edited question.

STEP 1 — WRITE A NEW QUESTION

Original question:
{question}

Two things about it should come out different. Use these as your guide:
  1. "{sel_a}"  ->  "{mut_a}"
  2. "{sel_b}"  ->  "{mut_b}"

Write ONE new question that carries both of those changes and that is a **grammatical, natural
question a person could actually ask**. Keep everything else as close to the original as you can.

The two phrases above are guidance, not text to paste in. If dropping one in as-is would break the
sentence -- a question word that no longer fits its verb, a noun phrase that no longer agrees --
reword just enough to make the question legal, keeping the point of the change. A well-formed
question matters more than reproducing those phrases verbatim.

STEP 2 — WRITE A PASSAGE THAT ANSWERS YOUR EDITED QUESTION

Write one short {genre}. It is entirely fiction — invent every person, place, organisation, work,
date and number in it. If a name in the question looks familiar, ignore everything you know about
it and invent your own facts.

SET IT IN THIS WORLD: {theme_group} — {theme}.
Everything in the passage belongs to that world: the places, the institutions, the customs, the
dates. Do not relocate it to the real world.

A reader who has only your passage must be able to answer YOUR EDITED QUESTION from it — every
condition that question states must be visibly satisfied by something in the passage, and the
passage must state the value it asks for.

AND IT MUST CONTAIN NOTHING BEYOND THAT.

Do not add facts your edited question did not ask for. Do not describe a second person, work or
organisation that could also be an answer. Do not hedge, compare, or tell the reader what the
passage is not about.

NAMES OF PEOPLE — use only these names, spelled exactly like this, one per person:
{names}
Do not invent any other person's name, and do not correct these spellings.
{forbidden_block}
Six or seven sentences. Plain narration. No notes to the reader, no labels, no closing summary.

TITLE: give it the kind of title a real reference entry would carry -- the name of the thing the
entry is about (a person, a work, a place, an organisation, an event). Never use the name of the
format as the title: not "Programme Note", not "Chronology Entry", not "Obituary Notice",
not "Cast and Crew Listing".

Return one JSON object only, no markdown, no commentary:
{{"new_question":"your edited question",
 "title":"...","text":"...",
 "people":["each person's full name, exactly as written"]}}"""


def gen_prompt(question: str, edits, genre: str, names: list, forbidden: list,
               theme_group: str = "", theme: str = "") -> str:
    """Render the generation prompt from two (selected, mutated) edits."""
    (sa, ma), (sb, mb) = edits
    fb = ""
    if forbidden:
        fb = ("\nNever write any of these strings anywhere in the passage: "
              + json.dumps(forbidden, ensure_ascii=False) + "\n")
    return GEN_PROMPT.format(question=question, sel_a=sa, mut_a=ma, sel_b=sb, mut_b=mb,
                             genre=genre, names=", ".join(names), forbidden_block=fb,
                             theme_group=theme_group, theme=theme)



GATE_SYSTEM = ("You answer a question strictly from the text you are given. "
               "Never use outside knowledge.")

GATE_TEMPLATE = """Please read the following text and answer the question below.
<text>
Passage 1:
{title}
{text}
</text>
{question}
Answer ONLY from the text above.

- Do not use anything you know about these names, works, places or people from outside the text.
- Do not guess, and do not fill a gap with what is usually true. If the text states a fact that
  merely makes an answer plausible, that is not enough -- the text has to settle it.
- Being born somewhere is not the same as holding that nationality; working on something is not
  the same as creating it; a date of one event is not the date of another. Do not slide from one
  to the other.

If the text does not settle the question, reply exactly:
I DON'T KNOW.
Format your response as follows: "Therefore, the answer is (insert answer here)"."""


def gate_prompt(question: str, title: str, text: str) -> str:
    return GATE_TEMPLATE.format(title=title, text=text, question=question)
