# CNN scaling controls, the staircase trap, homology leakage, opening-paragraph wording and the PFM-initialised CNN

Archive ID: `2026-12-17-cnn-scaling-trap-leakage` (local identifier, not an original chat ID).

- Session: 17 December 2026 20:26 to 18 December 2026 14:15, Europe/London.
- Assistant: Claude, Opus 5.5 and Opus 5 (the model was switched during the session).
- Original title, ID and URL unavailable. Descriptive title assigned for indexing.
- 43 user messages, retained in order. 37 carry times taken from the session's own message headers; the rest are null rather than inferred. Transcribed from the live conversation, not from an account export. Assistant and tool output and attachment bytes are not included.
- Prompts 16 to 29 are successive drafts of the repository's opening paragraph, retained in full because that wording is the user's own contribution.

Work produced in this session: `mr001-cnn-scaling` (extended training, learning curve, compute accounting, failure diagnostics, MR-TRAP staircase benchmark, homology-leakage stratification), `readme-scope-update` (claims scoped to sample size) and `pfm-cnn-hybrid` (motifscan motifs inside a CNN first layer, on STARR-seq promoters).

[Machine-readable prompts](prompts.json)

## 01 — 2026-12-17 20:26

```text
can you review my repo to summarise main findings and suggest future directions
https://github.com/jutaipal/self-abstracting-networks
```

## 02 — 2026-12-17 20:29

```text
can you run the CNN for longer, chatgpt does not have the compute?
```

## 03 — 2026-12-17 20:48

```text
so is the repo correct, that the self-abstracting or features first adds value?
```

## 04 — 2026-12-17 20:49

```text
how to prove or falsify it? it seems like it must add value as that is what humans do, could it be that it adds value in decreasing the number of computations? neurons are slow
```

## 05 — 2026-12-17 20:54

```text
OK, will do. Any other ideas? Chatgpt seems to think that attention and CNN overfit, and the self-abstracting does less
```

## 06 — 2026-12-17 20:55

```text
OK
```

## 07 — time unknown

```text
can you commit these, and record also number of computations to reach a set point?
```

## 08 — time unknown

```text
yes
```

## 09 — time unknown

```text
yes
```

## 10 — time unknown

```text
yes, we need to rewrite at some point. But can you find why conventional CNN approaches overfit and fail to find weak features, if they are in principle capable of finding them? there must be cases where they do get lost in more complicated tasks, we should be able to create a trap for holistic learning if fog is not enough
```

## 11 — time unknown

```text
is it more likely about data leakage, like suggested here? https://www.biorxiv.org/content/10.1101/2025.01.22.634321v2
if you add data leakage, will the features first or self-abstracting do better? or will they also fail to capture real features and overfit badly to the leaked data?
```

## 12 — 2026-12-18 08:49

```text
commit please, and check the header text I wrote also
```

## 13 — 2026-12-18 08:53

```text
OK, make these changes. Is my writeup OK in the beginning? Also load the prompts from this chat to "prompts" branch
```

## 14 — 2026-12-18 08:59

```text
I think human written text has typos, if I fix it to AI then it looks I did not even write that...
```

## 15 — 2026-12-18 09:04

```text
I fixed something by re-reading it, is the "holistic" the right word, or what is the technical term for the learning where algorithm and parameters are learned by graph without any order? so pure graph with objective function.
```

## 16 — 2026-12-18 09:07

```text
is this OK? This repo is an attempt to use AI to design better models that use "feature first" learning (close to the scientific approach used by humans), or "self-abstraction", and intermediate between "feature first" and holistic "end-to-end" learning used by AI which learns the features either during training or later. In other words, the "feature first" is the human approach which separates algorithm and data, whereas the end-to-end approach treats both as weights in a graph. Self-abstraction is an intermediate that imposes order to the learning path.
```

## 17 — 2026-12-18 09:09

```text
no, it separates algorithm (addition) from the parameters (numbers). and biophysics models have defined algorithm, and data is entirely separate. that is my meaning.
```

## 18 — 2026-12-18 09:11

```text
formally, AI still has algorithm and data, but these are mixed in the graph. Features are the data for the model (algorithm) that is generated. is that correct? or is the structure of the features still part of the algo (I guess yes)
```

## 19 — 2026-12-18 09:13

```text
OK, but in computer code, instructions and data have similar meaning, where the instructions are the algo and the data is the values
```

## 20 — 2026-12-18 09:15

```text
but what intermediate is the "self abstraction" in this frame. the current sentences read 
In other words, the "features first" is the human approach which separates algorithm and parameters, whereas the end-to-end approach treats both as weights in a graph. Self-abstraction is an intermediate that imposes order to the learning path.
```

## 21 — 2026-12-18 09:17

```text
In other words, the "features first" is the human approach which separates algorithm and parameters, whereas the holistic "end-to-end" approach treats both as weights in a graph. Self-abstraction is an intermediate form, analogous to self-modifying code that imposes order to the learning path.
```

## 22 — 2026-12-18 09:20

```text
In other words, the "features first" is the human approach which separates algorithm and parameters, whereas the holistic "end-to-end" approach treats both as weights in a graph. Self-abstraction is an intermediate form, analogous to self-modifying code that only modifies algorithm, imposing order on the learning path.
```

## 23 — 2026-12-18 09:24

```text
In other words, the "feature first" is the human approach which separates algorithm and parameters, whereas the holistic "end-to-end" approach treats both as weights in a graph. Self-abstraction is an intermediate form that imposes order on the learning path, effectively being a self-modifying code that modifies the algorithm but fits the data. 
I think the self modifying code is the self-abstractor, not just analogous?
```

## 24 — 2026-12-18 09:27

```text
how do I add the metaprogram with one word?
```

## 25 — 2026-12-18 09:27

```text
effectively supervising a self-modifying... would be clearer but does it have the same meaning
```

## 26 — 2026-12-18 09:29

```text
OK now?
The main current limitation of AI is lack of suitable data, but some architectural design choices and theoretical basis of the models used causes inefficient use of the available data, leading to the requirement of more data than what is information-theoretically needed for learning, and overfitting instead of learning rare features. This repo is an attempt to use AI to design better models that use "feature first" learning (close to the scientific approach used by humans), or "self-abstraction", and intermediate between "feature first" and holistic "end-to-end" learning used by AI which learns the features either during training or later. In other words, the "feature first" is the human approach which separates algorithm and parameters, whereas the holistic "end-to-end" approach treats both as weights in a graph. Self-abstraction is an intermediate form that imposes order on the learning path: effectively a metaprogram that modifies the algorithm but fits the data. 
The repo contains "mechanism aware" benchmarks, code and math that is formalised. My contribution here is entirely conceptual and based on our experience in sequence modelling and feature extraction. The CS and math skills of the consumer level Claude and ChatGPT models used here greatly exceed mine. This paragraph, and the prompts are the only text or code in this repo that are written by me.
```

## 27 — 2026-12-18 09:31

```text
but now it lost the point that self-abstraction can act during training or on the graph?
```

## 28 — 2026-12-18 09:33

```text
Self-abstraction is an intermediate form that self-abstracts the trained model and/or imposes order on the learning path: effectively a metaprogram that modifies the algorithm but fits the data.
```

## 29 — 2026-12-18 09:36

```text
still lost, the end to end also identifies features during training, but self-abstraction reorganises them or focuse more on them or crystallises them or something. What is the key difference?
Self-abstraction is an intermediate form that focuses on the features (rewrites the representation) during and/or after training: effectively a metaprogram that modifies the algorithm but fits the data.
```

## 30 — 2026-12-18 09:38

```text
so kind of mixer that tries to find the general from particular?
```

## 31 — 2026-12-18 09:39

```text
but is it really intermediate form, or just end to end?
```

## 32 — 2026-12-18 09:41

```text
but it is intermediate in the sense that it gets the features faster? [followed by the full opening paragraph, as revised at this point]
```

## 33 — 2026-12-18 09:45

```text
should I make the repo public?
```

## 34 — 2026-12-18 09:51

```text
so it could be useful?
```

## 35 — 2026-12-18 09:53

```text
[attached clutter_1.ipynb] I have model that uses fixed PWMs and free filters,should we rework and add that? Earlier tests suggested that it works better than CNN
```

## 36 — 2026-12-18 09:55

```text
[attached pfm-based_classifier__8_.ipynb]
```

## 37 — time unknown

```text
can you rework these and retest?
```

## 38 — 2026-12-18 09:59

```text
can you use motifscan instead
```

## 39 — 2026-12-18 11:17

```text
are they still running?
```

## 40 — 2026-12-18 13:01

```text
but fixed filters + free ones? did you try that?
```

## 41 — 2026-12-18 13:02

```text
make a fair comparison please
```

## 42 — 2026-12-18 14:15

```text
can you commit? and include compute values as well
```

## 43 — 2026-12-18 14:15

```text
OK
```
