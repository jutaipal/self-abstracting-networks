# Mission: Reasoning-Error-Blocked Discoveries (F46, F43, F06, F34, F44, F45, F47)

## Verbatim User Prompts

**Prompt 1:**
> Can you think how to transform interpretable math models to graphs and back with it? remember noise, and finite structure of real world things. do not stop because Gödel or Turing or someone says so

**Prompt 2:**
> so hypersphere subtraction!

**Prompt 3:**
> OK, go on please

**Prompt 4:**
> are these discoveries hidden behind Turing and Gödel, or trivial? I want to find something that is blocked by reasoning errors (see reasoning helper). If not, lets still keep going

## Scientific Objective
Audit our prior `HSS-GraphLang` benchmarks honestly (distinguishing clean architectural verifications from genuinely reasoning-blocked discoveries), and construct three non-trivial benchmarks directly grounded in `san/advisers/reasoning_helper.py` where naive learners, standard neural nets, and post-transform heuristics collapse completely due to **reasoning errors** (NOT Turing/Gödel walls and NOT Information Walls, `F43`):
1. **Challenge 1 (`F46`):** Unremoved high-$d$ background hypersphere before nonlinear graph/math transforms (`d = 32..256`).
2. **Challenge 2 (`F06 + F34 + F45`):** Hidden rare-regime Mechanism C with strictly zero marginal signal ("Formal Fog") hidden behind high bulk $R^2$.
3. **Challenge 3 (`F44 + F47`):** Heavy-tailed Student-$t$ finite-regime conservation PDE discovery + 50/50 maximum-entropy active query bandwidth on sparse 4% support.

All core obstructions are formally proved in Lean 4.16.0 (`proofs/ReasoningObstructions.lean`, 8 theorems, `0 sorry`).
