# Round three · Lexical diversity in a fixed token budget

A vocabulary contains multiple spellings of the same word. A top-ten list can spend several slots on one word or on punctuation. Can it surface more useful concepts without modifying the activation or the model scores? Test an order-preserving vocabulary cleanup, a class of approach discussed in the [challenge rules](https://ndif.us/looped-lens-challenge/). This is an independent implementation of a general technique.

## Plan before scoring

Use the plain logit lens at the ten starter visits. Build a deterministic table solely from the pinned public tokenizer. Exclude control tokens, broken Unicode fragments and tokens with no letters or digits. Collapse variants using Unicode case folding and trimming at both ends. Keep the first occurrence in descending score order. Start with the original torch top ten to preserve tie order, refill from the top 128, and use a complete ranking if necessary. Return exactly ten IDs. No prompt, option or reference data enter the cleanup rule. It may discard useful punctuation, symbols and partial tokens. The effect on open-ended judging is unknown.

Reserve the remaining eligible test items of math_two (cap 80), math_steps, mind and typo, and add a new public family, math_two_sd (cap 80). Use the same eligibility and hash order as [round two](ROUND2.md), excluding every earlier example, including the reference rows. Four families share templates with earlier experiments. The fifth family can also share arithmetic structure. Only exact text and ID separation is guaranteed.

Score plain and cleaned readouts with the local string matcher. Compute paired counts, a stratified 95% bootstrap interval and leave-one-family-out deltas as in round two. Record any loss as well as gains. Report by family, with equal family weight as primary. Require the lower interval bound to exceed zero for a positive claim on this set. No tuning on these outcomes. Run the ten known practice cases separately as a compatibility check.
