# Mock interview: build a bounded online cache

Allow 60–90 minutes. Use a blank file and PyTorch tensors, then explain your design aloud.
There is no supplied solution: combine what you learned and make your own tradeoffs explicit.

## Problem

Implement an online cache for two layers, each with two stored KV heads and dimension 4.
One token arrives per step. IDs are strictly increasing but may have gaps. Total capacity is
24 KV pairs summed across all layers and heads; one pair means a key vector plus a value vector.
Every layer/head group must retain at least two entries once enough candidates exist.
Position 0 is protected in every group if resident. The newest token must also survive.

Observe an attention row over each group's current residents plus the arriving token.
Update cumulative scores on every step; redo full importance rankings every fourth step.
Between full rankings, use a documented overflow rule that respects the returned global
capacity. At ranking events, adapt group budgets using diminishing marginal score gains,
subject to reservations and candidate availability.

Before implementation, resolve these contracts:

- What happens before enough tokens exist to satisfy all minimums?
- How do sink/newest reservations overlap, and can they ever exceed a group's budget?
- Is a group's allocation measured in positions, KV pairs, or bytes?
- What does a larger budget mean after its older entries have already been evicted?
- At what point is the current attention output computed relative to eviction?
- What candidate and scratch memory can temporarily exceed the returned-cache budget?

## Required checks

Encode `(layer, head, absolute_position)` in test K/V values. Verify values after every gather
with `torch.testing.assert_close`. Use a noncontiguous input tensor and test a token/feature
shape where gathering along the wrong axis would be easy to spot.
Test gaps, ties, initial underfill, overlapping reservations, topic changes, interval boundaries,
and unavailable historical tokens. Assert a global capacity bound after each transition.
Do not silently use full-history observations for an online policy.

Explain whether your allocator optimizes an exact objective or a surrogate. If the input
gains violate diminishing returns, provide a case where your greedy choice fails.

## Evaluation design

On the same synthetic stream, compare FIFO, sink + window, and heavy-hitter + recency at equal
payload budgets. Report retained future attention mass and single-step attention-output error
as **offline diagnostics**; never feed those future values into a policy. Include multiple
seeds, a distant fact, a topic switch, and a mostly local workload. Distinguish a full-cache
teacher trace from observations recomputed over surviving keys.

Then describe a real-model experiment: use held-out complete prompts/episodes, evaluate task
quality or likelihood, measure actual allocated/peak device memory, include policy overhead
in latency, and handle warmup consistently. If tokens disappear at different layers or heads,
explain the attention kernel's required position maps and GQA sharing semantics.

## Self-assessment

You are ready when you can justify every reservation, budget unit, tie rule, gather axis,
and irreversible decision, and can explain a workload where your combined design fails.
An implementation that passes indexing tests is a milestone; credible quality and performance
claims require the separate evaluation you designed.
