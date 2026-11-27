"""Lesson content: attention statistics and eviction timing."""

LESSONS = [
dict(
    slug="05_heavy_hitter_eviction", title="Heavy-hitter eviction", priority="Essential", difficulty="Medium",
    prerequisites="01 FIFO; attention probabilities; array reductions", minutes="60–90", functions=["heavy_hitter_step"],
    lesson=r"""
A **heavy hitter** is a token that has received a lot of attention over time. Give every
cached token a running score. At each step, average the attention it receives across heads,
then update its score with `decay * old_score + current_attention`.

With `decay = 1`, every past step's contribution keeps its full weight. With `decay = 0.5`,
half the old score carries forward. For example, a token with an old score of `0.8` that
receives `0.2` this step ends up at `0.6`. With `decay = 0`, only the current step counts.

Keep the highest-scoring entries that fit, then return them in their original token order.
Past attention is a clue to future usefulness. A token can keep a high score after its
topic has passed, and a new token can lose its slot before it has had time to build a score.
""",
    example="""
Positions `[0,1,2]` have old scores `[0.8,0.1,0.0]` and one new attention row `[0.1,0.2,0.7]`.
At decay 1, updated scores are `[0.9,0.3,0.7]`, so budget 2 keeps `[0,2]`.
At decay 0, only the new row matters, and the survivors become `[1,2]`.
""",
    demo='''
trace = torch.tensor([[.7, .2, .1], [.6, .2, .2], [.05, .15, .8], [.02, .08, .9]])
fig, ax = plt.subplots(figsize=(8, 3))
for decay in [1.0, .4]:
    score = torch.zeros(3); history = []
    for row in trace:
        score = decay * score + row
        history.append(score.clone())
    ax.plot(torch.arange(1, 5), torch.stack(history)[:, 0], marker='o', label=f'Token 0, decay={decay}')
ax.set(xlabel='Observation', ylabel='Score', title='Cumulative evidence can outlive a topic change')
ax.legend(); plt.show()
print('These traces keep all tokens for illustration; an online eviction cannot restore removed entries.')
''',
    predict="Which token wins after the fourth row under each decay? Why do older tokens have a built-in advantage when decay is 1?",
    problem="""
Implement `heavy_hitter_step(positions, scores, attention, budget, decay=1.0)`.

**When you call it:** The caller has assembled the candidates and computed the current
attention observation. If it just appended a token, its position and zero prior score are
already in the inputs. Your function updates the scores and prunes the candidates; it
doesn't append a token or compute attention.

| Parameter | Type / shape | What it represents |
|---|---|---|
| `positions` | Long tensor `(T,)` | Sorted, unique absolute positions of the `T` candidates. |
| `scores` | Float tensor `(T,)` | Prior accumulated scores aligned with those positions. This step's observation has **not** been added yet. |
| `attention` | Float tensor `(H, T)` | Probabilities from one current query per head over exactly these candidates. Column `i` refers to `positions[i]`. `H >= 1`; every row is finite, nonnegative and sums to 1 if `T > 0`. |
| `budget` | Python int | Maximum number of candidates to return after the update. No token is guaranteed a slot. |
| `decay` | Python float in `[0, 1]` | Multiplier on the prior scores only; 1 keeps all past evidence and 0 uses only the current observation. |

**Return and edge cases:** Update with the **mean over heads** and select `min(budget,T)`
entries, breaking ties by smaller absolute position. Return `(kept_positions, kept_updated_scores)`
aligned chronologically and with independent storage. An empty `T` uses attention shape
`(H, 0)`; zero budget is valid. Raise `ValueError` for negative budget or invalid decay.

Target: `O(HT + T log T)` time and `O(T)` score storage.
""",
    starter='''
def heavy_hitter_step(positions, scores, attention, budget, decay=1.0):
    """Accumulate mean attention, rank residents, return aligned score state."""
    # TODO: update BEFORE selection, and gather scores with the same indices.
    raise NotImplementedError("Implement heavy_hitter_step")
''',
    tests='''
def test_exercise():
    p = torch.tensor([0, 1, 2]); s = torch.tensor([.8, .1, 0.])
    a = torch.tensor([[.1, .2, .7]])
    out, updated = heavy_hitter_step(p, s, a, 2)
    assert_ids(out, [0, 2]); assert_tensor_close(updated, [.9, .7])
    assert_ids(heavy_hitter_step(p, s, a, 2, 0)[0], [1, 2])
    a2 = torch.tensor([[.1, .8, .1], [.3, .2, .5]])
    ids, values = heavy_hitter_step(p, torch.zeros(3), a2, 3)
    assert_tensor_close(values, [.2, .5, .3])  # mean, not sum
    assert_ids(heavy_hitter_step(p, torch.zeros(3), torch.ones((2, 3))/3, 2)[0], [0, 1])
    assert_ids(heavy_hitter_step(p, s, a, 0)[0], [])
    assert_ids(heavy_hitter_step(p, s, a, 9)[0], p)
    gapped = torch.tensor([10, 40, 90])
    assert_ids(heavy_hitter_step(gapped, s, a, 2)[0], [10, 90])
    assert_ids(heavy_hitter_step(torch.tensor([], dtype=torch.long), torch.tensor([]), torch.empty((2, 0)), 2)[0], [])
    assert_tensor_equal(s, [.8, .1, 0.])
    with expect_raises(ValueError):
        heavy_hitter_step(p, s, a, -1)
    with expect_raises(ValueError):
        heavy_hitter_step(p, s, a, 2, 1.1)
''',
    lab='''
def run_lab():
    p = torch.tensor([0, 1, 2]); scores = torch.zeros(3)
    for t in range(5):
        if t:
            p = torch.cat((p, p.new_tensor([t+2])))
            scores = torch.cat((scores, scores.new_zeros(1)))
        # Causal toy workload: key 0 is repeatedly useful; the newest key gets a little mass.
        weights = torch.where(p == 0, 10., 1.).float()
        attention = (weights / weights.sum())[None, :]
        p, scores = heavy_hitter_step(p, scores, attention, 3)
        print('Residents:', p.tolist(), 'scores:', scores.round(decimals=3).tolist())
    print('Observe whether low-score new admissions survive without explicit protection.')
''',
    hints=["Reduce axis 0 of `(H,T)` to obtain one score per token.", "Add current attention before ranking; score updates must survive compaction too.", "A lexicographic ranking can use negative score first and positive absolute ID second."],
    systems="""
Materializing full attention probabilities may be expensive or unavailable in fused attention
kernels. A policy's scoring cost can offset its reduced cache cost. Running statistics are
small relative to KV payloads but still require per-layer/head state, synchronization, and
correct gathering after every eviction. A high past score is not a guarantee of future need.
""",
    interview=[("Why reserve recent slots?", "A new token starts with little accumulated evidence. A recent region prevents the policy from discarding it before future queries can reveal its usefulness."),
               ("Would averaging over heads change ordering relative to summing?", "With the same fixed head count, pure attention ranking is scaled uniformly. It still changes the numerical state and the meaning of any thresholds, decay history, or combination with other terms.")],
    extensions="Compare cumulative scores with age-normalized means. Construct a stream where each wins. Measure how much metadata each policy must keep.",
    sources=[("H₂O: Heavy-Hitter Oracle", "https://arxiv.org/abs/2306.14048", "H₂O motivates using accumulated attention to identify heavy-hitter tokens.")],
),
dict(
    slug="06_heavy_hitter_plus_recency", title="Heavy-hitter + recency", priority="Essential", difficulty="Medium",
    prerequisites="05 heavy hitters; 02 sliding window", minutes="60–90", functions=["select_hh_recent"],
    lesson=r"""
New tokens have had little time to build a heavy-hitter score. **Heavy-hitter + recency**
gives them a guaranteed place for a few steps while keeping older tokens that scored well.

Split one cache budget into two parts. If you have four slots and reserve two for recency,
first protect the two newest entries. Then rank only the older entries and give the last
two slots to the highest scorers. Even if the newest entry has the best score overall, it
already has its place in the recent group. Ranking only the older group lets you fill all
four slots whenever there are at least four entries.

When a token falls out of the recent group, its score decides whether it stays. A larger
recent group keeps more of the current topic and leaves fewer slots for older context.
""",
    example="""
Positions `[0,1,2,3,4,5]`, scores `[9,1,8,0,0,0]`, budget 4, recent 2:
reserve `[4,5]`, select `[0,2]` from the older region, and return `[0,2,4,5]`.
If token 5 has score 100, it still takes just one recent slot; it does not also consume a
heavy-hitter slot.
""",
    demo='''
scores = torch.tensor([9., 1., 8., 0., 0., 100.])
fig, ax = plt.subplots(figsize=(8, 3))
ax.bar(torch.arange(6), scores, color=['#3f6d9c']*4 + ['#dc8745']*2)
ax.set(xlabel='Position', ylabel='Accumulated score', title='Recent tokens have a separate reservation')
plt.show()
print('Predict survivors for budget=4, recent=0, 2, and 4 before coding.')
''',
    predict="Why can selecting the top two from all positions and then adding the recent two produce only three survivors?",
    problem="""
Implement `select_hh_recent(positions, scores, budget, recent) -> kept_positions`.

**When you call it:** The caller provides the candidates and their scores for this decision.
This is selection only; there is no admission or score update inside the function.

| Parameter | Type / shape | What it represents |
|---|---|---|
| `positions` | Long tensor `(T,)` | Sorted, unique absolute positions for the `T` available entries. The newest candidates are at the end. |
| `scores` | Finite float tensor `(T,)` | Already-computed importance per candidate, in position order. Scores of reserved recent entries do not affect selection. |
| `budget` | Python int | Maximum total survivors, counting both recent and heavy-hitter slots. |
| `recent` | Python int | Portion of that budget reserved for the newest entries by count. It does not add slots to the budget or measure distance between positions. |

**Return and edge cases:** Reserve the last `min(recent,T)` candidates. Fill remaining
slots from the older candidates by score, favoring smaller positions on ties. Return exactly
`min(budget,T)` sorted unique positions as a long tensor. Do not mutate inputs. Raise
`ValueError` unless `0 <= recent <= budget`. Empty inputs and a zero budget are valid;
if there are fewer candidates than recent slots, keep them all.

Target: `O(T log T)` or better.
""",
    starter='''
def select_hh_recent(positions, scores, budget, recent):
    """Reserve recent entries, then rank only nonrecent candidates."""
    # TODO: partition candidates, apply quotas, merge in chronological order.
    raise NotImplementedError("Implement select_hh_recent")
''',
    tests='''
def test_exercise():
    p = torch.arange(6); s = torch.tensor([9., 1., 8., 0., 0., 100.])
    assert_ids(select_hh_recent(p, s, 4, 2), [0, 2, 4, 5])
    assert_ids(select_hh_recent(p, s, 4, 0), [0, 1, 2, 5])
    assert_ids(select_hh_recent(p, s, 4, 4), [2, 3, 4, 5])
    assert_ids(select_hh_recent(p, s, 10, 8), p)
    assert_ids(select_hh_recent(p, s, 0, 0), [])
    assert_ids(select_hh_recent(p, torch.zeros(6), 4, 2), [0, 1, 4, 5])
    assert_ids(select_hh_recent(torch.tensor([2, 5, 9, 20, 40, 80]), s, 4, 2), [2, 9, 40, 80])
    assert_ids(select_hh_recent(torch.tensor([], dtype=torch.long), torch.tensor([]), 4, 2), [])
    with expect_raises(ValueError):
        select_hh_recent(p, s, 2, 3)
    with expect_raises(ValueError):
        select_hh_recent(p, s, 2, -1)
    with expect_raises(ValueError):
        select_hh_recent(p, s, -1, 0)
    rng = torch.Generator().manual_seed(6)
    for budget in range(7):
        for recent in range(budget+1):
            out = select_hh_recent(p, torch.rand(6, generator=rng), budget, recent)
            assert len(out) == min(budget, 6)
            assert len(torch.unique(out)) == len(out)
            if recent:
                assert set(p[-recent:].tolist()).issubset(out.tolist())
''',
    lab='''
def run_lab():
    p = torch.arange(12); scores = torch.tensor([10., 1., 8., 1., 1., 1., 7., 1., 1., 1., 1., 1.])
    # This future utility is used ONLY for offline evaluation, never for selection.
    future = torch.tensor([.4, 0, .2, 0, 0, 0, .1, 0, 0, .05, .1, .15])
    for recent in [0, 2, 4, 6]:
        keep = select_hh_recent(p, scores, 6, recent)
        print('Recent quota', recent, 'survivors', keep.tolist(),
              'offline retained future mass', round(float(future[keep].sum()), 2))
''',
    hints=["Recent candidates should not be eligible for the older-token competition.", "Compute the actual recent count for short caches before filling the remaining slots.", "Restore chronological order after ranking; the output is not in descending score order."],
    systems="""
This exercise has no sink reservation; a low-scoring initial token can be removed. Adding
one requires an explicit three-way quota and overlap rule. The H₂O connection motivates mixing
importance and recency, but details such as admission, score maintenance, and per-head policy
remain separate implementation choices. Equal token budgets alone do not imply equal runtime.
""",
    interview=[("Why is top-k union recency dangerous?", "Independent selections overlap or exceed capacity. Reserve a disjoint recent region and rank only the remaining candidates to meet an exact budget."),
               ("When does a recent token become a heavy hitter?", "When it leaves the protected suffix, its score competes against older entries. Its identity and score must remain aligned across that transition.")],
    extensions="Implement sinks + heavy hitters + recency with an exact overlap contract. Build an adversarial example in which a fixed recency split loses an important old fact.",
    sources=[("H₂O: Heavy-Hitter Oracle", "https://arxiv.org/abs/2306.14048", "H₂O combines attention-based importance with recent tokens; this notebook isolates a quota-based selector.")],
),
dict(
    slug="07_attention_score_eviction", title="Attention-score eviction", priority="Essential", difficulty="Medium",
    prerequisites="05 heavy hitters; softmax; vector norms", minutes="75–90", functions=["attention_score_select"],
    lesson=r"""
**Attention-score eviction** uses the current step's attention to decide which tokens to
keep. Each attention head supplies raw scores called *logits*. Apply softmax across the
tokens in each head separately to turn those scores into weights that sum to one.

The exercise gives you two scoring rules.

- **Mass** uses the token's average attention weight across heads.
- **Value-weighted** multiplies the weight by the length of the token's value vector in
  each head, then averages those products. This gives a large vector more influence on
  the score when the same head also gives it attention.

Keep the tokens with the highest scores. The two rankings can disagree. A token with
weight `0.1` and a value vector of length `20` scores `2.0` in value-weighted mode. That
score estimates the size of the token's contribution now. Future queries can give the
same token very different weights.
""",
    example="""
One head assigns masses `[0.6,0.3,0.1]`; value norms are `[1,1,20]`.
Budget 1 keeps position 0 under `mass`, but position 2 under `value`, whose scores are
`[0.6,0.3,2.0]`. Neither ranking proves which subset best preserves the output direction.
""",
    demo='''
a = torch.tensor([.6, .3, .1]); values = torch.tensor([[1., 0.], [1., 0.], [0., 20.]])
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
axes[0].bar(range(3), a); axes[0].set_title('Probability mass')
axes[1].bar(range(3), a*torch.linalg.vector_norm(values, dim=1)); axes[1].set_title('Mass × value norm')
for ax in axes: ax.set(xlabel='Position', ylabel='Score')
plt.tight_layout(); plt.show()
print('Full output:', a @ values)
for idx in [0, 2]:
    print('Output using only token', idx, ':', values[idx])
''',
    predict="If two high-norm values point in opposite directions, does the value-weighted score account for their cancellation?",
    problem="""
Implement `attention_score_select(positions, logits, values, budget, mode='mass')`.

**When you call it:** The caller has computed attention logits for one query per head.
Every head sees the same candidate positions. Your function computes scores and chooses a
single shared subset; it does not gather K/V or recompute the query-key dot products.

| Parameter | Type / shape | What it represents |
|---|---|---|
| `positions` | Long tensor `(T,)` | Sorted, unique absolute candidate positions. All `T >= 1` columns are valid and ordered the same way in every head. |
| `logits` | Finite float tensor `(H, T)` | Current query-key scores **before softmax**, one row for each of `H >= 1` heads. There are no masked entries in this exercise. |
| `values` | Float tensor `(H, T, D)` | Value vectors with `D` features for those same heads and token columns. Required by the signature but used only in `'value'` mode. |
| `budget` | Python int | Maximum number of positions to keep from the shared candidate list. |
| `mode` | String | `'mass'` ranks by mean attention probability; `'value'` uses each head's probability times its value norm before taking the mean. |

**Return and edge cases:** Compute stable softmax per head along the token axis, then
compute the chosen score for each position. Return `(kept_positions, all_scores)`.
Keep `min(budget,T)` positions chronologically, with ties favoring smaller positions.
`all_scores` has shape `(T,)` in original input order, even if `budget=0`. Raise
`ValueError` for negative budget or an unknown mode.

Implement the stable softmax from tensor reductions and exponentiation rather than calling
`torch.softmax` or the provided helper. No mutation. Target: `O(HTD+T log T)` in value mode.
""",
    starter='''
def attention_score_select(positions, logits, values, budget, mode='mass'):
    """Compute stable attention scores and select a chronological subset."""
    # TODO: normalize each head, apply the mode before reducing, and rank.
    raise NotImplementedError("Implement attention_score_select")
''',
    tests='''
def test_exercise():
    p = torch.tensor([0, 2, 8]); logits = torch.log(torch.tensor([[.6, .3, .1]]))
    v = torch.tensor([[[1., 0.], [1., 0.], [0., 20.]]])
    ids, scores = attention_score_select(p, logits, v, 1)
    assert_ids(ids, [0]); assert_tensor_close(scores, [.6, .3, .1])
    ids, scores = attention_score_select(p, logits, v, 1, 'value')
    assert_ids(ids, [8]); assert_tensor_close(scores, [.6, .3, 2.])
    large = torch.tensor([[1000., 1001., 999.], [-1000., -999., -1001.]])
    v_two_heads = v.expand(2, -1, -1)
    ids, s = attention_score_select(p, large, v_two_heads, 2)
    assert torch.isfinite(s).all(); assert_tensor_close(s.sum(), 1.)
    assert_tensor_close(s, softmax(torch.tensor([0., 1., -1.])))
    mixed = torch.log(torch.tensor([[.8, .1, .1], [.2, .3, .5]]))
    _, s = attention_score_select(p, mixed, v_two_heads, 3)
    assert_tensor_close(s, [.5, .2, .3])
    head_values = torch.tensor([[[0.], [2.], [3.]], [[10.], [4.], [0.]]])
    keep, weighted = attention_score_select(p, mixed, head_values, 1, 'value')
    assert_ids(keep, [0])
    assert_tensor_close(weighted, [1., .7, .15])
    assert_ids(attention_score_select(p, torch.zeros((1, 3)), v, 2)[0], [0, 2])
    assert_ids(attention_score_select(p, logits, v, 0)[0], [])
    with expect_raises(ValueError):
        attention_score_select(p, logits, v, -1)
    with expect_raises(ValueError):
        attention_score_select(p, logits, v, 1, 'unknown')
''',
    lab='''
def run_lab():
    rng = torch.Generator().manual_seed(7)
    p = torch.arange(12); logits = torch.randn((3, 12), generator=rng); values = torch.randn((3, 12, 4), generator=rng)
    probabilities = softmax(logits)
    full_output = (probabilities.unsqueeze(-1) * values).sum(dim=1)
    for mode in ['mass', 'value']:
        for budget in [2, 5, 9]:
            kept, _ = attention_score_select(p, logits, values, budget, mode)
            kept_probabilities = softmax(logits[:, kept])
            compressed = (kept_probabilities.unsqueeze(-1) * values[:, kept]).sum(dim=1)
            error = torch.linalg.vector_norm(full_output-compressed)
            mass = probabilities[:, kept].sum(dim=1).mean()
            print(mode, 'budget', budget, 'retained mass', round(float(mass), 3),
                  'output L2 error', round(float(error), 3))
    print('Neither metric here measures end-to-end language quality.')
''',
    hints=["Subtract each head's maximum before exponentiating.", "Normalize over tokens first, then average heads.", "Keep the all-token score vector separate from the subset returned as IDs."],
    systems="""
Observing dense attention may require a different kernel path from the fastest decode path.
Scores from a compressed cache are normalized over its survivors and are not identical to
full-cache observations. Selection proxies should be evaluated using held-out outputs or
tasks. Retained attention mass is informative but is not an accuracy metric.
""",
    interview=[("Why not average logits before softmax?", "Normalization is nonlinear. Averaged logits generally produce a different distribution from averaged per-head probabilities."),
               ("Is low current attention sufficient evidence to evict?", "No. It describes the current query. A future query may require that token, which motivates cumulative, recent, or learned policies.")],
    extensions="Enumerate all size-2 subsets for a six-token example and find the subset minimizing actual output error. Compare its result with both score proxies.",
    sources=[("Transformers are Multi-State RNNs (TOVA)", "https://arxiv.org/abs/2401.06104", "TOVA is a research example of attention-based token omission. The two scoring modes here are teaching variants, not TOVA reproductions.")],
),
dict(
    slug="08_dynamic_eviction", title="Dynamic eviction", priority="Essential", difficulty="Hard",
    prerequisites="05 heavy hitters; aligned KV gathering", minutes="90–120", functions=["dynamic_step"],
    lesson=r"""
**Dynamic eviction** makes a new decision as each token is generated. The attention from
the current step helps decide what should stay in the cache for the next step.

In this exercise, one step works like this.

1. Add the new entry with a starting score of zero.
2. For each candidate, multiply its prior score by the decay factor and add its current
   attention averaged across heads.
3. Save one slot for the new entry. Fill the remaining slots with the highest-scoring old entries.
4. Copy the chosen positions, keys, values, and scores in the same order into the next cache.

The current step attends to all candidates before eviction. The next step starts with the
entries you returned, so any token dropped this step is unavailable in future rankings.
""",
    example="""
State positions `[0,4]`, scores `[2.0,0.2]`; append position 5 and observe `[0.1,0.8,0.1]`.
Updated scores are `[2.1,1.0,0.1]`. With budget 2, protect 5 and keep older heavy hitter 0:
the next state contains `[0,5]`, with scores `[2.1,0.1]` and their matching K/V rows.
""",
    demo='''
stages = ['Append new KV', 'Observe attention', 'Update scores', 'Reserve newest', 'Gather survivors']
fig, ax = plt.subplots(figsize=(10, 2))
for i, label in enumerate(stages):
    ax.text(i, 0, label.replace(' ', '\\n', 1), ha='center', va='center',
            bbox=dict(boxstyle='round,pad=.6', facecolor='#dce9f4'))
    if i < len(stages)-1: ax.annotate('', xy=(i+.75, 0), xytext=(i+.3, 0), arrowprops=dict(arrowstyle='->'))
ax.set(xlim=(-.6, 4.6), ylim=(-1, 1)); ax.axis('off'); plt.show()
''',
    predict="If you gather scores with a different index order from K/V, which future step first becomes incorrect? Can an ID-only test detect the problem?",
    problem="""
Implement `dynamic_step(state, position, key, value, attention, budget, decay=1.0)`.

**When you call it:** This advances one request by **one** token. The caller computes the
new K/V and the current query's attention over old entries plus that new entry, then passes
the **old** state and the new entry separately. Your function returns the state for the
**next** step. This toy policy reduces query-head observations to one shared score per token.

| Parameter | Type / shape | What it represents |
|---|---|---|
| `state` | Dict of tensors | `state["positions"]` is a sorted, unique long tensor `(T,)`; `state["k"]` and `state["v"]` are the aligned old K/V `(T, D)`; `state["scores"]` is the prior score `(T,)` before this query's update. None include the new token. |
| `position` | Python int | Absolute position of the incoming token, greater than all resident positions. |
| `key` | Float tensor `(D,)` | Already-computed key of the incoming token, a vector with no token axis. |
| `value` | Float tensor `(D,)` | Already-computed value of that same token. |
| `attention` | Float tensor `(H, T+1)` | Current probabilities across old residents in state order, followed by the new entry in the **last** column. `H >= 1`; each row sums to 1. No full-history or future-token columns. |
| `budget` | Python int | Maximum occupancy **after** eviction, including the guaranteed new entry; `budget=1` keeps only that entry. |
| `decay` | Python float in `[0, 1]` | Multiplier on prior scores; the new entry starts with zero prior score. |

For example, if the old positions are `[0, 4]` and the new position is `5`, the columns
of a single-head input `[[0.1, 0.8, 0.1]]` mean positions `0`, `4`, and `5`, in that order.
An empty state has zero-length tensors and receives attention of shape `(H, 1)`.

**Return and edge cases:** Update all candidates' scores by decay plus mean attention.
Always keep the new entry; fill remaining slots with highest-scoring old entries, breaking ties
by smaller position. Return a fresh dict with the same keys and aligned chronological tensors.
Do not mutate or alias inputs. Raise `ValueError` for `budget<1`, decay outside `[0,1]`, or
a nonincreasing new position. Target: `O(HT+TD+T log T)` for the copying implementation.
""",
    starter='''
def dynamic_step(state, position, key, value, attention, budget, decay=1.0):
    """Perform one append-observe-update-evict transition."""
    # TODO: synchronize scores, positions, keys, and values through selection.
    raise NotImplementedError("Implement dynamic_step")
''',
    tests='''
def test_exercise():
    state = dict(positions=torch.tensor([0, 4]), k=torch.tensor([[0., 10.], [4., 14.]]),
                 v=torch.tensor([[0., -10.], [-4., -14.]]), scores=torch.tensor([2., .2]))
    before = {name: a.clone() for name, a in state.items()}
    out = dynamic_step(state, 5, torch.tensor([5., 15.]), torch.tensor([-5., -15.]),
                       torch.tensor([[.1, .8, .1]]), 2)
    assert_ids(out['positions'], [0, 5])
    assert_tensor_close(out['scores'], [2.1, .1])
    assert_tensor_equal(out['k'], [[0., 10.], [5., 15.]])
    assert_tensor_equal(out['v'], -out['k'])
    for name in state:
        assert_tensor_equal(state[name], before[name])
        assert_independent(state[name], out[name])
    key = torch.tensor([5., 15.]); zero_key = torch.zeros(2)
    one = dynamic_step(state, 5, key, -key, torch.tensor([[.1, .8, .1]]), 1)
    assert_ids(one['positions'], [5])
    empty = dict(positions=torch.tensor([], dtype=torch.long), k=torch.empty((0, 2)),
                 v=torch.empty((0, 2)), scores=torch.tensor([]))
    assert_ids(dynamic_step(empty, 10, key, -key, torch.ones((1, 1)), 3)['positions'], [10])
    decayed = dynamic_step(state, 5, key, -key, torch.tensor([[.1, .8, .1]]), 2, 0)
    assert_ids(decayed['positions'], [4, 5])
    with expect_raises(ValueError):
        dynamic_step(state, 4, zero_key, zero_key, torch.ones((1, 3))/3, 2)
    with expect_raises(ValueError):
        dynamic_step(empty, 0, zero_key, zero_key, torch.ones((1, 1)), 0)
    with expect_raises(ValueError):
        dynamic_step(empty, 0, zero_key, zero_key, torch.ones((1, 1)), 1, -0.1)
    previous = empty
    evicted = set()
    for position in [2, 8, 20, 21, 55, 89]:
        length = previous['positions'].numel() + 1
        new_key = torch.tensor([float(position), position + 100.])
        next_state = dynamic_step(previous, position, new_key, -new_key,
                                  torch.ones(2, length) / length, 2)
        old_ids = set(previous['positions'].tolist())
        new_ids = set(next_state['positions'].tolist())
        assert new_ids <= old_ids | {position} and not new_ids & evicted
        assert position in new_ids and len(new_ids) == min(2, length)
        evicted.update(old_ids - new_ids)
        assert_tensor_equal(next_state['k'][:, 0].long(), next_state['positions'])
        assert_tensor_equal(next_state['v'], -next_state['k'])
        previous = next_state
''',
    lab='''
def run_lab():
    state = dict(positions=torch.tensor([], dtype=torch.long), k=torch.empty((0, 2)),
                 v=torch.empty((0, 2)), scores=torch.tensor([]))
    oracle_keys = []
    for step in range(14):
        key = torch.tensor([math.cos(step), math.sin(step)])
        candidates_k = torch.cat((state['k'], key.unsqueeze(0)))
        candidates_v = torch.cat((state['v'], -key.unsqueeze(0)))
        query = torch.tensor([1., 0.]) if step < 7 else torch.tensor([0., 1.])
        attention = softmax((candidates_k @ query) * 3)
        compressed_output = attention @ candidates_v
        state = dynamic_step(state, step, key, -key, attention.unsqueeze(0), 4, .8)
        assert len(state['positions']) <= 4 and step in state['positions']
        oracle_keys.append(key)
        full_keys = torch.stack(oracle_keys)
        full_output = softmax((full_keys @ query) * 3) @ -full_keys
        error = torch.linalg.vector_norm(full_output - compressed_output)
        if step in [3, 7, 10, 13]:
            print('Step:', step, 'next residents:', state['positions'].tolist(),
                  'current output error:', round(error.item(), 3))
    print('The full cache is an offline comparison; only resident attention enters the policy.')
''',
    hints=["Treat the appended token as index T, with prior score zero.", "Rank only old candidates because the newest slot is reserved.", "Create one sorted keep-index vector and apply it to all four arrays."],
    systems="""
Returned storage is bounded by $B$, but candidates briefly have $B+1$ entries and gathering
allocates new arrays. Strict device peaks require preallocation, scratch-space accounting,
or a compatible eviction-before-admission protocol. This lab models cache transitions, not
a transformer forward pass, paged allocator, batching scheduler, or GPU kernel.
""",
    interview=[("Why can't a dynamic policy restore an old important token?", "The policy only owns surviving KV. Restoration requires another storage tier or recomputation from an available prefix, neither of which is part of this API."),
               ("Which should happen first: scoring or eviction?", "This contract observes the current candidates before eviction, so the newest attention contributes to the decision. A different order defines different behavior and peak memory.")],
    extensions="Add an event log of admitted/evicted absolute IDs. Verify that no evicted ID reappears. Then add a configurable recent quota while keeping a single gather map.",
    sources=[("H₂O: Heavy-Hitter Oracle", "https://arxiv.org/abs/2306.14048", "An example of managing importance-based retention during generation; the transition here is a simplified online lab.")],
),
dict(
    slug="09_static_eviction", title="Static eviction", priority="Important", difficulty="Medium–Hard",
    prerequisites="07 attention scores; causal masks; prefill vs decode", minutes="75–105", functions=["compress_prefill"],
    lesson=r"""
**Static eviction** chooses which prompt entries to keep once, after the model finishes
reading the prompt. The model reuses that smaller set of prompt entries during generation.

This exercise uses the last few prompt tokens as clues about which parts of the prompt matter.
Each of those tokens has an attention row showing how much weight it gave to other tokens.
A row can only see its own position and earlier positions. Set later columns to zero,
then average across all selected rows and heads. Every prompt entry is eligible to stay,
including entries from the beginning of the prompt.

Keep the highest-scoring prompt entries. This works best when the end of the prompt points
to context the model will need later. The chosen set stays fixed, and newly generated
tokens need a cache rule of their own.
""",
    example="""
For `H=1,T=3,O=2`, valid final attention rows are `[0.2,0.8,0]` and `[0.6,0.1,0.3]`.
Scores are `[0.4,0.45,0.15]`; budget 2 retains `[0,1]`. An arbitrary value in row 1,
column 2 must be masked because that key is in the query's future.
""",
    demo='''
t = 8; observation = 3
visible = torch.arange(t)[None, :] <= torch.arange(t)[:, None]
fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(visible, cmap='Blues', vmin=0, vmax=1)
ax.axhline(t-observation-.5, color='#dc8745', linewidth=3)
ax.set(xlabel='Key offset', ylabel='Query offset', title='Causal support; observation rows below orange line')
plt.show()
print('Observation exposure per key:', visible[-observation:].sum(dim=0).tolist())
''',
    predict="Which keys receive fewer scoring opportunities? Why must you distinguish the prompt observation window from a reserved recent cache region?",
    problem="""
Implement `compress_prefill(positions, k, v, attention, budget, observation)`.

**When you call it:** Prefill for one request is complete. The caller supplies the full prompt
K/V and an already-computed attention tensor. This function selects a prompt subset once;
no generated tokens are present.

| Parameter | Type / shape | What it represents |
|---|---|---|
| `positions` | Long tensor `(T,)` | Sorted, unique absolute positions of the `T >= 1` prompt tokens. |
| `k` | Float tensor `(T, D)` | Prompt keys in position order; `D` is the vector width. The exercise uses one shared prompt K/V stream. |
| `v` | Float tensor `(T, D)` | Prompt values in that same order. |
| `attention` | Float tensor `(H, T, T)` | Axes are `(head, query offset, key offset)`. Both token axes follow `positions`. Entries with key offset `<=` query offset are finite nonnegative probabilities; the rest may be NaN, infinite, or finite padding. |
| `budget` | Python int | Maximum number of prompt K/V rows that survive; it does not count future decode tokens. |
| `observation` | Python int | Number of **final prompt query rows** used to score keys, in `[1,T]`. All `T` keys remain candidates; this is not a recent-token reservation. |

**Return and edge cases:** Replace future-key padding with zero before reduction
(`NaN * 0` is still NaN). Score using the last `observation` query rows, averaged over
heads and all those rows, without renormalizing. Keep `min(budget,T)` positions by score,
breaking ties by smaller position. Return `(kept_positions, kept_k, kept_v)` in chronological
order, without mutation or aliasing. Raise `ValueError` for negative budget or invalid
`observation`. Target: `O(H*observation*T+T log T+TD)` scoring/gather;
the provided dense attention input already occupies `O(HT²)` memory.
""",
    starter='''
def compress_prefill(positions, k, v, attention, budget, observation):
    """Select a fixed prompt subset using causal end-of-prompt observations."""
    # TODO: use absolute query ROW OFFSETS for the mask, not observation-local rows.
    raise NotImplementedError("Implement compress_prefill")
''',
    tests='''
def test_exercise():
    p = torch.tensor([10, 20, 30]); k = p[:, None].float(); v = -k
    a = torch.tensor([[[1., float('inf'), 900.], [.2, .8, float('nan')], [.6, .1, .3]]])
    before = a.clone()
    ids, kk, vv = compress_prefill(p, k, v, a, 2, 2)
    assert_ids(ids, [10, 20]); assert_tensor_equal(kk[:, 0], ids.to(kk.dtype))
    assert_tensor_equal(vv, -kk)
    assert_ids(compress_prefill(p, k, v, a, 1, 1)[0], [10])
    assert_ids(compress_prefill(p, k, v, a, 0, 2)[0], [])
    assert_ids(compress_prefill(p, k, v, a, 9, 3)[0], p)
    assert_tensor_close(a, before, rtol=0, atol=0, equal_nan=True)
    kk[0, 0] = -1; assert k[0, 0] == 10
    # Changing non-observed rows must not affect selection.
    changed = a.clone(); changed[:, 0, :] = 12345
    assert_ids(compress_prefill(p, k, v, changed, 2, 2)[0], ids)
    # Changing one head must contribute to the average.
    two = torch.cat((a, a.clone()), dim=0)
    two[1, -1] = a.new_tensor([.01, .01, .98])
    assert_ids(compress_prefill(p, k, v, two, 1, 1)[0], [30])
    with expect_raises(ValueError):
        compress_prefill(p, k, v, a, 2, 0)
    with expect_raises(ValueError):
        compress_prefill(p, k, v, a, 2, 4)
    with expect_raises(ValueError):
        compress_prefill(p, k, v, a, -1, 2)
''',
    lab='''
def run_lab():
    rng = torch.Generator().manual_seed(9); t = 10
    raw = torch.rand((2, t, t), generator=rng)
    raw *= (torch.arange(t)[None, :] <= torch.arange(t)[:, None])[None, :, :]
    raw /= raw.sum(dim=2, keepdim=True)
    p = torch.arange(t); k = p[:, None].float()
    for observation in [1, 3, 10]:
        kept, _, _ = compress_prefill(p, k, -k, raw, 4, observation)
        print('Observation rows', observation, 'fixed prompt IDs', kept.tolist())
        print('  With 20 uncompressed generated tokens, total resident tokens would be', len(kept)+20)
''',
    hints=["For the final O rows, query offsets are `T-O` through `T-1`.", "Zero invalid key/query pairs before reducing heads and queries.", "Use the same survivor indices for prompt IDs, keys, and values."],
    systems="""
Post-prefill compression reduces decode-time storage but does not eliminate the peak needed
to construct the prompt cache or dense prefill attention in this toy API. Production methods
can obtain observation statistics without storing the full matrix. A static prompt subset
also needs a separate plan for generated KV growth and changing conversational tasks.
""",
    interview=[("How is static different from periodic?", "Static chooses at a designated point without repeating that selection during the described phase. Periodic selection repeats on a schedule; both can use the same scoring rule."),
               ("Why is this not a full SnapKV implementation?", "It teaches causal observation-window scoring but omits head-specific subsets and neighborhood pooling. Matching one high-level idea is not reproducing a paper.")],
    extensions="Add recent-prompt protection with an exact budget, then neighborhood pooling. Compare causal exposure-normalized scores while explaining the estimator change.",
    sources=[("SnapKV", "https://arxiv.org/abs/2404.14469", "SnapKV uses observations near the end of a prompt to guide prompt KV compression.")],
),
]
