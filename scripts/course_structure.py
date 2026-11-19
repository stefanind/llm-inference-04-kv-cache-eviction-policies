"""Lesson content: selection granularity, scheduling, allocation, and learning."""

LESSONS = [
dict(
    slug="10_head_specific_eviction", title="Head-specific eviction", priority="Important", difficulty="Hard",
    prerequisites="07 attention scores; multidimensional indexing", minutes="75–105", functions=["head_specific_gather"],
    lesson=r"""
Different heads can attend to different historical positions. A shared token subset forces
them to compromise; independent subsets let one head retain a distant identifier while
another keeps local syntax. Here, each **KV head** gets the same count budget but may keep
different absolute IDs.

Inputs use $K,V\in\mathbb{R}^{H_{kv}\times T\times D}$ and scores
$S\in\mathbb{R}^{H_{kv}\times T}$. For each head $h$, select a chronological subset $I_h$.
Outputs have shapes $(H_{kv},b)$ for IDs and $(H_{kv},b,D)$ for K/V, with
$b=\min(B,T)$. There is no single global position vector after this operation.

Do not confuse query heads with stored KV heads. In grouped-query attention (GQA), multiple
query heads share one KV head. Selecting a separate physical cache for every query head can
duplicate KV and erase memory savings. This exercise assumes query-head scores have already
been reduced within each sharing group to produce one row per KV head. The reduction choice
is part of the policy, not merely a reshape.

If head 0 stores position 3 in local slot 1 while head 1 stores position 9 there, a later
attention kernel needs each head's position mapping for masks and any position-dependent
operations. Reusing one shared ID vector silently gives incorrect semantics even when all
tensor shapes look plausible.
""",
    example="""
For positions `[0,1,2,3]`, head scores `[9,8,0,0]` and `[0,0,8,9]`, budget 2:
head 0 retains `[0,1]`; head 1 retains `[2,3]`. Selecting from the mean score instead could
choose a shared compromise and fail to preserve each head's preferred context.
""",
    demo='''
scores = torch.tensor([[9., 8., 0., 0.], [0., 0., 8., 9.]])
fig, ax = plt.subplots(figsize=(7, 2.5))
ax.imshow(scores, aspect='auto', cmap='viridis')
ax.set(yticks=[0, 1], yticklabels=['KV head 0', 'KV head 1'], xticks=range(4),
       xlabel='Absolute position', title='Different heads prefer different positions')
plt.show()
print('Mean scores:', scores.mean(dim=0).tolist())
''',
    predict="Would a single shared subset preserve both heads' top two positions under a two-position-per-head budget? How many KV vectors are stored in each layout?",
    problem="""
Implement `head_specific_gather(positions, k, v, scores, budget)`.

**When you call it:** For one request and layer, the caller supplies a cache where all KV
heads start with the same candidate positions. Your outputs may have different positions
per head, so they aren't automatically valid input to a second call with this signature.

| Parameter | Type / shape | What it represents |
|---|---|---|
| `positions` | Long tensor `(T,)` | Sorted, unique absolute positions shared by all heads **on input**. |
| `k` | Float tensor `(Hkv, T, D)` | Keys for `Hkv` stored KV heads, `T` tokens, and `D` features per key. |
| `v` | Float tensor `(Hkv, T, D)` | Values with the same head and position order. |
| `scores` | Finite float tensor `(Hkv, T)` | Priorities already computed per **KV** head. If multiple query heads share one KV head, their scores have already been reduced to one row by the caller. |
| `budget` | Python int | Maximum number of survivors **per KV head**, not a total across heads. |

**Return and edge cases:** Rank each head independently, with ties favoring smaller positions.
Return `(head_positions, kept_k, kept_v)` with shapes `(Hkv,b)`, `(Hkv,b,D)`, `(Hkv,b,D)`,
where `b=min(budget,T)`. Within each head, return chronological, aligned tensors without
mutating or aliasing inputs. Raise `ValueError` for negative budget. Empty `T` and zero
budget are valid; `Hkv,D>=1`. Target: `O(Hkv*T log T + Hkv*b*D)`.

Start with a loop if it helps you reason about the axes, then replace it with batched
`argsort` and `gather`. In the final version, do not loop over heads or tokens.
""",
    starter='''
def head_specific_gather(positions, k, v, scores, budget):
    """Gather a different chronological subset for each stored KV head."""
    # TODO: produce per-head ID maps and gather along the token axis.
    raise NotImplementedError("Implement head_specific_gather")
''',
    tests='''
def test_exercise():
    p = torch.tensor([0, 3, 5, 9]); k = torch.empty((2, 4, 6), dtype=torch.float64)[:, :, ::2]
    for h in range(2):
        k[h, :, 0] = p; k[h, :, 1] = 100*h+p; k[h, :, 2] = 1000*h+p
    v = -k; scores = torch.tensor([[9., 8., 0., 0.], [0., 0., 8., 9.]], dtype=k.dtype)
    ids, kk, vv = head_specific_gather(p, k, v, scores, 2)
    assert_tensor_equal(ids, [[0, 3], [5, 9]])
    assert ids.dtype == torch.long and kk.dtype == vv.dtype == k.dtype
    assert kk.shape == vv.shape == (2, 2, 3)
    for h in range(2):
        assert_tensor_equal(kk[h, :, 0], ids[h].to(k.dtype))
        assert_tensor_equal(kk[h, :, 1], 100*h+ids[h].to(k.dtype))
        assert_tensor_equal(kk[h, :, 2], 1000*h+ids[h].to(k.dtype))
    assert_tensor_equal(vv, -kk)
    assert_independent(kk, k)
    ids, _, _ = head_specific_gather(p, k, v, torch.zeros_like(scores), 2)
    assert_tensor_equal(ids, [[0, 3], [0, 3]])
    assert head_specific_gather(p, k, v, scores, 0)[1].shape == (2, 0, 3)
    assert head_specific_gather(p, k, v, scores, 8)[0].shape == (2, 4)
    assert head_specific_gather(p[:0], k[:, :0], v[:, :0], scores[:, :0], 3)[0].shape == (2, 0)
    with expect_raises(ValueError):
        head_specific_gather(p, k, v, scores, -1)
''',
    lab='''
def run_lab():
    rng = torch.Generator().manual_seed(10); p = torch.arange(8)
    k = torch.randn((2, 8, 3), generator=rng); v = torch.randn((2, 8, 3), generator=rng)
    scores = torch.tensor([[8., 7., 6., 5., 0., 0., 0., 0.], [0., 0., 0., 0., 5., 6., 7., 8.]])
    head_p, _, _ = head_specific_gather(p, k, v, scores, 3)
    shared = scores.mean(dim=0).argsort(descending=True, stable=True)[:3].sort().values
    independent_mass = sum(scores[h, head_p[h]].sum() for h in range(2))
    shared_mass = scores[:, shared].sum()
    print('Independent maps:', head_p.tolist(), 'score retained:', independent_mass)
    print('Shared IDs:', shared.tolist(), 'score retained:', shared_mass)
    print('Both store', 2*3, 'KV pairs; metadata/layout requirements differ.')
''',
    hints=["Rank along the token dimension of the `(Hkv,T)` scores. Keep the head axis.", "`index_select` shares one index vector across heads; `gather` can use different offsets for each head.", "Unsqueeze the `(Hkv,b)` index on the feature axis, expand it to `(Hkv,b,D)`, then gather tokens along `dim=1`."],
    systems="""
Independent subsets can require additional position maps and specialized attention kernels.
A logical mask over an unchanged dense tensor does not produce the intended physical savings.
Equal per-head budgets keep shapes rectangular here. Adaptive per-head budgets can create
ragged layouts, which notebook 13 treats as an allocation problem rather than a kernel exercise.
""",
    interview=[("Why does GQA complicate head-specific selection?", "Several query heads share a KV head. Independent query-head copies can multiply stored KV. A practical policy must aggregate sharing-group preferences or explicitly account for duplication."),
               ("Why are per-head positions required?", "The same local offset can identify a different historical token in each head, so one shared mapping no longer describes the cache.")],
    extensions="Given `(Hq,T)` query-head scores and an explicit query-to-KV mapping, implement mean and maximum group reductions. Explain how each favors different attention patterns.",
    sources=[("SnapKV", "https://arxiv.org/abs/2404.14469", "SnapKV motivates head-dependent prompt selection; the exercise uses explicitly stored KV-head groups.")],
),
dict(
    slug="11_layer_specific_eviction", title="Layer-specific eviction", priority="Important", difficulty="Hard",
    prerequisites="10 head-specific gathering; ragged arrays", minutes="75–105", functions=["layer_specific_gather"],
    lesson=r"""
Transformer layers need not receive identical cache budgets. They represent different stages
of computation and may exhibit different attention patterns. Layer-specific retention adds
a budget vector $(B_0,\ldots,B_{L-1})$ and potentially different retained positions per layer.
This notebook separates applying those budgets from deciding how to allocate them.

Input K/V have shape $(L,H_{kv},T,D)$. Each layer gets one score vector of length $T$, already
aggregated across its heads. Within a layer, all KV heads retain the same subset. Across
layers, counts and IDs may differ. Return a list of layer records rather than padding all
layers to the largest budget; padding would obscure the intended memory reduction.

With equal $H_{kv},D$, dtype size $s$, and batch size one, payload bytes are
$$2H_{kv}Ds\sum_{\ell=0}^{L-1}\min(B_\ell,T).$$
The factor 2 accounts for both keys and values. If head counts, dimensions, or dtypes differ
across layers, each layer needs its own byte cost. Counting selected positions alone would
then be an incorrect global memory budget.

A small budget in one layer can remove a useful dependency even if other layers retain that
position. More context in lower layers is one researched allocation pattern, not a theorem
that every model or task should follow. A policy should be evaluated over complete forward
passes, not just score sums measured independently at each layer.
""",
    example="""
Three layers with budgets `[4,2,1]` and two KV heads store `2*(4+2+1)=14` KV pairs,
not 7 and not `3*2*4=24`. The output token dimensions are 4, 2, and 1, so the result
is naturally a list of different-sized records.
""",
    demo='''
budgets = torch.tensor([8, 6, 4, 2]); uniform = torch.full((4,), 5)
fig, ax = plt.subplots(figsize=(7, 3))
x = torch.arange(4)
ax.bar(x-.18, uniform, .36, label='Uniform'); ax.bar(x+.18, budgets, .36, label='Layer-specific')
ax.set(xlabel='Layer', ylabel='Retained positions per head', xticks=x, title='Equal total slots, different depth allocation')
ax.legend(); plt.show()
print('Both totals:', int(budgets.sum()), 'positions summed over layers (before multiplying by KV heads).')
''',
    predict="If a dense output is padded to shape `(4,2,8,D)`, has the nonuniform budget reduced its allocated tensor bytes?",
    problem="""
Implement `layer_specific_gather(positions, k, v, scores, budgets)`.

**When you call it:** All layers of one request start with the same candidate positions.
The caller has already computed scores and assigned layer budgets. Your job is to apply
each budget, not allocate a global budget or update scores.

| Parameter | Type / shape | What it represents |
|---|---|---|
| `positions` | Long tensor `(T,)` | Sorted, unique absolute positions shared by all input layers and heads. |
| `k` | Float tensor `(L, Hkv, T, D)` | Keys for `L` layers, `Hkv` stored heads per layer, `T` candidates, and `D` features per key. |
| `v` | Float tensor `(L, Hkv, T, D)` | Values with the same axes and order. |
| `scores` | Finite float tensor `(L, T)` | Already-aggregated token priorities for each layer. All heads in a layer use that one score row and keep the same positions. |
| `budgets` | Sequence of `L` Python ints | `budgets[layer]` caps the number of distinct positions kept in that layer. Each retained position stores `Hkv` K/V pairs there. |

**Return and edge cases:** Return a length-`L` list of dicts with `positions`, `k`, and `v`.
Layer `l` keeps `b_l=min(budgets[l],T)` positions by score, breaking ties by smaller
position. Its output shapes are `(b_l,)`, `(Hkv,b_l,D)`, `(Hkv,b_l,D)`. Return aligned,
chronological, independent tensors without padding. Raise `ValueError` for a budget-length
mismatch or any negative budget. Empty `T` and zero layer budgets are valid.

Target: `O(L*T log T + Hkv*D*sum(b_l))`.
""",
    starter='''
def layer_specific_gather(positions, k, v, scores, budgets):
    """Apply independent layer budgets and return physically unpadded records."""
    # TODO: gather along each layer's TOKEN axis, preserving its head axis.
    raise NotImplementedError("Implement layer_specific_gather")
''',
    tests='''
def test_exercise():
    p = torch.tensor([1, 3, 7, 9]); k = torch.empty((3, 2, 4, 1), dtype=torch.float64)
    for layer in range(3):
        for head in range(2): k[layer, head, :, 0] = 1000*layer+100*head+p
    scores = torch.tensor([[9., 8., 7., 6.], [0., 9., 0., 8.], [0., 0., 9., 0.]], dtype=k.dtype)
    out = layer_specific_gather(p, k, -k, scores, [4, 2, 1])
    assert len(out) == 3
    for layer, expected in enumerate([[1, 3, 7, 9], [3, 9], [7]]):
        entry = out[layer]; assert_ids(entry['positions'], expected)
        assert entry['k'].shape == (2, len(expected), 1)
        for head in range(2):
            assert_tensor_equal(entry['k'][head, :, 0], 1000*layer+100*head+torch.tensor(expected, dtype=k.dtype))
        assert_tensor_equal(entry['v'], -entry['k'])
        assert_independent(entry['k'], k)
    assert sum(e['k'].nbytes+e['v'].nbytes for e in out) == 2*2*1*k.element_size()*7
    zeros = layer_specific_gather(p, k, -k, scores, [0, 0, 0])
    assert all(e['k'].shape == (2, 0, 1) for e in zeros)
    empty = layer_specific_gather(p[:0], k[:, :, :0], -k[:, :, :0], scores[:, :0], [2, 3, 4])
    assert all(len(e['positions']) == 0 for e in empty)
    with expect_raises(ValueError):
        layer_specific_gather(p, k, -k, scores, [2])
    with expect_raises(ValueError):
        layer_specific_gather(p, k, -k, scores, [2, -1, 2])
''',
    lab='''
def run_lab():
    rng = torch.Generator().manual_seed(11); p = torch.arange(8)
    k = torch.randn((4, 2, 8, 3), generator=rng); v = torch.randn(k.shape, generator=rng)
    scores = torch.rand((4, 8), generator=rng)
    for budgets in [[5, 5, 5, 5], [8, 6, 4, 2]]:
        out = layer_specific_gather(p, k, v, scores, budgets)
        payload = sum(e['k'].nbytes+e['v'].nbytes for e in out)
        print('Budgets:', budgets, 'KV payload bytes:', payload)
        print('Position maps:', [e['positions'].tolist() for e in out])
''',
    hints=["Inside one layer, K has shape `(Hkv,T,D)`, so its token axis is 1.", "`tensor.index_select(1, offsets)` avoids advanced-indexing axis-order surprises.", "A list of per-layer arrays represents different lengths without padding."],
    systems="""
Irregular budgets can conflict with batching, block allocation, and kernel assumptions.
A saved logical slot may not release a whole physical page. This lab measures PyTorch payload
bytes, excluding IDs, scores, scratch storage, allocator overhead, and fragmentation. It also
does not prove that any particular depth allocation preserves generation quality.
""",
    interview=[("Why not use a rectangular tensor?", "Padding all layers to the maximum length allocates unused slots. A ragged list or block layout can represent the intended savings, but requires compatible execution support."),
               ("Does doubling one layer's budget compensate for deleting another layer's cache?", "There is no general equivalence: different layers perform different computations, and a missing dependency at one layer may not be repaired by storage elsewhere.")],
    extensions="Support different per-layer head counts and dimensions using lists as input. Convert a byte budget into feasible layer allocations and account for page rounding.",
    sources=[("PyramidKV", "https://arxiv.org/abs/2406.02069", "PyramidKV motivates nonuniform cache allocation across transformer depth.")],
),
dict(
    slug="12_periodic_eviction", title="Periodic eviction", priority="Important", difficulty="Medium–Hard",
    prerequisites="05 scoring; 08 dynamic state transitions", minutes="60–90", functions=["periodic_step"],
    lesson=r"""
Ranking every token at every step can cost more than the cache savings justify. A periodic
policy performs expensive score-based selection every $N$ decode steps. Statistics may still
be updated cheaply between selection events; the period governs the decision schedule.
Static, periodic, and every-step dynamic selection are points on a timing axis, independent
of the choice of score or the per-head/per-layer granularity.

Skipping selection does not suspend a memory limit. This notebook keeps a strict returned
budget $B$: at scheduled steps, choose top scores; otherwise, apply FIFO overflow eviction.
That cheap fallback is part of the policy. A token removed by FIFO between scheduled steps
cannot return when the next full ranking occurs.

Steps are one-based: a full ranking runs when `step % interval == 0`. With interval 1,
every step ranks by score. With a very large interval, the exercise behaves like FIFO until
the first scheduled event. The newest token is not protected on ranking steps and may itself
lose; this differs explicitly from notebook 08's admission rule.

An alternative design can allow temporary growth between events. If a full ranking returns
$B$ entries and one arrives per step, the pre-ranking candidate peak can reach $B+N$.
Such a design needs physical headroom; it cannot claim a hard $B$-entry memory bound. Compare
decision frequency, cheap overflow behavior, and transient allocation separately.
""",
    example="""
Budget 2, interval 3, resident `[0,1]` with scores `[10,1]`:
step 2 appends position 2 (score 2), and FIFO fallback returns `[1,2]`.
At step 3, append position 3 (score 0), rank `[1,2,3]`, and retain `[1,2]`.
Position 0's large score cannot save it after step 2 already removed its KV.
""",
    demo='''
steps = torch.arange(1, 17); interval = 4
fig, ax = plt.subplots(figsize=(9, 2.5))
ax.bar(steps, torch.where(steps % interval == 0, 1., .15), color=['#3f6d9c' if step % interval == 0 else '#dc8745' for step in steps.tolist()])
ax.set(xlabel='One-based decode step', ylabel='Illustrative decision cost', xticks=steps,
       title='Full ranking every fourth step; cheap overflow handling between events')
plt.show()
''',
    predict="If a high-score old token reaches the FIFO boundary one step before ranking, will the next ranking recover it? What memory would a no-fallback version require?",
    problem="""
Implement `periodic_step(positions, scores, new_position, new_score, step, budget, interval)`.

**When you call it:** One token is arriving. The caller provides the old positions and
their scores for this decision, plus one new position and score. No K/V or attention
tensors enter the function. You schedule eviction and keep the score rows aligned; you
don't recompute the scores.

| Parameter | Type / shape | What it represents |
|---|---|---|
| `positions` | Long tensor `(T,)` | Sorted, unique absolute positions in the cache **before** the append. |
| `scores` | Finite float tensor `(T,)` | The old entries' scores as provided by the caller for this step, aligned with `positions`. |
| `new_position` | Python int | Absolute position of the one new token, greater than all resident positions. |
| `new_score` | Python numeric scalar | Already-computed score of that new token; use the dtype of `scores` when appending it. |
| `step` | Python int | One-based decode-step counter. This is not the token's absolute position or the number of entries resident. |
| `budget` | Python int | Hard cap on survivors after **every** call, including nonranking steps. |
| `interval` | Python int | Number of decode steps between scheduled rankings. For `interval=3`, rank on steps 3, 6, 9, and so on. |

**Return and edge cases:** Append the new pair. On scheduled steps keep the top
`min(budget,T+1)` by score, breaking ties by smaller position. Otherwise keep the newest
entries by FIFO. Return `(kept_positions, kept_scores, did_rank)` chronologically,
without mutation. The Boolean flag reports whether ranking was scheduled even when no
overflow occurred. Raise `ValueError` for negative budget, `interval<1`, or `step<1`.
Zero budget is valid. Target: linear cheap steps and
`O(T log T)` scheduled steps; copying API costs remain.
""",
    starter='''
def periodic_step(positions, scores, new_position, new_score, step, budget, interval):
    """Schedule score-based rankings while enforcing a FIFO overflow fallback."""
    # TODO: append, choose scheduled or cheap branch, gather IDs and scores.
    raise NotImplementedError("Implement periodic_step")
''',
    tests='''
def test_exercise():
    p = torch.tensor([0, 1]); s = torch.tensor([10., 1.])
    ids, scores, flag = periodic_step(p, s, 2, 2., 2, 2, 3)
    assert_ids(ids, [1, 2]); assert_tensor_close(scores, [1., 2.]); assert not flag
    ids, scores, flag = periodic_step(ids, scores, 3, 0., 3, 2, 3)
    assert_ids(ids, [1, 2]); assert flag and 0 not in ids
    assert_ids(periodic_step(p, s, 2, 0., 1, 2, 1)[0], [0, 1])
    assert_ids(periodic_step(p, torch.ones(2), 2, 1., 3, 2, 3)[0], [0, 1])
    gp = torch.tensor([10, 30])
    assert_ids(periodic_step(gp, s, 99, 0., 3, 2, 3)[0], [10, 30])
    assert_ids(periodic_step(gp, s, 99, 0., 2, 2, 3)[0], [30, 99])
    for step in [1, 3]:
        out, values, flag = periodic_step(p, s, 2, 2., step, 0, 3)
        assert_ids(out, []); assert len(values) == 0
        assert flag == (step == 3)
    _, _, flag = periodic_step(torch.tensor([], dtype=torch.long), torch.tensor([]), 0, 1., 3, 5, 3)
    assert flag
    assert_tensor_equal(p, [0, 1]); assert_tensor_equal(s, [10., 1.])
    with expect_raises(ValueError):
        periodic_step(p, s, 2, 1., 0, 2, 3)
    with expect_raises(ValueError):
        periodic_step(p, s, 2, 1., 1, 2, 0)
    with expect_raises(ValueError):
        periodic_step(p, s, 2, 1., 1, -1, 3)
''',
    lab='''
def run_lab():
    for interval in [1, 3, 20]:
        p = torch.tensor([], dtype=torch.long); scores = torch.tensor([]); rankings = 0
        for step in range(1, 13):
            token = step-1
            score = 10. if token == 0 else 1.
            p, scores, flag = periodic_step(p, scores, token, score, step, 4, interval)
            rankings += int(flag)
            assert len(p) <= 4
        print('Interval', interval, 'full rankings', rankings, 'final IDs', p.tolist())
    print('Try changing both the interval and budget; explain the loss of token 0.')
''',
    hints=["Scheduling depends on step, not on current cache length.", "Unscheduled steps still need a capacity rule.", "A ranking flag can be true even when the candidate count is smaller than the budget."],
    systems="""
Ranking cost is amortized across roughly $N$ steps, but this copying exercise still touches
arrays on every transition. Real speedups depend on statistic collection, GPU sorting,
compaction, synchronization, and the fallback data structure. The returned bound excludes
the transient appended candidate and output-copy allocations.
""",
    interview=[("Does periodic selection imply periodic score updates?", "No. Scores can update every step while ranking is periodic. The cadence of observations and the cadence of decisions are separate choices."),
               ("Why isn't 'evict every N steps' a complete specification?", "It leaves overflow behavior, transient memory, schedule origin, and candidate admission undefined. Those choices determine correctness and the actual memory bound.")],
    extensions="Implement a headroom variant with no FIFO fallback. Track returned and candidate peaks and verify the `B+N` candidate bound under one-token arrivals.",
    sources=[("H₂O: Heavy-Hitter Oracle", "https://arxiv.org/abs/2306.14048", "Related reading on importance-based generation-time retention. The periodic/FIFO schedule is a teaching design, not an attributed H₂O rule.")],
),
dict(
    slug="13_adaptive_cache_budgets", title="Adaptive cache budgets", priority="Important", difficulty="Hard",
    prerequisites="10–11 head/layer budgets; greedy algorithms", minutes="90–120", functions=["allocate_budget"],
    lesson=r"""
Selection asks which entries survive within a group. Allocation asks how many slots each
head, layer, or request receives. Adaptive budgets move slots toward groups expected to use
them more effectively, while respecting a global resource constraint and any minimums.

This interview problem makes the objective precise. Group $g$ has nonnegative, nonincreasing
marginal gains $\Delta_{g,1},\ldots,\Delta_{g,C_g}$. Utility at budget $b$ is the prefix sum
$U_g(b)=\sum_{j=1}^{b}\Delta_{g,j}$. Choose integer budgets to maximize
$$\sum_g U_g(b_g)\quad\text{subject to}\quad m_g\le b_g\le C_g,\;\sum_g b_g=M.$$
Start with mandatory minimums $m_g$. Repeatedly give the next slot to the group with the
largest available next marginal gain. Ties favor the smaller group index.

Why is greedy justified? Every group's marginal gains diminish, so choosing its next gain
unlocks no larger later gain. The best available next marginal can be exchanged with a
lower-valued optional choice in an optimum without violating the prefix constraint. Repeating
this exchange gives an optimal allocation. If marginal gains are not nonincreasing, an
initially unattractive slot could unlock a huge later gain, and this argument fails.

To derive one such gain curve, sort a group's attention mass in descending order. Under
the surrogate that utility is retained mass, the next slot adds the next sorted mass.
A sharp head may earn most of its utility with few entries; a diffuse head may gain more
from the next slot even when both heads have total attention mass one.

The guarantees apply only to this separable, equal-slot-cost surrogate. Attention-derived gains
are estimates, utilities across layers can interact, and a slot with more KV heads costs more
bytes. Production allocation needs those limitations made explicit, rather than treating a
greedy slot assignment as globally optimal language-model behavior.
""",
    example="""
Gains `[[9,4,1], [8,7,2]]`, minimums `[1,1]`, total 4:
start `[1,1]`. Next available gains are 4 and 7, so allocate to group 1.
Then gains are 4 and 2, so allocate to group 0. Final `[2,2]`, utility `9+4+8+7=28`.
""",
    demo='''
gains = [torch.tensor([9., 4., 1.]), torch.tensor([8., 7., 2.])]
fig, ax = plt.subplots(figsize=(7, 3))
for g, values in enumerate(gains):
    ax.plot(torch.arange(4), torch.cat((values.new_zeros(1), values.cumsum(dim=0))), marker='o', label=f'Group {g}')
ax.set(xlabel='Allocated slots', ylabel='Prefix utility', title='Diminishing returns make marginal allocation tractable')
ax.legend(); plt.show()
''',
    predict="If gains become `[1,100]` for one group, why might picking the largest currently available gain fail? Give a two-group counterexample.",
    problem="""
Implement `allocate_budget(gains, total, minimums) -> integer allocation vector`.

**When you call it:** The caller has estimated how much each available slot would help each
group, such as a head or layer. You assign counts; there are no positions or K/V tensors
to move. The exercise assumes all slots cost the same amount.

| Parameter | Type / shape | What it represents |
|---|---|---|
| `gains` | List of `G` one-dimensional CPU tensors | `gains[group][j]` is the **extra** utility of growing that group's allocation from `j` to `j+1`. Each row is finite, nonnegative, and nonincreasing. Its length is that group's maximum available slots and can be zero. |
| `total` | Python int | Exact number of slots to assign across all groups, **including** minimums, in slots rather than bytes. |
| `minimums` | Sequence of `G` Python ints | Required floor for each group. For floor 2, the first two slots are already assigned and the next available gain is `gains[group][2]`, if present. |

**Return and edge cases:** Allocate exactly `total` slots, starting at the minimums.
Choose the largest available next gain, breaking ties by smaller group index. Return a
`(G,)` CPU long tensor of counts without mutating inputs. Raise `ValueError` for a
minimum-length mismatch, negative total, a minimum outside its group's capacity, total
below the sum of minimums, or total above the combined capacities. An empty group list
with total 0 is valid. Gain ordering is assumed. With `G` groups and
`R = total - sum(minimums)` optional
slots, aim for `O(G + R*G)` by scanning or `O(G + R*log(G+1))` with a heap.
""",
    starter='''
def allocate_budget(gains, total, minimums):
    """Allocate equal-cost slots under diminishing returns and minimum reservations."""
    # TODO: validate feasibility, initialize minima, allocate by next marginal.
    raise NotImplementedError("Implement allocate_budget")
''',
    tests='''
def test_exercise():
    from itertools import product
    gains = [torch.tensor([9., 4., 1.]), torch.tensor([8., 7., 2.])]
    assert_ids(allocate_budget(gains, 4, [1, 1]), [2, 2])
    assert_ids(allocate_budget([torch.tensor([1., 1.]), torch.tensor([1., 1.])], 2, [0, 0]), [2, 0])
    assert_ids(allocate_budget([torch.tensor([]), torch.tensor([2.])], 1, [0, 0]), [0, 1])
    assert_ids(allocate_budget([], 0, []), [])
    assert_ids(allocate_budget(gains, 2, [1, 1]), [1, 1])
    with expect_raises(ValueError):
        allocate_budget(gains, 1, [1, 1])
    with expect_raises(ValueError):
        allocate_budget(gains, 7, [0, 0])
    with expect_raises(ValueError):
        allocate_budget(gains, 2, [4, 0])
    with expect_raises(ValueError):
        allocate_budget(gains, 2, [-1, 0])
    with expect_raises(ValueError):
        allocate_budget(gains, 2, [0])
    with expect_raises(ValueError):
        allocate_budget(gains, -1, [0, 0])
    # Exhaustive small instances verify the optimization objective independently.
    rng = torch.Generator().manual_seed(13)
    for _ in range(15):
        g = [torch.randint(0, 10, (3,), generator=rng).sort(descending=True).values for _ in range(3)]
        total = int(torch.randint(3, 10, (), generator=rng)); mins = [1, 1, 1]
        result = allocate_budget(g, total, mins)
        assert result.sum() == total and torch.all(result >= torch.tensor(mins)) and torch.all(result <= 3)
        utility = lambda a: sum(float(row[:int(b)].sum()) for row, b in zip(g, a))
        optimum = max(utility(a) for a in product(range(1, 4), repeat=3) if sum(a) == total)
        assert utility(result) == optimum
''',
    lab='''
def run_lab():
    workloads = {
        'Head 0 sharp': [torch.tensor([.55, .25, .12, .08]), torch.tensor([.27, .26, .24, .23])],
        'Head 1 sharp': [torch.tensor([.27, .26, .24, .23]), torch.tensor([.55, .25, .12, .08])]}
    for name, gains in workloads.items():
        allocation = allocate_budget(gains, 6, [1, 1])
        utility = sum(row[:int(b)].sum() for row, b in zip(gains, allocation))
        uniform = sum(row[:3].sum() for row in gains)
        print(name, 'allocation', allocation.tolist(), 'retained mass', round(utility.item(), 3),
              'uniform retained mass', round(uniform.item(), 3))
    print('A larger future budget admits more candidates; it cannot restore already-evicted KV by itself.')
''',
    hints=["Feasibility includes both per-group minima and the global total.", "At allocation b[g], the next optional gain is `gains[g][b[g]]`.", "A full group is not eligible. Resolve equal gains by index before incrementing one group."],
    systems="""
Actual allocations can oscillate as scores fluctuate; smoothing and change costs can help.
The reference heap reads CPU scores as Python scalars. Reading GPU scores with `.item()`
one at a time can force synchronization, so this is a scheduler exercise, not a GPU allocator.
Growing a budget only provides room for available or future KV, not missing historical entries.
Fairness minimums, request admission, unequal byte costs, and page rounding complicate a real
scheduler. Ada-KV is a research example of adaptive allocation; this utility optimizer is a
generic interview model, not its complete objective or implementation.
""",
    interview=[("Why is the concavity assumption necessary?", "Diminishing marginal gains make each next choice compatible with the prefix constraint. With increasing gains, a low first reward can unlock a large second reward, so local greedy choices can fail."),
               ("What changes with unequal slot costs?", "A fixed count is no longer a fixed byte budget. The allocation becomes a different constrained problem; choosing the largest raw marginal gain has no general optimality guarantee.")],
    extensions="Replace scans with a heap and compare outputs. Add unequal byte costs and construct a case where gain-per-byte greedy is also suboptimal for indivisible allocations.",
    sources=[("Ada-KV", "https://arxiv.org/abs/2407.11550", "Ada-KV studies adaptive cache-budget allocation rather than assigning the same capacity to every head.")],
),
dict(
    slug="14_learned_eviction", title="Learned eviction", priority="Advanced", difficulty="Hard",
    prerequisites="07 scoring; 08 online causality; gradients and binary cross-entropy", minutes="120–150",
    functions=["train_ranker", "learned_select"],
    lesson=r"""
Handwritten scores use past attention or recency as proxies for future usefulness. A learned
policy fits a predictor from features available at decision time. Its labels or rewards can
use future observations during offline training; its inference features cannot. That boundary
is central to a valid experiment.

This lab trains a small logistic classifier as a ranking surrogate. A token feature vector
contains a past-attention feature, recency, and a key-magnitude proxy. The binary target
means that the token will be useful in a later synthetic continuation. For features $x$,
$z=x^\top w+b$, $p=\sigma(z)$, and $n$ training rows:
$$L=\frac1n\sum_i[\log(1+e^{z_i})-y_i z_i]+\frac{\alpha}{2}\|w\|_2^2.$$
The gradients are $\nabla_w L=X^\top(p-y)/n+\alpha w$ and
$\partial_b L=\operatorname{mean}(p-y)$. Do not regularize the bias. Use full-batch gradient
descent, then retain the largest logits. Sigmoid is monotone, so computing it at selection
time would not change the ranking.

Split complete episodes before training. Randomly mixing tokens from the same prompt into
training and evaluation can leak shared context. Any feature normalization must be fitted
on training data only; our synthetic features are already generated on a common scale.
Future-derived labels belong only in training or offline evaluation, never in `learned_select`.

This supervised linear predictor is intentionally smaller than a research policy. Learned
eviction can also use pairwise/listwise ranking, imitation, or reinforcement learning. Predicting
binary utility ignores relative value and interactions; classification loss is only a surrogate
for retaining useful context. Evaluate top-budget utility and whole-model quality separately.
""",
    example="""
With two features, initial weights/bias zero, training rows `[[1,0],[0,1]]`, labels `[1,0]`,
and learning rate 0.2: probabilities are `[0.5,0.5]`, weight gradient `[-0.25,0.25]`,
and bias gradient 0. One update gives weights `[0.05,-0.05]`, bias 0.
The initial loss is `log(2)`. Check this tiny case before training a larger dataset.
""",
    demo='''
rng = torch.Generator().manual_seed(14)
past = torch.rand(120, generator=rng); recent = torch.rand(120, generator=rng)
future_probability = 1/(1+torch.exp(-(4*past + 2*recent - 3)))
fig, ax = plt.subplots(figsize=(6, 4))
sc = ax.scatter(past, recent, c=future_probability, cmap='viridis', vmin=0, vmax=1)
fig.colorbar(sc, ax=ax, label='Synthetic future usefulness probability')
ax.set(xlabel='Past attention feature', ylabel='Recency feature', title='Fit a proxy using only observable features')
plt.show()
print('The color is a training/evaluation target; it must not be an inference feature.')
''',
    predict="Would adding the next query's attention as a feature improve offline scores? Why would that make the deployed eviction policy invalid?",
    problem="""
Implement both functions with PyTorch tensor operations. Compute the training gradients
yourself; do not use autograd, an optimizer, or a built-in loss in the exercise cell.

**Offline training: `train_ranker(x, y, epochs=300, learning_rate=0.1, l2=0.0)`**

| Parameter | Type / shape | What it represents |
|---|---|---|
| `x` | Finite float tensor `(N, F)` | `N >= 1` token examples with `F >= 1` features available at their decision times. Rows can come from different training episodes. |
| `y` | Float tensor `(N,)` | Aligned binary targets: 1 if that example was useful later, 0 otherwise. These future-derived labels are for training only. |
| `epochs` | Python int | Number of full-batch updates. Every update uses all `N` rows. |
| `learning_rate` | Python float | Positive multiplier on the gradient update. |
| `l2` | Python float | Nonnegative strength of the weight penalty; the bias is not penalized. |

**Return:** `(w,b,losses)` with shapes `(F,)`, `()`, and `(epochs,)`. Start the weight
and bias tensors at zero, and record the stable regularized loss **before** each update.
Zero epochs returns zero parameters and an empty loss tensor. Use `torch.sigmoid` for
probabilities and `torch.logaddexp` for the loss. Raise `ValueError` for negative epochs,
nonpositive learning rate, or negative `l2`.

**Online selection: `learned_select(positions, features, w, b, budget)`**

| Parameter | Type / shape | What it represents |
|---|---|---|
| `positions` | Long tensor `(T,)` | Sorted, unique absolute positions of currently available candidates. |
| `features` | Finite float tensor `(T, F)` | Current features, one row per candidate. Feature meanings and column order match `x`. No future labels. |
| `w` | Float tensor `(F,)` | Fitted feature weights, typically from `train_ranker`. |
| `b` | Scalar float tensor or Python float | Fitted bias added to each candidate's logit. |
| `budget` | Python int | Maximum number of candidate positions to retain. |

**Return:** The highest-logit `min(budget,T)` positions as a chronological long tensor.
Break ties by smaller absolute position. Empty candidates and zero budget are valid;
negative budget raises `ValueError`. Do not mutate inputs in either function. Target training cost:
`O(epochs*N*F)` time, `O(N+F)` extra working storage, excluding loss history.
""",
    starter='''
def train_ranker(x, y, epochs=300, learning_rate=0.1, l2=0.0):
    """Fit a binary utility surrogate using stable full-batch gradient descent."""
    # TODO: initialize, record loss, compute gradients, update parameters.
    raise NotImplementedError("Implement train_ranker")


def learned_select(positions, features, w, b, budget):
    """Rank observable token features; no future target is available here."""
    # TODO: compute logits, select with deterministic ties, return chronology.
    raise NotImplementedError("Implement learned_select")
''',
    tests='''
def test_exercise():
    x = torch.eye(2); y = torch.tensor([1., 0.])
    w, b, losses = train_ranker(x, y, epochs=1, learning_rate=.2)
    assert_tensor_close(w, [.05, -.05]); assert_tensor_close(b, 0., rtol=0, atol=1e-7)
    assert_tensor_close(losses, [math.log(2)])
    w0, b0, loss0 = train_ranker(x, y, epochs=0)
    assert_tensor_equal(w0, [0., 0.]); assert b0 == 0 and loss0.shape == (0,)
    # Second update verifies regularization and bias handling independently.
    w, b, losses = train_ranker(x, y, epochs=2, learning_rate=.2, l2=.5)
    p1 = 1/(1+math.exp(-.05))
    expected0 = .05 - .2*((p1-1)/2 + .5*.05)
    assert_tensor_close(w, [expected0, -expected0]); assert_tensor_close(b, 0., rtol=0, atol=1e-7)
    xb = torch.zeros((4, 2)); yb = torch.ones(4)
    _, bias, _ = train_ranker(xb, yb, epochs=2, learning_rate=.2, l2=2.)
    assert_tensor_close(bias, .1 + .2*(1-1/(1+math.exp(-.1))))
    xs = torch.tensor([[-2.], [-1.], [1.], [2.]]); ys = torch.tensor([0., 0., 1., 1.])
    w, b, losses = train_ranker(xs, ys, epochs=150, learning_rate=.2)
    assert torch.isfinite(losses).all() and losses[-1] < losses[0]/3
    assert torch.all(((xs @ w+b)>0) == ys.bool())
    # Stable loss and sigmoid must survive very large post-update logits.
    _, _, extreme_loss = train_ranker(torch.tensor([[1000.], [-1000.]]),
                                     torch.tensor([0., 1.]), epochs=2, learning_rate=.1)
    assert torch.isfinite(extreme_loss).all()
    features = torch.tensor([[1., -2.], [0., 1.], [3., .5]], dtype=torch.float64)
    labels = features.new_tensor([1., 0., 0.])
    weights_oracle = features.new_zeros(2).requires_grad_()
    bias_oracle = features.new_zeros(()).requires_grad_()
    history = []
    for _ in range(4):
        objective = torch.nn.functional.binary_cross_entropy_with_logits(features @ weights_oracle + bias_oracle, labels)
        objective = objective + .15 * weights_oracle.square().sum()
        history.append(objective.detach())
        grad_weights, grad_bias = torch.autograd.grad(objective, (weights_oracle, bias_oracle))
        weights_oracle = (weights_oracle - .17 * grad_weights).detach().requires_grad_()
        bias_oracle = (bias_oracle - .17 * grad_bias).detach().requires_grad_()
    fitted, offset, history_manual = train_ranker(features, labels, epochs=4, learning_rate=.17, l2=.3)
    assert_tensor_close(fitted, weights_oracle.detach())
    assert_tensor_close(offset, bias_oracle.detach())
    assert_tensor_close(history_manual, torch.stack(history))
    ids = torch.tensor([1, 4, 9])
    assert_ids(learned_select(ids, torch.tensor([[1.], [0.], [2.]]), torch.tensor([1.]), 1000., 2), [1, 9])
    assert_ids(learned_select(ids, torch.zeros((3, 1)), torch.tensor([1.]), 0., 2), [1, 4])
    assert_ids(learned_select(ids, torch.zeros((3, 1)), torch.tensor([1.]), 0., 0), [])
    assert_ids(learned_select(ids[:0], torch.empty((0, 1)), torch.ones(1), 0., 2), [])
    with expect_raises(ValueError):
        train_ranker(x, y, epochs=-1)
    with expect_raises(ValueError):
        train_ranker(x, y, learning_rate=0)
    with expect_raises(ValueError):
        train_ranker(x, y, l2=-1)
    with expect_raises(ValueError):
        learned_select(ids, torch.zeros((3, 1)), torch.ones(1), 0., -1)
''',
    lab='''
def run_lab():
    rng = torch.Generator().manual_seed(140)
    def episode(shift=False):
        length = 32
        past = torch.randn(length, generator=rng)
        recency = torch.linspace(-1, 1, length)
        key_proxy = torch.randn(length, generator=rng).abs() - .8
        features = torch.stack((past, recency, key_proxy), dim=1)
        teacher = torch.tensor([-2.5 if shift else 2.5, 1.5, -1.2])
        labels = (torch.rand(length, generator=rng) < (features @ teacher).sigmoid()).float()
        return features, labels
    train_episodes = [episode() for _ in range(40)]
    test_episodes = [episode() for _ in range(15)]
    shifted_episodes = [episode(True) for _ in range(15)]
    x = torch.cat([e[0] for e in train_episodes]); y = torch.cat([e[1] for e in train_episodes])
    w, b, losses = train_ranker(x, y, epochs=350, learning_rate=.15, l2=.01)
    print('Fitted weights:', w.round(decimals=3), 'bias:', round(float(b), 3))
    for name, episodes in [('Held-out episodes', test_episodes), ('Shifted episodes', shifted_episodes)]:
        learned_utility = []; past_utility = []; recent_utility = []; oracle_utility = []
        for features, labels in episodes:
            kept = learned_select(torch.arange(32), features, w, b, 8)
            past_only = features[:, 0].argsort(descending=True, stable=True)[:8]
            learned_utility.append(labels[kept].sum())
            past_utility.append(labels[past_only].sum())
            recent_utility.append(labels[-8:].sum())
            oracle_utility.append(min(8., labels.sum()))  # offline upper bound, never an online policy
        print(name, 'useful selected / 8:', round(float(sum(learned_utility) / len(learned_utility)), 2),
              'past-only:', round(float(sum(past_utility) / len(past_utility)), 2),
              'recent-only:', round(float(sum(recent_utility) / len(recent_utility)), 2),
              'offline oracle:', round(float(sum(oracle_utility) / len(oracle_utility)), 2))
    fig, ax = plt.subplots(figsize=(7, 3)); ax.plot(losses)
    ax.set(xlabel='Gradient update', ylabel='Training objective', title='Training loss is only one diagnostic')
    plt.show()
''',
    hints=["With p=sigmoid(z), the derivative of binary cross-entropy with respect to z is p-y.", "Use the same old w/b for both gradients, and record loss before updating.", "Ranking logits avoids sigmoid saturation at selection time; ties still need an explicit ID rule."],
    systems="""
Future utility labels can require full-cache traces, expensive rollouts, or task rewards.
Features must be available with acceptable latency, and training on full caches may differ
from deployment after repeated evictions. Distribution shift and policy-induced observation
changes are central risks. The synthetic exercise provides neither a real LLM benchmark nor
evidence that its learned policy is superior to research baselines.
""",
    interview=[("Is future information always leakage?", "Future-derived targets are allowed in offline supervised training and evaluation. Future-derived inference features, test labels used for tuning, or shared episodes across splits can invalidate a claimed deployed result."),
               ("Why can training loss improve while cache quality worsens?", "Classification loss differs from top-budget utility and downstream generation quality; distribution shift and interactions among evicted tokens can also break the surrogate.")],
    extensions="Implement pairwise ranking on episode-local token pairs. Evaluate multiple budgets, add a recency reservation, and test deployment with features recomputed only from surviving tokens.",
    sources=[("Learning to Evict from Key-Value Cache", "https://arxiv.org/abs/2602.10238", "A research example of learned eviction using reinforcement learning; this notebook instead teaches a small supervised surrogate.")],
),
]
