"""Lesson content: chronological eviction and protected tokens."""

LESSONS = [
dict(
    slug="01_fifo_eviction", title="FIFO eviction", priority="Essential", difficulty="Easy",
    prerequisites="Python arrays; no earlier notebook required", minutes="45–60",
    functions=["fifo_append"],
    lesson=r"""
FIFO means first in, first out: admission time, rather than importance, determines the victim.
For an append-only chronological stream, keeping capacity $B$ after appending $M$ tokens is
equivalent to keeping the last $\min(B,T+M)$ entries. A key and its value form one indivisible
cache entry. The absolute position must travel with them.

If $P=[p_0,\ldots,p_{T-1}]$ and new positions are $Q$, the survivor list is the suffix of
$P\Vert Q$ starting at $\max(0,T+M-B)$. This definition handles an append larger than the
entire cache. The cache is configured with a positive capacity $B$ before any tokens arrive.
Its occupancy $T$ starts at zero and grows up to $B$.

FIFO is a useful baseline because it has no attention statistics or scoring overhead.
It assumes recent context is more useful than distant context. A distant variable definition,
instruction, or retrieved fact can therefore vanish just before it is needed. Removing its
KV does not erase every indirect influence it already had on later hidden states, but direct
attention to that entry becomes impossible.

In this stream, FIFO and a last-$W$ token window choose the same survivors when $B=W$.
They describe different things: FIFO specifies a victim order; a window specifies a retained
region. They diverge when admission order differs from token order, or some entries are pinned.
Notebook 02 implements the same chronological policy using reusable storage.
""",
    example="""
| Event | Resident absolute positions, capacity 3 |
|---|---|
| Start | `[10, 11]` |
| Append `[12]` | `[10, 11, 12]` |
| Append `[13, 14]` | `[12, 13, 14]` |
| Append `[15, 16, 17, 18]` | `[16, 17, 18]` |

The position IDs do not become `[0, 1, 2]` after compaction.
""",
    demo="""
capacity = 4
timeline = torch.arange(12)
resident = torch.tensor([[max(0, t-capacity+1) <= p <= t for p in timeline]
                     for t in timeline], dtype=torch.float32)
fig, ax = plt.subplots(figsize=(9, 3))
ax.imshow(resident, aspect='auto', origin='lower', cmap='Blues', vmin=0, vmax=1)
ax.set(xlabel='Absolute token position', ylabel='After append step', title='FIFO: the oldest column leaves first')
plt.show()
print('Capacity 4 at step 8:', timeline[max(0, 8-capacity+1):9])
""",
    predict="At step 8, would raising token 1's attention score change the picture? What happens if a chunk of six tokens arrives at once?",
    problem="""
Implement `fifo_append(k, v, positions, new_k, new_v, new_positions, capacity)`.

**When you call it:** The model has already computed K/V for a chunk of one request. This
exercise handles one layer and one KV head. The caller gives you the cache **before** adding
the chunk and the new entries **separately**. Cache creation sets and validates the capacity
once. This stateless helper gets that same configured limit on every append.

| Parameter | Type / shape | What it represents |
|---|---|---|
| `k` | Float tensor `(T, D)` | Keys for the `T` tokens already in the cache; `D` is the vector width. |
| `v` | Float tensor `(T, D)` | Values for the same tokens, in the same row order. |
| `positions` | Long tensor `(T,)` | Absolute sequence positions of the cached rows. Row `i` in both tensors belongs to `positions[i]`. |
| `new_k` | Float tensor `(M, D)` | Keys for `M` new tokens. `M` can be zero, one, or many. For one token the shape is `(1, D)`, not `(D,)`. |
| `new_v` | Float tensor `(M, D)` | Values for those same `M` tokens. |
| `new_positions` | Long tensor `(M,)` | Absolute sequence positions of the new rows, in matching order. |
| `capacity` | Positive Python int | Configured maximum number of stored token positions. Current occupancy is `T = positions.numel()`, which may be zero or smaller than the limit. |

**Assume** all tensors are aligned and on the same device, and all K/V tensors share a dtype.
Positions are strictly increasing across the two chunks but needn't be contiguous. Assume
`capacity >= 1` and `T <= capacity`. No capacity validation or cache resizing is required.
A one-token decode append typically
has `M=1`; a prefill chunk can have `M>1`. You could also use this API after
[speculative verification](https://arxiv.org/abs/2211.17192) to append multiple committed
tokens whose target-model K/V are ready. Rejected drafts and tokens without computed K/V
aren't passed in.

**Example call:** If `positions=[10, 11]`, `new_positions=[12, 13, 14]`, and `D=2`, the
old K/V tensors each have shape `(2, 2)`, the new tensors each have shape `(3, 2)`, and there
are five candidates. With `capacity=3`, return positions `[12, 13, 14]` and their K/V rows;
with `capacity=8`, return all five entries with no padding.

**Return and edge cases:** Return `(kept_k, kept_v, kept_positions)` in chronological order,
each with independent storage. Retain exactly `min(capacity, T+M)` tokens. Do not mutate
inputs or return views into them. If both chunks are empty, return empty tensors of the
correct shapes. If the incoming chunk is larger than capacity, keep only its newest
`capacity` rows. The limit applies to the returned cache, not peak temporary memory
inside the function.

You may use PyTorch concatenation and slicing; you may not call another eviction implementation.
Start with linear work in the input data. As a follow-up, slice both chunks **before** concatenating
so the copied elements are proportional to the survivors, even if the incoming chunk is huge.
""",
    starter='''
def fifo_append(k, v, positions, new_k, new_v, new_positions, capacity):
    """Return aligned chronological survivors after a bulk FIFO append."""
    # TODO: append all three tensors and trim consistently.
    raise NotImplementedError("Implement fifo_append")
''',
    tests='''
def test_exercise():
    p = torch.tensor([10, 11]); q = torch.tensor([12, 13, 14])
    k = torch.tensor([[10., 100.], [11., 110.]])
    v = -k; nk = torch.column_stack((q, 10*q)).float(); nv = -nk
    original = k.clone()
    a, b, ids = fifo_append(k, v, p, nk, nv, q, 3)
    assert_ids(ids, [12, 13, 14])
    assert_tensor_equal(a, nk)
    assert_tensor_equal(b, nv)
    assert_tensor_equal(k, original)
    a[0, 0] = -999
    assert nk[0, 0] == 12, "Returned arrays must not alias inputs"
    for capacity in [2, 4, 5, 8]:
        a, b, ids = fifo_append(k, v, p, nk, nv, q, capacity)
        expected = list(range(10, 15))
        expected = expected[len(expected)-min(capacity, len(expected)):]
        assert_ids(ids, expected)
        assert a.shape == b.shape == (len(expected), 2)
        assert_tensor_equal(a[:, 0], ids.to(a.dtype))
        assert_tensor_equal(b, -a)
    kept_k, kept_v, kept_ids = fifo_append(k[:1], v[:1], p[:1], nk[:1], nv[:1], q[:1], 1)
    assert_ids(kept_ids, [12])
    assert_tensor_equal(kept_k, nk[:1])
    assert_tensor_equal(kept_v, nv[:1])
    empty = torch.empty((0, 2)); ep = torch.tensor([], dtype=torch.long)
    assert_ids(fifo_append(empty, empty, ep, empty, empty, ep, 2)[2], [])
    assert_ids(fifo_append(k, v, p, empty, empty, ep, 4)[2], p)
    old_ids = torch.tensor([10, 40])
    new_ids = torch.tensor([70, 110])
    old_keys = torch.arange(8, dtype=torch.float64).reshape(2, 4)[:, ::2]
    new_keys = old_keys + 20
    kept_k, kept_v, kept_ids = fifo_append(old_keys, -old_keys, old_ids,
                                          new_keys, -new_keys, new_ids, 3)
    assert_ids(kept_ids, [40, 70, 110])
    assert_tensor_equal(kept_k, torch.tensor([[4., 6.], [20., 22.], [24., 26.]], dtype=torch.float64))
    assert_tensor_equal(kept_v, -kept_k)
    for source, result in [(old_keys, kept_k), (new_keys, kept_k), (old_ids, kept_ids), (new_ids, kept_ids)]:
        assert_independent(source, result)
''',
    lab='''
def run_lab():
    k = torch.empty((0, 1)); v = k.clone(); positions = torch.tensor([], dtype=torch.long)
    for start, size in [(0, 2), (2, 1), (3, 6)]:
        new_p = torch.arange(start, start+size)
        nk = new_p[:, None].float()
        k, v, positions = fifo_append(k, v, positions, nk, -nk, new_p, 4)
        print('After chunk', new_p.tolist(), 'cache =', positions.tolist())
    print('Fact at position 0 still directly retrievable?', 0 in positions)
''',
    hints=["Think in terms of one combined chronological sequence.", "Count how many candidate rows exceed the configured capacity, if any.", "Use exactly the same slice for K, V, and IDs; explicit copies make ownership clear."],
    systems="""
Concatenation before trimming copies $O((T+M)D)$ data. A trailing slice alone can keep the
entire allocation alive: its `numel()` shrinks while `untyped_storage().nbytes()` does not.
Slicing each input before concatenating avoids copying the dropped entries altogether.
A deque or ring can admit each token in $O(D)$ work with $O(BD)$ persistent
storage. KV eviction only reduces physical memory if storage is actually released or reused;
an attention mask alone still stores all the entries. Peak memory and steady state memory differ.
""",
    interview=[("Why is FIFO not LRU?", "FIFO uses insertion time. LRU changes priority on access. Attention usually touches many tokens at once, so an ordinary CPU cache access model is a poor direct analogy."),
               ("What invariant catches the most dangerous bug?", "Every row in K and V must refer to the same absolute position before and after compaction; correct IDs with incorrect values still produce wrong attention.")],
    extensions="Implement an append-only deque version without concatenation. Compare allocated bytes for bulk appends, then explain why a Python timing result does not predict GPU serving throughput.",
    sources=[("Mistral 7B", "https://arxiv.org/abs/2310.06825", "Related reading on windowed attention and rolling KV storage; this FIFO exercise is a generic baseline.")],
),
dict(
    slug="02_sliding_window", title="Sliding window", priority="Essential", difficulty="Medium",
    prerequisites="01 FIFO; modular arithmetic", minutes="60–90", functions=["RingWindow"],
    lesson=r"""
A last-$W$ token window keeps the most recent $W$ admitted positions. If positions are
contiguous through $t$, its region is $[\max(0,t-W+1),t]$. This notebook uses token **count**,
so gaps in absolute position IDs do not shrink the number of retained entries. An age-based
rule such as $p>t-W$ would behave differently on a gapped stream.

A ring buffer gives these survivors fixed storage. Maintain a cursor for the next write,
a valid count, and arrays with $W$ slots. Once full, every write replaces the oldest entry.
Physical slot order wraps; attention and tests need a logical chronological view. The cursor
tracks insertion count, not absolute token position modulo $W$, because this exercise allows gaps.

The training architecture matters. Window attention built into a model and post-hoc truncation
of a model trained with full attention need not have the same quality. Multiple local-attention
layers can propagate information farther than one layer's window; that does not make an evicted
KV directly addressable again.

For our post-append cache, the current token counts toward $W$. Some implementations describe
the preceding $W$ tokens plus the current token instead. State this convention before coding:
an off-by-one changes both memory and the attention mask. In a real decode step, attending
before versus after eviction can likewise change the current output.
""",
    example="""
With `W=3`, physical slots after positions `0,1,2,3` contain `[3,1,2]`.
The next-write cursor is 1, and `view()` must return positions `[1,2,3]`.
Appending position 8 next gives logical `[2,3,8]`, even though IDs have a gap.
""",
    demo='''
width = 4
insertions = torch.arange(11)
fig, ax = plt.subplots(figsize=(8, 3))
ax.scatter(insertions, insertions % width, s=100, c=insertions, cmap='viridis')
for t in insertions:
    ax.annotate(str(t), (t, t % width), xytext=(0, 10), textcoords='offset points', ha='center')
ax.set(xlabel='Insertion number', ylabel='Physical write slot', yticks=range(width),
       title='Logical time increases; physical storage cycles')
ax.set_ylim(-0.5, width)
plt.show()
''',
    predict="After 11 insertions into four slots, where is the cursor? Which slot contains the oldest resident token?",
    problem="""
Implement `RingWindow(width, dim, *, dtype=torch.float32, device='cpu')` with methods
`append(position, key, value)` and `view()`.

**When you call it:** Create one empty ring for one request, layer, and KV head. Unlike
`fifo_append`, each call to `append` admits **exactly one** token. The previous cache and its
occupancy live inside the ring; neither is passed back to `append`.

| Parameter | Type / shape | What it represents |
|---|---|---|
| `width` | Python int | Fixed maximum number of token slots, not the current count. |
| `dim` | Python int | Number of features in one key or value vector. |
| `dtype` | Floating-point PyTorch dtype | Requested K/V storage dtype; defaults to `torch.float32`. IDs always use `torch.long`. |
| `device` | Device string or `torch.device` | Where all three storage tensors live; defaults to CPU. |
| `position` | Python int | New token's absolute sequence position. Must be greater than the last appended position; gaps are allowed. |
| `key` | Float tensor `(dim,)` | Already-computed key for this token, matching the storage dtype and device. |
| `value` | Float tensor `(dim,)` | Already-computed value for the same token, with the same dtype and device. |

**Return and edge cases:** Allocate fixed K/V storage of shape `(width, dim)` and position
storage of shape `(width,)`. `append` copies into one slot and returns `None`. Reject
nonpositive width/dim or nonincreasing positions with `ValueError`. No concatenating,
rolling, deleting, or resizing inside `append`. `view()` takes no arguments and returns
`(k, v, positions)` as independent, chronological tensors. With `n` occupied slots, the
shapes are `(n, dim)`, `(n, dim)`, and `(n,)`, including `n=0`.

Target: `O(dim)` append, `O(width*dim)` view, `O(width*dim)` persistent storage.
""",
    starter='''
class RingWindow:
    def __init__(self, width, dim, *, dtype=torch.float32, device='cpu'):
        # TODO: allocate storage and initialize cursor/count/last ID.
        raise NotImplementedError("Implement RingWindow.__init__")

    def append(self, position, key, value):
        # TODO: overwrite one slot and update metadata.
        raise NotImplementedError("Implement RingWindow.append")

    def view(self):
        # TODO: translate physical slots into logical chronology.
        raise NotImplementedError("Implement RingWindow.view")
''',
    tests='''
def test_exercise():
    r = RingWindow(3, 2)
    k, v, p = r.view()
    assert k.shape == v.shape == (0, 2)
    assert_ids(p, [])
    history = []
    for position in [0, 1, 2, 3, 8, 9, 15, 16]:
        history.append(position)
        assert r.append(position, torch.tensor([position, position+100.]),
                        torch.tensor([-position, -position-100.])) is None
        k, v, p = r.view()
        assert_ids(p, history[-3:])
        assert_tensor_equal(k[:, 0], p.to(k.dtype))
        assert_tensor_equal(v, -k)
    k[0, 0] = 999
    assert r.view()[0][0, 0] != 999
    with expect_raises(ValueError):
        r.append(16, torch.zeros(2), torch.zeros(2))
    with expect_raises(ValueError):
        r.append(10, torch.zeros(2), torch.zeros(2))
    with expect_raises(ValueError):
        RingWindow(0, 2)
    with expect_raises(ValueError):
        RingWindow(2, 0)
    one = RingWindow(1, 1)
    for position in range(5):
        one.append(position, torch.tensor([float(position)]), torch.tensor([-float(position)]))
    assert_ids(one.view()[2], [4])
    double_ring = RingWindow(2, 1, dtype=torch.float64, device='cpu')
    key = torch.tensor([5.], dtype=torch.float64)
    double_ring.append(20, key, -key)
    key.fill_(-99)
    assert_tensor_equal(double_ring.view()[0], torch.tensor([[5.]], dtype=torch.float64))
''',
    lab='''
def run_lab():
    r = RingWindow(4, 1)
    for t in range(12):
        key = torch.tensor([float(t)])
        r.append(t, key, -key)
        if t in [0, 3, 4, 11]:
            print('Time', t, 'logical cache:', r.view()[2].tolist())
    keys, values, _ = r.view()
    print('Full ring KV payload:', keys.nbytes + values.nbytes, 'bytes, excluding IDs/metadata')
''',
    hints=["Keep `count <= width` and a cursor pointing to the next write.", "The oldest valid slot is `(cursor-count) % width`.", "Build a modular index array in `view`; fancy indexing produces a copy."],
    systems="""
Materializing the chronological view every step still copies the window. Production kernels
can consume wrapped segments directly or use block tables. Ring slot IDs must not replace
logical position IDs in a model's positional encoding. This lab preserves IDs; it does not
implement a RoPE extension or the positional transformations of a particular streaming method.
""",
    interview=[("Are FIFO and sliding window redundant?", "For a chronological append-only stream with equal capacity, their survivor sets coincide. The ring exercise adds a storage implementation and makes the policy/storage distinction explicit."),
               ("Can a window remove the prompt's instruction?", "Yes. It bounds direct context. Whether useful instruction information persists indirectly depends on the model and task; there is no general preservation guarantee.")],
    extensions="Add a method returning two physical slices without copying. Specify their order and lifetime. Design a test showing why using `position % width` fails for gapped positions.",
    sources=[("Mistral 7B", "https://arxiv.org/abs/2310.06825", "The original Mistral 7B paper describes sliding-window attention and a rolling buffer cache.")],
),
dict(
    slug="03_attention_sinks", title="Attention sinks", priority="Essential", difficulty="Medium",
    prerequisites="01 FIFO; sorting and set membership", minutes="60–75", functions=["protect_sinks"],
    lesson=r"""
Some models assign substantial attention to a few initial tokens even when those tokens carry
little semantic content. These positions can act as attention sinks. Removing them can change
the distribution of attention across all remaining tokens. Preserving a small designated set
is therefore a structural prior, distinct from deciding which facts are important.

For logits $z_i$, $a_i=\exp(z_i)/\sum_j\exp(z_j)$. Removing a sink changes the denominator
as well as removing its value contribution. A large sink weight is not by itself proof that
its text is the most relevant fact. Conversely, this intuition does not prove that arbitrary
initial tokens will stabilize every model.

Here, a protected set $S$ has precedence over a general score-based fallback. The candidate
set is only the resident cache $P$: keep $P\cap S$, then use the remaining slots for the
highest-scoring non-sinks. The policy cannot recover a sink that was evicted earlier. Pinning
must normally begin when the designated token first appears.

Do not choose the first few **array rows** at each eviction: after previous removals, those
rows may no longer be the original initial tokens. The exercise accepts absolute sink IDs so
this distinction is testable. It intentionally isolates protection from recency; the next
notebook combines sinks and a recent window.
""",
    example="""
Positions `[0, 2, 5, 9]`, scores `[0.01, 0.2, 0.9, 0.5]`, designated sinks `{0,1}`, budget 3:
resident sink 0 survives, missing sink 1 stays missing, and fallback selects 5 and 9.
Return `[0,5,9]`. If budget is zero while sink 0 is resident, the contract is infeasible.
""",
    demo='''
logits = torch.tensor([3.0, 0.0, 1.0, 0.5])
full = softmax(logits)
without_sink = softmax(logits[1:])
fig, ax = plt.subplots(figsize=(8, 3))
x = torch.arange(1, 4)
ax.bar(x-.18, full[1:], width=.36, label='With sink at position 0')
ax.bar(x+.18, without_sink, width=.36, label='Sink removed')
ax.set(xlabel='Other token position', ylabel='Normalized attention', title='Deleting a sink redistributes probability')
ax.legend(); plt.show()
print('Sink attention mass:', round(float(full[0]), 3))
''',
    predict="If the sink value vector were zero, could deleting it still change the attention output? Explain using the normalization denominator.",
    problem="""
Implement `protect_sinks(positions, sink_ids, scores, budget) -> kept_positions`.

**When you call it:** The caller already assembled the candidate cache and decided which
absolute positions to protect. Your function selects positions; the caller handles K/V.

| Parameter | Type / shape | What it represents |
|---|---|---|
| `positions` | Long tensor `(T,)` | The sorted, unique absolute sequence positions available to keep. `T` is candidate count. |
| `sink_ids` | Long tensor `(S,)` | Designated sink positions, not local row offsets. They can be absent from the candidates, unordered, repeated, or empty. |
| `scores` | Finite float tensor `(T,)` | Caller-provided priorities aligned with `positions`; higher is better. They need not be probabilities. A resident sink stays regardless of its score. |
| `budget` | Python int | Maximum total survivors, **including** the resident sinks. |

**Return and edge cases:** Keep every resident sink, then fill to `min(budget, T)` with
the highest-scoring non-sinks; ties favor smaller absolute positions. Return a sorted, unique
`torch.long` tensor. Do not mutate inputs. Raise `ValueError` for negative budget or if
resident sinks alone exceed it. Empty candidates and zero budget without resident sinks are
valid. Aim for `O(T log T)` ranking work or better, plus sink membership.
""",
    starter='''
def protect_sinks(positions, sink_ids, scores, budget):
    """Pin resident designated IDs before filling remaining score-based slots."""
    # TODO: identify resident sinks, check feasibility, rank only other entries.
    raise NotImplementedError("Implement protect_sinks")
''',
    tests='''
def test_exercise():
    p = torch.tensor([0, 2, 5, 9]); s = torch.tensor([.01, .2, .9, .5])
    empty_ids = p[:0]
    assert_ids(protect_sinks(p, torch.tensor([1, 0, 0]), s, 3), [0, 5, 9])
    assert_ids(protect_sinks(p, empty_ids, torch.ones(4), 2), [0, 2])
    assert_ids(protect_sinks(p, torch.tensor([9]), s, 1), [9])
    assert_ids(protect_sinks(p, torch.tensor([0]), s, 10), p)
    assert_ids(protect_sinks(p, torch.tensor([88]), s, 0), [])
    assert_ids(protect_sinks(empty_ids, torch.tensor([0]), torch.tensor([]), 0), [])
    with expect_raises(ValueError):
        protect_sinks(p, torch.tensor([0, 2]), s, 1)
    with expect_raises(ValueError):
        protect_sinks(p, empty_ids, s, -1)
    rng = torch.Generator().manual_seed(3)
    for _ in range(20):
        scores = torch.rand(4, generator=rng)
        out = protect_sinks(p, torch.tensor([0]), scores, 2)
        assert 0 in out and len(out) == 2
        best_other = max([2, 5, 9], key=lambda q: scores[(p == q).nonzero(as_tuple=True)[0][0]])
        assert best_other in out
    assert_tensor_equal(p, [0, 2, 5, 9])
''',
    lab='''
def run_lab():
    p = torch.arange(8); scores = torch.tensor([.001, .002, .7, .3, .6, .1, .8, .2])
    for sinks in [[], [0], [0, 1], [0, 1, 99]]:
        kept = protect_sinks(p, torch.tensor(sinks, dtype=torch.long), scores, 4)
        print('Designated', sinks, '->', kept.tolist(),
              'retained raw score', round(float(scores[kept].sum()), 3))
    print('Discuss why raw score alone may undervalue the protected tokens.')
''',
    hints=["Use membership in the designated absolute IDs, not a prefix slice.", "Reserve slots for resident sinks before ranking anything else.", "Tie-breaking must be explicit: score descending, absolute ID ascending."],
    systems="""
This is a protection policy, not an automatic sink detector. Initial sink counts and positional
handling are model-dependent choices. The toy softmax demo explains a mechanism but cannot
establish a language-quality benefit; that requires model evaluation. A pinning policy also
spends slots that could otherwise hold semantically relevant context.
""",
    interview=[("Are attention sinks the same as important facts?", "No. A structural normalization role and semantic usefulness can differ. A good policy may reserve slots for both."),
               ("Why preserve original IDs?", "After compaction, row 0 can refer to a very different historical token. Protection and positional encoding need a persistent identity.")],
    extensions="Add an explicit feasibility result instead of throwing when sink reservations exceed capacity. Explain the quality tradeoff of each possible fallback.",
    sources=[("Efficient Streaming Language Models with Attention Sinks", "https://arxiv.org/abs/2309.17453", "StreamingLLM studies initial attention sinks and retaining their KV entries during streaming.")],
),
dict(
    slug="04_sink_plus_window", title="Sink + window", priority="Essential", difficulty="Medium",
    prerequisites="02 sliding window; 03 attention sinks", minutes="60–75", functions=["sink_window"],
    lesson=r"""
Combine two reasons to keep a token: a designated structural role and temporal locality.
For resident positions $P$, designated sink IDs $S$, and a recent-token quota $W$:
$$K=(P\cap S)\cup\operatorname{suffix}_W(P).$$
This is a set union, so overlapping tokens consume one slot, not two. During a short prompt,
all sinks might also be in the recent window. During a long stream, the two regions separate.

This exercise defines $W$ as the number of recent resident tokens **including** any sink in
that suffix. It does not mean $W$ additional non-sinks. The union is used exactly as written:
unused capacity is left empty. That makes overlap behavior unambiguous and distinguishes the
policy from a different rule that backfills every available slot.

The worst-case persistent count is at most $|S|+W$, assuming all sinks are present. For a fixed
budget $B$, choosing $W=B-|S|$ is a conservative configuration; overlap can make actual use
smaller. Our function checks the actual resident union instead of rejecting every configuration
with $|S|+W>B$.

Sink + window can support streaming with bounded direct history, but it is not a long-term
retrieval mechanism. A fact in the middle, outside both regions, is deliberately discarded.
In notebook 06, an importance region will compete for some of these slots.
""",
    example="""
For positions `[0,1,2,3,4,5]`, sinks `{0,1}`, window 3, budget 5, keep `[0,1,3,4,5]`.
For positions `[0,1,2]` with the same sinks/window and budget 3, keep `[0,1,2]`:
the overlap is not counted twice. With window 0, retain resident sinks only.
""",
    demo='''
p = torch.arange(16); sinks = torch.isin(p, torch.tensor([0, 1])); recent = p >= 11
regions = torch.stack((sinks, recent, sinks | recent))
fig, ax = plt.subplots(figsize=(10, 2.5))
ax.imshow(regions, aspect='auto', cmap='Blues', vmin=0, vmax=1)
ax.set(yticks=[0, 1, 2], yticklabels=['Sinks', 'Recent 5', 'Union'],
       xticks=p, xlabel='Absolute position', title='Two retained regions; an unprotected middle')
plt.show()
print('Hand-worked union:', p[sinks | recent].tolist())
''',
    predict="Where would an instruction at position 7 land? If both sinks are still recent, should the function fill spare capacity from the middle?",
    problem="""
Implement `sink_window(positions, sink_ids, window, budget) -> kept_positions`.

**When you call it:** Selection happens on the available candidates. If the caller has just
appended tokens, those positions are already included. There are no scores or K/V tensors
in this API.

| Parameter | Type / shape | What it represents |
|---|---|---|
| `positions` | Long tensor `(T,)` | Current candidates' sorted, unique absolute positions. Gaps are allowed. |
| `sink_ids` | Long tensor `(S,)` | Designated absolute positions, possibly empty, repeated, or missing from the cache. Only resident sinks can survive. |
| `window` | Python int | Number of most recent **candidate tokens** to keep, counting any sinks in the suffix. It is neither position distance nor a quota of extra non-sink slots. |
| `budget` | Python int | Hard maximum for the combined result, not a target to fill or a hint to shrink the window. |

**Return and edge cases:** Return the sorted unique union of resident sinks and the last
`min(window, T)` candidates as a `torch.long` tensor. An overlapping token takes one slot.
Do not backfill unused slots or mutate inputs. Zero window means no recent reservation.
Raise `ValueError` for negative window/budget or if the **actual** union exceeds the budget.
Aim to compute membership and the union without a nested loop over all candidate/sink pairs.
""",
    starter='''
def sink_window(positions, sink_ids, window, budget):
    """Return the exact union of protected IDs and a recent-token suffix."""
    # TODO: handle zero window, form a deduplicated union, validate capacity.
    raise NotImplementedError("Implement sink_window")
''',
    tests='''
def test_exercise():
    p = torch.arange(6)
    sinks = torch.tensor([0, 1])
    empty_ids = p[:0]
    assert_ids(sink_window(p, sinks, 3, 5), [0, 1, 3, 4, 5])
    assert_ids(sink_window(torch.arange(3), sinks, 3, 3), [0, 1, 2])
    assert_ids(sink_window(p, torch.tensor([0, 0, 99]), 0, 2), [0])
    assert_ids(sink_window(p, empty_ids, 0, 0), [])
    assert_ids(sink_window(torch.tensor([0, 4, 20]), sinks, 1, 2), [0, 20])
    assert_ids(sink_window(p, torch.tensor([0]), 1, 6), [0, 5])
    assert_ids(sink_window(empty_ids, sinks, 5, 0), [])
    with expect_raises(ValueError):
        sink_window(p, sinks, 4, 5)
    with expect_raises(ValueError):
        sink_window(p, empty_ids, -1, 5)
    with expect_raises(ValueError):
        sink_window(p, empty_ids, 0, -1)
    for length in range(9):
        positions = torch.arange(length)
        out = sink_window(positions, sinks, 3, 5)
        expected = sorted(set(positions[:2].tolist()) | set(positions[-3:].tolist()))
        assert_ids(out, expected)
''',
    lab='''
def run_lab():
    positions = torch.tensor([], dtype=torch.long)
    sinks = torch.tensor([0, 1])
    for t in range(18):
        positions = sink_window(torch.cat((positions, positions.new_tensor([t]))), sinks, 4, 6)
        if t in [1, 5, 9, 17]:
            print('After token', t, positions.tolist())
    print('Middle fact at 7 survives?', 7 in positions)
    assert 0 in positions and 1 in positions and len(positions) <= 6
''',
    hints=["The rule is a union, not concatenation.", "`positions[-0:]` is not an empty window.", "Check actual union size after deduplication; sinks outside the cache are not candidates."],
    systems="""
A practical layout can store a pinned prefix plus a ring for recent tokens. Handle early overlap
so the same KV is not duplicated accidentally. Persistent memory is bounded, but an append-before-
evict operation may need one transient extra token. Streaming quality, position encoding,
and prompt semantics need separate evaluation beyond the set-selection contract.
""",
    interview=[("Does this give infinite context?", "It can process an indefinitely long stream with bounded stored context. It does not retain arbitrary distant facts or provide exact full-history attention."),
               ("What happens when a sink is also recent?", "It occupies one union slot. This exercise leaves any spare budget unused; a backfilling variant would be a different contract.")],
    extensions="Implement two storage regions with an explicit overlap protocol. Add a third region for one user-pinned fact and describe admission when reservations exceed the budget.",
    sources=[("Efficient Streaming Language Models with Attention Sinks", "https://arxiv.org/abs/2309.17453", "StreamingLLM combines initial sink tokens with a recent cache; this exercise teaches the retention-set idea only.")],
),
]
