"""Small standalone tensor exercises in notebook order."""

DRILLS = [
    ("Victim order", "A slice can share storage with its input. Before running, predict which assignments change `source`. Replace the view with a clone and compare.", '''
source = torch.arange(6).reshape(3, 2)
tail_view = source[1:]
tail_copy = source[1:].clone()
tail_view[0, 0] = -7
tail_copy[0, 1] = -9
print('Original:', source.tolist(), 'clone:', tail_copy.tolist())
'''),
    ("Storage layout for a recency rule", "Separate the order of physical slots from the order in which you read them. Change the read offsets and predict the selected rows.", '''
slots = torch.tensor([[30., 31.], [10., 11.], [20., 21.]])
read_order = torch.tensor([1, 2, 0])
chronological = slots.index_select(0, read_order)
print('Shape:', tuple(chronological.shape), 'first feature:', chronological[:, 0].tolist())
'''),
    ("Protected positions", "`torch.isin` compares the values of IDs. Replace `wanted` with an empty `torch.long` tensor and predict the Boolean mask.", '''
absolute_ids = torch.tensor([10, 28, 41, 93])
wanted = torch.tensor([93, 11, 93])
mask = torch.isin(absolute_ids, wanted)
print('Membership:', mask.tolist(), 'offsets:', mask.nonzero(as_tuple=True)[0].tolist())
'''),
    ("Combining two reservations", "Compare the number of `True` elements in each mask with the size of their union. Try full overlap. How many entries would concatenating two masked slices duplicate?", '''
left = torch.tensor([True, True, False, False])
right = torch.tensor([False, True, False, True])
print('Separate counts:', left.sum().item(), right.sum().item())
print('Union count:', (left | right).sum().item())
'''),
    ("Scoring from past attention", "In `(heads, tokens)`, predict which reduction returns a score for each token. Use a rectangular input so the wrong axis cannot pass a shape check.", '''
observations = torch.tensor([[.1, .2, .7], [.8, .1, .1]])
print('Mean on dim 0:', observations.mean(dim=0).tolist())
print('Mean on dim 1:', observations.mean(dim=1).tolist())
'''),
    ("Dividing a budget between importance and recency", "Observe how stable descending order handles a tied score. The order starts chronological, so a stable tie retains the earlier ID. Change the tie into a strict preference.", '''
token_ids = torch.tensor([5, 20, 27, 80])
priority = torch.tensor([.5, .9, .9, .1])
permutation = priority.argsort(descending=True, stable=True)
print('Ranked IDs:', token_ids[permutation].tolist())
'''),
    ("Scoring the current attention distribution", "Predict the output shape with and without `keepdim`. Try subtracting the row maximum with `keepdim=False` to see why `[H, 1]` broadcasts correctly over `[H, T]`.", '''
logit_rows = torch.tensor([[1000., 1001., 999.], [-3., 2., 1.]])
row_max = logit_rows.amax(dim=-1, keepdim=True)
print('Shapes:', tuple(logit_rows.shape), tuple(row_max.shape))
print('Row maxima after shifting:', (logit_rows - row_max).amax(dim=-1).tolist())
'''),
    ("Updating state at each decode step", "A new key is one vector; the cache is a matrix. Predict the shape before and after `unsqueeze`. Try concatenating the vector directly and explain the error.", '''
cached_keys = torch.zeros(3, 2)
incoming_key = torch.tensor([10., 11.])
print('New row:', tuple(incoming_key.unsqueeze(0).shape))
print('Candidate shape:', tuple(torch.cat((cached_keys, incoming_key.unsqueeze(0))).shape))
'''),
    ("Selecting once after prefill", "`masked_fill` replaces invalid entries even when they are NaN. Broadcasting lets a `(queries, keys)` mask apply to every head. Test multiplication by the inverse mask and compare.", '''
weights = torch.tensor([[[.3, float('nan')], [.4, .6]], [[.7, float('nan')], [.1, .9]]])
invalid = torch.tensor([[False, True], [False, False]])
print(weights.masked_fill(invalid, 0))
'''),
    ("Selecting independent subsets per KV head", "`gather` takes an index with the same rank as the input. Predict the shape and which rows survive, then gather on `dim=2` with the same index and explain why it addresses the wrong axis.", '''
head_rows = torch.arange(18).reshape(2, 3, 3)
row_choice = torch.tensor([[1], [0]])
feature_index = row_choice[:, :, None].expand(-1, -1, head_rows.size(-1))
print('Index shape:', tuple(feature_index.shape))
print(head_rows.gather(dim=1, index=feature_index))
'''),
    ("Using different budgets across layers", "After indexing a layer, the token axis moves. Predict both selected shapes, then try stacking them and explain why a list suits different lengths.", '''
cache = torch.arange(60).reshape(2, 2, 5, 3)
low_layer = cache[0].index_select(1, torch.tensor([0, 2, 4]))
high_layer = cache[1].index_select(1, torch.tensor([1]))
print('Ragged layer shapes:', tuple(low_layer.shape), tuple(high_layer.shape))
'''),
    ("Scheduling when to rank", "When appending a scalar statistic, make it a length-one tensor with the existing dtype. Change the score dtype and compare `new_tensor` with a bare `torch.tensor`.", '''
known_scores = torch.tensor([.25, .75], dtype=torch.float64)
incoming_score = known_scores.new_tensor([.5])
print('Input and new dtype:', known_scores.dtype, incoming_score.dtype)
print(torch.cat((known_scores, incoming_score)))
'''),
    ("Allocating a global slot budget", "Read the marginal gain at the current budget, rather than the utility already earned. Move a group to full capacity and decide what the scheduler should do before looking up its next index.", '''
gains = [torch.tensor([4., 2., 1.]), torch.tensor([3., 2.5])]
allocation = [1, 0]
for group, count in enumerate(allocation):
    print('Group', group, 'earned:', gains[group][:count].sum().item(),
          'next gain:', gains[group][count].item())
'''),
    ("Fitting a utility score offline", "Trace a batch of logits `(N,)` and feature gradients `(F,)`. Change the number of examples, then predict which tensor changes shape and which does not.", '''
features = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
weights = features.new_zeros(features.size(1))
targets = features.new_tensor([1., 0., 1.])
errors = (features @ weights).sigmoid() - targets
print('Errors:', errors, 'feature-wise gradient:', features.T @ errors / features.size(0))
'''),
]
