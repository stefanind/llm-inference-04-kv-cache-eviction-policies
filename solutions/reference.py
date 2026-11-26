"""Optional spoilers: PyTorch reference implementations for the fourteen exercises."""
import heapq

import torch


def _rank(scores, count):
    """Rank scores of chronological candidates, then restore chronological offsets."""
    return scores.argsort(descending=True, stable=True)[:count].sort().values


def fifo_append(k, v, positions, new_k, new_v, new_positions, capacity):
    drop = max(0, positions.numel() + new_positions.numel() - capacity) # overflowed
    old_start = min(drop, positions.numel()) # 
    new_start = drop - old_start
    return (
        torch.cat((k[old_start:], new_k[new_start:]), dim=0),
        torch.cat((v[old_start:], new_v[new_start:]), dim=0),
        torch.cat((positions[old_start:], new_positions[new_start:])),
    )


class RingWindow:
    def __init__(self, width, dim, *, dtype=torch.float32, device="cpu"):
        if width <= 0 or dim <= 0:
            raise ValueError("width and dim must be positive")
        self.width = width
        self.keys = torch.empty((width, dim), dtype=dtype, device=device)
        self.values = torch.empty_like(self.keys)
        self.positions = torch.empty(width, dtype=torch.long, device=device)
        self.count = 0
        self.cursor = 0
        self.last_position = None

    def append(self, position, key, value):
        if self.last_position is not None and position <= self.last_position:
            raise ValueError("positions must increase")
        self.keys[self.cursor].copy_(key)
        self.values[self.cursor].copy_(value)
        self.positions[self.cursor] = position
        self.cursor = (self.cursor + 1) % self.width
        self.count = min(self.count + 1, self.width)
        self.last_position = position

    def view(self):
        offsets = (torch.arange(self.count, device=self.positions.device)
                   + self.cursor - self.count) % self.width
        return tuple(tensor.index_select(0, offsets)
                     for tensor in (self.keys, self.values, self.positions))


def protect_sinks(positions, sink_ids, scores, budget):
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    pinned_mask = torch.isin(positions, sink_ids)
    pinned_offsets = pinned_mask.nonzero(as_tuple=True)[0]
    if pinned_offsets.numel() > budget:
        raise ValueError("resident sinks exceed budget")
    other_offsets = (~pinned_mask).nonzero(as_tuple=True)[0]
    chosen = other_offsets[_rank(scores[other_offsets], budget - pinned_offsets.numel())]
    keep = torch.cat((pinned_offsets, chosen)).sort().values
    return positions.index_select(0, keep)


def sink_window(positions, sink_ids, window, budget):
    if window < 0 or budget < 0:
        raise ValueError("window and budget must be nonnegative")
    offsets = torch.arange(positions.numel(), device=positions.device)
    recent = offsets >= max(0, positions.numel() - window)
    keep = positions[recent | torch.isin(positions, sink_ids)]
    if keep.numel() > budget:
        raise ValueError("required union exceeds budget")
    return keep


def heavy_hitter_step(positions, scores, attention, budget, decay=1.0):
    if budget < 0 or not 0 <= decay <= 1:
        raise ValueError("invalid budget or decay")
    updated = decay * scores + attention.mean(dim=0)
    keep = _rank(updated, budget)
    return positions.index_select(0, keep), updated.index_select(0, keep)


def select_hh_recent(positions, scores, budget, recent):
    if budget < 0 or recent < 0 or recent > budget:
        raise ValueError("require 0 <= recent <= budget")
    n_recent = min(recent, positions.numel())
    split = positions.numel() - n_recent
    older = positions.index_select(0, _rank(scores[:split], budget - n_recent))
    return torch.cat((older, positions[split:]))


def attention_score_select(positions, logits, values, budget, mode="mass"):
    if budget < 0 or mode not in ("mass", "value"):
        raise ValueError("invalid budget or mode")
    weights = (logits - logits.amax(dim=-1, keepdim=True)).exp()
    weights = weights / weights.sum(dim=-1, keepdim=True)
    if mode == "value":
        weights = weights * torch.linalg.vector_norm(values, dim=-1)
    scores = weights.mean(dim=0)
    return positions.index_select(0, _rank(scores, budget)), scores


def dynamic_step(state, position, key, value, attention, budget, decay=1.0):
    if budget < 1 or not 0 <= decay <= 1:
        raise ValueError("positive budget and valid decay required")
    positions = state["positions"]
    if positions.numel() and position <= positions[-1].item():
        raise ValueError("positions must increase")
    candidates = {
        "positions": torch.cat((positions, positions.new_tensor([position]))),
        "k": torch.cat((state["k"], key.unsqueeze(0))),
        "v": torch.cat((state["v"], value.unsqueeze(0))),
    }
    prior = torch.cat((state["scores"], state["scores"].new_zeros(1)))
    candidates["scores"] = decay * prior + attention.mean(dim=0)
    older = _rank(candidates["scores"][:-1], budget - 1)
    keep = torch.cat((older, older.new_tensor([positions.numel()])))
    return {name: tensor.index_select(0, keep) for name, tensor in candidates.items()}


def compress_prefill(positions, k, v, attention, budget, observation):
    length = positions.numel()
    if budget < 0 or observation < 1 or observation > length:
        raise ValueError("invalid budget or observation window")
    queries = torch.arange(length - observation, length, device=positions.device)
    keys = torch.arange(length, device=positions.device)
    invalid = keys[None, :] > queries[:, None]
    observed = attention[:, -observation:, :].masked_fill(invalid, 0)
    keep = _rank(observed.mean(dim=(0, 1)), budget)
    return tuple(tensor.index_select(0, keep) for tensor in (positions, k, v))


def head_specific_gather(positions, k, v, scores, budget):
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    offsets = scores.argsort(dim=1, descending=True, stable=True)[:, :budget].sort(dim=1).values
    gather_index = offsets.unsqueeze(-1).expand(-1, -1, k.size(-1))
    return positions[offsets], k.gather(1, gather_index), v.gather(1, gather_index)


def layer_specific_gather(positions, k, v, scores, budgets):
    if len(budgets) != len(k) or any(budget < 0 for budget in budgets):
        raise ValueError("one nonnegative budget per layer required")
    result = []
    for layer, budget in enumerate(budgets):
        offsets = _rank(scores[layer], budget)
        result.append({"positions": positions.index_select(0, offsets),
                       "k": k[layer].index_select(1, offsets),
                       "v": v[layer].index_select(1, offsets)})
    return result


def periodic_step(positions, scores, new_position, new_score, step, budget, interval):
    if budget < 0 or interval < 1 or step < 1:
        raise ValueError("invalid scheduling parameters")
    candidates = torch.cat((positions, positions.new_tensor([new_position])))
    updated = torch.cat((scores, scores.new_tensor([new_score])))
    scheduled = step % interval == 0
    if scheduled:
        offsets = _rank(updated, budget)
        return candidates.index_select(0, offsets), updated.index_select(0, offsets), scheduled
    start = max(0, candidates.numel() - budget)
    return candidates[start:].clone(), updated[start:].clone(), scheduled


def allocate_budget(gains, total, minimums):
    if len(gains) != len(minimums) or total < 0:
        raise ValueError("invalid dimensions or total")
    capacities = [row.numel() for row in gains]
    if any(minimum < 0 or minimum > capacity for minimum, capacity in zip(minimums, capacities)):
        raise ValueError("invalid minimums")
    if sum(minimums) > total or total > sum(capacities):
        raise ValueError("infeasible total")
    allocation = list(minimums)
    available = [(-gains[group][count].item(), group) for group, count in enumerate(allocation)
                 if count < capacities[group]]
    heapq.heapify(available)
    for _ in range(total - sum(minimums)):
        _, group = heapq.heappop(available)
        allocation[group] += 1
        if allocation[group] < capacities[group]:
            heapq.heappush(available, (-gains[group][allocation[group]].item(), group))
    return torch.tensor(allocation, dtype=torch.long)


def train_ranker(x, y, epochs=300, learning_rate=0.1, l2=0.0):
    if epochs < 0 or learning_rate <= 0 or l2 < 0:
        raise ValueError("invalid optimization parameters")
    weights = x.new_zeros(x.size(1))
    bias = x.new_zeros(())
    losses = x.new_empty(epochs)
    for epoch in range(epochs):
        logits = x @ weights + bias
        losses[epoch] = (torch.logaddexp(torch.zeros_like(logits), logits) - y * logits).mean()
        losses[epoch] += 0.5 * l2 * weights.square().sum()
        error = logits.sigmoid() - y
        gradient = x.T @ error / x.size(0) + l2 * weights
        weights = weights - learning_rate * gradient
        bias = bias - learning_rate * error.mean()
    return weights, bias, losses


def learned_select(positions, features, w, b, budget):
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    return positions.index_select(0, _rank(features @ w + b, budget))
