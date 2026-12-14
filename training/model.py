"""Elastic exits around the unchanged, pinned Progres graph layers and shared head."""

from __future__ import annotations

import torch
import copy
from torch.nn.functional import normalize

from upstream_core import Model, coords_to_graph as coords_to_graph


def collate(graphs, device):
    batch, size = len(graphs), max(g.num_nodes for g in graphs)
    x = torch.zeros(batch, size, 68)
    coords = torch.zeros(batch, size, 3)
    mask = torch.zeros(batch, size, dtype=torch.bool)
    adj = torch.zeros(batch, size, size, dtype=torch.bool)
    for i, graph in enumerate(graphs):
        n = graph.num_nodes
        x[i, :n] = graph.x
        coords[i, :n] = graph.coords
        mask[i, :n] = True
        adj[i, graph.edge_index[0], graph.edge_index[1]] = True
    return tuple(t.to(device) for t in (x, coords, mask, adj))


class ElasticProgres(Model):
    """Identical parameter names/shapes to Progres; masked padded batches and shared exit head."""

    def enable_separate_head(self, depth):
        if depth not in range(1, len(self.layers)):
            raise ValueError("A separate head must exit before the full model")
        if getattr(self, "separate_head_depth", None) is not None:
            raise ValueError("Separate head already configured")
        self.early_node_dec = copy.deepcopy(self.node_dec)
        self.early_graph_dec = copy.deepcopy(self.graph_dec)
        self.separate_head_depth = depth

    def load_released_state(self, state):
        expanded = dict(state)
        if getattr(self, "separate_head_depth", None) is not None:
            for name, value in state.items():
                if name.startswith("node_dec.") or name.startswith("graph_dec."):
                    expanded["early_" + name] = value
        self.load_state_dict(expanded, strict=True)

    @classmethod
    def from_checkpoint(cls, checkpoint):
        model = cls()
        if checkpoint.get("separate_head_depth") is not None:
            model.enable_separate_head(checkpoint["separate_head_depth"])
        model.load_state_dict(checkpoint["model"], strict=True)
        return model

    def forward(self, batch, exits=(6,)):
        if not exits or any(d not in range(1, len(self.layers) + 1) for d in exits):
            raise ValueError("Exit depths must be between 1 and 6")
        feats, coords, mask, adj = batch
        feats = self.node_enc(feats)
        outputs = {}
        for depth, layer in enumerate(self.layers, 1):
            feats, coords = layer(feats, coords, mask, adj)
            if depth in exits:
                separate = depth == getattr(self, "separate_head_depth", None)
                decoded = (
                    self.early_node_dec(feats) if separate else self.node_dec(feats)
                )
                pooled = (decoded * mask.unsqueeze(-1)).sum(dim=1)
                outputs[depth] = (
                    self.early_graph_dec(pooled) if separate else self.graph_dec(pooled)
                )
            if depth == max(exits):
                break
        return outputs


def embedding(raw, dimension):
    # Slicing a normalized 128D embedding alone does not produce a normalized prefix.
    return normalize(raw[:, :dimension], dim=1)


def supervised_contrastive(z, labels, temperature=0.1):
    """Multi-positive SupCon with self comparisons removed from numerator and denominator."""
    logits = z @ z.T / temperature
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positives = labels[:, None].eq(labels[None, :]) & ~eye
    counts = positives.sum(1)
    if not bool((counts > 0).all()):
        raise ValueError("Every anchor needs another sample from its family")
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    log_probs = logits - torch.logsumexp(
        logits.masked_fill(eye, -torch.inf), dim=1, keepdim=True
    )
    return -((log_probs * positives).sum(1) / counts).mean()


def relation_alignment(shallow, deep, temperature=0.1):
    """Optional retrieval-oriented KL adaptation, not a literal reproduction of paper Eq. 6."""
    from torch.nn.functional import kl_div, log_softmax, softmax

    eye = torch.eye(len(shallow), dtype=torch.bool, device=shallow.device)
    a = (shallow @ shallow.T / temperature).masked_fill(eye, -1e4)
    b = (deep.detach() @ deep.detach().T / temperature).masked_fill(eye, -1e4)
    return kl_div(log_softmax(a, dim=1), softmax(b, dim=1), reduction="batchmean")
