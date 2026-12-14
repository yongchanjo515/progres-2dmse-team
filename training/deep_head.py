# Class copied via AST without semantic edits from depth36_deephead_core.py.
import copy
from model import ElasticProgres


class DeepHeadProgres(ElasticProgres):
    """Original readout serves depth3; a cloned independent readout serves depth6."""

    def __init__(self):
        super().__init__()
        self.deep_node_dec = copy.deepcopy(self.node_dec)
        self.deep_graph_dec = copy.deepcopy(self.graph_dec)

    def load_released_state(self, state):
        expanded = dict(state)
        for name, value in state.items():
            if name.startswith(("node_dec.", "graph_dec.")):
                expanded["deep_" + name] = value
        self.load_state_dict(expanded, strict=True)

    @classmethod
    def from_checkpoint(cls, checkpoint):
        assert checkpoint["independent_deep_head_depth"] == 6
        assert checkpoint["separate_head_depth"] is None
        model = cls()
        model.load_state_dict(checkpoint["model"], strict=True)
        return model

    def forward(self, batch, exits=(6,)):
        if not exits or any((d not in range(1, len(self.layers) + 1) for d in exits)):
            raise ValueError("Exit depths must be between1and6")
        feats, coords, mask, adj = batch
        feats = self.node_enc(feats)
        outputs = {}
        for depth, layer in enumerate(self.layers, 1):
            feats, coords = layer(feats, coords, mask, adj)
            if depth in exits:
                decoded = (
                    self.deep_node_dec(feats) if depth == 6 else self.node_dec(feats)
                )
                pooled = (decoded * mask.unsqueeze(-1)).sum(dim=1)
                outputs[depth] = (
                    self.deep_graph_dec(pooled)
                    if depth == 6
                    else self.graph_dec(pooled)
                )
            if depth == max(exits):
                break
        return outputs
