"""Research-only simpleKT adapter for causal, shared Bubble board features.

The pinned simpleKT attention and output head are retained. Board IDs are not
inputs: a shared projection represents current board and past-only features.
This is a new research contract, not an artifact accepted by the serving API.
"""
from __future__ import annotations

import math

import torch
from torch import nn


ARCHITECTURE = "simplekt-board-features-v2"


class FeatureSimpleKT(nn.Module):
    def __init__(self, base_class, num_features, prior_probability, d_model=32,
                 n_blocks=1, dropout=.1, d_ff=64, heads=4, sequence_length=200,
                 linear_residual=False):
        super().__init__()
        if (type(num_features) is not int or num_features < 1
                or not math.isfinite(prior_probability) or not 0 < prior_probability < 1
                or d_model < 2 or d_model % heads or not 0 <= dropout < 1
                or not 2 <= sequence_length <= 200 or type(linear_residual) is not bool):
            raise ValueError("Invalid feature model configuration")
        self.num_features = num_features
        self.sequence_length = sequence_length
        self.core = base_class(n_question=1, n_pid=0, d_model=d_model,
            n_blocks=n_blocks, dropout=dropout, d_ff=d_ff, final_fc_dim=32,
            final_fc_dim2=16, num_attn_heads=heads, seq_len=sequence_length,
            emb_type="qid")
        self.feature_projection = nn.Linear(num_features, d_model)
        # Optional direct path gives shared structural/history features an
        # immediate gradient while the prior-initialized deep head warms up.
        # False preserves strict loading of the first feature-model experiment.
        self.feature_residual = nn.Linear(num_features, 1, bias=False) if linear_residual else None
        if self.feature_residual is not None:
            nn.init.zeros_(self.feature_residual.weight)
        # Epoch zero is the train-fitted constant-probability baseline.
        nn.init.zeros_(self.core.out[-1].weight)
        nn.init.constant_(self.core.out[-1].bias,
                          math.log(prior_probability / (1 - prior_probability)))

    def logits(self, features, responses):
        if (features.ndim != 3 or responses.ndim != 2
                or tuple(features.shape[:2]) != tuple(responses.shape)
                or features.shape[2] != self.num_features
                or not 1 <= features.shape[1] <= self.sequence_length
                or not features.is_floating_point()
                or responses.dtype != torch.int64
                or features.device != responses.device):
            raise ValueError("Incompatible feature/response tensors")
        if not torch.isfinite(features).all() or not ((responses == 0) | (responses == 1)).all():
            raise ValueError("Non-finite feature or non-binary response")
        concepts = torch.zeros_like(responses)
        question = self.core.q_embed(concepts) + self.feature_projection(features)
        interaction = question + self.core.qa_embed(responses)
        # Pinned simpleKT uses a strict-past mask: current/future responses are
        # excluded while current question features are known before the answer.
        retrieved = self.core.model(question, interaction)
        logits = self.core.out(torch.cat((retrieved, question), dim=-1)).squeeze(-1)
        if self.feature_residual is not None:
            logits = logits + self.feature_residual(features).squeeze(-1)
        return logits

    def forward(self, features, responses):
        return torch.sigmoid(self.logits(features, responses))
