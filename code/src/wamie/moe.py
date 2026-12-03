"""Weather-aware mixture of incremental experts for link-quality forecasting (WAMIE architecture, Option B).

Deviations from the WAMIE paper (reference [5] of the paper), recorded on purpose (the paper):
- Experts are recursive-least-squares (RLS) linear models with exponential forgetting instead of incremental
  RBF-SVR: exact O(d^2) online updates, small memory, suited to a gateway (decision 30 Nov 2026).
- The gate is an online performance-weighted (Hedge-type) gate instead of the CNN gate: weights are a
  softmax of -eta * (exponentially weighted MSE of each expert / its mean over experts), with WAMIE's
  minimum weight per expert (5 %). It needs no batch training and adapts with every label.
- Experts predict the change y(t+h) - x(t) (residual on persistence), so a level shift that is already
  visible in x(t) does not have to be relearned.
- One model per device (node): drift may affect only some links, and the drift layer acts per node.

Classes
- RLS        : one linear expert with bias, forgetting factor lam, prior P0 = I / delta.
- NodeMoE    : the experts of one node + gate. update() is prequential (expert errors are taken before
               the experts are updated). reset() is the drift response (covariance reset + gate reset).
"""
import numpy as np


class RLS:
    def __init__(self, d, lam, delta):
        self.lam, self.delta = lam, delta
        self.w = np.zeros(d + 1)
        self.P = np.eye(d + 1) / delta

    def predict(self, x):
        return self.w[0] + self.w[1:] @ x

    def update(self, x, y):
        z = np.concatenate(([1.0], x))
        Pz = self.P @ z
        k = Pz / (self.lam + z @ Pz)
        self.w += k * (y - self.w @ z)
        self.P = (self.P - np.outer(k, Pz)) / self.lam

    def reset_cov(self):
        """Keep the weights, restore prior uncertainty: the next updates move the weights quickly."""
        self.P = np.eye(len(self.w)) / self.delta


class NodeMoE:
    def __init__(self, groups, cfg):
        """groups: list of integer index arrays into the feature vector, one per expert."""
        self.groups = groups
        self.experts = [RLS(len(g), cfg["lam"], cfg["delta"]) for g in groups]
        self.eta, self.beta, self.w_min = cfg["gate_eta"], cfg["gate_beta"], cfg["gate_min_weight"]
        self.loss = np.ones(len(groups))  # EW-MSE per expert (relative scale only matters)

    def weights(self):
        rel = self.loss / self.loss.mean()
        a = np.exp(-self.eta * (rel - rel.min()))
        a /= a.sum()
        k = len(a)
        return self.w_min + (1 - k * self.w_min) * a

    def expert_preds(self, x):
        return np.array([e.predict(x[g]) for e, g in zip(self.experts, self.groups)])

    def predict(self, x):
        return float(self.weights() @ self.expert_preds(x))

    def update(self, x, y, update_experts=True):
        p = self.expert_preds(x)
        self.loss = self.beta * self.loss + (1 - self.beta) * (p - y) ** 2
        if update_experts:
            for e, g in zip(self.experts, self.groups):
                e.update(x[g], y)

    def reset(self):
        for e in self.experts:
            e.reset_cov()
        self.loss = np.full(len(self.loss), self.loss.mean())

    def n_params(self):
        return int(sum(e.w.size + e.P.size for e in self.experts) + self.loss.size)
