"""Optional PyTorch implementation of the Surprise- & Margin-Gated Ladder Runtime Adapter.

Connects the formally verified kernel (`Provenance`, `FastWeaveMarginShield`,
`FixedShareEvidenceGate`) directly to frozen PyTorch/HuggingFace backbones such as
`Qwen3.5-0.8B` without backpropagating through the frozen model.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SurpriseGatedLadderAdapter(nn.Module):
    """Exact null-init slow+fast residual ladder adapter on `(h_mid, h_last)`.

    - Zero-initialized output projections (`B_slow=0, B_fast=0`) guarantee step-0
      identity with the frozen backbone.
    - `fast` low-rank delta adapts online per session on top of a frozen or slow prior,
      attacking the per-document cold-start failure (`+0.74%` from zero init).
    - `surprise_gated_loss` masks out `Generated` tokens AND already-confident tokens
      (`base_nll <= tau_surp`), eliminating self-contamination and low-loss giveback.
    - `shielded_logits` routes high-margin tokens (`margin > tau_conf`) directly to
      the frozen readout (zero giveback on syntax/JSON/tool tokens).
    """

    def __init__(
        self,
        d_model: int,
        r_slow: int = 64,
        r_fast: int = 8,
        use_mid_tap: bool = True,
        tau_surp: float = 3.0,
        tau_conf: float = 2.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_mid_tap = use_mid_tap
        self.tau_surp = tau_surp
        self.tau_conf = tau_conf
        in_dim = 2 * d_model if use_mid_tap else d_model

        # Slow domain prior branch (exact null at init)
        self.slow_A = nn.Linear(in_dim, r_slow)
        self.slow_B = nn.Linear(r_slow, d_model)
        nn.init.zeros_(self.slow_B.weight)
        nn.init.zeros_(self.slow_B.bias)

        # Fast per-session runtime delta branch (exact null at init)
        self.fast_A = nn.Linear(in_dim, r_fast)
        self.fast_B = nn.Linear(r_fast, d_model)
        nn.init.zeros_(self.fast_B.weight)
        nn.init.zeros_(self.fast_B.bias)

    def reset_fast(self) -> None:
        """Reset only the fast per-session delta back to exact zero (preserving slow prior)."""
        nn.init.zeros_(self.fast_B.weight)
        nn.init.zeros_(self.fast_B.bias)

    def fast_parameters(self) -> list[nn.Parameter]:
        return list(self.fast_A.parameters()) + list(self.fast_B.parameters())

    def fast_state_snapshot(self) -> dict[str, torch.Tensor]:
        return {
            k: v.detach().clone()
            for k, v in self.state_dict().items()
            if k.startswith("fast_")
        }

    def load_fast_state_snapshot(self, snap: dict[str, torch.Tensor]) -> None:
        self.load_state_dict(snap, strict=False)

    def refine_hidden(
        self, h_last: torch.Tensor, h_mid: torch.Tensor | None = None
    ) -> torch.Tensor:
        rms_last = h_last.pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
        h_last_n = h_last / rms_last
        if self.use_mid_tap:
            if h_mid is None:
                raise ValueError("h_mid is required when use_mid_tap=True")
            rms_mid = h_mid.pow(2).mean(dim=-1, keepdim=True).add(1e-12).sqrt()
            feats = torch.cat([h_last_n, h_mid / rms_mid], dim=-1)
        else:
            feats = h_last_n
        delta = self.slow_B(F.gelu(self.slow_A(feats))) + self.fast_B(F.gelu(self.fast_A(feats)))
        return h_last + rms_last * delta

    def shielded_logits(
        self,
        base_logits: torch.Tensor,
        adapted_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply causal FastWeave logit margin shield.

        Returns `(out_logits, shielded_mask)` where `shielded_mask[t] == True`
        means `margin(base_logits[t]) > tau_conf` and `out_logits[t] == base_logits[t]`.
        """
        top2 = torch.topk(base_logits, k=2, dim=-1).values
        margin = top2[..., 0] - top2[..., 1]
        shielded_mask = margin > self.tau_conf
        out = torch.where(shielded_mask.unsqueeze(-1), base_logits, adapted_logits)
        return out, shielded_mask

    def surprise_gated_loss(
        self,
        base_logits: torch.Tensor,
        adapted_logits: torch.Tensor,
        targets: torch.Tensor,
        is_external_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Compute provenance- and surprise-gated cross-entropy loss.

        Only tokens where `is_external_mask == True` AND `base_nll > tau_surp`
        contribute gradients. Returns `(loss, num_admitted_tokens)`.
        """
        with torch.no_grad():
            base_nll = F.cross_entropy(base_logits, targets, reduction="none")
            admit = is_external_mask.bool() & (base_nll > self.tau_surp)
        n_admit = int(admit.sum().item())
        if n_admit == 0:
            return adapted_logits.sum() * 0.0, 0
        per_tok = F.cross_entropy(adapted_logits, targets, reduction="none")
        return per_tok[admit].mean(), n_admit
