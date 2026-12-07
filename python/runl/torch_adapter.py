"""Optional PyTorch implementation of the Surprise- & Margin-Gated Ladder Runtime Adapter.

Connects the formally verified kernel (`Provenance`, `LogitMarginShield`,
`FixedShareEvidenceGate`) directly to any frozen PyTorch/HuggingFace language model
without backpropagating through the frozen backbone.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SurpriseGatedLadderAdapter(nn.Module):
    """Exact null-init slow+fast residual ladder adapter on `(h_mid, h_last)`.

    - Zero-initialized output projections (`slow_B = 0`, `fast_B = 0`) guarantee
      step-0 identity with the frozen backbone.
    - `fast` low-rank delta adapts online per session on top of a frozen or slow prior.
    - `surprise_gated_loss` supports both 2D `(N, V)` and 3D `(B, T, V)` tensors,
      masking out `Generated` tokens AND already-confident tokens (`base_nll <= tau_surp`).
    - `shielded_logits` fails closed to `base_logits` on high-margin tokens AND
      non-finite (`NaN`/`inf`) adapted logits.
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
        if tau_surp < 0.0:
            raise ValueError("tau_surp must be >= 0")
        if tau_conf < 0.0:
            raise ValueError("tau_conf must be >= 0 so ties are never shielded")
        self.d_model = d_model
        self.use_mid_tap = use_mid_tap
        self.tau_surp = tau_surp
        self.tau_conf = tau_conf
        in_dim = 2 * d_model if use_mid_tap else d_model

        self.slow_A = nn.Linear(in_dim, r_slow)
        self.slow_B = nn.Linear(r_slow, d_model)
        nn.init.zeros_(self.slow_B.weight)
        nn.init.zeros_(self.slow_B.bias)

        self.fast_A = nn.Linear(in_dim, r_fast)
        self.fast_B = nn.Linear(r_fast, d_model)
        nn.init.zeros_(self.fast_B.weight)
        nn.init.zeros_(self.fast_B.bias)

    def reset_fast(self) -> None:
        """Reset fast per-session branch cleanly (re-init `fast_A`, zero `fast_B`)."""
        self.fast_A.reset_parameters()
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
        bad_keys = [k for k in snap if not k.startswith("fast_")]
        if bad_keys:
            raise ValueError(f"Snapshot may only contain fast_* keys, got {bad_keys}")
        self.load_state_dict(snap, strict=False)

    def refine_hidden(
        self, h_last: torch.Tensor, h_mid: torch.Tensor | None = None
    ) -> torch.Tensor:
        eps = 1e-6 if h_last.dtype == torch.float16 else 1e-12
        rms_last = h_last.float().pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt().to(h_last.dtype)
        h_last_n = h_last / rms_last
        if self.use_mid_tap:
            if h_mid is None:
                raise ValueError("h_mid is required when use_mid_tap=True")
            rms_mid = h_mid.float().pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt().to(h_mid.dtype)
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
        """Apply causal logit margin shield (fails closed to `base_logits` on NaN/inf)."""
        top2 = torch.topk(base_logits, k=2, dim=-1).values
        margin = top2[..., 0] - top2[..., 1]
        finite_base = torch.isfinite(margin)
        finite_adapted = torch.isfinite(adapted_logits).all(dim=-1)
        shielded_mask = (margin > self.tau_conf) | (~finite_base) | (~finite_adapted)
        out = torch.where(shielded_mask.unsqueeze(-1), base_logits, adapted_logits)
        return out, shielded_mask

    def surprise_gated_loss(
        self,
        base_logits: torch.Tensor,
        adapted_logits: torch.Tensor,
        targets: torch.Tensor,
        is_external_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Compute provenance- and surprise-gated cross-entropy loss (supports 2D and 3D).

        Only tokens where `is_external_mask == True` AND `base_nll > tau_surp`
        contribute gradients. Returns `(loss, num_admitted_tokens)`.
        """
        vocab = base_logits.shape[-1]
        base_flat = base_logits.reshape(-1, vocab)
        adapted_flat = adapted_logits.reshape(-1, vocab)
        targets_flat = targets.reshape(-1)
        ext_flat = is_external_mask.reshape(-1).bool()
        if not (base_flat.shape[0] == adapted_flat.shape[0] == targets_flat.shape[0] == ext_flat.shape[0]):
            raise ValueError("Batch/sequence shape mismatch across logits, targets, and is_external_mask")
        with torch.no_grad():
            base_nll = F.cross_entropy(base_flat, targets_flat, reduction="none")
            admit = ext_flat & torch.isfinite(base_nll) & (base_nll > self.tau_surp)
        n_admit = int(admit.sum().item())
        if n_admit == 0:
            # Safe zero loss that stays attached to graph without `inf * 0 = NaN`
            zero = sum(p.sum() * 0.0 for p in self.parameters())
            return zero, 0
        per_tok = F.cross_entropy(adapted_flat[admit], targets_flat[admit], reduction="none")
        return per_tok.mean(), n_admit
