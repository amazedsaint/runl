"""Optional PyTorch implementation of the Margin-Gated Ladder Runtime Adapter.

Connects the formally verified kernel (`Provenance`, `LogitMarginShield`,
`FixedShareEvidenceGate`) directly to any frozen PyTorch/HuggingFace language model
without backpropagating through the frozen backbone or invalidating its KV cache.
"""
from __future__ import annotations

import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F


def verify_readout_parity(model: nn.Module, sample_input_ids: torch.Tensor, atol: float = 0.0) -> float:
    """Assert `lm_head(hidden_states[-1])` matches `model(input_ids).logits`.

    In HuggingFace causal LMs (e.g., Qwen2, Llama), `hidden_states[-1]` is already
    post-`norm`. Running this check at startup catches accidental double-RMSNorm bugs
    immediately. Fails closed on `NaN`/`inf` logits or invalid `atol`.
    """
    if isinstance(atol, bool) or not math.isfinite(atol) or atol < 0.0:
        raise ValueError("atol must be a finite float >= 0")
    was_training = model.training
    if was_training:
        model.eval()
    try:
        with torch.no_grad():
            full = model(sample_input_ids).logits
            base = model.model(sample_input_ids, output_hidden_states=True)
            recomputed = model.lm_head(base.hidden_states[-1])
            if not (torch.isfinite(full).all().item() and torch.isfinite(recomputed).all().item()):
                raise ValueError("Frozen readout parity check failed: non-finite logits detected")
            diff = float((full - recomputed).abs().max().item())
    finally:
        if was_training:
            model.train()
    if not math.isfinite(diff) or diff > atol:
        raise ValueError(
            f"Frozen readout parity check failed: max_diff={diff} > atol={atol} "
            "(check whether hidden_states[-1] is already post-norm)"
        )
    return diff


def _lm_head_dtype(lm_head: nn.Module, fallback: torch.dtype) -> torch.dtype:
    for p in lm_head.parameters():
        return p.dtype
    return fallback


class SurpriseGatedLadderAdapter(nn.Module):
    """Exact null-init slow+fast residual ladder adapter on `(h_mid, h_last)`.

    - Zero-initialized output projections (`slow_B = 0`, `fast_B = 0`) and optional
      zero-initialized logit recalibration head (`fast_recalib_log_scale = 0`,
      `fast_recalib_bias = 0`) guarantee step-0 identity with the frozen backbone.
    - Mixed-precision safe: accepts BF16/FP16/FP32 frozen-backbone hidden states
      directly while keeping adapter parameters in FP32.
    - `margin_gated_loss` & `forward_and_loss_early_exit` implement **unbiased input-only**
      margin gating (`margin_base(h) <= tau_conf`) with physical early-exit skipping on
      shielded tokens (avoiding the Bayes label-selection bias of hard target-loss gating).
    - `shielded_logits` and `shielded_probability_mixture` fail closed to the frozen base
      on high-margin tokens AND non-finite (`NaN`/`inf`) logits.
    """

    def __init__(
        self,
        d_model: int,
        r_slow: int = 64,
        r_fast: int = 8,
        use_mid_tap: bool = True,
        tau_surp: float = 3.0,
        tau_conf: float = 2.0,
        vocab_size: int | None = None,
        use_recalib_head: bool = False,
        max_log_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if isinstance(tau_surp, bool) or not math.isfinite(tau_surp) or tau_surp < 0.0:
            raise ValueError("tau_surp must be finite and >= 0")
        if isinstance(tau_conf, bool) or not math.isfinite(tau_conf) or tau_conf < 0.0:
            raise ValueError("tau_conf must be finite and >= 0 so ties are never shielded")
        if use_recalib_head and (vocab_size is None or isinstance(vocab_size, bool) or vocab_size < 2):
            raise ValueError("vocab_size >= 2 is required when use_recalib_head=True")
        if isinstance(max_log_scale, bool) or max_log_scale <= 0.0 or not math.isfinite(max_log_scale):
            raise ValueError("max_log_scale must be finite and > 0")

        self.d_model = d_model
        self.use_mid_tap = use_mid_tap
        self.tau_surp = float(tau_surp)
        self.tau_conf = float(tau_conf)
        self.use_recalib_head = use_recalib_head
        self.max_log_scale = float(max_log_scale)
        in_dim = 2 * d_model if use_mid_tap else d_model

        self.slow_A = nn.Linear(in_dim, r_slow)
        self.slow_B = nn.Linear(r_slow, d_model)
        nn.init.zeros_(self.slow_B.weight)
        nn.init.zeros_(self.slow_B.bias)

        self.fast_A = nn.Linear(in_dim, r_fast)
        self.fast_B = nn.Linear(r_fast, d_model)
        nn.init.zeros_(self.fast_B.weight)
        nn.init.zeros_(self.fast_B.bias)

        if use_recalib_head:
            assert vocab_size is not None
            self.slow_recalib_log_scale = nn.Parameter(torch.zeros(1))
            self.slow_recalib_bias = nn.Parameter(torch.zeros(vocab_size))
            self.fast_recalib_log_scale = nn.Parameter(torch.zeros(1))
            self.fast_recalib_bias = nn.Parameter(torch.zeros(vocab_size))
        else:
            self.register_parameter("slow_recalib_log_scale", None)
            self.register_parameter("slow_recalib_bias", None)
            self.register_parameter("fast_recalib_log_scale", None)
            self.register_parameter("fast_recalib_bias", None)

    def reset_fast(self) -> None:
        """Reset fast per-session branch cleanly (re-init `fast_A`, zero `fast_B` & recalib)."""
        self.fast_A.reset_parameters()
        nn.init.zeros_(self.fast_B.weight)
        nn.init.zeros_(self.fast_B.bias)
        if self.fast_recalib_log_scale is not None:
            nn.init.zeros_(self.fast_recalib_log_scale)
        if self.fast_recalib_bias is not None:
            nn.init.zeros_(self.fast_recalib_bias)

    def fast_parameters(self) -> list[nn.Parameter]:
        params = list(self.fast_A.parameters()) + list(self.fast_B.parameters())
        if self.fast_recalib_log_scale is not None:
            params.append(self.fast_recalib_log_scale)
        if self.fast_recalib_bias is not None:
            params.append(self.fast_recalib_bias)
        return params

    def slow_parameters(self) -> list[nn.Parameter]:
        params = list(self.slow_A.parameters()) + list(self.slow_B.parameters())
        if self.slow_recalib_log_scale is not None:
            params.append(self.slow_recalib_log_scale)
        if self.slow_recalib_bias is not None:
            params.append(self.slow_recalib_bias)
        return params

    def slow_state_snapshot(self) -> dict[str, torch.Tensor]:
        return {
            k: v.detach().clone()
            for k, v in self.state_dict().items()
            if k.startswith("slow_")
        }

    def load_slow_state_snapshot(self, snap: dict[str, torch.Tensor]) -> None:
        bad_keys = [k for k in snap if not k.startswith("slow_")]
        if bad_keys:
            raise ValueError(f"Snapshot may only contain slow_* keys, got {bad_keys}")
        self.load_state_dict(snap, strict=False)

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

    def calibrate_tau_conf(self, base_margins: torch.Tensor, target_skip_rate: float = 0.40) -> float:
        """Calibrate `tau_conf` strictly from a causal prefix of frozen-base logit margins.

        Uses `kthvalue` on CPU (safe on MPS and above `2^24` elements where `torch.quantile`
        fails). `target_skip_rate=0.40` sets `tau_conf` to the 60th percentile.
        """
        if isinstance(target_skip_rate, bool) or not math.isfinite(target_skip_rate) or not (0.0 <= target_skip_rate < 1.0):
            raise ValueError("target_skip_rate must be finite and lie in [0, 1)")
        flat = base_margins.detach().float().reshape(-1).cpu()
        finite = flat[torch.isfinite(flat)]
        n = int(finite.numel())
        if n == 0:
            raise ValueError("base_margins contains no finite values")
        q = max(0.0, min(1.0, 1.0 - target_skip_rate))
        k = max(1, min(n, int(round(q * (n - 1))) + 1))
        tau = float(torch.kthvalue(finite, k).values.item())
        self.tau_conf = max(0.0, tau)
        return self.tau_conf

    def refine_hidden(
        self, h_last: torch.Tensor, h_mid: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Mixed-precision safe hidden-state refinement (exact step-0 identity in `h_last.dtype`)."""
        orig_dtype = h_last.dtype
        param_dtype = self.slow_A.weight.dtype
        eps_last = 1e-6 if orig_dtype == torch.float16 else 1e-12
        hl_f = h_last.float()
        rms_last = hl_f.pow(2).mean(dim=-1, keepdim=True).add(eps_last).sqrt()
        h_last_n = (hl_f / rms_last).to(param_dtype)
        if self.use_mid_tap:
            if h_mid is None:
                raise ValueError("h_mid is required when use_mid_tap=True")
            if h_mid.shape != h_last.shape:
                raise ValueError(f"h_mid shape {tuple(h_mid.shape)} != h_last shape {tuple(h_last.shape)}")
            eps_mid = 1e-6 if h_mid.dtype == torch.float16 else 1e-12
            hm_f = h_mid.float()
            rms_mid = hm_f.pow(2).mean(dim=-1, keepdim=True).add(eps_mid).sqrt()
            feats = torch.cat([h_last_n, (hm_f / rms_mid).to(param_dtype)], dim=-1)
        else:
            feats = h_last_n
        delta = self.slow_B(F.gelu(self.slow_A(feats))) + self.fast_B(F.gelu(self.fast_A(feats)))
        out = hl_f + rms_last * delta.float()
        return out.to(orig_dtype)

    def apply_recalib(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply optional zero-init slow + fast temperature scale and unigram logit bias."""
        if (
            self.fast_recalib_log_scale is None
            or self.fast_recalib_bias is None
            or self.slow_recalib_log_scale is None
            or self.slow_recalib_bias is None
        ):
            return logits
        tot_log_scale = (self.slow_recalib_log_scale + self.fast_recalib_log_scale).clamp(
            -self.max_log_scale, self.max_log_scale
        )
        scale = torch.exp(tot_log_scale)
        tot_bias = self.slow_recalib_bias + self.fast_recalib_bias
        return logits * scale.to(logits.dtype) + tot_bias.to(logits.dtype)

    @staticmethod
    def compute_base_margin(base_logits: torch.Tensor) -> torch.Tensor:
        top2 = torch.topk(base_logits.float(), k=2, dim=-1).values
        return top2[..., 0] - top2[..., 1]

    @staticmethod
    def _base_rows_valid(base_logits: torch.Tensor, margin: torch.Tensor) -> torch.Tensor:
        # Reject any row with NaN anywhere in base_logits OR non-finite margin
        return torch.isfinite(margin) & (~torch.isnan(base_logits).any(dim=-1))

    def shielded_logits(
        self,
        base_logits: torch.Tensor,
        adapted_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply causal logit margin shield (fails closed to `base_logits` on NaN/inf)."""
        if base_logits.shape != adapted_logits.shape:
            raise ValueError(
                f"Shape mismatch: base_logits {tuple(base_logits.shape)} != adapted_logits {tuple(adapted_logits.shape)}"
            )
        margin = self.compute_base_margin(base_logits)
        valid_base = self._base_rows_valid(base_logits, margin)
        finite_adapted = torch.isfinite(adapted_logits).all(dim=-1)
        shielded_mask = (margin > self.tau_conf) | (~valid_base) | (~finite_adapted)
        out = torch.where(shielded_mask.unsqueeze(-1), base_logits, adapted_logits)
        return out, shielded_mask

    def shielded_probability_mixture(
        self,
        base_logits: torch.Tensor,
        adapted_logits: torch.Tensor,
        w_base: float = 0.95,
        w_adapt: float = 0.05,
        min_base_prob: float = 0.0,
        activation_deadzone: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Fixed-Share probability mixture `w_base * p_base + w_adapt * p_adapt`.

        Matches `Runl.MarginShield` & `Runl.EvidenceGate` (probability mixing, not logit
        interpolation). Defaults to a conservative `0.95 / 0.05` prior so unproven adapters
        cannot corrupt free-running generation before external evidence is observed.
        - Optional `min_base_prob > 0`: masks unsupported tokens in log-space before softmax
          (exact probability simplex preservation without underflow).
        - Optional `activation_deadzone > 0` (for free-running greedy decoding): when
          `w_adapt < activation_deadzone` (i.e. Fixed-Share has routed back to `frozen_base`),
          emits bit-exact `p_base` so off-domain near-tie tokens never flip greedy argmax.
        """
        if any(isinstance(x, bool) for x in (w_base, w_adapt, min_base_prob, activation_deadzone)):
            raise TypeError("w_base, w_adapt, min_base_prob, and activation_deadzone must not be booleans")
        if not (0.0 <= w_base <= 1.0 and 0.0 <= w_adapt <= 1.0) or not math.isclose(
            w_base + w_adapt, 1.0, rel_tol=1e-6, abs_tol=1e-6
        ):
            raise ValueError("w_base and w_adapt must be >= 0 and sum to 1")
        if not math.isfinite(min_base_prob) or not (0.0 <= min_base_prob < 1.0):
            raise ValueError("min_base_prob must be finite and lie in [0, 1)")
        if not math.isfinite(activation_deadzone) or not (0.0 <= activation_deadzone <= 1.0):
            raise ValueError("activation_deadzone must be finite and lie in [0, 1]")
        if base_logits.shape != adapted_logits.shape:
            raise ValueError(
                f"Shape mismatch: base_logits {tuple(base_logits.shape)} != adapted_logits {tuple(adapted_logits.shape)}"
            )

        bl_f = base_logits.float()
        p_base = F.softmax(bl_f, dim=-1)
        if w_adapt < activation_deadzone:
            all_shielded = torch.ones(base_logits.shape[:-1], dtype=torch.bool, device=base_logits.device)
            return p_base, all_shielded

        margin = self.compute_base_margin(base_logits)
        valid_base = self._base_rows_valid(base_logits, margin)
        finite_adapted = torch.isfinite(adapted_logits).all(dim=-1)
        shielded_mask = (margin > self.tau_conf) | (~valid_base) | (~finite_adapted)

        safe_adapt = torch.where(finite_adapted.unsqueeze(-1), adapted_logits.float(), bl_f)
        if min_base_prob > 0.0:
            support = (p_base >= min_base_prob) | (p_base == p_base.max(dim=-1, keepdim=True).values)
            masked_adapt = safe_adapt.masked_fill(~support, float("-inf"))
            p_adapt = F.softmax(masked_adapt, dim=-1)
        else:
            p_adapt = F.softmax(safe_adapt, dim=-1)

        p_mix = w_base * p_base + w_adapt * p_adapt
        out_probs = torch.where(shielded_mask.unsqueeze(-1), p_base, p_mix)
        return out_probs, shielded_mask

    def margin_gated_loss(
        self,
        base_logits: torch.Tensor,
        adapted_logits: torch.Tensor,
        targets: torch.Tensor,
        is_external_mask: torch.Tensor,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, int]:
        """Unbiased input-only margin-gated cross-entropy loss (recommended default).

        Only tokens where `is_external_mask == True`, `targets != ignore_index`,
        `margin_base(h) <= tau_conf`, and logits are finite contribute gradients.
        """
        if base_logits.shape != adapted_logits.shape:
            raise ValueError(
                f"Shape mismatch: base_logits {tuple(base_logits.shape)} != adapted_logits {tuple(adapted_logits.shape)}"
            )
        vocab = base_logits.shape[-1]
        base_flat = base_logits.reshape(-1, vocab)
        adapted_flat = adapted_logits.reshape(-1, vocab)
        targets_flat = targets.reshape(-1)
        ext_flat = is_external_mask.reshape(-1).bool()
        if not (base_flat.shape[0] == targets_flat.shape[0] == ext_flat.shape[0]):
            raise ValueError("Batch/sequence shape mismatch across logits, targets, and is_external_mask")
        with torch.no_grad():
            margin = self.compute_base_margin(base_flat)
            valid_base = self._base_rows_valid(base_flat, margin)
            finite_adapt = torch.isfinite(adapted_flat).all(dim=-1)
            valid_tgt = targets_flat != ignore_index
            admit = ext_flat & valid_base & finite_adapt & valid_tgt & (margin <= self.tau_conf)
        n_admit = int(admit.sum().item())
        if n_admit == 0:
            zero = sum(p.sum() * 0.0 for p in self.parameters())
            return zero, 0
        per_tok = F.cross_entropy(adapted_flat[admit].float(), targets_flat[admit], reduction="none")
        return per_tok.mean(), n_admit

    def forward_and_loss_early_exit(
        self,
        lm_head: nn.Module,
        h_last: torch.Tensor,
        targets: torch.Tensor,
        is_external_mask: torch.Tensor,
        h_mid: torch.Tensor | None = None,
        base_logits: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
        """Physical early-exit forward + unbiased margin-gated loss.

        Checks frozen-base margin first and **physically skips** `refine_hidden` and the
        second `lm_head` projection on all shielded tokens (`margin > tau_conf`).
        Never populates gradients on `lm_head` if `lm_head` params are already frozen.
        Returns `(loss, n_admitted, shielded_mask, out_logits)`.
        """
        if h_last.shape[-1] != self.d_model:
            raise ValueError(f"Expected h_last[..., {self.d_model}], got {tuple(h_last.shape)}")
        orig_shape = h_last.shape[:-1]
        n_tok = int(h_last.reshape(-1, self.d_model).shape[0])
        hl_flat = h_last.reshape(n_tok, self.d_model)
        hm_flat = h_mid.reshape(n_tok, self.d_model) if h_mid is not None else None
        t_flat = targets.reshape(-1)
        ext_flat = is_external_mask.reshape(-1).bool()
        if t_flat.shape[0] != n_tok or ext_flat.shape[0] != n_tok:
            raise ValueError("Batch/sequence shape mismatch across h_last, targets, and is_external_mask")
        if h_mid is not None and h_mid.shape != h_last.shape:
            raise ValueError(f"h_mid shape {tuple(h_mid.shape)} != h_last shape {tuple(h_last.shape)}")

        head_dtype = _lm_head_dtype(lm_head, hl_flat.dtype)
        if base_logits is None:
            with torch.no_grad():
                bl_flat = lm_head(hl_flat.to(head_dtype)).detach()
        else:
            bl_flat = base_logits.reshape(-1, base_logits.shape[-1]).detach()
            if bl_flat.shape[0] != n_tok:
                raise ValueError("base_logits batch/sequence length mismatch with h_last")

        with torch.no_grad():
            margin = self.compute_base_margin(bl_flat)
            valid_base = self._base_rows_valid(bl_flat, margin)
            shielded_flat = (margin > self.tau_conf) | (~valid_base)

        unsh_idx = torch.nonzero(~shielded_flat, as_tuple=False).squeeze(-1)
        out_flat = bl_flat.float().clone()

        if unsh_idx.numel() == 0:
            zero = sum(p.sum() * 0.0 for p in self.parameters())
            return zero, 0, shielded_flat.reshape(orig_shape), out_flat.reshape(*orig_shape, -1)

        hm_u = hm_flat[unsh_idx] if hm_flat is not None else None
        h_ref_u = self.refine_hidden(hl_flat[unsh_idx], hm_u)
        logits_u = self.apply_recalib(lm_head(h_ref_u.to(head_dtype)).float())

        finite_u = torch.isfinite(logits_u).all(dim=-1)
        if (~finite_u).any().item():
            shielded_flat[unsh_idx[~finite_u]] = True
        safe_u = torch.where(finite_u.unsqueeze(-1), logits_u, bl_flat[unsh_idx].float())
        out_flat[unsh_idx] = safe_u.detach()

        # Backpropagate strictly through unshielded EXTERNAL finite non-ignored tokens
        t_u = t_flat[unsh_idx]
        admit_u = ext_flat[unsh_idx] & finite_u & (t_u != ignore_index)
        n_admit = int(admit_u.sum().item())
        if n_admit == 0:
            zero = sum(p.sum() * 0.0 for p in self.parameters())
            return zero, 0, shielded_flat.reshape(orig_shape), out_flat.reshape(*orig_shape, -1)

        loss = F.cross_entropy(logits_u[admit_u], t_u[admit_u], reduction="mean")
        return loss, n_admit, shielded_flat.reshape(orig_shape), out_flat.reshape(*orig_shape, -1)

    def consolidate_slow_skill(
        self,
        lm_head: nn.Module,
        h_last: torch.Tensor,
        targets: torch.Tensor,
        base_margins: torch.Tensor,
        h_mid: torch.Tensor | None = None,
        is_external_mask: torch.Tensor | None = None,
        epochs: int = 2,
        batch_size: int = 256,
        lr: float = 2e-4,
        lr_recalib: float = 2e-3,
        weight_decay: float = 1e-2,
        kl_beta: float = 0.5,
        canary_data: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor] | None = None,
        seed: int = 0,
        ignore_index: int = -100,
    ) -> list[float]:
        """KL-anchored shuffled consolidation into `slow_*` (+ optional canary early stopping).

        Minimizes `CE(z_adapt, y) + kl_beta * KL(p_base || p_adapt)` over unshielded
        external tokens (`base_margins <= tau_conf`), keeping `p_adapt` inside a calibrated
        trust region around `p_base` so persistent Slow Skills generalize to unseen files
        instead of memorizing training files.

        If `canary_data = (h_last_can, h_mid_can, targets_can, base_nll_can)` is supplied,
        evaluates shielded NLL after every epoch and restores the lowest-canary `slow_*`
        snapshot (including step-0 identity if all epochs degrade the canary).
        """
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be >= 1")
        if isinstance(kl_beta, bool) or not math.isfinite(kl_beta) or kl_beta < 0.0:
            raise ValueError("kl_beta must be finite and >= 0")
        if h_last.shape[-1] != self.d_model:
            raise ValueError(f"Expected h_last[..., {self.d_model}], got {tuple(h_last.shape)}")
        hl_all = h_last.detach().reshape(-1, self.d_model)
        n_tok = hl_all.shape[0]
        hm_all = h_mid.detach().reshape(-1, self.d_model) if h_mid is not None else None
        y_all = targets.detach().reshape(-1)
        m_all = base_margins.detach().float().reshape(-1).cpu()
        if hm_all is not None and hm_all.shape != hl_all.shape:
            raise ValueError("h_mid shape mismatch with h_last")
        if y_all.shape[0] != n_tok or m_all.shape[0] != n_tok:
            raise ValueError("Shape mismatch across h_last, targets, and base_margins")

        valid_mask = torch.isfinite(m_all) & (m_all <= self.tau_conf) & (y_all.cpu() != ignore_index)
        if is_external_mask is not None:
            ext_cpu = is_external_mask.detach().reshape(-1).bool().cpu()
            if ext_cpu.shape[0] != n_tok:
                raise ValueError("is_external_mask length mismatch with h_last")
            valid_mask = valid_mask & ext_cpu

        valid_cpu = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        if valid_cpu.numel() == 0:
            return []

        dev = self.slow_A.weight.device
        head_dtype = _lm_head_dtype(lm_head, hl_all.dtype)
        param_groups: list[dict] = [
            {"params": list(self.slow_A.parameters()) + list(self.slow_B.parameters()), "lr": lr, "weight_decay": weight_decay}
        ]
        if self.slow_recalib_log_scale is not None and self.slow_recalib_bias is not None:
            param_groups.append(
                {"params": [self.slow_recalib_log_scale, self.slow_recalib_bias], "lr": lr_recalib, "weight_decay": 0.0}
            )
        opt = torch.optim.AdamW(param_groups)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        epoch_losses: list[float] = []

        # Freeze fast_* and lm_head cleanly during slow consolidation, restore in finally
        fast_snap = self.fast_state_snapshot()
        saved_req_grad: list[tuple[nn.Parameter, bool]] = []
        for p in list(self.fast_parameters()) + list(lm_head.parameters()):
            saved_req_grad.append((p, p.requires_grad))
            p.requires_grad_(False)
        self.reset_fast()

        def _eval_canary_nll() -> float:
            assert canary_data is not None
            c_hl, c_hm, c_y, _ = canary_data
            c_hl = c_hl.detach().reshape(-1, self.d_model)
            c_hm = c_hm.detach().reshape(-1, self.d_model) if c_hm is not None else None
            c_y = c_y.detach().reshape(-1)
            tot_nll, tot_cnt = 0.0, 0
            with torch.no_grad():
                for ca in range(0, c_hl.shape[0], batch_size):
                    cb = min(ca + batch_size, c_hl.shape[0])
                    hl_c = c_hl[ca:cb].to(dev)
                    hm_c = c_hm[ca:cb].to(dev) if c_hm is not None else None
                    y_c = c_y[ca:cb].to(dev)
                    bl_c = lm_head(hl_c.to(head_dtype)).float()
                    al_c = self.apply_recalib(lm_head(self.refine_hidden(hl_c, hm_c).to(head_dtype)).float())
                    out_c, _ = self.shielded_logits(bl_c, al_c)
                    keep_c = y_c != ignore_index
                    if keep_c.any().item():
                        tot_nll += float(F.cross_entropy(out_c[keep_c], y_c[keep_c], reduction="sum").item())
                        tot_cnt += int(keep_c.sum().item())
            return tot_nll / max(1, tot_cnt)

        best_snap = self.slow_state_snapshot() if canary_data is not None else None
        best_can_nll = _eval_canary_nll() if canary_data is not None else math.inf

        try:
            for _ in range(epochs):
                perm = valid_cpu[torch.randperm(valid_cpu.numel(), generator=gen)]
                tot_loss, steps = 0.0, 0
                for a in range(0, perm.numel(), batch_size):
                    idx_cpu = perm[a : a + batch_size]
                    hl_b = hl_all[idx_cpu.to(hl_all.device)].to(dev)
                    hm_b = hm_all[idx_cpu.to(hm_all.device)].to(dev) if hm_all is not None else None
                    y_b = y_all[idx_cpu.to(y_all.device)].to(dev)
                    h_ref = self.refine_hidden(hl_b, hm_b)
                    logits = self.apply_recalib(lm_head(h_ref.to(head_dtype)).float())
                    loss = F.cross_entropy(logits, y_b)
                    if kl_beta > 0.0:
                        with torch.no_grad():
                            base_logits_b = lm_head(hl_b.to(head_dtype)).float()
                            p_base_b = F.softmax(base_logits_b, dim=-1)
                        log_p_adapt = F.log_softmax(logits, dim=-1)
                        # Exact KL(p_base || p_adapt) = sum p_base * (log p_base - log p_adapt)
                        kl = F.kl_div(log_p_adapt, p_base_b, reduction="batchmean")
                        loss = loss + kl_beta * kl
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    tot_loss += float(loss.item())
                    steps += 1
                epoch_losses.append(tot_loss / max(1, steps))
                if canary_data is not None:
                    cur_can = _eval_canary_nll()
                    if cur_can < best_can_nll:
                        best_can_nll = cur_can
                        best_snap = self.slow_state_snapshot()
            if best_snap is not None:
                self.load_slow_state_snapshot(best_snap)
        finally:
            for p, prev in saved_req_grad:
                p.requires_grad_(prev)
            self.load_fast_state_snapshot(fast_snap)
        return epoch_losses

    def surprise_gated_loss(
        self,
        base_logits: torch.Tensor,
        adapted_logits: torch.Tensor,
        targets: torch.Tensor,
        is_external_mask: torch.Tensor,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, int]:
        """Legacy target-surprise-gated cross-entropy loss (DEPRECATED for online SGD).

        .. warning::
           Hard-thresholding online gradients by `base_nll > tau_surp` introduces
           Bayes label-selection bias (`P(y | h, L_base > tau) != P(y | h)`). Prefer
           `margin_gated_loss` or `forward_and_loss_early_exit` for unbiased online updates.
        """
        warnings.warn(
            "surprise_gated_loss uses hard target-loss thresholding which induces Bayes "
            "label-selection bias; prefer margin_gated_loss() or forward_and_loss_early_exit().",
            UserWarning,
            stacklevel=2,
        )
        if base_logits.shape != adapted_logits.shape:
            raise ValueError(
                f"Shape mismatch: base_logits {tuple(base_logits.shape)} != adapted_logits {tuple(adapted_logits.shape)}"
            )
        vocab = base_logits.shape[-1]
        base_flat = base_logits.reshape(-1, vocab)
        adapted_flat = adapted_logits.reshape(-1, vocab)
        targets_flat = targets.reshape(-1)
        ext_flat = is_external_mask.reshape(-1).bool()
        if not (base_flat.shape[0] == targets_flat.shape[0] == ext_flat.shape[0]):
            raise ValueError("Batch/sequence shape mismatch across logits, targets, and is_external_mask")
        with torch.no_grad():
            valid_tgt = targets_flat != ignore_index
            safe_t = torch.where(valid_tgt, targets_flat, torch.zeros_like(targets_flat))
            base_nll = F.cross_entropy(base_flat.float(), safe_t, reduction="none")
            admit = ext_flat & valid_tgt & torch.isfinite(base_nll) & (base_nll > self.tau_surp)
        n_admit = int(admit.sum().item())
        if n_admit == 0:
            zero = sum(p.sum() * 0.0 for p in self.parameters())
            return zero, 0
        per_tok = F.cross_entropy(adapted_flat[admit].float(), targets_flat[admit], reduction="none")
        return per_tok.mean(), n_admit


# Clean forward-looking alias reflecting unbiased input-only margin gating
MarginGatedLadderAdapter = SurpriseGatedLadderAdapter
