from __future__ import annotations

import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from fractal_mamba import FractalMambaNet


class TokenSequenceDataset(Dataset):
    """Loads character/byte tokens from a text file or generates multi-scale synthetic sequences."""

    def __init__(self, seq_len: int = 128, num_samples: int = 512, text_path: str | None = None):
        self.seq_len = seq_len
        if text_path and Path(text_path).exists():
            raw_bytes = Path(text_path).read_bytes()
            data = torch.tensor(list(raw_bytes), dtype=torch.long)
            self.vocab_size = 256
            # Slice into contiguous (seq_len + 1) chunks
            n_chunks = (len(data) - 1) // seq_len
            self.samples = data[: n_chunks * seq_len + 1].unfold(0, seq_len + 1, seq_len)
        else:
            # Synthetic multi-scale signal (fast + slow periodic components) to test RG scales
            self.vocab_size = 128
            t = torch.arange(seq_len + 1).unsqueeze(0).expand(num_samples, -1)
            phase_fast = torch.randint(0, 8, (num_samples, 1))
            phase_slow = torch.randint(0, 32, (num_samples, 1))
            fast = (t + phase_fast) % 8
            slow = ((t + phase_slow) // 8) % 16
            self.samples = (fast + 8 * slow) % self.vocab_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.samples[idx]
        return chunk[:-1], chunk[1:]


def compute_feature_stats(hidden: torch.Tensor) -> dict[str, float]:
    """Monitors representation collapse via token-wise std and normalized effective rank."""
    flat = hidden.detach().reshape(-1, hidden.size(-1)).float()
    token_std = hidden.detach().float().std(dim=1).mean().item()
    channel_std = flat.std(dim=0).mean().item()

    # Effective rank (entropy of normalized singular values) to detect dimensional collapse
    centered = flat - flat.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(centered)
    p = s / (s.sum() + 1e-8)
    eff_rank = torch.exp(-(p * torch.log(p + 1e-8)).sum()).item()

    return {
        "token_std": token_std,
        "channel_std": channel_std,
        "eff_rank": eff_rank,
    }


def format_scale_gains(model: nn.Module) -> str:
    """Extracts learned effective gain exp(log_lambda) across RG levels."""
    block_logs = []
    block_idx = 0
    for module in model.modules():
        if hasattr(module, "log_lambda") and isinstance(module.log_lambda, torch.Tensor):
            raw = module.log_lambda.detach().float().flatten()
            gains = torch.exp(raw)
            gains_str = ",".join(f"{g.item():.2f}" for g in gains)
            block_logs.append(f"B{block_idx}:[{gains_str}]")
            block_idx += 1
    return " | ".join(block_logs)


def main():
    parser = argparse.ArgumentParser(description="Train and monitor FractalMambaNet.")
    parser.add_argument("--data", type=str, default=None, help="Optional path to a .txt file")
    parser.add_argument("--seq-len", type=int, default=64, help="Sequence length")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--d-model", type=int, default=128, help="Model hidden dimension")
    parser.add_argument("--d-state", type=int, default=16, help="SSM state dimension")
    parser.add_argument("--n-blocks", type=int, default=4, help="Number of FractalMambaBlocks")
    parser.add_argument("--aux-weight", type=float, default=0.05, help="Weight on scale_invariant_loss")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--steps", type=int, default=100, help="Total training steps")
    parser.add_argument("--log-every", type=int, default=10, help="Logging interval")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = TokenSequenceDataset(seq_len=args.seq_len, num_samples=512, text_path=args.data)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    model = FractalMambaNet(
        vocab_size=dataset.vocab_size,
        d_model=args.d_model,
        d_state=args.d_state,
        n_blocks=args.n_blocks,
    ).to(device)

    # Hook the last FractalMambaBlock output to monitor feature variance without changing model.py
    latest_hidden: dict[str, torch.Tensor] = {}
    target_block = None
    for module in model.modules():
        if module.__class__.__name__ == "FractalMambaBlock":
            target_block = module

    if target_block is not None:
        def _capture_hook(_mod, _inp, out):
            latest_hidden["h"] = out[0] if isinstance(out, tuple) else out
        target_block.register_forward_hook(_capture_hook)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    print(f"Device: {device} | Vocab: {dataset.vocab_size} | Params: {sum(p.numel() for p in model.parameters()):,}")
    print("-" * 88)

    model.train()
    step = 0
    while step < args.steps:
        for x, y in loader:
            if step >= args.steps:
                break
            x, y = x.to(device), y.to(device)

            logits, aux = model(x)
            task_loss = F.cross_entropy(logits.reshape(-1, dataset.vocab_size), y.reshape(-1))
            aux_loss = aux["scale_invariant_loss"]
            loss = task_loss + args.aux_weight * aux_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            step += 1
            if step == 1 or step % args.log_every == 0:
                comps = aux.get("components", {})
                rg_val = float(comps.get("rg_fixed_point", 0.0))
                pl_val = float(comps.get("power_law_spectrum", 0.0))

                var_str = ""
                if "h" in latest_hidden:
                    stats = compute_feature_stats(latest_hidden["h"])
                    var_str = (
                        f" | tok_std: {stats['token_std']:.4f}"
                        f" | eff_rank: {stats['eff_rank']:.1f}/{args.d_model}"
                    )

                print(
                    f"step {step:03d}/{args.steps:03d} "
                    f"| loss: {loss.item():.4f} "
                    f"(ce: {task_loss.item():.4f}, rg: {rg_val:.4f}, pl: {pl_val:.4f})"
                    f"{var_str}"
                )
                scale_str = format_scale_gains(model)
                if scale_str:
                    print(f"         gains exp(log_lambda): {scale_str}")


if __name__ == "__main__":
    main()