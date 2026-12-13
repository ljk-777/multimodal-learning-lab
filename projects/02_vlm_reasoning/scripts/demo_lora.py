import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):

    def __init__(self, base, rank=4, alpha=8):

        super().__init__()

        self.base = base

        # Freeze pretrained parameters
        self.base.requires_grad_(False)

        self.rank = rank
        self.scaling = alpha / rank

        # Low-rank projection
        self.A = nn.Linear(
            base.in_features,
            rank,
            bias=False,
        )

        # Restore output dimension
        self.B = nn.Linear(
            rank,
            base.out_features,
            bias=False,
        )

        # Initialize LoRA parameters
        nn.init.kaiming_uniform_(
            self.A.weight,
            a=math.sqrt(5),
        )

        nn.init.zeros_(self.B.weight)

    def forward(self, x):

        base_output = self.base(x)

        lora_output = self.B(self.A(x))

        return base_output + self.scaling * lora_output

    def effective_weight(self):

        delta_weight = (
            self.B.weight @ self.A.weight
        )

        return (
            self.base.weight
            + self.scaling * delta_weight
        )


def main():

    torch.manual_seed(42)
    torch.set_num_threads(2)

    # 1. Create a base model
    base = nn.Linear(
        32,
        16,
        bias=False,
    )

    model = LoRALinear(
        base,
        rank=4,
        alpha=8,
    )

    original_weight = base.weight.detach().clone()

    # 2. Count parameters
    frozen_params = sum(
        p.numel()
        for p in model.parameters()
        if not p.requires_grad
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Frozen parameters:", frozen_params)
    print("Trainable parameters:", trainable_params)

    # 3. Construct a synthetic regression task
    x = torch.randn(256, 32)

    with torch.no_grad():

        true_A = (
            torch.randn(4, 32)
            / math.sqrt(32)
        )

        true_B = (
            torch.randn(16, 4)
            / math.sqrt(4)
        )

        target_delta = F.linear(
            F.linear(x, true_A),
            true_B,
        )

        target = base(x) + target_delta

        initial_output = model(x)

        initial_loss = F.mse_loss(
            initial_output,
            target,
        ).item()

        initial_difference = (
            initial_output - base(x)
        ).abs().max().item()

    print("\n--- Initialization ---")
    print("Initial output difference:", initial_difference)
    print("Initial loss:", initial_loss)

    # 4. Optimize only trainable parameters
    optimizer = torch.optim.Adam(
        (
            p for p in model.parameters()
            if p.requires_grad
        ),
        lr=0.03,
    )

    # 5. Training loop
    print("\n--- Training ---")

    for step in range(200):

        optimizer.zero_grad()

        prediction = model(x)

        loss = F.mse_loss(
            prediction,
            target,
        )

        loss.backward()

        if step == 0:

            print("\nFirst backward:")
            print("Base gradient:", base.weight.grad)

            print(
                "A gradient norm:",
                model.A.weight.grad.norm().item(),
            )

            print(
                "B gradient norm:",
                model.B.weight.grad.norm().item(),
            )

        optimizer.step()

        if (step + 1) % 20 == 0:

            print(
                f"Step {step + 1:3d}"
                f" | Loss: {loss.item():.8f}"
            )
    
    # 6. Analyze learned weights
    with torch.no_grad():

        final_loss = F.mse_loss(
            model(x),
            target,
        ).item()

        delta_weight = (
            model.B.weight @ model.A.weight
        )

        learned_rank = torch.linalg.matrix_rank(
            delta_weight
        ).item()

        merged_output = F.linear(
            x,
            model.effective_weight(),
            base.bias,
        )

        base_unchanged = torch.equal(
            original_weight,
            base.weight,
        )

        merge_equivalent = torch.allclose(
            model(x),
            merged_output,
            atol=1e-5,
            rtol=1e-5,
        )

    print("\n--- Final Results ---")

    print("Initial loss:", initial_loss)
    print("Final loss:", final_loss)
    print("Delta weight shape:", delta_weight.shape)
    print("Learned delta rank:", learned_rank)
    print("Base weight unchanged:", base_unchanged)
    print("Merged output equivalent:", merge_equivalent)

    assert base_unchanged
    assert merge_equivalent
    assert learned_rank <= model.rank
    assert final_loss < initial_loss * 0.1

    print("\nLoRA training: SUCCESS")


if __name__ == "__main__":
    main()
