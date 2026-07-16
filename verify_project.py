"""Run fast, dataset-free structural checks for both comparison models."""

from __future__ import annotations

import torch

from models import SimpleCNN, create_resnet18


EXPECTED_PARAMETERS = {
    "simplecnn": 620_810,
    "resnet18": 11_173_962,
}


def verify_model(name: str, model: torch.nn.Module) -> None:
    model.eval()
    sample_batch = torch.randn(2, 3, 32, 32)
    with torch.inference_mode():
        output = model(sample_batch)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    assert parameter_count == EXPECTED_PARAMETERS[name]
    assert output.shape == (2, 10)
    assert torch.isfinite(output).all()
    print(
        f"{name}: OK | parameters={parameter_count} | "
        f"output_shape={tuple(output.shape)}"
    )


def main() -> None:
    torch.manual_seed(42)
    verify_model("simplecnn", SimpleCNN())
    verify_model("resnet18", create_resnet18())
    print(f"PyTorch: {torch.__version__}")
    print("Project verification: OK")


if __name__ == "__main__":
    main()
