import torch


if torch.xpu.is_available():
    print("xpu available")
else:
    print("Not")