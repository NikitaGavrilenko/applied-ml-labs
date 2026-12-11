"""Common PyTorch optimizer definitions for the compact model and LoRA."""
import torch


def optimizer_for(name, params, lr, decay):
    common = dict(lr=lr, weight_decay=decay, foreach=False)
    if name in ("SGD", "Momentum", "Nesterov"):
        return torch.optim.SGD(params, momentum=0 if name == "SGD" else .9,
                               nesterov=name == "Nesterov", **common)
    adaptive = {
        "AdaGrad": torch.optim.Adagrad,
        "RMSprop": torch.optim.RMSprop,
        "Adam": torch.optim.Adam,
        "AdamW": torch.optim.AdamW,
        "RAdam": torch.optim.RAdam,
    }
    return adaptive[name](params, **common)

