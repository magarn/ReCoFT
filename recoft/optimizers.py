"""Optimizer parameter groups for ReCoFT warm-up and selected columns.

The weight-decay grouping follows the DeepSpeedExamples training utilities:
https://github.com/microsoft/DeepSpeedExamples/blob/cce62236a2c8f52d5548f310e64ee09ed2785416/applications/DeepSpeed-Chat/dschat/utils/utils.py
"""

from __future__ import annotations


_NO_DECAY_NAMES = (
    "bias", "layer_norm.weight", "layernorm.weight", "norm.weight", "ln_f.weight"
)


def get_optimizer_sparse_grouped_parameters(model, weight_decay, learning_rate,
                                             no_decay_name_list=None):
    """Group active column parameters, leaving all frozen parameters out."""
    no_decay = _NO_DECAY_NAMES if no_decay_name_list is None else tuple(no_decay_name_list)
    active = [(name, parameter) for name, parameter in model.named_parameters()
              if parameter.requires_grad]
    groups = [
        {"params": [parameter for name, parameter in active
                    if not any(token in name.lower() for token in no_decay)],
         "weight_decay": weight_decay, "lr": learning_rate},
        {"params": [parameter for name, parameter in active
                    if any(token in name.lower() for token in no_decay)],
         "weight_decay": 0.0},
    ]
    return [group for group in groups if group["params"]]


def get_optimizer_qk_augment_grouped_parameters(model, weight_decay,
                                                ft_learning_rate, module_lr=5e-4,
                                                no_decay_name_list=None,
                                                module_name_list=None):
    """Optionally use a distinct warm-up rate for Q/K projection weights."""
    no_decay = _NO_DECAY_NAMES if no_decay_name_list is None else tuple(no_decay_name_list)
    special = ("q_proj", "k_proj") if module_name_list is None else tuple(module_name_list)
    active = [(name, parameter) for name, parameter in model.named_parameters()
              if parameter.requires_grad]
    groups = [
        {"params": [parameter for name, parameter in active
                    if not any(token in name.lower() for token in no_decay)
                    and not any(token in name.lower() for token in special)],
         "weight_decay": weight_decay, "lr": ft_learning_rate},
        {"params": [parameter for name, parameter in active
                    if not any(token in name.lower() for token in no_decay)
                    and any(token in name.lower() for token in special)],
         "weight_decay": weight_decay, "lr": module_lr},
        {"params": [parameter for name, parameter in active
                    if any(token in name.lower() for token in no_decay)],
         "weight_decay": 0.0},
    ]
    return [group for group in groups if group["params"]]
