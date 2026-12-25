"""Trainable input-column overrides used by ReCoFT.

The frozen dense weight retains the model state, while ``selected_delta`` stores
the absolute values of the selected columns. Its historical field name is kept
so existing ReCoFT checkpoints and selection artifacts remain compatible.
"""

from __future__ import annotations

import re

import torch
from torch import nn
from torch.nn import functional as F


_QKV_MODULE_PATTERN = re.compile(
    r"(?:^|\.)layers\.(?P<layer>\d+)\.self_attn\."
    r"(?P<projection>q_proj|k_proj|v_proj)$"
)


class LinearLayerChannelDelta(nn.Module):
    """A frozen linear layer with trainable absolute input-channel columns."""

    def __init__(self, weight, bias=None, index_list=None):
        super().__init__()
        if weight.ndim != 2:
            raise ValueError("Channel overrides require a two-dimensional weight.")
        indices = [] if index_list is None else list(index_list)
        if any(int(index) != index for index in indices):
            raise ValueError("Channel indices must be integers.")
        indices = [int(index) for index in indices]
        if len(indices) != len(set(indices)):
            raise ValueError("Channel indices must be unique.")
        if any(index < 0 or index >= weight.shape[1] for index in indices):
            raise ValueError("A selected channel is outside the input dimension.")

        self.weight = weight
        self.weight.requires_grad = False
        self.bias = bias
        if self.bias is not None:
            self.bias.requires_grad = False
        self.register_buffer(
            "index_tensor", torch.tensor(indices, dtype=torch.long, device=weight.device)
        )
        self.selected_delta = nn.Parameter(
            weight.detach().index_select(1, self.index_tensor).clone()
        )
        self.num_active_channels = len(indices)
        self.selected_delta_is_absolute_weight = True
        self.delta_merged = False
        self._merged_base_column_backup = None

    def forward(self, x):
        output = F.linear(x, self.weight, self.bias)
        if self.num_active_channels and not self.delta_merged:
            selected_inputs = x.index_select(-1, self.index_tensor)
            base_columns = self.weight.index_select(1, self.index_tensor).to(
                dtype=self.selected_delta.dtype
            )
            output = output + F.linear(
                selected_inputs, self.selected_delta - base_columns
            )
        return output

    @torch.no_grad()
    def merge_active_delta_to_base(self):
        """Temporarily materialize selected columns for saving or evaluation."""
        if self.delta_merged:
            return
        self._merged_base_column_backup = self.weight.detach().index_select(
            1, self.index_tensor
        ).clone()
        self.weight.index_copy_(
            1, self.index_tensor,
            self.selected_delta.detach().to(device=self.weight.device, dtype=self.weight.dtype),
        )
        self.delta_merged = True

    @torch.no_grad()
    def unmerge_active_delta_from_base(self):
        """Restore the frozen columns preceding a temporary merge."""
        if not self.delta_merged:
            return
        if self._merged_base_column_backup is None:
            raise RuntimeError("The temporary merged-column backup is missing.")
        self.weight.index_copy_(
            1, self.index_tensor,
            self._merged_base_column_backup.to(device=self.weight.device, dtype=self.weight.dtype),
        )
        self._merged_base_column_backup = None
        self.delta_merged = False

    @torch.no_grad()
    def finalize_merge_active_delta_to_base(self):
        """Commit selected absolute weights into the dense model."""
        self.merge_active_delta_to_base()
        self._merged_base_column_backup = None
        self.delta_merged = False


def _selected_qkv_modules(model, selected_channels):
    modules = {}
    for path, module in model.named_modules():
        match = _QKV_MODULE_PATTERN.search(path)
        if match is None:
            continue
        key = (match.group("projection"), int(match.group("layer")))
        if key in selected_channels:
            if not isinstance(module, nn.Linear):
                raise TypeError(f"Expected an ordinary linear projection at {path}.")
            modules[key] = (path, module)
    missing = set(selected_channels).difference(modules)
    if missing:
        raise ValueError(f"Selected Q/K/V matrices are absent from the model: {sorted(missing)}")
    return modules


def freeze_unselected_channel_layer(model, select_parameters,
                                    select_attention_parameters, mixture=False):
    """Freeze the model and mark selected Q/K/V projections for conversion."""
    if select_parameters or mixture:
        raise ValueError("ReCoFT channel conversion supports selected Q/K/V columns only.")
    selected = {key: value for key, value in select_attention_parameters.items() if len(value)}
    modules = _selected_qkv_modules(model, selected)
    for parameter in model.parameters():
        parameter.requires_grad = False
        parameter.grad = None
    for _, module in modules.values():
        module.weight.requires_grad = True
    return model


def convert_linear_layer_to_channel_sparsity(model, selected_channel,
                                             selected_channel_attention,
                                             part_module_name=None):
    """Install ReCoFT column overrides and return them keyed by matrix."""
    if selected_channel:
        raise ValueError("ReCoFT channel conversion supports selected Q/K/V columns only.")
    selected = {key: value for key, value in selected_channel_attention.items() if len(value)}
    modules = _selected_qkv_modules(model, selected)
    installed = {}
    for key, (path, module) in modules.items():
        if part_module_name is not None and not any(part in path for part in part_module_name):
            raise ValueError(f"Selected projection is excluded by part_module_name: {path}.")
        wrapper = LinearLayerChannelDelta(module.weight, module.bias, selected[key])
        parent_path, child_name = path.rsplit(".", 1)
        parent = model.get_submodule(parent_path)
        setattr(parent, child_name, wrapper)
        installed[key] = wrapper
    return model, installed
