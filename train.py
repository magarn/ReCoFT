import argparse
import gc
import json
import logging
import math
import os
import re
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping, Tuple

import deepspeed
from deepspeed.ops.adam import DeepSpeedCPUAdam, FusedAdam
from deepspeed import get_accelerator
from deepspeed.utils import safe_get_full_fp32_param
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, Subset
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForCausalLM, SchedulerType, get_scheduler

try:
    import swanlab
except ImportError:
    swanlab = None

from recoft.layers import (
    freeze_unselected_channel_layer,
    convert_linear_layer_to_channel_sparsity,
)
from recoft.optimizers import (
    get_optimizer_sparse_grouped_parameters,
    get_optimizer_qk_augment_grouped_parameters,
)
from recoft.svd_fullspace_selector import (
    FullSpaceCalibrationCollector,
    LayerActivationCache,
    SelectionProposal,
)
from recoft.fullspace_gradient_importance import WarmupQKVGradientCollector
from recoft.svd_fullspace_global_selector import (
    select_fullspace_channels_global_budget,
)
from recoft.fullspace_global_dynamic_refresh import (
    AbsolutePositionRestartScheduler,
    assert_no_selected_delta,
    build_dense_probe_sample_plan,
    build_refresh_boundaries,
    capture_probe_rng_state,
    materialize_and_unwrap_channel_deltas,
    restore_probe_rng_state,
    restore_qkv_weight_snapshots,
)
from recoft.tools.swanlab_selection_charts import log_fullspace_selection_charts
from recoft.warmup_ablation import (
    filter_snapshots_to_layer_range,
    summarize_warmup_column_energy,
    validate_warmup_weight_mode,
)
from helpers.deepspeed_helpers import (
    calculate_flops,
    get_train_ds_config,
    print_rank_0,
    to_device,
    set_random_seed,
    create_hf_model,
    get_optimizer_grouped_parameters,
    load_hf_tokenizer,
    make_model_gradient_checkpointing_compatible,
)

from helpers.helper import (
    evaluation,
    make_supervised_data_module,
    final_eval_save_model,
    epoch_save_model,
    iteration_save_model,
    temporarily_merge_channel_deltas_for_save,
)


# The commonsense_170k JSON is a fixed concatenation of these source training
# sets. Keep the manifest here so balanced calibration fails loudly if a
# different dataset is passed instead of silently inferring task labels from
# prompt text.
_COMMONSENSE_170K_TASK_SPANS = (
    ("boolq", 9_427),
    ("piqa", 16_113),
    ("social_i_qa", 33_410),
    ("hellaswag", 39_905),
    ("winogrande", 63_238),
    ("ARC-Easy", 2_251),
    ("ARC-Challenge", 1_119),
    ("openbookqa", 4_957),
)
_COMMONSENSE_170K_FILENAMES = frozenset({
    "commonsense_170k.json",
    "commonsense_170k_full.json",
    "commonsense_170k_template.json",
    "commonsense_170k_answer.json",
})
_CALIBRATION_TASK_SEED_STRIDE = 1_000_003


def init_swanlab(args):
    if args.global_rank != 0:
        return False
    if swanlab is None:
        print_rank_0("SwanLab is not installed; skip SwanLab logging.",
                     args.global_rank)
        return False

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        num_gpus = torch.distributed.get_world_size()
    else:
        num_gpus = torch.cuda.device_count()

    swanlab_config = {
        "model_name_or_path": args.model_name_or_path,
        "data_path": args.data_path,
        "output_dir": args.output_dir,
        "learning_rate": args.ft_learning_rate,
        "sparse_learning_rate": args.sparse_learning_rate,
        "epochs": args.num_ft_epochs,
        "per_device_ft_batch_size": args.per_device_ft_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "max_seq_len": args.max_seq_len,
        "lr_scheduler_type": str(args.lr_scheduler_type),
        "lr_warmup_steps": args.lr_warmup_steps,
        "sparse_lr_warmup_steps": args.sparse_lr_warmup_steps,
        "eval_step": args.eval_step,
        "seed": args.seed,
        "dtype": args.dtype,
        "zero_stage": args.zero_stage,
        "offload": args.offload,
        "GPUs": num_gpus,
        "num_attention_channel": args.num_attention_channel,
        "ft_target_scope": args.ft_target_scope,
        "svd_target_layer_start": args.svd_target_layer_start,
        "svd_target_layer_end": args.svd_target_layer_end,
        "svd_target_layer_start_resolved": getattr(args, "svd_target_layer_start_resolved", None),
        "svd_target_layer_end_resolved": getattr(args, "svd_target_layer_end_resolved", None),
        "svd_fullspace_global_utility": args.svd_fullspace_global_utility,
        "svd_fullspace_global_energy_beta": (
            args.svd_fullspace_global_energy_beta
        ),
        "svd_fullspace_global_compare_energy_beta": (
            args.svd_fullspace_global_compare_energy_beta
        ),
        "svd_warmup_weight_mode": args.svd_warmup_weight_mode,
        "svd_fullspace_selection_only": args.svd_fullspace_selection_only,
        "svd_fullspace_calibration_num_samples": args.svd_fullspace_calibration_num_samples,
        "svd_fullspace_calibration_sampling": (
            args.svd_fullspace_calibration_sampling
        ),
        "svd_fullspace_cache_dtype": args.svd_fullspace_cache_dtype,
        "svd_fullspace_cache_mode": args.svd_fullspace_cache_mode,
        "svd_fullspace_ridge_relative": args.svd_fullspace_ridge_relative,
        "svd_fullspace_variance_floor_relative": args.svd_fullspace_variance_floor_relative,
        "svd_fullspace_keep_cache": args.svd_fullspace_keep_cache,
        "dynamic_refresh_count": getattr(args, "dynamic_refresh_count", None),
        "dynamic_refresh_lr_warmup_steps": getattr(
            args, "dynamic_refresh_lr_warmup_steps", None
        ),
        "dynamic_dense_probe_steps": getattr(
            args, "dynamic_dense_probe_steps", None
        ),
    }

    try:
        swanlab.init(project=os.environ.get("SWANLAB_PROJECT", "ReCoFT"),
                     experiment_name=args.experiment_name,
                     logdir=os.path.join(args.output_dir, "swanlog"),
                     config=swanlab_config)
    except Exception as error:
        print_rank_0(f"SwanLab init failed: {error}; skip SwanLab logging.",
                     args.global_rank)
        return False
    return True


def log_swanlab_metrics(enabled, metrics, step, global_rank):
    if not enabled:
        return False
    try:
        swanlab.log(metrics, step=step)
    except Exception as error:
        print_rank_0(f"SwanLab log failed: {error}; disable SwanLab logging.",
                     global_rank)
        return False
    return True


def finish_swanlab(enabled, global_rank):
    if not enabled:
        return
    try:
        swanlab.finish()
    except Exception as error:
        print_rank_0(f"SwanLab finish failed: {error}", global_rank)


def get_optimizer_learning_rate(optimizer):
    if optimizer is None:
        return None

    base_optimizer = getattr(optimizer, "optimizer", optimizer)
    param_groups = getattr(base_optimizer, "param_groups", None)
    if not param_groups:
        return None

    learning_rates = [
        group["lr"] for group in param_groups if group.get("lr") is not None
    ]
    if not learning_rates:
        return None
    return sum(learning_rates) / len(learning_rates)


def get_logging_model(model):
    if hasattr(model, "model"):
        return model.model
    if hasattr(model, "module"):
        return model.module
    return model


def get_batch_stats(batch, default_seq_len):
    input_ids = batch.get("input_ids") if isinstance(batch, dict) else None
    if torch.is_tensor(input_ids):
        return input_ids.shape[0], input_ids.numel()

    for value in batch.values():
        if torch.is_tensor(value) and value.ndim > 0:
            batch_size = value.shape[0]
            return batch_size, batch_size * default_seq_len

    return 0, 0


def get_throughput_metrics(hf_model, args, window_time, window_steps,
                           global_samples, global_tokens):
    if window_time <= 0 or window_steps <= 0 or global_samples <= 0:
        return {}

    world_size = max(torch.distributed.get_world_size(), 1)
    avg_step_time = window_time / window_steps
    avg_global_batch_size = global_samples / window_steps
    avg_local_batch_size = avg_global_batch_size / world_size

    checkpoint_activations_factor = 4
    hf_model._num_params = sum([
        p.ds_numel if hasattr(p, "ds_tensor") else p.numel()
        for p in hf_model.parameters()
    ])
    params_in_billions = hf_model._num_params / 1e9
    train_flops_per_iteration = calculate_flops(
        checkpoint_activations_factor,
        avg_local_batch_size,
        args.max_seq_len,
        hf_model.config,
    )
    train_tflops = train_flops_per_iteration / (avg_step_time * world_size *
                                                (10**12))

    return {
        "step_time_sec": avg_step_time,
        "samples_per_sec": global_samples / window_time,
        "tokens_per_sec": global_tokens / window_time if global_tokens > 0 else 0.0,
        "time_per_sample_sec": window_time / global_samples,
        "avg_seq_len": global_tokens / global_samples if global_tokens > 0 else 0.0,
        "train_tflops": train_tflops,
        "params_in_billions": params_in_billions,
    }


def flush_swanlab_window(swanlab_enabled, model, optimizer, args,
                         current_step_count, loss_window, window_time,
                         window_global_samples, window_global_tokens,
                         last_loss=None):
    if not swanlab_enabled or not loss_window:
        return swanlab_enabled, [], 0.0, 0, 0

    current_lr = get_optimizer_learning_rate(optimizer)
    metrics = {
        "train/loss_step": loss_window[-1] if last_loss is None else last_loss,
        "train/loss_window": sum(loss_window) / len(loss_window),
    }
    if current_lr is not None:
        metrics["train/learning_rate"] = current_lr

    perf_metrics = get_throughput_metrics(
        get_logging_model(model),
        args,
        window_time,
        len(loss_window),
        window_global_samples,
        window_global_tokens,
    )
    for metric_name, metric_value in perf_metrics.items():
        metrics[f"perf/{metric_name}"] = metric_value

    swanlab_enabled = log_swanlab_metrics(
        swanlab_enabled, metrics, current_step_count, args.global_rank)

    return swanlab_enabled, [], 0.0, 0, 0


def parse_projection_weight_name(name):
    """Return the (Q/K/V projection, layer) key of a dense weight parameter."""
    match = re.search(
        r"(?:^|\.)layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj)\.weight$",
        name,
    )
    return (match.group(2), int(match.group(1))) if match else None


def count_trainable_parameters(model):
    """
    Args:
        model (torch.nn.Module): HuggingFace model whose parameters will be
            counted.

    Returns:
        tuple[int, int]: (trainable_parameter_count, total_parameter_count).
    """
    trainable_parameter_count = 0
    total_parameter_count = 0
    for param in model.parameters():
        parameter_count = param.numel()
        total_parameter_count += parameter_count
        if param.requires_grad:
            trainable_parameter_count += parameter_count

    return trainable_parameter_count, total_parameter_count


def build_uniform_benchmark_channel_selection(target_snapshots,
                                              total_parameter_count, args):
    """Build a deterministic equal-budget layout for sparse execution tests."""
    requested_budget = int(
        int(total_parameter_count) * float(args.num_attention_channel))
    entries = []
    for (module_name, layer_index), tensor in sorted(target_snapshots.items()):
        if tensor.ndim != 2:
            raise ValueError(
                f"Expected a two-dimensional Q/K/V weight for "
                f"{(module_name, layer_index)}.")
        entries.append(((module_name, layer_index), int(tensor.shape[0]),
                        int(tensor.shape[1])))
    if not entries:
        raise ValueError("No Q/K/V matrices are available for benchmark selection.")

    projection_offsets = {"q_proj": 0, "k_proj": 37, "v_proj": 73}
    selected = {key: [] for key, _, _ in entries}
    offsets = {
        key: (layer_index * 97 + projection_offsets[module_name]) % in_dim
        for (module_name, layer_index), _, in_dim in entries
        for key in [(module_name, layer_index)]
    }
    used_budget = 0
    while True:
        selected_any = False
        for key, out_dim, in_dim in entries:
            if (used_budget + out_dim > requested_budget
                    or len(selected[key]) >= in_dim):
                continue
            selected[key].append((offsets[key] + len(selected[key])) % in_dim)
            used_budget += out_dim
            selected_any = True
        if not selected_any:
            break

    selected = {key: channels for key, channels in selected.items() if channels}
    if used_budget <= 0:
        raise RuntimeError("Uniform benchmark selection produced no parameters.")
    return selected, SimpleNamespace(
        total_parameter_budget=requested_budget,
        used_parameter_budget=used_budget,
    )


def set_finetune_target_scope(model, target_scope):
    """
    Args:
        model (torch.nn.Module): HuggingFace causal language model before
            DeepSpeed wrapping.
        target_scope (str): Warm-up scope: "full" or "qkv".

    Returns:
        tuple[int, int]: (trainable_parameter_count, total_parameter_count)
        after applying the requested scope.
    """
    scope_to_module_names = {
        "qkv": ("q_proj", "k_proj", "v_proj"),
    }
    target_scope = target_scope.lower()
    if target_scope == "full":
        return count_trainable_parameters(model)

    if target_scope not in scope_to_module_names:
        raise ValueError(
            f"Unsupported ft_target_scope: {target_scope}. "
            "Choose from full or qkv.")

    target_module_names = scope_to_module_names[target_scope]
    for name, param in model.named_parameters():
        param.requires_grad = any(module_name in name
                                  for module_name in target_module_names)

    return count_trainable_parameters(model)


def get_full_fp32_weight(param):
    """
    Args:
        param (torch.nn.Parameter): Model parameter, possibly sharded by ZeRO.

    Returns:
        torch.Tensor: Detached CPU float32 clone of the full parameter.
    """
    try:
        full_param = safe_get_full_fp32_param(param)
    except Exception:
        full_param = None
    if full_param is None:
        full_param = param
    return full_param.detach().to(device="cpu", dtype=torch.float32).clone()


def get_num_hidden_layers(model):
    root_model = model.module if hasattr(model, "module") else model
    config = getattr(root_model, "config", None)
    if config is not None and hasattr(config, "num_hidden_layers"):
        return int(config.num_hidden_layers)

    transformer = getattr(root_model, "model", None)
    layers = getattr(transformer, "layers", None)
    if layers is not None:
        return len(layers)

    return None


def resolve_svd_target_layer_range(args, model):
    """Resolve the layer range used by SVD channel selection."""
    num_layers = get_num_hidden_layers(model)
    start = getattr(args, "svd_target_layer_start", None)
    end = getattr(args, "svd_target_layer_end", None)

    if start is None:
        start = 0
    else:
        start = int(start)

    if start < 0:
        if num_layers is None:
            raise ValueError("--svd_target_layer_start must be non-negative when layer count is unknown.")
        start = num_layers + start

    if end is None:
        end = num_layers
    else:
        end = int(end)
        if end < 0:
            if num_layers is None:
                raise ValueError("--svd_target_layer_end must be non-negative when layer count is unknown.")
            end = num_layers + end

    if start < 0:
        raise ValueError(f"Invalid --svd_target_layer_start: {start}")
    if num_layers is not None and start >= num_layers:
        raise ValueError(f"--svd_target_layer_start {start} is outside [0, {num_layers}).")
    if end is not None:
        if end <= start:
            raise ValueError(f"Invalid SVD target layer range: start={start}, end={end}.")
        if num_layers is not None and end > num_layers:
            raise ValueError(f"--svd_target_layer_end {end} is outside [0, {num_layers}].")

    return start, end


def layer_in_target_range(layer_number, target_layer_range):
    if target_layer_range is None:
        return True

    start, end = target_layer_range
    if layer_number < start:
        return False
    if end is not None and layer_number >= end:
        return False
    return True


def collect_target_weight_snapshots(model, target_module_names, target_layer_range=None):
    """
    Args:
        model (deepspeed.DeepSpeedEngine): Wrapped training model.
        target_module_names (set[str] | list[str] | tuple[str, ...]): Module
            names to collect, e.g. {"q_proj", "k_proj", "v_proj"}.
        target_layer_range (tuple[int, int | None] | None): Layer range
            [start, end) included in the SVD experiment.

    Returns:
        dict[tuple[str, int], torch.Tensor]: Initial CPU float32 weight
        snapshots keyed by (module_name, layer_number).
    """
    target_weights = {}
    for name, param in model.module.named_parameters():
        key = parse_projection_weight_name(name)
        if key is None:
            continue

        module_name, layer_number = key
        if module_name not in target_module_names:
            continue
        if not layer_in_target_range(layer_number, target_layer_range):
            continue

        target_weights[key] = get_full_fp32_weight(param)

    return target_weights


def collect_target_weight_deltas(model, initial_weights, target_module_names, target_layer_range=None):
    """
    Args:
        model (deepspeed.DeepSpeedEngine): Wrapped training model.
        initial_weights (dict[tuple[str, int], torch.Tensor]): CPU float32
            initial weights from collect_target_weight_snapshots().
        target_module_names (set[str] | list[str] | tuple[str, ...]): Module
            names to process.
        target_layer_range (tuple[int, int | None] | None): Layer range
            [start, end) included in the SVD experiment.

    Returns:
        dict[tuple[str, int], torch.Tensor]: CPU float32 delta weights keyed by
        (module_name, layer_number), where delta = W_current - W_initial.
    """
    weight_deltas = {}
    if not initial_weights:
        return weight_deltas

    for name, param in model.module.named_parameters():
        key = parse_projection_weight_name(name)
        if key is None or key not in initial_weights:
            continue

        module_name, layer_number = key
        if module_name not in target_module_names:
            continue
        if not layer_in_target_range(layer_number, target_layer_range):
            continue

        current_weight = get_full_fp32_weight(param)
        weight_deltas[key] = current_weight - initial_weights[key]

    return weight_deltas


def summarize_svd_ranks(svd_results):
    """
    Args:
        svd_results (dict[tuple[str, int], dict[str, object]]): Output from
            compute_delta_weight_truncated_svd().

    Returns:
        dict[tuple[str, int], dict[str, object]]: Lightweight summary with
        only "rank" and "shape", useful for logging.
    """
    return {
        key: {
            "rank": value["rank"],
            "shape": value["shape"],
        }
        for key, value in svd_results.items()
    }


FULLSPACE_TARGET_MODULE_NAMES = ("q_proj", "k_proj", "v_proj")


def get_fullspace_projection_module_key(module_path):
    """Return ``(projection_name, layer_index)`` for a supported Q/K/V path."""
    layer_match = re.search(r"model\.layers\.(\d+)\.", module_path)
    if layer_match is None:
        return None
    projection_name = module_path.rsplit(".", maxsplit=1)[-1]
    if projection_name not in FULLSPACE_TARGET_MODULE_NAMES:
        return None
    return projection_name, int(layer_match.group(1))


def _fullspace_reduce_sum(value, device):
    """All-reduce a local sum and return a CPU tensor in its original dtype."""
    if (not torch.distributed.is_available()
            or not torch.distributed.is_initialized()):
        return value
    work = value.detach().to(device=device)
    torch.distributed.all_reduce(work, op=torch.distributed.ReduceOp.SUM)
    return work.detach().to(device="cpu", dtype=value.dtype)


def _fullspace_broadcast_object(value, device, src=0):
    if (not torch.distributed.is_available()
            or not torch.distributed.is_initialized()):
        return value
    objects = [value if torch.distributed.get_rank() == src else None]
    try:
        torch.distributed.broadcast_object_list(objects, src=src, device=device)
    except TypeError:
        torch.distributed.broadcast_object_list(objects, src=src)
    return objects[0]


def choose_fullspace_svd_rank(singular_values, eta=0.9, max_rank=None):
    """Choose energy rank against the full update spectrum, then cap it."""
    if singular_values.ndim != 1:
        raise ValueError("singular_values must be a one-dimensional tensor.")
    if singular_values.numel() == 0:
        return 0
    if not 0.0 < float(eta) <= 1.0:
        raise ValueError("--svd_energy_eta must lie in (0, 1].")

    full_energy = singular_values.square().sum()
    if float(full_energy.item()) <= 0.0:
        return 0
    cumulative_ratio = torch.cumsum(
        singular_values.square(), dim=0) / full_energy
    rank = int(torch.searchsorted(
        cumulative_ratio, float(eta)).item()) + 1
    if max_rank is not None:
        if int(max_rank) <= 0:
            raise ValueError("--svd_max_rank must be positive when provided.")
        rank = min(rank, int(max_rank))
    return min(rank, int(singular_values.numel()))


def compute_fullspace_truncated_svd(weight_deltas, eta=0.9, max_rank=None):
    """Build compact selector metadata, retaining only ``s`` and ``vh``."""
    results = {}
    for matrix_key in sorted(weight_deltas, key=lambda item: (item[1], item[0])):
        delta_weight = weight_deltas[matrix_key].to(
            device="cpu", dtype=torch.float32)
        if delta_weight.ndim != 2:
            continue
        _, singular_values, vh = torch.linalg.svd(
            delta_weight, full_matrices=False)
        rank = choose_fullspace_svd_rank(
            singular_values, eta=eta, max_rank=max_rank)
        result = {"rank": int(rank), "shape": tuple(delta_weight.shape)}
        if rank > 0:
            result["s"] = singular_values[:rank].detach().cpu().contiguous()
            result["vh"] = vh[:rank, :].detach().cpu().contiguous()
        results[matrix_key] = result
    return results


def _fullspace_cache_dtype(args):
    if args.svd_fullspace_cache_dtype == "fp32":
        return torch.float32
    if args.svd_fullspace_cache_dtype == "fp16":
        return torch.float16
    if args.dtype == "bf16":
        return torch.bfloat16
    if args.dtype == "fp16":
        return torch.float16
    return torch.float32


def _find_fullspace_qproj_modules(model, target_delta_svd,
                                  target_layer_range):
    """Find the one shared-input q_proj hook for each target layer."""
    root_model = model.module if hasattr(model, "module") else model
    modules = {}
    layer_input_dims = {}
    for matrix_key, svd_info in target_delta_svd.items():
        layer_index = int(matrix_key[1])
        input_dim = int(svd_info["shape"][1])
        previous_dim = layer_input_dims.setdefault(layer_index, input_dim)
        if previous_dim != input_dim:
            raise ValueError(
                f"Layer {layer_index} has inconsistent Q/K/V input dimensions "
                f"({previous_dim} and {input_dim}).")
    for module_path, module in root_model.named_modules():
        module_key = get_fullspace_projection_module_key(module_path)
        if module_key is None:
            continue
        projection_name, layer_index = module_key
        if (projection_name != "q_proj"
                or not layer_in_target_range(layer_index, target_layer_range)
                or layer_index not in layer_input_dims):
            continue
        input_dim = int(module.weight.shape[1])
        expected_dim = layer_input_dims[layer_index]
        if input_dim != expected_dim:
            raise ValueError(
                f"{module_path} input dimension {input_dim} does not match "
                f"SVD input dimension {expected_dim}.")
        modules[layer_index] = module

    expected_layers = sorted(layer_input_dims)
    missing_layers = sorted(set(expected_layers).difference(modules))
    if missing_layers:
        raise ValueError(
            "Could not find target q_proj modules for layers "
            f"{missing_layers}. This entry supports LLaMA-style "
            "model.layers.<index>.self_attn.q_proj paths.")
    return modules


def _validate_fullspace_target_projection_modules(model, target_delta_svd):
    """Reject projections the existing bias-free static converter cannot preserve."""
    root_model = model.module if hasattr(model, "module") else model
    found = set()
    for module_path, module in root_model.named_modules():
        module_key = get_fullspace_projection_module_key(module_path)
        if module_key is None or module_key not in target_delta_svd:
            continue
        found.add(module_key)
        if getattr(module, "bias", None) is not None:
            raise ValueError(
                f"{module_path} has a bias, but the existing static channel "
                "converter would discard it. Use a bias-free target model or "
                "extend the converter before running this entry.")
        if not hasattr(module, "weight") or module.weight.ndim != 2:
            raise ValueError(
                f"{module_path} must expose a two-dimensional Linear weight.")
        expected_input_dim = int(target_delta_svd[module_key]["shape"][1])
        if int(module.weight.shape[1]) != expected_input_dim:
            raise ValueError(
                f"{module_path} input dimension {module.weight.shape[1]} does "
                f"not match SVD input dimension {expected_input_dim}.")

    missing = sorted(set(target_delta_svd).difference(found),
                     key=lambda key: (key[1], key[0]))
    if missing:
        raise ValueError(
            "Could not find Q/K/V modules for SVD targets "
            f"{missing}; this entry supports LLaMA-style projection paths.")


def _resolve_root_dataset_indices(dataset):
    """Return the root dataset and the corresponding root index per row."""
    local_to_root = torch.arange(len(dataset), dtype=torch.long)
    current_dataset = dataset
    while isinstance(current_dataset, Subset):
        parent_indices = torch.as_tensor(
            current_dataset.indices, dtype=torch.long)
        local_to_root = parent_indices.index_select(0, local_to_root)
        current_dataset = current_dataset.dataset
    return current_dataset, local_to_root


def _build_balanced_task_calibration_indices(train_dataset, sample_count,
                                             world_size, seed):
    """Sample equal task quotas from the verified commonsense_170k manifest."""
    task_count = len(_COMMONSENSE_170K_TASK_SPANS)
    if sample_count % task_count != 0:
        raise ValueError(
            "--svd_fullspace_calibration_num_samples must be divisible by "
            f"the {task_count} commonsense_170k tasks when "
            "--svd_fullspace_calibration_sampling=balanced_tasks.")

    samples_per_task = sample_count // task_count
    if samples_per_task % world_size != 0:
        raise ValueError(
            "Balanced task calibration requires the per-task sample quota "
            f"({samples_per_task}) to be divisible by world size ({world_size}).")

    root_dataset, root_indices = _resolve_root_dataset_indices(train_dataset)
    expected_dataset_size = sum(size for _, size in _COMMONSENSE_170K_TASK_SPANS)
    data_filename = Path(str(getattr(root_dataset, "data_path", ""))).name
    if (len(root_dataset) != expected_dataset_size
            or data_filename not in _COMMONSENSE_170K_FILENAMES):
        raise ValueError(
            "Balanced task calibration is defined only for the verified "
            "commonsense_170k dataset manifest. Got root dataset "
            f"size={len(root_dataset)}, data_path="
            f"{getattr(root_dataset, 'data_path', None)!r}.")

    rank_buckets = [[] for _ in range(world_size)]
    task_counts = {}
    start = 0
    for task_index, (task_name, task_size) in enumerate(
            _COMMONSENSE_170K_TASK_SPANS):
        end = start + task_size
        candidates = torch.nonzero(
            (root_indices >= start) & (root_indices < end),
            as_tuple=False,
        ).flatten()
        if candidates.numel() < samples_per_task:
            raise ValueError(
                f"Task {task_name!r} has only {candidates.numel()} training "
                f"samples, but balanced calibration requires {samples_per_task}.")
        task_generator = torch.Generator(device="cpu")
        task_generator.manual_seed(
            int(seed) + _CALIBRATION_TASK_SEED_STRIDE * (task_index + 1))
        selected = candidates[torch.randperm(
            candidates.numel(), generator=task_generator)[:samples_per_task]]
        for rank in range(world_size):
            rank_buckets[rank].append(selected[rank::world_size])
        task_counts[task_name] = int(selected.numel())
        start = end

    expected_local_count = sample_count // world_size
    sample_indices = torch.empty(sample_count, dtype=torch.long)
    for rank, parts in enumerate(rank_buckets):
        local_indices = torch.cat(parts)
        rank_generator = torch.Generator(device="cpu")
        rank_generator.manual_seed(
            int(seed) + _CALIBRATION_TASK_SEED_STRIDE * (task_count + rank + 1))
        local_indices = local_indices[torch.randperm(
            local_indices.numel(), generator=rank_generator)]
        if local_indices.numel() != expected_local_count:
            raise RuntimeError(
                "Balanced calibration produced unequal per-rank sample counts.")
        sample_indices[rank::world_size] = local_indices

    return sample_indices, {
        "calibration_sampling": "balanced_tasks",
        "calibration_task_counts": task_counts,
        "calibration_task_count_per_rank": samples_per_task // world_size,
    }


def _build_fullspace_calibration_dataloader(train_dataset, data_collator,
                                             args):
    sample_count = int(args.svd_fullspace_calibration_num_samples)
    if sample_count <= 0:
        raise ValueError("--svd_fullspace_calibration_num_samples must be positive.")
    if sample_count > len(train_dataset):
        raise ValueError(
            f"Requested {sample_count} calibration samples, but train_dataset "
            f"contains only {len(train_dataset)}.")
    world_size = (torch.distributed.get_world_size()
                  if torch.distributed.is_available()
                  and torch.distributed.is_initialized() else 1)
    if sample_count % world_size != 0:
        raise ValueError(
            "--svd_fullspace_calibration_num_samples must be divisible by "
            f"world size ({world_size}) so every rank runs equal forwards.")

    seed = (args.seed if args.svd_fullspace_calibration_seed is None else
            args.svd_fullspace_calibration_seed)
    sampling = getattr(args, "svd_fullspace_calibration_sampling", "uniform")
    if sampling == "uniform":
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        sample_indices = torch.randperm(
            len(train_dataset), generator=generator)[:sample_count]
        calibration_metadata = {
            "calibration_sampling": "uniform",
            "calibration_task_counts": None,
            "calibration_task_count_per_rank": None,
        }
    elif sampling == "balanced_tasks":
        sample_indices, calibration_metadata = (
            _build_balanced_task_calibration_indices(
                train_dataset,
                sample_count,
                world_size,
                int(seed),
            ))
    else:
        raise ValueError(
            "Unsupported --svd_fullspace_calibration_sampling value: "
            f"{sampling!r}.")
    rank = (torch.distributed.get_rank()
            if torch.distributed.is_available()
            and torch.distributed.is_initialized() else 0)
    local_indices = sample_indices[rank::world_size].tolist()
    print_rank_0(
        "Full-space calibration sampling "
        f"mode={calibration_metadata['calibration_sampling']}, "
        f"task_counts={calibration_metadata['calibration_task_counts']}",
        rank,
    )
    calibration_dataloader = DataLoader(
        Subset(train_dataset, local_indices),
        batch_size=args.per_device_eval_batch_size,
        collate_fn=data_collator,
    )
    return (calibration_dataloader, sample_indices.cpu(), int(seed),
            local_indices, calibration_metadata)


def _serialize_fullspace_results(results):
    serialized = {}
    for matrix_key, result in sorted(results.items(),
                                     key=lambda item: (item[0][1], item[0][0])):
        serialized[matrix_key] = {
            "indices": result.indices.detach().cpu(),
            "gains": result.gains.detach().cpu(),
            "coverage": result.coverage.detach().cpu(),
            "conditional_variances": result.conditional_variances.detach().cpu(),
            "row_diagonal_abs_errors": result.row_diagonal_abs_errors.detach().cpu(),
            "ridge": float(result.ridge),
            "ridge_scale": float(result.ridge_scale),
            "target_energy": float(result.target_energy),
            "num_tokens": int(result.num_tokens),
            "diagnostics": dict(result.diagnostics),
        }
    return serialized


def _fullspace_proposal_synchronizer(local_proposals, device, global_rank):
    """Use rank zero's greedy proposal before any covariance all-reduce."""
    serialized = None
    if global_rank == 0:
        serialized = {}
        for matrix_key, proposal in local_proposals.items():
            serialized[matrix_key] = (
                None if proposal is None else (
                    int(proposal.channel_idx),
                    float(proposal.gain),
                    float(proposal.conditional_variance),
                    float(proposal.residual_norm_sq),
                )
            )
    canonical = _fullspace_broadcast_object(serialized, device)
    if not isinstance(canonical, dict):
        raise TypeError("Rank-zero proposal broadcast did not return a mapping.")

    synchronized = {}
    for matrix_key, value in canonical.items():
        if value is None:
            synchronized[matrix_key] = None
            continue
        if not isinstance(value, tuple) or len(value) != 4:
            raise TypeError(
                f"Invalid synchronized proposal for {matrix_key}: {value!r}.")
        synchronized[matrix_key] = SelectionProposal(
            channel_idx=int(value[0]), gain=float(value[1]),
            conditional_variance=float(value[2]), residual_norm_sq=float(value[3]))
    return synchronized


def _collect_fullspace_target_parameters(model, target_module_names,
                                         target_layer_range=None):
    """Return in-range dense Q/K/V weight parameters keyed by matrix key."""
    root_model = model.module if hasattr(model, "module") else model
    parameters = {}
    for name, parameter in root_model.named_parameters():
        matrix_key = parse_projection_weight_name(name)
        if matrix_key is None:
            continue
        module_name, layer_index = matrix_key
        if module_name not in target_module_names:
            continue
        if not layer_in_target_range(layer_index, target_layer_range):
            continue
        if parameter.ndim != 2:
            raise ValueError(
                f"Expected a rank-2 Q/K/V weight for {matrix_key}, got "
                f"{tuple(parameter.shape)}."
            )
        if matrix_key in parameters:
            raise ValueError(f"Duplicate Q/K/V parameter for {matrix_key}.")
        parameters[matrix_key] = parameter

    if not parameters:
        raise RuntimeError("No in-range Q/K/V weight parameters were found.")
    return parameters


def _validate_fullspace_global_energy_beta(value, argument_name):
    """Return one finite residual-energy normalization exponent in [0, 1]."""
    try:
        beta = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{argument_name} must be a real number in [0, 1]."
        ) from error
    if not math.isfinite(beta) or not 0.0 <= beta <= 1.0:
        raise ValueError(
            f"{argument_name} must be finite and lie in [0, 1]."
        )
    return 0.0 if beta == 0.0 else beta


def _format_fullspace_energy_beta_filename(beta):
    """Format beta deterministically while retaining integral values' .0 suffix."""
    return str(float(beta))


def _fullspace_global_parameter_costs(target_delta_svd):
    """Return the trainable column cost d_out for every active SVD matrix."""
    costs = {}
    for matrix_key, svd_info in target_delta_svd.items():
        shape = svd_info.get("shape")
        if shape is None or len(shape) != 2:
            raise ValueError(
                f"Invalid SVD shape for global budget matrix {matrix_key}: "
                f"{shape!r}."
            )
        output_dim = int(shape[0])
        if output_dim <= 0:
            raise ValueError(
                f"Global budget cost for {matrix_key} must be positive, got "
                f"{output_dim}."
            )
        costs[matrix_key] = output_dim
    return costs


def _serialize_final_marginal_utility(candidate):
    """Return one terminal matrix proposal in the selection artifact format."""
    if candidate is None:
        return None
    return {
        "matrix_key": candidate.matrix_key,
        "channel_idx": (
            None if candidate.channel_idx is None else int(candidate.channel_idx)
        ),
        "gain": None if candidate.gain is None else float(candidate.gain),
        "normalized_gain": (
            None
            if candidate.normalized_gain is None
            else float(candidate.normalized_gain)
        ),
        "utility": (
            None if candidate.utility is None else float(candidate.utility)
        ),
        "conditional_variance": (
            None
            if candidate.conditional_variance is None
            else float(candidate.conditional_variance)
        ),
        "residual_norm_sq": (
            None
            if candidate.residual_norm_sq is None
            else float(candidate.residual_norm_sq)
        ),
        "parameter_cost": int(candidate.parameter_cost),
        "status": candidate.status,
        "eligible": bool(candidate.eligible),
        "fits_remaining_budget": bool(candidate.fits_remaining_budget),
        "budget_shortfall": (
            None
            if candidate.budget_shortfall is None
            else int(candidate.budget_shortfall)
        ),
    }


def _serialize_global_budget_boundary(boundary):
    """Return the terminal allocator-frontier diagnostic for persistence."""
    return {
        "termination_reason": boundary.stop_reason,
        "stop_reason": boundary.stop_reason,
        "remaining_parameter_budget": int(boundary.remaining_parameter_budget),
        "eligible_next_count": int(boundary.eligible_next_count),
        "feasible_next_count": int(boundary.feasible_next_count),
        "budget_infeasible_next_count": int(
            boundary.budget_infeasible_next_count
        ),
        "unavailable_next_count": int(boundary.unavailable_next_count),
        "nonpositive_utility_next_count": int(
            boundary.nonpositive_utility_next_count
        ),
        "minimum_eligible_parameter_cost": (
            None
            if boundary.minimum_eligible_parameter_cost is None
            else int(boundary.minimum_eligible_parameter_cost)
        ),
        "minimum_eligible_cost_shortfall": (
            None
            if boundary.minimum_eligible_cost_shortfall is None
            else int(boundary.minimum_eligible_cost_shortfall)
        ),
        "uniform_eligible_parameter_cost": (
            None
            if boundary.uniform_eligible_parameter_cost is None
            else int(boundary.uniform_eligible_parameter_cost)
        ),
        "uniform_cost_remainder": (
            None
            if boundary.uniform_cost_remainder is None
            else int(boundary.uniform_cost_remainder)
        ),
        "last_selected_utility": (
            None
            if boundary.last_selected_utility is None
            else float(boundary.last_selected_utility)
        ),
        "minimum_selected_utility": (
            None
            if boundary.minimum_selected_utility is None
            else float(boundary.minimum_selected_utility)
        ),
        "best_eligible_next": _serialize_final_marginal_utility(
            boundary.best_eligible_candidate
        ),
        "best_feasible_next": _serialize_final_marginal_utility(
            boundary.best_feasible_candidate
        ),
        "best_unaffordable_next": _serialize_final_marginal_utility(
            boundary.best_budget_infeasible_candidate
        ),
    }


def _serialize_global_budget_selection(global_selection):
    """Convert global allocator diagnostics into a torch-saveable artifact."""
    sort_key = lambda key: (int(key[1]), str(key[0]))
    return {
        "utility_mode": global_selection.utility_mode,
        "energy_beta": float(global_selection.energy_beta),
        "total_parameter_budget": int(global_selection.total_parameter_budget),
        "used_parameter_budget": int(global_selection.used_parameter_budget),
        "remaining_parameter_budget": int(
            global_selection.remaining_parameter_budget
        ),
        "allocated_counts": {
            matrix_key: int(count)
            for matrix_key, count in sorted(
                global_selection.allocated_counts.items(), key=lambda item: sort_key(item[0])
            )
        },
        "parameter_costs": {
            matrix_key: int(cost)
            for matrix_key, cost in sorted(
                global_selection.parameter_costs.items(), key=lambda item: sort_key(item[0])
            )
        },
        "matrix_importance": {
            matrix_key: float(value)
            for matrix_key, value in sorted(
                global_selection.matrix_importance.items(), key=lambda item: sort_key(item[0])
            )
        },
        "marginal_utility_increase_tolerance": float(
            global_selection.marginal_utility_increase_tolerance
        ),
        "final_marginal_utilities": {
            matrix_key: _serialize_final_marginal_utility(candidate)
            for matrix_key, candidate in sorted(
                global_selection.final_marginal_utilities.items(),
                key=lambda item: sort_key(item[0]),
            )
        },
        "final_allocator_boundary": _serialize_global_budget_boundary(
            global_selection.boundary_diagnostic
        ),
        "matrix_marginal_diagnostics": {
            matrix_key: {
                "matrix_key": diagnostic.matrix_key,
                "selected_count": int(diagnostic.selected_count),
                "transition_count": int(diagnostic.transition_count),
                "increase_count": int(diagnostic.increase_count),
                "increase_rate": float(diagnostic.increase_rate),
                "max_increase_ratio": float(
                    diagnostic.max_increase_ratio
                ),
                "last_selected_utility": (
                    None
                    if diagnostic.last_selected_utility is None
                    else float(diagnostic.last_selected_utility)
                ),
                "minimum_selected_utility": (
                    None
                    if diagnostic.minimum_selected_utility is None
                    else float(diagnostic.minimum_selected_utility)
                ),
            }
            for matrix_key, diagnostic in sorted(
                global_selection.marginal_utility_sequences.items(),
                key=lambda item: sort_key(item[0]),
            )
        },
        "marginal_utility_sequence_aggregate": {
            "selected_matrix_count": int(
                global_selection.marginal_utility_sequence_aggregate.selected_matrix_count
            ),
            "selected_channel_count": int(
                global_selection.marginal_utility_sequence_aggregate.selected_channel_count
            ),
            "transition_count": int(
                global_selection.marginal_utility_sequence_aggregate.transition_count
            ),
            "increase_count": int(
                global_selection.marginal_utility_sequence_aggregate.increase_count
            ),
            "increase_rate": float(
                global_selection.marginal_utility_sequence_aggregate.increase_rate
            ),
            "max_increase_ratio": float(
                global_selection.marginal_utility_sequence_aggregate.max_increase_ratio
            ),
            "last_selected_utility": (
                None
                if global_selection.marginal_utility_sequence_aggregate.last_selected_utility is None
                else float(
                    global_selection.marginal_utility_sequence_aggregate.last_selected_utility
                )
            ),
            "minimum_selected_utility": (
                None
                if global_selection.marginal_utility_sequence_aggregate.minimum_selected_utility is None
                else float(
                    global_selection.marginal_utility_sequence_aggregate.minimum_selected_utility
                )
            ),
        },
        "budget_rejected_matrix_keys": list(
            global_selection.budget_rejected_matrix_keys
        ),
        "nonpositive_utility_matrix_keys": list(
            global_selection.nonpositive_utility_matrix_keys
        ),
        "unavailable_matrix_keys": list(
            global_selection.unavailable_matrix_keys
        ),
        "diagnostics": dict(global_selection.diagnostics),
        "steps": [
            {
                "selection_index": int(step.selection_index),
                "matrix_key": step.matrix_key,
                "channel_idx": int(step.channel_idx),
                "gain": float(step.gain),
                "normalized_gain": float(step.normalized_gain),
                "utility": float(step.utility),
                "importance": float(step.importance),
                "parameter_cost": int(step.parameter_cost),
                "used_parameter_budget": int(step.used_parameter_budget),
                "remaining_parameter_budget": int(
                    step.remaining_parameter_budget
                ),
            }
            for step in global_selection.steps
        ],
    }


def _global_allocator_swanlab_metrics(global_selection):
    """Return scalar SwanLab metrics for allocator-frontier diagnostics."""
    boundary = global_selection.boundary_diagnostic
    aggregate = global_selection.marginal_utility_sequence_aggregate
    metrics = {
        "selection/global_budget/boundary/eligible_next_count": int(
            boundary.eligible_next_count
        ),
        "selection/global_budget/boundary/feasible_next_count": int(
            boundary.feasible_next_count
        ),
        "selection/global_budget/boundary/budget_infeasible_next_count": int(
            boundary.budget_infeasible_next_count
        ),
        "selection/global_budget/boundary/minimum_shortfall": (
            0
            if boundary.minimum_eligible_cost_shortfall is None
            else int(boundary.minimum_eligible_cost_shortfall)
        ),
        "selection/global_budget/boundary/is_granularity_infeasible": int(
            boundary.stop_reason == "budget_granularity_infeasible"
        ),
        "selection/global_budget/boundary/has_feasible_next": int(
            boundary.feasible_next_count > 0
        ),
        "selection/global_budget/marginal/transition_count": int(
            aggregate.transition_count
        ),
        "selection/global_budget/marginal/increase_count": int(
            aggregate.increase_count
        ),
        "selection/global_budget/marginal/increase_rate": float(
            aggregate.increase_rate
        ),
        "selection/global_budget/marginal/max_increase_ratio": float(
            aggregate.max_increase_ratio
        ),
    }
    if boundary.last_selected_utility is not None:
        metrics["selection/global_budget/boundary/last_selected_utility"] = (
            float(boundary.last_selected_utility)
        )
    if boundary.minimum_selected_utility is not None:
        metrics["selection/global_budget/boundary/minimum_selected_utility"] = (
            float(boundary.minimum_selected_utility)
        )
    best_next = boundary.best_eligible_candidate
    if best_next is not None:
        metrics["selection/global_budget/boundary/best_next_utility"] = float(
            best_next.utility
        )
        metrics["selection/global_budget/boundary/best_next_cost"] = int(
            best_next.parameter_cost
        )
    return metrics


def run_fullspace_global_svd_selection(
    model,
    train_dataset,
    data_collator,
    args,
    device,
    target_delta_svd,
    target_layer_range,
    total_parameter_count,
    matrix_importance=None,
    gradient_optimizer_step_count=0,
):
    """Allocate the primary budget and an optional paired beta comparison."""
    if not target_delta_svd:
        raise ValueError("No nonzero truncated SVD targets are available.")
    if int(total_parameter_count) <= 0:
        raise ValueError("total_parameter_count must be positive.")
    if not 0.0 < float(args.num_attention_channel) <= 1.0:
        raise ValueError(
            "--num_attention_channel must be a fraction in (0, 1]."
        )
    if args.svd_fullspace_global_utility == "loss_aware":
        if matrix_importance is None:
            raise ValueError(
                "loss_aware global allocation requires warm-up matrix importance."
            )
        if not any(float(value) > 0.0 for value in matrix_importance.values()):
            raise RuntimeError(
                "All warm-up gradient/update importances are zero; "
                "loss_aware global allocation has no positive utility."
            )
    if args.svd_fullspace_ridge_relative < 0:
        raise ValueError("--svd_fullspace_ridge_relative must be non-negative.")
    if args.svd_fullspace_eps <= 0:
        raise ValueError("--svd_fullspace_eps must be positive.")
    energy_beta = _validate_fullspace_global_energy_beta(
        args.svd_fullspace_global_energy_beta,
        "--svd_fullspace_global_energy_beta",
    )
    compare_energy_beta = None
    if args.svd_fullspace_global_compare_energy_beta is not None:
        compare_energy_beta = _validate_fullspace_global_energy_beta(
            args.svd_fullspace_global_compare_energy_beta,
            "--svd_fullspace_global_compare_energy_beta",
        )
        if math.isclose(
            compare_energy_beta, energy_beta, rel_tol=0.0, abs_tol=1e-15
        ):
            raise ValueError(
                "--svd_fullspace_global_compare_energy_beta must differ from "
                "--svd_fullspace_global_energy_beta."
            )
    if args.svd_fullspace_variance_floor_relative < 0:
        raise ValueError(
            "--svd_fullspace_variance_floor_relative must be non-negative."
        )

    parameter_budget = int(
        int(total_parameter_count) * float(args.num_attention_channel)
    )
    if parameter_budget <= 0:
        raise ValueError(
            "--num_attention_channel produces a zero parameter budget for "
            f"total_parameter_count={total_parameter_count}."
        )
    parameter_costs = _fullspace_global_parameter_costs(target_delta_svd)

    (calibration_dataloader, sample_indices, calibration_seed, local_indices,
     calibration_metadata) = (
        _build_fullspace_calibration_dataloader(
            train_dataset, data_collator, args
        )
    )
    _validate_fullspace_target_projection_modules(model, target_delta_svd)
    target_qproj_modules = _find_fullspace_qproj_modules(
        model, target_delta_svd, target_layer_range
    )
    cache_root = (
        Path(args.svd_fullspace_cache_dir)
        if args.svd_fullspace_cache_dir
        else Path(args.output_dir) / "svd_fullspace_calibration_cache"
    )
    cache_dir = None
    cache_session = None
    if args.svd_fullspace_cache_mode == "disk":
        cache_session = _fullspace_broadcast_object(
            (
                f"global_step_{int(args.full_ft_steps):08d}_"
                f"seed_{calibration_seed}_ns_{time.time_ns()}"
                if args.global_rank == 0
                else None
            ),
            device,
        )
        cache_dir = cache_root / cache_session / f"rank_{args.global_rank:05d}"

    activation_cache = LayerActivationCache(
        cache_dir=cache_dir,
        cache_dtype=_fullspace_cache_dtype(args),
        max_chunk_tokens=args.svd_fullspace_cache_chunk_tokens,
    )
    collector = FullSpaceCalibrationCollector(
        target_delta_svd,
        activation_cache,
        statistics_dtype=torch.float32,
        compute_device=device,
        statistics_chunk_tokens=args.svd_fullspace_cache_chunk_tokens,
    )

    hook_state = {"attention_mask": None}
    hook_call_count = defaultdict(int)
    hook_handles = []

    def make_pre_hook(layer_index):
        def pre_hook(_module, inputs):
            if not inputs:
                raise ValueError(
                    f"q_proj in layer {layer_index} received no input tensor."
                )
            collector.update(
                layer_index, inputs[0], hook_state["attention_mask"]
            )
            hook_call_count[layer_index] += 1
        return pre_hook

    for layer_index, module in sorted(target_qproj_modules.items()):
        hook_handles.append(
            module.register_forward_pre_hook(make_pre_hook(layer_index))
        )

    was_training = bool(model.training)
    model.eval()
    try:
        with torch.inference_mode():
            for calibration_batch in calibration_dataloader:
                calibration_batch = to_device(calibration_batch, device)
                hook_state["attention_mask"] = calibration_batch.get(
                    "attention_mask"
                )
                forward_inputs = {
                    name: value
                    for name, value in calibration_batch.items()
                    if name != "labels"
                }
                outputs = model(**forward_inputs, use_cache=False)
                del outputs
    finally:
        for handle in hook_handles:
            handle.remove()
        hook_state["attention_mask"] = None
        if was_training:
            model.train()
        else:
            model.eval()

    if local_indices:
        missing_hooks = [
            layer_index
            for layer_index in sorted(target_qproj_modules)
            if hook_call_count[layer_index] == 0
        ]
        if missing_hooks:
            raise RuntimeError(
                f"q_proj calibration hooks were not invoked for {missing_hooks}."
            )

    reduce_sum = lambda value: _fullspace_reduce_sum(value, device)
    proposal_synchronizer = (
        lambda proposals: _fullspace_proposal_synchronizer(
            proposals, device, args.global_rank
        )
    )
    calibration = collector.finalize(reduce_sum=reduce_sum)

    def run_allocator_for_energy_beta(beta):
        """Build fresh matrix selectors over the shared cached calibration."""
        return select_fullspace_channels_global_budget(
            calibration,
            activation_cache,
            parameter_costs,
            parameter_budget,
            matrix_importance=matrix_importance,
            utility_mode=args.svd_fullspace_global_utility,
            ridge_relative=float(args.svd_fullspace_ridge_relative),
            energy_epsilon=float(args.svd_fullspace_eps),
            energy_beta=beta,
            reduce_sum=reduce_sum,
            proposal_synchronizer=proposal_synchronizer,
            covariance_compute_dtype=torch.float32,
            covariance_compute_device=device,
            solve_dtype=torch.float64,
            min_conditional_variance=float(args.svd_fullspace_eps),
            min_conditional_variance_relative=float(
                args.svd_fullspace_variance_floor_relative
            ),
            min_cholesky_pivot=float(args.svd_fullspace_eps),
            coverage_tolerance=1e-10,
        )

    global_selection = run_allocator_for_energy_beta(energy_beta)
    comparison_global_selection = None
    if compare_energy_beta is not None:
        print_rank_0(
            "Running paired global allocation over the same calibration cache: "
            f"primary_beta={energy_beta:g}, comparison_beta="
            f"{compare_energy_beta:g}.",
            args.global_rank,
        )
        comparison_global_selection = run_allocator_for_energy_beta(
            compare_energy_beta
        )
    results = dict(global_selection.matrix_results)
    if global_selection.used_parameter_budget <= 0:
        raise RuntimeError(
            "Global full-space allocation selected no channels. Inspect "
            "importance, target energy, and requested parameter budget."
        )
    comparison_results = None
    if comparison_global_selection is not None:
        if comparison_global_selection.used_parameter_budget <= 0:
            raise RuntimeError(
                "Paired global full-space allocation selected no channels. "
                "Inspect the comparison beta and warm-up importances."
            )
        comparison_results = dict(comparison_global_selection.matrix_results)

    boundary = global_selection.boundary_diagnostic
    marginal_aggregate = global_selection.marginal_utility_sequence_aggregate
    best_next = boundary.best_eligible_candidate
    best_next_utility = (
        "none" if best_next is None else f"{best_next.utility:.6e}"
    )
    last_selected_utility = (
        "none"
        if boundary.last_selected_utility is None
        else f"{boundary.last_selected_utility:.6e}"
    )
    print_rank_0(
        "Global allocator boundary: "
        f"stop={boundary.stop_reason}, remaining="
        f"{boundary.remaining_parameter_budget}, eligible_next="
        f"{boundary.eligible_next_count}, feasible_next="
        f"{boundary.feasible_next_count}, last_utility="
        f"{last_selected_utility}, best_next_utility="
        f"{best_next_utility}.",
        args.global_rank,
    )
    print_rank_0(
        "Global allocator marginal utilities: "
        f"increases={marginal_aggregate.increase_count}/"
        f"{marginal_aggregate.transition_count} "
        f"({marginal_aggregate.increase_rate:.4%}), max_ratio="
        f"{marginal_aggregate.max_increase_ratio:.6g}.",
        args.global_rank,
    )

    local_selection = {
        matrix_key: [int(index) for index in result.indices.tolist()]
        for matrix_key, result in results.items()
        if result.indices.numel() > 0
    }
    canonical_selection = _fullspace_broadcast_object(
        local_selection if args.global_rank == 0 else None, device
    )
    if local_selection != canonical_selection:
        raise RuntimeError(
            "Distributed global full-space selection diverged before final "
            "broadcast."
        )

    comparison_canonical_selection = None
    if comparison_results is not None:
        local_comparison_selection = {
            matrix_key: [int(index) for index in result.indices.tolist()]
            for matrix_key, result in comparison_results.items()
            if result.indices.numel() > 0
        }
        comparison_canonical_selection = _fullspace_broadcast_object(
            (
                local_comparison_selection
                if args.global_rank == 0
                else None
            ),
            device,
        )
        if local_comparison_selection != comparison_canonical_selection:
            raise RuntimeError(
                "Distributed paired global full-space selection diverged before "
                "final broadcast."
            )

    primary_artifact_filename = "svd_fullspace_global_selection.pt"
    comparison_artifact_filename = None
    pair_identifier = None
    if compare_energy_beta is not None:
        primary_beta_filename = _format_fullspace_energy_beta_filename(
            energy_beta
        )
        comparison_beta_filename = _format_fullspace_energy_beta_filename(
            compare_energy_beta
        )
        comparison_artifact_filename = (
            "svd_fullspace_global_selection_beta"
            f"{comparison_beta_filename}.pt"
        )
        pair_identifier = (
            f"energy_beta_primary_{primary_beta_filename}__comparison_"
            f"{comparison_beta_filename}"
        )

    def paired_artifact_metadata(role, artifact_filename, paired_filename):
        if compare_energy_beta is None:
            return None
        return {
            "pair_identifier": pair_identifier,
            "artifact_role": role,
            "primary_energy_beta": energy_beta,
            "comparison_energy_beta": compare_energy_beta,
            "primary_artifact_filename": primary_artifact_filename,
            "comparison_artifact_filename": comparison_artifact_filename,
            "artifact_filename": artifact_filename,
            "paired_artifact_filename": paired_filename,
            "shared_calibration": True,
            "shared_activation_cache": True,
            "shared_cache_session": cache_session,
            "shared_target_svd": True,
            "shared_matrix_importance": True,
            "matrix_importance_available": matrix_importance is not None,
            "shared_parameter_costs": True,
            "shared_parameter_budget": int(parameter_budget),
            "shared_gradient_optimizer_step_count": int(
                gradient_optimizer_step_count
            ),
        }

    def build_selection_artifact(selection, selection_results, *, beta, pairing):
        if not math.isclose(
            float(selection.energy_beta), beta, rel_tol=0.0, abs_tol=1e-15
        ):
            raise RuntimeError(
                "Serialized global selection beta does not match the requested "
                "paired-allocation beta."
            )
        artifact = {
            "method": (
                "activation_aware_svd_fullspace_global_parameter_budget"
            ),
            "coverage_definition": "ridge_regularized_explained_fraction",
            "calibration_seed": calibration_seed,
            "calibration_sample_indices": sample_indices,
            "calibration_num_samples": int(sample_indices.numel()),
            **calibration_metadata,
            "calibration_token_counts": {
                layer_index: int(layer.num_tokens)
                for layer_index, layer in calibration.layers.items()
            },
            "cache_dtype": str(activation_cache.cache_dtype),
            "cache_mode": args.svd_fullspace_cache_mode,
            "cache_session": cache_session,
            "cache_directory": (
                str(activation_cache.cache_dir)
                if activation_cache.cache_dir is not None
                else None
            ),
            "svd_ranks": summarize_svd_ranks(target_delta_svd),
            "total_model_parameters": int(total_parameter_count),
            "num_attention_channel": float(args.num_attention_channel),
            "global_utility": args.svd_fullspace_global_utility,
            "warmup_weight_mode": args.svd_warmup_weight_mode,
            "energy_beta": float(beta),
            "gradient_optimizer_step_count": int(
                gradient_optimizer_step_count
            ),
            "ridge_relative": float(args.svd_fullspace_ridge_relative),
            "variance_floor_relative": float(
                args.svd_fullspace_variance_floor_relative
            ),
            "global_budget": _serialize_global_budget_selection(selection),
            "results": _serialize_fullspace_results(selection_results),
        }
        if pairing is not None:
            artifact["paired_energy_beta_comparison"] = pairing
        return artifact

    if args.global_rank == 0:
        artifact_path = Path(args.output_dir) / primary_artifact_filename
        artifact = build_selection_artifact(
            global_selection,
            results,
            beta=energy_beta,
            pairing=paired_artifact_metadata(
                "primary",
                primary_artifact_filename,
                comparison_artifact_filename,
            ),
        )
        torch.save(artifact, artifact_path)
        selection_counts = {
            str(key): len(value)
            for key, value in canonical_selection.items()
        }
        print_rank_0(
            f"Saved global full-space SVD selection artifact to {artifact_path}.",
            args.global_rank,
        )
        print_rank_0(
            f"Global full-space budget (beta={energy_beta:g}): "
            f"{global_selection.used_parameter_budget}/"
            f"{global_selection.total_parameter_budget} parameters; "
            f"remaining={global_selection.remaining_parameter_budget}.",
            args.global_rank,
        )
        print_rank_0(
            f"Global full-space selected channels per matrix: "
            f"{selection_counts}",
            args.global_rank,
        )
        if comparison_global_selection is not None:
            comparison_artifact_path = (
                Path(args.output_dir) / comparison_artifact_filename
            )
            comparison_artifact = build_selection_artifact(
                comparison_global_selection,
                comparison_results,
                beta=compare_energy_beta,
                pairing=paired_artifact_metadata(
                    "comparison",
                    comparison_artifact_filename,
                    primary_artifact_filename,
                ),
            )
            torch.save(comparison_artifact, comparison_artifact_path)
            comparison_counts = {
                str(key): len(value)
                for key, value in comparison_canonical_selection.items()
            }
            print_rank_0(
                "Saved paired global full-space SVD selection artifact to "
                f"{comparison_artifact_path}.",
                args.global_rank,
            )
            print_rank_0(
                "Paired global full-space budget: "
                f"beta={compare_energy_beta:g}, "
                f"{comparison_global_selection.used_parameter_budget}/"
                f"{comparison_global_selection.total_parameter_budget} "
                "parameters; "
                f"remaining={comparison_global_selection.remaining_parameter_budget}.",
                args.global_rank,
            )
            print_rank_0(
                "Paired global full-space selected channels per matrix: "
                f"{comparison_counts}",
                args.global_rank,
            )

    if (
        not args.svd_fullspace_keep_cache
        and activation_cache.cache_dir is not None
    ):
        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            torch.distributed.barrier()
        shutil.rmtree(activation_cache.cache_dir)
        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            torch.distributed.barrier()
    return canonical_selection, results, global_selection


def will_update_weights(model):
    """
    Args:
        model (deepspeed.DeepSpeedEngine): Wrapped training model.

    Returns:
        bool: True when the current micro-batch is an optimizer-step boundary.
    """
    is_boundary = getattr(model, "is_gradient_accumulation_boundary", None)
    return True if is_boundary is None else is_boundary()


# the trainer function refer to DeepSpeed Examples:
# Source Code please refer to:
# https://github.com/microsoft/DeepSpeedExamples/blob/master/applications/DeepSpeed-Chat/training/step1_supervised_finetuning/main.py


def _dynamic_barrier():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def _dynamic_optimizer_step_applied(model, is_boundary):
    """Return whether this microbatch consumed one optimizer update."""
    if not is_boundary:
        return False
    value = getattr(model, "was_step_applied", None)
    if callable(value):
        return bool(value())
    if value is not None:
        return bool(value)
    # DeepSpeed versions before was_step_applied do not expose overflow state.
    return True


def _dynamic_schedule_name(schedule_type):
    return str(getattr(schedule_type, "value", schedule_type)).lower()


def _dynamic_sparse_baseline_multiplier(schedule_type, total_sparse_updates,
                                        sparse_warmup_updates, step):
    """Match the linear/cosine Transformers sparse schedule at absolute step."""
    total_sparse_updates = max(int(total_sparse_updates), 1)
    sparse_warmup_updates = max(int(sparse_warmup_updates), 0)
    step = max(int(step), 0)
    if sparse_warmup_updates > 0 and step < sparse_warmup_updates:
        return float(step) / float(max(1, sparse_warmup_updates))

    denominator = max(1, total_sparse_updates - sparse_warmup_updates)
    progress = min(
        1.0,
        max(0.0, float(step - sparse_warmup_updates) / float(denominator)),
    )
    schedule_name = _dynamic_schedule_name(schedule_type)
    if schedule_name == "linear":
        return max(0.0, 1.0 - progress)
    if schedule_name == "cosine":
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    raise ValueError(
        "Dynamic refresh supports only linear and cosine LR schedules, got "
        f"{schedule_type!r}."
    )


def _dynamic_snapshot_phase_weights(root_model, target_module_names,
                                    target_layer_range):
    """Snapshot actual model weights for a ZeRO 0/1/2 sparse phase.

    Sparse refreshes materialize ``selected_delta`` directly into the bf16/fp16
    model weight.  Do not use ``safe_get_full_fp32_param`` here: that API reads
    a high-precision optimizer mapping which can be stale for a frozen base
    weight after selected columns are committed.
    """
    snapshots = {}
    for name, parameter in root_model.named_parameters():
        matrix_key = parse_projection_weight_name(name)
        if matrix_key is None:
            continue
        module_name, layer_index = matrix_key
        if module_name not in target_module_names:
            continue
        if not layer_in_target_range(layer_index, target_layer_range):
            continue
        snapshots[matrix_key] = parameter.detach().to(
            device="cpu", dtype=torch.float32
        ).clone()

    if not snapshots:
        raise RuntimeError("No in-range Q/K/V phase weights were found.")
    return snapshots


@dataclass(frozen=True)
class DynamicDenseProbeResult:
    """Transient dense-Q/K/V measurement used to drive one refresh."""

    target_delta_svd: Mapping[Tuple[str, int], Mapping[str, object]]
    matrix_importance: Mapping[Tuple[str, int], float]
    optimizer_step_count: int
    sample_indices: torch.Tensor
    sample_seed: int
    local_microbatch_count: int
    mean_local_loss: float


def _dynamic_destroy_engine(model):
    """Release a DeepSpeed engine's ZeRO parameter mappings before reuse."""
    destroy = getattr(model, "destroy", None)
    if callable(destroy):
        destroy()


def _dynamic_set_dense_probe_trainability(root_model, target_module_names,
                                           target_layer_range, enabled):
    """Make exactly the dense in-range Q/K/V weights trainable or frozen."""
    root_model = root_model.module if hasattr(root_model, "module") else root_model
    target_parameters = _collect_fullspace_target_parameters(
        root_model,
        target_module_names,
        target_layer_range,
    )
    for parameter in root_model.parameters():
        parameter.requires_grad = False
        parameter.grad = None
    for parameter in target_parameters.values():
        parameter.requires_grad = bool(enabled)

    if enabled and not all(parameter.requires_grad
                           for parameter in target_parameters.values()):
        raise RuntimeError("Could not unfreeze every dense Q/K/V probe weight.")
    return target_parameters


def _dynamic_clear_qkv_zero_mappings(root_model, target_module_names,
                                     target_layer_range):
    """Discard stale ZeRO-2 master mappings before a dense probe reuses weights."""
    parameters = _collect_fullspace_target_parameters(
        root_model,
        target_module_names,
        target_layer_range,
    )
    for parameter in parameters.values():
        if hasattr(parameter, "_hp_mapping"):
            parameter._hp_mapping = None
        parameter.grad = None
    return parameters


def _dynamic_build_dense_probe_dataloader(train_dataset, data_collator, args,
                                          refresh_index):
    """Build a separate, deterministic data stream with exact probe updates."""
    world_size = (
        torch.distributed.get_world_size()
        if torch.distributed.is_available() and torch.distributed.is_initialized()
        else 1
    )
    rank = (
        torch.distributed.get_rank()
        if torch.distributed.is_available() and torch.distributed.is_initialized()
        else 0
    )
    seed = (
        int(args.seed) + 1_000_003 * int(refresh_index)
    ) % (2**63 - 1)
    sample_plan = build_dense_probe_sample_plan(
        len(train_dataset),
        probe_steps=int(args.dynamic_dense_probe_steps),
        gradient_accumulation_steps=int(args.gradient_accumulation_steps),
        per_device_batch_size=int(args.per_device_ft_batch_size),
        world_size=world_size,
        seed=seed,
    )
    local_indices = list(sample_plan.indices_for_rank(rank))

    dataloader = DataLoader(
        Subset(train_dataset, local_indices),
        batch_size=int(args.per_device_ft_batch_size),
        collate_fn=data_collator,
        drop_last=True,
    )
    if len(dataloader) != sample_plan.microbatches_per_rank:
        raise RuntimeError(
            "Dense probe dataloader length does not match requested microbatches: "
            f"expected={sample_plan.microbatches_per_rank}, got={len(dataloader)}."
        )
    return (
        dataloader,
        sample_plan.global_indices.detach().cpu().clone(),
        int(sample_plan.seed),
        int(sample_plan.microbatches_per_rank),
    )


def _dynamic_initialize_dense_probe_engine(root_model, args, ds_config):
    """Create a disposable dense Q/K/V optimizer with a constant probe LR."""
    optimizer_groups = get_optimizer_grouped_parameters(
        root_model,
        args.w_decay,
        args.ft_learning_rate,
    )
    if not optimizer_groups:
        raise RuntimeError("Dense Q/K/V probe found no trainable optimizer parameters.")
    adam_optimizer = DeepSpeedCPUAdam if args.offload else FusedAdam
    optimizer = adam_optimizer(
        optimizer_groups,
        lr=args.ft_learning_rate,
        betas=(0.9, 0.95),
    )
    del optimizer_groups

    offload_device = "cpu" if args.offload else "none"
    zero_config = ds_config.get("zero_optimization", {})
    if "offload_param" in zero_config:
        zero_config["offload_param"]["device"] = offload_device
    if "offload_optimizer" in zero_config:
        zero_config["offload_optimizer"]["device"] = offload_device
    model, optimizer, _, _ = deepspeed.initialize(
        model=root_model,
        optimizer=optimizer,
        args=args,
        config=ds_config,
    )
    return model, optimizer


def _dynamic_assert_probe_weights_restored(root_model, snapshots,
                                            target_module_names,
                                            target_layer_range):
    """Verify a probe left the physical Q/K/V weights exactly at ``W_t``."""
    restored = _dynamic_snapshot_phase_weights(
        root_model,
        target_module_names,
        target_layer_range,
    )
    if set(restored) != set(snapshots):
        raise RuntimeError("Dense probe restoration changed the Q/K/V key set.")
    for matrix_key, expected in snapshots.items():
        current = restored[matrix_key]
        if not torch.equal(current, expected):
            max_abs = float((current - expected).abs().max().item())
            raise RuntimeError(
                "Dense probe failed to restore Q/K/V weights exactly for "
                f"{matrix_key}; max_abs_difference={max_abs}."
            )


def _dynamic_run_dense_qkv_probe(root_model, train_dataset, data_collator,
                                 args, ds_config, device, target_module_names,
                                 target_layer_range, refresh_index):
    """Measure a fresh full-space Q/K/V update without changing main training."""
    probe_dataloader, sample_indices, sample_seed, local_microbatch_count = (
        _dynamic_build_dense_probe_dataloader(
            train_dataset,
            data_collator,
            args,
            refresh_index,
        )
    )
    start_snapshots = _dynamic_snapshot_phase_weights(
        root_model,
        target_module_names,
        target_layer_range,
    )
    rng_state = capture_probe_rng_state()
    was_training = bool(root_model.training)
    probe_model = None
    probe_optimizer = None
    completed_updates = 0
    local_loss_sum = 0.0

    try:
        _dynamic_clear_qkv_zero_mappings(
            root_model,
            target_module_names,
            target_layer_range,
        )
        _dynamic_set_dense_probe_trainability(
            root_model,
            target_module_names,
            target_layer_range,
            enabled=True,
        )
        probe_model, probe_optimizer = _dynamic_initialize_dense_probe_engine(
            root_model,
            args,
            ds_config,
        )
        probe_parameters = _collect_fullspace_target_parameters(
            probe_model,
            target_module_names,
            target_layer_range,
        )
        if set(probe_parameters) != set(start_snapshots):
            raise RuntimeError("Dense probe targets disagree with the saved Q/K/V state.")
        gradient_collector = WarmupQKVGradientCollector(probe_parameters)
        probe_model.train()

        for probe_batch in probe_dataloader:
            probe_batch = to_device(probe_batch, device)
            outputs = probe_model(**probe_batch, use_cache=False)
            loss = outputs.loss
            local_loss_sum += float(loss.detach().item())
            is_boundary = will_update_weights(probe_model)
            probe_model.backward(loss)
            if is_boundary:
                gradient_collector.accumulate_optimizer_step()
            del probe_batch
            del outputs
            probe_model.step()
            step_applied = _dynamic_optimizer_step_applied(probe_model, is_boundary)
            if is_boundary and not step_applied:
                raise RuntimeError(
                    "A dense probe optimizer update was skipped; cannot form a "
                    "well-defined probe gradient/update alignment."
                )
            if step_applied:
                completed_updates += 1
            if completed_updates == int(args.dynamic_dense_probe_steps):
                break

        if completed_updates != int(args.dynamic_dense_probe_steps):
            raise RuntimeError(
                "Dense Q/K/V probe did not complete the requested optimizer updates: "
                f"expected={args.dynamic_dense_probe_steps}, got={completed_updates}."
            )
        if gradient_collector.optimizer_step_count != completed_updates:
            raise RuntimeError(
                "Dense probe gradient collection and optimizer updates disagree: "
                f"gradients={gradient_collector.optimizer_step_count}, "
                f"updates={completed_updates}."
            )

        probe_deltas = _dynamic_collect_phase_weight_deltas(
            probe_model.module,
            start_snapshots,
            target_module_names,
            target_layer_range,
        )
        probe_importances = gradient_collector.compute_importances(
            probe_deltas,
            reduce_sum=lambda value: _fullspace_reduce_sum(value, device),
        )
        target_delta_svd = _dynamic_build_target_svd(
            probe_deltas,
            args,
            device,
            args.global_rank,
            f"Dynamic refresh {refresh_index} dense probe",
        )
        probe_importances = {
            matrix_key: float(probe_importances[matrix_key])
            for matrix_key in target_delta_svd
        }
        if args.svd_fullspace_global_utility == "loss_aware" and not any(
            value > 0.0 for value in probe_importances.values()
        ):
            raise RuntimeError(
                "Dense probe produced no positive gradient/update matrix importance."
            )
        return DynamicDenseProbeResult(
            target_delta_svd=target_delta_svd,
            matrix_importance=probe_importances,
            optimizer_step_count=completed_updates,
            sample_indices=sample_indices,
            sample_seed=sample_seed,
            local_microbatch_count=local_microbatch_count,
            mean_local_loss=local_loss_sum / float(local_microbatch_count),
        )
    finally:
        if probe_model is not None:
            root_model = probe_model.module
            _dynamic_destroy_engine(probe_model)
        _dynamic_set_dense_probe_trainability(
            root_model,
            target_module_names,
            target_layer_range,
            enabled=False,
        )
        restore_qkv_weight_snapshots(
            root_model,
            start_snapshots,
            target_module_names=tuple(sorted(target_module_names)),
            target_layer_range=target_layer_range,
        )
        _dynamic_assert_probe_weights_restored(
            root_model,
            start_snapshots,
            target_module_names,
            target_layer_range,
        )
        restore_probe_rng_state(rng_state)
        root_model.train(was_training)
        del probe_optimizer
        del probe_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _dynamic_collect_phase_weight_deltas(root_model, phase_start_snapshots,
                                         target_module_names,
                                         target_layer_range):
    """Return materialized ``W_end - W_start`` for one sparse phase."""
    if not phase_start_snapshots:
        raise RuntimeError("Missing Q/K/V phase-start snapshots for refresh.")

    phase_end_snapshots = _dynamic_snapshot_phase_weights(
        root_model, target_module_names, target_layer_range
    )
    deltas = {}
    for matrix_key, start in phase_start_snapshots.items():
        current = phase_end_snapshots.get(matrix_key)
        if current is None:
            continue
        if tuple(current.shape) != tuple(start.shape):
            raise RuntimeError(
                f"Phase snapshot shape changed for {matrix_key}: "
                f"start={tuple(start.shape)}, end={tuple(current.shape)}."
            )
        deltas[matrix_key] = current - start

    missing = set(phase_start_snapshots).difference(deltas)
    if missing:
        raise RuntimeError(
            "Could not materialize phase-end Q/K/V weights for "
            f"{sorted(missing, key=lambda key: (key[1], key[0]))}."
        )
    return deltas


def _dynamic_build_target_svd(weight_deltas, args, device, global_rank,
                              phase_label):
    """Compute compact SVD metadata on rank zero and broadcast it."""
    local_svd = None
    if global_rank == 0:
        delta_summary = {
            matrix_key: {
                "fro_norm": float(torch.linalg.vector_norm(delta).item()),
                "max_abs": float(delta.abs().max().item()),
            }
            for matrix_key, delta in sorted(
                weight_deltas.items(), key=lambda item: (item[0][1], item[0][0])
            )
        }
        nonzero_matrix_count = sum(
            values["max_abs"] > 0.0 for values in delta_summary.values()
        )
        print_rank_0(
            f"{phase_label} phase delta diagnostics: "
            f"nonzero_matrices={nonzero_matrix_count}/"
            f"{len(delta_summary)}, details={delta_summary}",
            global_rank,
        )
        compact_svd = compute_fullspace_truncated_svd(
            weight_deltas,
            eta=args.svd_energy_eta,
            max_rank=args.svd_max_rank,
        )
        local_svd = {
            matrix_key: value
            for matrix_key, value in compact_svd.items()
            if int(value["rank"]) > 0
        }
        del compact_svd
    target_delta_svd = _fullspace_broadcast_object(local_svd, device)
    if not target_delta_svd:
        raise RuntimeError(
            f"{phase_label} has no nonzero truncated Q/K/V SVD target. "
            "The preceding sparse phase did not change any target matrix."
        )
    return target_delta_svd


def _dynamic_refresh_artifact(selection, results, *, target_delta_svd,
                              calibration_seed, sample_indices,
                              calibration_metadata,
                              calibration, activation_cache, output_dir,
                              refresh_index, phase_start_sparse_update,
                              phase_end_sparse_update, total_parameter_count,
                              matrix_importance,
                              gradient_optimizer_step_count,
                              probe_metadata, args, global_rank):
    """Persist one loss-aware refresh driven by a disposable dense probe."""
    if global_rank != 0:
        return

    refresh_dir = Path(output_dir) / f"dynamic_refresh_{refresh_index:02d}"
    refresh_dir.mkdir(parents=True, exist_ok=True)
    channel_map = {
        matrix_key: [int(index) for index in result.indices.tolist()]
        for matrix_key, result in results.items()
        if result.indices.numel() > 0
    }
    artifact = {
        "method": "activation_aware_svd_fullspace_dynamic_dense_probe_refresh",
        "refresh_index": int(refresh_index),
        "phase_start_sparse_update": int(phase_start_sparse_update),
        "phase_end_sparse_update": int(phase_end_sparse_update),
        "phase_delta_definition": "W_probe - W_before_probe",
        "gradient_free": False,
        "matrix_importance_used": bool(
            args.svd_fullspace_global_utility == "loss_aware"
        ),
        "matrix_importance": {
            matrix_key: float(value)
            for matrix_key, value in sorted(
                matrix_importance.items(), key=lambda item: (item[0][1], item[0][0])
            )
        },
        "probe": dict(probe_metadata),
        "global_utility": str(selection.utility_mode),
        "energy_beta": float(selection.energy_beta),
        "gradient_optimizer_step_count": int(gradient_optimizer_step_count),
        "calibration_seed": int(calibration_seed),
        "calibration_sample_indices": sample_indices,
        "calibration_num_samples": int(sample_indices.numel()),
        **calibration_metadata,
        "calibration_token_counts": {
            layer_index: int(layer.num_tokens)
            for layer_index, layer in calibration.layers.items()
        },
        "cache_dtype": str(activation_cache.cache_dtype),
        "cache_mode": args.svd_fullspace_cache_mode,
        "cache_directory": (
            None
            if activation_cache.cache_dir is None
            else str(activation_cache.cache_dir)
        ),
        "svd_ranks": summarize_svd_ranks(target_delta_svd),
        "total_model_parameters": int(total_parameter_count),
        "num_attention_channel": float(args.num_attention_channel),
        "ridge_relative": float(args.svd_fullspace_ridge_relative),
        "variance_floor_relative": float(args.svd_fullspace_variance_floor_relative),
        "selected_channels": channel_map,
        "global_budget": {
            "utility_mode": selection.utility_mode,
            "energy_beta": float(selection.energy_beta),
            "total_parameter_budget": int(selection.total_parameter_budget),
            "used_parameter_budget": int(selection.used_parameter_budget),
            "remaining_parameter_budget": int(selection.remaining_parameter_budget),
            "allocated_counts": dict(selection.allocated_counts),
            "parameter_costs": dict(selection.parameter_costs),
            "diagnostics": dict(selection.diagnostics),
            "steps": [
                {
                    "selection_index": int(step.selection_index),
                    "matrix_key": step.matrix_key,
                    "channel_idx": int(step.channel_idx),
                    "gain": float(step.gain),
                    "normalized_gain": float(step.normalized_gain),
                    "utility": float(step.utility),
                    **(
                        {"importance": float(step.importance)}
                        if hasattr(step, "importance")
                        else {}
                    ),
                    "parameter_cost": int(step.parameter_cost),
                    "used_parameter_budget": int(step.used_parameter_budget),
                    "remaining_parameter_budget": int(step.remaining_parameter_budget),
                }
                for step in selection.steps
            ],
        },
        "results": _serialize_fullspace_results(results),
    }
    artifact_path = refresh_dir / "svd_fullspace_global_refresh_selection.pt"
    torch.save(artifact, artifact_path)
    print_rank_0(
        f"Saved dynamic refresh {refresh_index} selection artifact to "
        f"{artifact_path}.",
        global_rank,
    )


def _dynamic_record_selected_channels(history, selected_channels, *, output_dir,
                                      selection_index, event, sparse_update,
                                      utility_mode, energy_beta, global_rank):
    """Append one compact channel map to a root-level refresh history artifact."""
    canonical_map = {
        matrix_key: [int(index) for index in indices]
        for matrix_key, indices in sorted(
            selected_channels.items(), key=lambda item: (item[0][1], item[0][0])
        )
    }
    event_record = {
        "selection_index": int(selection_index),
        "event": str(event),
        "sparse_update": int(sparse_update),
        "utility_mode": str(utility_mode),
        "energy_beta": float(energy_beta),
        "selected_channels": canonical_map,
        "selected_channel_count": int(sum(len(indices) for indices in canonical_map.values())),
    }
    history.append(event_record)
    print_rank_0(
        f"Dynamic selection {selection_index} ({event}) channels: {canonical_map}",
        global_rank,
    )
    if global_rank == 0:
        torch.save(
            {"events": history},
            Path(output_dir) / "dynamic_selected_channel_history.pt",
        )


def run_fullspace_refresh_svd_selection(model, train_dataset, data_collator,
                                        args, device, target_delta_svd,
                                        target_layer_range,
                                        total_parameter_count, refresh_index,
                                        phase_start_sparse_update,
                                        phase_end_sparse_update,
                                        matrix_importance,
                                        gradient_optimizer_step_count,
                                        probe_metadata):
    """Run calibration and loss-aware allocation from a dense probe target."""
    if not target_delta_svd:
        raise ValueError("No nonzero refresh SVD targets were supplied.")
    if not 0.0 < float(args.num_attention_channel) <= 1.0:
        raise ValueError("--num_attention_channel must lie in (0, 1].")
    if int(total_parameter_count) <= 0:
        raise ValueError("total_parameter_count must be positive.")
    if args.svd_fullspace_global_utility == "loss_aware":
        if matrix_importance is None:
            raise ValueError(
                "Loss-aware dense-probe refresh requires matrix importance."
            )
        if not any(float(value) > 0.0 for value in matrix_importance.values()):
            raise RuntimeError(
                "Dense-probe refresh has no positive gradient/update matrix importance."
            )

    energy_beta = _validate_fullspace_global_energy_beta(
        args.svd_fullspace_global_energy_beta,
        "--svd_fullspace_global_energy_beta",
    )
    parameter_budget = int(
        int(total_parameter_count) * float(args.num_attention_channel)
    )
    if parameter_budget <= 0:
        raise ValueError("The requested refresh parameter budget is zero.")
    parameter_costs = _fullspace_global_parameter_costs(target_delta_svd)
    (calibration_dataloader, sample_indices, calibration_seed, local_indices,
     calibration_metadata) = (
        _build_fullspace_calibration_dataloader(train_dataset, data_collator, args)
    )
    _validate_fullspace_target_projection_modules(model, target_delta_svd)
    target_qproj_modules = _find_fullspace_qproj_modules(
        model, target_delta_svd, target_layer_range
    )

    cache_root = (
        Path(args.svd_fullspace_cache_dir)
        if args.svd_fullspace_cache_dir
        else Path(args.output_dir) / "svd_fullspace_calibration_cache"
    )
    cache_dir = None
    if args.svd_fullspace_cache_mode == "disk":
        cache_session = _fullspace_broadcast_object(
            (
                f"dynamic_refresh_{refresh_index:02d}_sparse_"
                f"{phase_end_sparse_update:08d}_seed_{calibration_seed}_"
                f"ns_{time.time_ns()}"
                if args.global_rank == 0
                else None
            ),
            device,
        )
        cache_dir = cache_root / cache_session / f"rank_{args.global_rank:05d}"

    activation_cache = LayerActivationCache(
        cache_dir=cache_dir,
        cache_dtype=_fullspace_cache_dtype(args),
        max_chunk_tokens=args.svd_fullspace_cache_chunk_tokens,
    )
    collector = FullSpaceCalibrationCollector(
        target_delta_svd,
        activation_cache,
        statistics_dtype=torch.float32,
        compute_device=device,
        statistics_chunk_tokens=args.svd_fullspace_cache_chunk_tokens,
    )
    hook_state = {"attention_mask": None}
    hook_count = defaultdict(int)
    hook_handles = []

    def make_pre_hook(layer_index):
        def pre_hook(_module, inputs):
            if not inputs:
                raise RuntimeError(
                    f"q_proj in layer {layer_index} received no input tensor."
                )
            collector.update(layer_index, inputs[0], hook_state["attention_mask"])
            hook_count[layer_index] += 1
        return pre_hook

    for layer_index, module in sorted(target_qproj_modules.items()):
        hook_handles.append(module.register_forward_pre_hook(make_pre_hook(layer_index)))

    was_training = bool(model.training)
    model.eval()
    try:
        with torch.inference_mode():
            for calibration_batch in calibration_dataloader:
                calibration_batch = to_device(calibration_batch, device)
                hook_state["attention_mask"] = calibration_batch.get("attention_mask")
                forward_inputs = {
                    name: value
                    for name, value in calibration_batch.items()
                    if name != "labels"
                }
                outputs = model(**forward_inputs, use_cache=False)
                del outputs
    finally:
        for handle in hook_handles:
            handle.remove()
        hook_state["attention_mask"] = None
        model.train(was_training)

    if local_indices:
        missing = [
            layer_index for layer_index in sorted(target_qproj_modules)
            if hook_count[layer_index] == 0
        ]
        if missing:
            raise RuntimeError(f"Refresh calibration hooks were not invoked for {missing}.")

    reduce_sum = lambda value: _fullspace_reduce_sum(value, device)
    proposal_synchronizer = lambda proposals: _fullspace_proposal_synchronizer(
        proposals, device, args.global_rank
    )
    calibration = collector.finalize(reduce_sum=reduce_sum)
    selection = select_fullspace_channels_global_budget(
        calibration,
        activation_cache,
        parameter_costs,
        parameter_budget,
        matrix_importance=matrix_importance,
        utility_mode=args.svd_fullspace_global_utility,
        ridge_relative=float(args.svd_fullspace_ridge_relative),
        energy_epsilon=float(args.svd_fullspace_eps),
        energy_beta=energy_beta,
        reduce_sum=reduce_sum,
        proposal_synchronizer=proposal_synchronizer,
        covariance_compute_dtype=torch.float32,
        covariance_compute_device=device,
        solve_dtype=torch.float64,
        min_conditional_variance=float(args.svd_fullspace_eps),
        min_conditional_variance_relative=float(
            args.svd_fullspace_variance_floor_relative
        ),
        min_cholesky_pivot=float(args.svd_fullspace_eps),
        coverage_tolerance=1e-10,
    )
    if selection.used_parameter_budget <= 0:
        raise RuntimeError("Dense-probe refresh allocation selected no channels.")

    results = dict(selection.matrix_results)
    local_selection = {
        matrix_key: [int(index) for index in result.indices.tolist()]
        for matrix_key, result in results.items()
        if result.indices.numel() > 0
    }
    canonical_selection = _fullspace_broadcast_object(
        local_selection if args.global_rank == 0 else None,
        device,
    )
    if local_selection != canonical_selection:
        raise RuntimeError("Distributed refresh selection diverged before broadcast.")

    _dynamic_refresh_artifact(
        selection,
        results,
        target_delta_svd=target_delta_svd,
        calibration_seed=calibration_seed,
        sample_indices=sample_indices,
        calibration_metadata=calibration_metadata,
        calibration=calibration,
        activation_cache=activation_cache,
        output_dir=args.output_dir,
        refresh_index=refresh_index,
        phase_start_sparse_update=phase_start_sparse_update,
        phase_end_sparse_update=phase_end_sparse_update,
        total_parameter_count=total_parameter_count,
        matrix_importance=matrix_importance,
        gradient_optimizer_step_count=gradient_optimizer_step_count,
        probe_metadata=probe_metadata,
        args=args,
        global_rank=args.global_rank,
    )
    selection_counts = {str(key): len(value) for key, value in canonical_selection.items()}
    print_rank_0(
        "Dynamic dense-probe global full-space selected channels "
        f"(refresh={refresh_index}, utility={selection.utility_mode}, "
        f"beta={energy_beta:g}): {selection_counts}",
        args.global_rank,
    )

    if not args.svd_fullspace_keep_cache and activation_cache.cache_dir is not None:
        _dynamic_barrier()
        shutil.rmtree(activation_cache.cache_dir)
        _dynamic_barrier()
    return canonical_selection, results, selection


def _dynamic_install_channel_selection(root_model, selected_channel_attention,
                                       global_selection, args):
    """Freeze, wrap, and validate one newly selected Q/K/V configuration."""
    selected_channel = {}
    root_model = freeze_unselected_channel_layer(
        root_model,
        selected_channel,
        selected_channel_attention,
    )
    root_model, sparse_modules_by_key = convert_linear_layer_to_channel_sparsity(
        root_model,
        selected_channel,
        selected_channel_attention,
    )
    if set(sparse_modules_by_key) != set(selected_channel_attention):
        raise RuntimeError(
            "Channel conversion did not preserve exactly the selected Q/K/V matrices."
        )
    sparse_parameter_count = sum(
        module.selected_delta.numel()
        for module in sparse_modules_by_key.values()
    )
    if sparse_parameter_count != global_selection.used_parameter_budget:
        raise RuntimeError(
            "Channel conversion parameter count does not match global allocation: "
            f"converted={sparse_parameter_count}, allocated="
            f"{global_selection.used_parameter_budget}."
        )
    root_model = make_model_gradient_checkpointing_compatible(root_model)
    return root_model, sparse_modules_by_key, sparse_parameter_count


def _dynamic_initialize_sparse_engine(root_model, args, ds_config,
                                      total_sparse_updates,
                                      completed_sparse_updates,
                                      use_refresh_gate):
    """Create a fresh sparse optimizer, scheduler, and DeepSpeed engine."""
    optimizer_groups = get_optimizer_sparse_grouped_parameters(
        root_model, args.w_decay, args.sparse_learning_rate
    )
    adam_optimizer = DeepSpeedCPUAdam if args.offload else FusedAdam
    optimizer = adam_optimizer(
        optimizer_groups,
        lr=args.sparse_learning_rate,
        betas=(0.95, 0.999),
    )
    del optimizer_groups

    if use_refresh_gate:
        baseline = lambda step: _dynamic_sparse_baseline_multiplier(
            args.lr_scheduler_type,
            total_sparse_updates,
            args.sparse_lr_warmup_steps,
            step,
        )
        lr_scheduler = AbsolutePositionRestartScheduler(
            optimizer,
            baseline,
            restart_absolute_step=int(completed_sparse_updates),
            warmup_steps=int(args.dynamic_refresh_lr_warmup_steps),
        )
    else:
        lr_scheduler = get_scheduler(
            name=args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=args.sparse_lr_warmup_steps,
            num_training_steps=max(1, int(total_sparse_updates)),
        )

    offload_device = "cpu" if args.offload else "none"
    zero_config = ds_config.get("zero_optimization", {})
    if "offload_param" in zero_config:
        zero_config["offload_param"]["device"] = offload_device
    if "offload_optimizer" in zero_config:
        zero_config["offload_optimizer"]["device"] = offload_device
    model, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=root_model,
        optimizer=optimizer,
        args=args,
        config=ds_config,
        lr_scheduler=lr_scheduler,
    )
    return model, optimizer, lr_scheduler


def dynamic_trainer(args):
    """Global SVD channel training with optional support refreshes."""
    if args.zero_stage >= 3:
        raise ValueError("Dynamic channel refresh currently supports ZeRO 0/1/2 only.")
    if args.ft_target_scope == "mlp":
        raise ValueError("Use --ft_target_scope full or qkv with this entry.")
    args.svd_warmup_weight_mode = validate_warmup_weight_mode(
        args.svd_warmup_weight_mode,
        channel_sparsity=True,
        ft_target_scope=args.ft_target_scope,
    )
    if not 0.0 < float(args.num_attention_channel) <= 1.0:
        raise ValueError("--num_attention_channel must be a fraction in (0, 1].")
    if int(args.dynamic_refresh_lr_warmup_steps) != 50:
        raise ValueError(
            "This experiment requires a 50-update local LR gate after each "
            "refresh; set --dynamic_refresh_lr_warmup_steps 50."
        )
    if int(args.dynamic_dense_probe_steps) <= 0:
        raise ValueError("--dynamic_dense_probe_steps must be positive.")
    if args.svd_fullspace_global_compare_energy_beta is not None:
        raise ValueError(
            "Paired beta comparison is not supported by the dynamic entry; "
            "run separate dynamic jobs for each beta."
        )
    energy_beta = _validate_fullspace_global_energy_beta(
        args.svd_fullspace_global_energy_beta,
        "--svd_fullspace_global_energy_beta",
    )

    if args.local_rank == -1:
        device = torch.device(get_accelerator().device_name())
    else:
        get_accelerator().set_device(args.local_rank)
        device = torch.device(get_accelerator().device_name(), args.local_rank)
        deepspeed.init_distributed()
    args.global_rank = torch.distributed.get_rank()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    ds_config = get_train_ds_config(
        offload=args.offload,
        dtype=args.dtype,
        stage=args.zero_stage,
        enable_tensorboard=False,
        tb_path="step1_tensorboard",
        profiler_path=args.output_dir,
    )
    ds_config["train_micro_batch_size_per_gpu"] = args.per_device_ft_batch_size
    ds_config["zero_allow_untested_optimizer"] = True
    ds_config["train_batch_size"] = (
        args.per_device_ft_batch_size
        * torch.distributed.get_world_size()
        * args.gradient_accumulation_steps
    )
    ds_config["zero_force_ds_cpu_optimizer"] = False
    set_random_seed(args.seed)
    _dynamic_barrier()

    logging.warning("Loading tokenizer...")
    tokenizer = load_hf_tokenizer(
        args.model_name_or_path,
        args.max_seq_len,
        fast_tokenizer=True,
    )
    train_module_dict = make_supervised_data_module(tokenizer, args)
    if args.local_rank == -1:
        train_sampler = RandomSampler(train_module_dict["train_dataset"])
        eval_sampler = SequentialSampler(train_module_dict["eval_dataset"])
    else:
        train_sampler = DistributedSampler(train_module_dict["train_dataset"])
        eval_sampler = DistributedSampler(train_module_dict["eval_dataset"])
    train_dataloader = DataLoader(
        train_module_dict["train_dataset"],
        sampler=train_sampler,
        batch_size=args.per_device_ft_batch_size,
        collate_fn=train_module_dict["data_collator"],
    )
    eval_dataloader = DataLoader(
        train_module_dict["eval_dataset"],
        sampler=eval_sampler,
        batch_size=args.per_device_eval_batch_size,
        collate_fn=train_module_dict["data_collator"],
    )

    model = create_hf_model(
        AutoModelForCausalLM,
        args.model_name_or_path,
        tokenizer,
        ds_config,
        dropout=args.dropout,
    )
    trainable_params, total_params = set_finetune_target_scope(
        model, args.ft_target_scope
    )
    print_rank_0(
        f"Fine-tune target scope: {args.ft_target_scope}; trainable="
        f"{trainable_params}/{total_params}.",
        args.global_rank,
    )

    full_optimizer_groups = (
        get_optimizer_qk_augment_grouped_parameters(
            model,
            args.w_decay,
            args.ft_learning_rate,
            args.ft_learning_rate * args.qk_lr_times,
        )
        if args.qk_scheduler
        else get_optimizer_grouped_parameters(
            model, args.w_decay, args.ft_learning_rate
        )
    )
    adam_optimizer = DeepSpeedCPUAdam if args.offload else FusedAdam
    optimizer = adam_optimizer(
        full_optimizer_groups,
        lr=args.ft_learning_rate,
        betas=(0.9, 0.95),
    )
    del full_optimizer_groups

    updates_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps
    )
    total_training_updates = int(args.num_ft_epochs) * updates_per_epoch
    full_ft_steps = int(args.full_ft_steps)
    direct_sparse_benchmark = (
        bool(args.benchmark_uniform_channel_selection)
        and int(args.benchmark_sparse_steps) > 0
    )
    if (full_ft_steps < 0
            or (full_ft_steps == 0 and not direct_sparse_benchmark)
            or full_ft_steps >= total_training_updates):
        raise ValueError(
            "--full_ft_steps must be a positive optimizer-update count smaller "
            f"than total updates ({total_training_updates}), except that zero "
            "is allowed with the direct sparse benchmark mode."
        )
    total_sparse_updates = total_training_updates - full_ft_steps
    refresh_schedule = build_refresh_boundaries(
        total_sparse_updates,
        num_refreshes=int(args.dynamic_refresh_count),
    )
    if refresh_schedule.num_refreshes != int(args.dynamic_refresh_count):
        raise RuntimeError("Dynamic refresh boundary construction lost a refresh.")
    if (refresh_schedule.refresh_steps
            and refresh_schedule.refresh_steps[-1]
            + int(args.dynamic_refresh_lr_warmup_steps) > total_sparse_updates):
        raise ValueError(
            "The final dynamic refresh does not leave 50 optimizer updates for "
            "the required LR gate. Increase total training steps."
        )
    print_rank_0(
        "Dynamic refresh schedule: initial selection + "
        f"{refresh_schedule.num_refreshes} refreshes at "
        f"sparse updates {list(refresh_schedule.refresh_steps)} of "
        f"{total_sparse_updates}; dense_probe_steps="
        f"{args.dynamic_dense_probe_steps}; energy_beta={energy_beta:g}.",
        args.global_rank,
    )

    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=total_training_updates,
    )
    model, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        args=args,
        config=ds_config,
        lr_scheduler=lr_scheduler,
        dist_init_required=True,
    )

    target_layer_range = resolve_svd_target_layer_range(args, model)
    args.svd_target_layer_start_resolved = target_layer_range[0]
    args.svd_target_layer_end_resolved = target_layer_range[1]
    target_module_names = set(FULLSPACE_TARGET_MODULE_NAMES)
    initial_all_qkv_weight_snapshots = {}
    if args.svd_warmup_weight_mode == "reset_qkv":
        initial_all_qkv_weight_snapshots = collect_target_weight_snapshots(
            model, target_module_names
        )
        initial_target_snapshots = filter_snapshots_to_layer_range(
            initial_all_qkv_weight_snapshots, target_layer_range
        )
        print_rank_0(
            "Captured initial Q/K/V weights for reset_qkv warm-up ablation: "
            f"{len(initial_all_qkv_weight_snapshots)} matrices.",
            args.global_rank,
        )
    else:
        initial_target_snapshots = collect_target_weight_snapshots(
            model, target_module_names, target_layer_range
        )
    warmup_gradient_collector = None
    if args.svd_fullspace_global_utility == "loss_aware":
        target_parameters = _collect_fullspace_target_parameters(
            model, target_module_names, target_layer_range
        )
        if set(target_parameters) != set(initial_target_snapshots):
            raise RuntimeError("Initial Q/K/V snapshots and gradient targets disagree.")
        warmup_gradient_collector = WarmupQKVGradientCollector(target_parameters)

    swanlab_enabled = init_swanlab(args) if args.enable_tensorboard else False
    current_micro_step = 0
    warmup_update_count = 0
    sparse_update_count = 0
    refresh_cursor = 0
    converted = False
    sparse_modules_by_key = {}
    selected_channel_attention = {}
    selection_history = []
    best_eval_loss = float("inf")
    best_model_state_dict = None
    final_saved_model_index = "final"
    training_loss_list = []
    eval_loss_list = []
    ppl_list = []
    log_loss_window = []
    log_window_time = 0.0
    log_window_global_samples = 0
    log_window_global_tokens = 0
    benchmark_sparse_steps = int(args.benchmark_sparse_steps)
    benchmark_warmup_steps = int(args.benchmark_warmup_steps)
    if benchmark_sparse_steps < 0 or benchmark_warmup_steps < 0:
        raise ValueError("Benchmark step counts must be non-negative.")
    benchmark_active = benchmark_sparse_steps > 0
    benchmark_measured_steps = 0
    benchmark_window_time = 0.0
    benchmark_window_global_samples = 0
    benchmark_window_global_tokens = 0
    benchmark_peak_memory_reset = False

    def enter_sparse_phase(root_model, selected, selection, *, refresh_gate):
        root_model, modules, sparse_count = _dynamic_install_channel_selection(
            root_model, selected, selection, args
        )
        new_model, new_optimizer, new_scheduler = _dynamic_initialize_sparse_engine(
            root_model,
            args,
            ds_config,
            total_sparse_updates,
            sparse_update_count,
            use_refresh_gate=refresh_gate,
        )
        print_rank_0(
            f"Installed sparse channel phase with {sparse_count} trainable "
            "Q/K/V parameters and a fresh optimizer.",
            args.global_rank,
        )
        return new_model, new_optimizer, new_scheduler, modules

    for epoch in range(int(args.num_ft_epochs)):
        if isinstance(train_sampler, DistributedSampler):
            train_sampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0
        for step, batch in enumerate(train_dataloader):
            if (
                args.benchmark_uniform_channel_selection
                and not converted
                and warmup_update_count == full_ft_steps
            ):
                selected_channel_attention, global_selection = (
                    build_uniform_benchmark_channel_selection(
                        initial_target_snapshots,
                        total_params,
                        args,
                    )
                )
                print_rank_0(
                    "Benchmark mode: installing deterministic uniform channel "
                    f"selection with {global_selection.used_parameter_budget}/"
                    f"{global_selection.total_parameter_budget} parameters.",
                    args.global_rank,
                )
                root_model = model.module
                _dynamic_destroy_engine(model)
                del optimizer
                del lr_scheduler
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                model, optimizer, lr_scheduler, sparse_modules_by_key = enter_sparse_phase(
                    root_model,
                    selected_channel_attention,
                    global_selection,
                    refresh_gate=False,
                )
                converted = True
                initial_target_snapshots = {}
                initial_all_qkv_weight_snapshots = {}
                warmup_gradient_collector = None
                model.train()
                _dynamic_barrier()
                continue

            if not converted and warmup_update_count == full_ft_steps:
                print_rank_0(
                    "Running initial loss-aware full-space global SVD selection.",
                    args.global_rank,
                )
                initial_deltas = collect_target_weight_deltas(
                    model,
                    initial_target_snapshots,
                    target_module_names,
                    target_layer_range,
                )
                target_delta_svd = _dynamic_build_target_svd(
                    initial_deltas, args, device, args.global_rank, "Initial warm-up"
                )
                matrix_importance = None
                gradient_steps = 0
                if args.svd_fullspace_global_utility == "loss_aware":
                    if warmup_gradient_collector is None:
                        raise RuntimeError("Missing initial warm-up gradient collector.")
                    if warmup_gradient_collector.optimizer_step_count != full_ft_steps:
                        raise RuntimeError(
                            "Initial gradient collector did not capture exactly "
                            f"{full_ft_steps} updates."
                        )
                    local_importance = None
                    if args.global_rank == 0:
                        all_importance = warmup_gradient_collector.compute_importances(
                            initial_deltas
                        )
                        local_importance = {
                            key: all_importance[key] for key in target_delta_svd
                        }
                    matrix_importance = _fullspace_broadcast_object(
                        local_importance, device
                    )
                    gradient_steps = warmup_gradient_collector.optimizer_step_count

                warmup_column_energies = {
                    matrix_key: delta.float().square().sum(dim=0).cpu()
                    for matrix_key, delta in initial_deltas.items()
                }
                del initial_deltas

                selected_channel_attention, fullspace_results, global_selection = (
                    run_fullspace_global_svd_selection(
                        model,
                        train_module_dict["train_dataset"],
                        train_module_dict["data_collator"],
                        args,
                        device,
                        target_delta_svd,
                        target_layer_range,
                        total_params,
                        matrix_importance=matrix_importance,
                        gradient_optimizer_step_count=gradient_steps,
                    )
                )
                _dynamic_record_selected_channels(
                    selection_history,
                    selected_channel_attention,
                    output_dir=args.output_dir,
                    selection_index=0,
                    event="initial",
                    sparse_update=0,
                    utility_mode=args.svd_fullspace_global_utility,
                    energy_beta=energy_beta,
                    global_rank=args.global_rank,
                )
                warmup_energy = summarize_warmup_column_energy(
                    warmup_column_energies, selected_channel_attention
                )
                del warmup_column_energies
                if swanlab_enabled:
                    swanlab_enabled = log_swanlab_metrics(
                        swanlab_enabled,
                        {
                            "selection/initial/is_loss_aware": int(
                                args.svd_fullspace_global_utility == "loss_aware"
                            ),
                            "selection/initial/energy_beta": energy_beta,
                            "selection/initial/used_parameter_budget": int(
                                global_selection.used_parameter_budget
                            ),
                            "selection/warmup/is_reset_qkv": int(
                                args.svd_warmup_weight_mode == "reset_qkv"
                            ),
                            "selection/warmup/target_delta_energy": (
                                warmup_energy.total_energy
                            ),
                            "selection/warmup/selected_column_energy": (
                                warmup_energy.selected_energy
                            ),
                            "selection/warmup/unselected_column_energy": (
                                warmup_energy.unselected_energy
                            ),
                            "selection/warmup/unselected_column_fraction": (
                                warmup_energy.unselected_fraction
                            ),
                        } | _global_allocator_swanlab_metrics(global_selection),
                        current_micro_step,
                        args.global_rank,
                    )
                    swanlab_enabled = log_fullspace_selection_charts(
                        fullspace_results,
                        swanlab_module=swanlab,
                        enabled=swanlab_enabled,
                        step=current_micro_step,
                        global_rank=args.global_rank,
                        layer_range=target_layer_range,
                    )
                if args.svd_fullspace_selection_only:
                    _dynamic_barrier()
                    finish_swanlab(swanlab_enabled, args.global_rank)
                    return

                root_model = model.module
                _dynamic_destroy_engine(model)
                del optimizer
                del lr_scheduler
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                restored_qkv_keys = ()
                if args.svd_warmup_weight_mode == "reset_qkv":
                    restored_qkv_keys = restore_qkv_weight_snapshots(
                        root_model,
                        initial_all_qkv_weight_snapshots,
                        target_module_names=target_module_names,
                    )
                    print_rank_0(
                        "reset_qkv restored initial dense Q/K/V weights before "
                        f"sparse conversion: {len(restored_qkv_keys)} matrices.",
                        args.global_rank,
                    )
                    _dynamic_barrier()
                    if swanlab_enabled:
                        swanlab_enabled = log_swanlab_metrics(
                            swanlab_enabled,
                            {
                                "selection/warmup/reset/restored_matrix_count": (
                                    len(restored_qkv_keys)
                                ),
                            },
                            current_micro_step,
                            args.global_rank,
                        )
                model, optimizer, lr_scheduler, sparse_modules_by_key = enter_sparse_phase(
                    root_model,
                    selected_channel_attention,
                    global_selection,
                    refresh_gate=False,
                )
                converted = True
                initial_target_snapshots = {}
                initial_all_qkv_weight_snapshots = {}
                warmup_gradient_collector = None
                model.train()

            measuring_benchmark_step = (
                benchmark_active and converted
                and sparse_update_count >= benchmark_warmup_steps
            )
            if measuring_benchmark_step:
                if not benchmark_peak_memory_reset:
                    torch.cuda.reset_peak_memory_stats(device)
                    benchmark_peak_memory_reset = True
                torch.cuda.synchronize(device)
            step_start_time = time.perf_counter()
            batch = to_device(batch, device)
            local_batch_size, local_token_count = get_batch_stats(batch, args.max_seq_len)
            outputs = model(**batch, use_cache=False)
            loss = outputs.loss
            task_loss_value = float(loss.detach().item())
            is_boundary = will_update_weights(model)
            model.backward(loss)
            if (
                warmup_gradient_collector is not None
                and not converted
                and warmup_update_count < full_ft_steps
                and is_boundary
            ):
                warmup_gradient_collector.accumulate_optimizer_step()
            del batch
            del outputs
            model.step()
            step_applied = _dynamic_optimizer_step_applied(model, is_boundary)
            if not converted and step_applied:
                warmup_update_count += 1
            elif converted and step_applied:
                sparse_update_count += 1

            if measuring_benchmark_step:
                torch.cuda.synchronize(device)

            if (
                converted
                and refresh_cursor < len(refresh_schedule.refresh_steps)
                and sparse_update_count == refresh_schedule.refresh_steps[refresh_cursor]
            ):
                refresh_index = refresh_cursor + 1
                phase_start_sparse_update = (
                    0 if refresh_cursor == 0 else refresh_schedule.refresh_steps[refresh_cursor - 1]
                )
                phase_end_sparse_update = sparse_update_count
                print_rank_0(
                    "Starting dynamic dense Q/K/V probe refresh "
                    f"{refresh_index}/{refresh_schedule.num_refreshes} at sparse update {sparse_update_count} "
                    f"with {args.dynamic_dense_probe_steps} probe updates.",
                    args.global_rank,
                )
                _dynamic_barrier()
                root_model = model.module
                # selected_delta contains absolute selected columns; materialize first.
                unwrap_result = materialize_and_unwrap_channel_deltas(root_model)
                if not unwrap_result.modules:
                    raise RuntimeError(
                        "Dynamic refresh found no active Q/K/V selected_delta "
                        "modules to materialize."
                )
                assert_no_selected_delta(root_model)
                del sparse_modules_by_key
                _dynamic_destroy_engine(model)
                del optimizer
                del lr_scheduler
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                probe_result = _dynamic_run_dense_qkv_probe(
                    root_model,
                    train_module_dict["train_dataset"],
                    train_module_dict["data_collator"],
                    args,
                    ds_config,
                    device,
                    target_module_names,
                    target_layer_range,
                    refresh_index,
                )
                probe_metadata = {
                    "optimizer_step_count": int(probe_result.optimizer_step_count),
                    "sample_seed": int(probe_result.sample_seed),
                    "sample_indices": probe_result.sample_indices,
                    "local_microbatch_count": int(
                        probe_result.local_microbatch_count
                    ),
                    "learning_rate": float(args.ft_learning_rate),
                    "mean_local_loss": float(probe_result.mean_local_loss),
                    "weights_restored": True,
                }
                selected_channel_attention, fullspace_results, refresh_selection = (
                    run_fullspace_refresh_svd_selection(
                        root_model,
                        train_module_dict["train_dataset"],
                        train_module_dict["data_collator"],
                        args,
                        device,
                        probe_result.target_delta_svd,
                        target_layer_range,
                        total_params,
                        refresh_index,
                        phase_start_sparse_update,
                        phase_end_sparse_update,
                        probe_result.matrix_importance,
                        probe_result.optimizer_step_count,
                        probe_metadata,
                    )
                )
                _dynamic_record_selected_channels(
                    selection_history,
                    selected_channel_attention,
                    output_dir=args.output_dir,
                    selection_index=refresh_index,
                    event=f"refresh_{refresh_index:02d}",
                    sparse_update=sparse_update_count,
                    utility_mode=refresh_selection.utility_mode,
                    energy_beta=energy_beta,
                    global_rank=args.global_rank,
                )
                if swanlab_enabled:
                    swanlab_enabled = log_swanlab_metrics(
                        swanlab_enabled,
                        {
                            "selection/refresh/index": refresh_index,
                            "selection/refresh/is_gradient_free": 0,
                            "selection/refresh/dense_probe_steps": int(
                                probe_result.optimizer_step_count
                            ),
                            "selection/refresh/dense_probe_learning_rate": float(
                                args.ft_learning_rate
                            ),
                            "selection/refresh/energy_beta": energy_beta,
                            "selection/refresh/used_parameter_budget": int(
                                refresh_selection.used_parameter_budget
                            ),
                        } | _global_allocator_swanlab_metrics(refresh_selection),
                        current_micro_step,
                        args.global_rank,
                    )
                    swanlab_enabled = log_fullspace_selection_charts(
                        fullspace_results,
                        swanlab_module=swanlab,
                        enabled=swanlab_enabled,
                        step=current_micro_step,
                        global_rank=args.global_rank,
                        layer_range=target_layer_range,
                    )
                del probe_result
                model, optimizer, lr_scheduler, sparse_modules_by_key = enter_sparse_phase(
                    root_model,
                    selected_channel_attention,
                    refresh_selection,
                    refresh_gate=True,
                )
                refresh_cursor += 1
                model.train()
                _dynamic_barrier()

            current_micro_step += 1
            step_time = time.perf_counter() - step_start_time
            if measuring_benchmark_step:
                benchmark_measured_steps += 1
                benchmark_window_time += step_time
                benchmark_window_global_samples += (
                    local_batch_size * torch.distributed.get_world_size())
                benchmark_window_global_tokens += (
                    local_token_count * torch.distributed.get_world_size())
                if benchmark_measured_steps == benchmark_sparse_steps:
                    peak_memory = torch.tensor(
                        torch.cuda.max_memory_allocated(device), device=device,
                        dtype=torch.int64)
                    torch.distributed.all_reduce(
                        peak_memory, op=torch.distributed.ReduceOp.MAX)
                    if args.global_rank == 0:
                        metrics = get_throughput_metrics(
                            get_logging_model(model), args, benchmark_window_time,
                            benchmark_measured_steps,
                            benchmark_window_global_samples,
                            benchmark_window_global_tokens,
                        )
                        metrics.update({
                            "method": "ours_fullspace_global_dynamic_channel",
                            "measured_sparse_steps": benchmark_measured_steps,
                            "discarded_sparse_warmup_steps": benchmark_warmup_steps,
                            "peak_memory_allocated_gib": (
                                peak_memory.item() / (1024**3)),
                        })
                        print("BENCHMARK_RESULT " + json.dumps(metrics, sort_keys=True))
                    torch.distributed.barrier()
                    finish_swanlab(swanlab_enabled, args.global_rank)
                    return
            epoch_loss += task_loss_value
            training_loss_list.append(task_loss_value)
            log_loss_window.append(task_loss_value)
            log_window_time += step_time
            log_window_global_samples += local_batch_size * torch.distributed.get_world_size()
            log_window_global_tokens += local_token_count * torch.distributed.get_world_size()

            if swanlab_enabled and current_micro_step % args.tensorboard_log_interval == 0:
                swanlab_enabled, log_loss_window, log_window_time, log_window_global_samples, log_window_global_tokens = flush_swanlab_window(
                    swanlab_enabled,
                    model,
                    optimizer,
                    args,
                    current_micro_step,
                    log_loss_window,
                    log_window_time,
                    log_window_global_samples,
                    log_window_global_tokens,
                    task_loss_value,
                )
            if args.eval_step > 0 and current_micro_step % args.eval_step == 0:
                ppl, eval_loss = evaluation(model, eval_dataloader, device)
                eval_loss_list.append(eval_loss)
                ppl_list.append(ppl)
                if eval_loss < best_eval_loss:
                    best_eval_loss = eval_loss
                    final_saved_model_index = current_micro_step
                    if args.global_rank == 0:
                        with temporarily_merge_channel_deltas_for_save(
                            model, zero_delta_in_state_dict=True
                        ):
                            best_model_state_dict = {
                                key: value.detach().cpu().clone()
                                for key, value in model.module.state_dict().items()
                            }
                swanlab_enabled = log_swanlab_metrics(
                    swanlab_enabled,
                    {
                        "eval/loss": eval_loss,
                        "eval/perplexity": ppl,
                        "eval/best_loss": best_eval_loss,
                    },
                    current_micro_step,
                    args.global_rank,
                )
            if args.save_interval > 0 and current_micro_step % args.save_interval == 0:
                with temporarily_merge_channel_deltas_for_save(
                    model, zero_delta_in_state_dict=True
                ):
                    iteration_save_model(
                        model,
                        eval_dataloader,
                        device,
                        best_eval_loss,
                        current_micro_step,
                        tokenizer,
                        args,
                    )

        print_rank_0(
            f"Epoch {epoch + 1}/{args.num_ft_epochs}: mean training loss "
            f"{epoch_loss / max(1, len(train_dataloader)):.6f}",
            args.global_rank,
        )
        with temporarily_merge_channel_deltas_for_save(
            model, zero_delta_in_state_dict=True
        ):
            epoch_save_model(
                model,
                eval_dataloader,
                device,
                best_eval_loss,
                epoch + 1,
                tokenizer,
                args,
            )

    if refresh_cursor != len(refresh_schedule.refresh_steps):
        raise RuntimeError(
            "Training ended before every planned dynamic refresh occurred: "
            f"completed={refresh_cursor}, expected={len(refresh_schedule.refresh_steps)}."
        )
    with temporarily_merge_channel_deltas_for_save(model, zero_delta_in_state_dict=True):
        final_eval_save_model(
            model,
            eval_dataloader,
            device,
            best_eval_loss,
            final_saved_model_index,
            tokenizer,
            best_model_state_dict,
            args,
        )
    finish_swanlab(swanlab_enabled, args.global_rank)


if __name__ == "__main__":
    # parse_args source code example refer to DeepSpeed Example official website:
    # https://github.com/microsoft/DeepSpeedExamples/blob/cce62236a2c8f52d5548f310e64ee09ed2785416/applications/DeepSpeed-Chat/training/step2_reward_model_finetuning/main.py#L308
    def parse_args():
        parser = argparse.ArgumentParser()
        parser.add_argument('--data_path',
                            action='append',
                            type=str,
                            help='The path to your fine-tuning dataset',
                            required=True)

        parser.add_argument(
            "--model_name_or_path",
            type=str,
            help=
            "Path to pretrained model or model identifier from huggingface.co/models.",
            required=True,
        )
        parser.add_argument(
            "--per_device_ft_batch_size",
            type=int,
            default=16,
            help="BS for ft process",
        )
        parser.add_argument(
            "--per_device_eval_batch_size",
            type=int,
            default=16,
            help="BS for evaluation process",
        )
        parser.add_argument(
            "--max_seq_len",
            type=int,
            default=2048,
            help="The maximum sequence length.",
        )
        parser.add_argument(
            "--eval_set_ratio",
            type=int,
            default=120, # 20% by default.
            help="Ratio of the dataset to use as validation.",
        )
        parser.add_argument(
            "--eval_step",
            type=int,
            default=30,
            help="interval steps between evaluation",
        )
        parser.add_argument(
            "--ft_learning_rate",
            type=float,
            default=9.65e-6,
            help="learning rate for full fine-tuning",
        )
        parser.add_argument(
            "--ft_target_scope",
            type=str,
            default="qkv",
            choices=["full", "qkv"],
            help="Trainable parameter scope during warm-up.",
        )
        parser.add_argument("--w_decay",
                            type=float,
                            default=0.,
                            help="Weight decay")
        parser.add_argument("--num_ft_epochs",
                            type=int,
                            default=3,
                            help="Number of fine-tuning epochs")
        parser.add_argument(
            "--gradient_accumulation_steps",
            type=int,
            default=1,
            help="Number of minibatches before backward and optimizer update.",
        )
        parser.add_argument(
            "--lr_scheduler_type",
            type=SchedulerType,
            default="linear",
            help="learning rate scheduler type",
            choices=["linear", "cosine"],
        )
        parser.add_argument(
            "--lr_warmup_steps",
            type=int,
            default=0,
            help="Number of steps for the warmup in the lr scheduler.")
        parser.add_argument("--sparse_lr_warmup_steps",
                            type=int,
                            default=0,
                            help="Learning-rate warm-up for selected columns.")
        parser.add_argument("--full_ft_steps",
                            type=int,
                            default=float('inf'),
                            help="Number of optimizer updates before channel selection.")
        parser.add_argument(
            "--benchmark_sparse_steps",
            type=int,
            default=0,
            help=("Measure this many post-selection sparse optimizer steps and "
                  "exit; zero disables benchmark mode."),
        )
        parser.add_argument(
            "--benchmark_warmup_steps",
            type=int,
            default=10,
            help=("Post-selection sparse steps to discard before benchmark "
                  "measurement."),
        )
        parser.add_argument(
            "--benchmark_uniform_channel_selection",
            action="store_true",
            help=("Benchmark-only: bypass the SVD/calibration allocator and "
                  "install a deterministic equal-budget Q/K/V channel layout."),
        )
        parser.add_argument('--dtype',
                            type=str,
                            default='bf16',
                            choices=['fp16', 'bf16', 'fp32'],
                            help='fine-tuning data type')
        parser.add_argument("--output_dir",
                            type=str,
                            default=None,
                            help="Where to store the model.")
        parser.add_argument("--seed",
                            type=int,
                            default=1234,
                            help="Random seed")
        parser.add_argument("--local_rank",
                            type=int,
                            default=-1,
                            help="GPU id")

        parser.add_argument('--dropout',
                            type=float,
                            default=0.0,
                            help='set the dropout rate of the model')
        # deepspeed features
        parser.add_argument('--offload',
                            action='store_true',
                            help='zero offload or not')
        parser.add_argument(
            '--zero_stage',
            type=int,
            default=0,
            help='ZeRO optimization stage for Actor model (and clones).')

        ## Tokenizer

        ## Hector TODO: low precision, recommend on step2, may test in the future condense NN project.

        # ReCoFT channel selection.
        parser.add_argument(
            "--svd_energy_eta",
            type=float,
            default=0.9,
            help="Energy threshold for choosing truncated SVD rank."
        )
        parser.add_argument(
            "--svd_max_rank",
            type=int,
            default=128,
            help="Optional upper bound for truncated SVD rank."
        )
        parser.add_argument(
            "--svd_fullspace_global_utility",
            type=str,
            choices=["raw", "loss_aware"],
            default="loss_aware",
            help="Global utility: raw residual gain or loss-aware gradient alignment.",
        )
        parser.add_argument(
            "--svd_warmup_weight_mode",
            type=str,
            choices=["retain_warmup", "reset_qkv"],
            default="retain_warmup",
            help=(
                "Whether sparse training retains dense warm-up weights or "
                "restores all initial Q/K/V weights before conversion. "
                "reset_qkv requires --ft_target_scope qkv."
            ),
        )
        parser.add_argument(
            "--svd_fullspace_global_energy_beta",
            type=float,
            default=1.0,
            help=(
                "Energy-normalization exponent beta in [0, 1] for loss-aware "
                "global utility: I * delta / (cost * (0.5 * E + eps)^beta)."
            ),
        )
        parser.add_argument(
            "--svd_fullspace_global_compare_energy_beta",
            type=float,
            default=None,
            help=(
                "Optional second beta in [0, 1] for a paired global allocation "
                "over the same calibration cache. It must differ from the primary beta."
            ),
        )
        parser.add_argument(
            "--svd_fullspace_selection_only",
            action="store_true",
            help=(
                "Stop after warm-up, global SVD channel selection, artifact "
                "writing, and SwanLab selection charts."
            ),
        )
        parser.add_argument(
            "--dynamic_refresh_count",
            type=int,
            default=0,
            help=(
                "Number of non-destructive dense-Q/K/V-probe refreshes after "
                "the initial warm-up selection. Zero keeps the initial support."
            ),
        )
        parser.add_argument(
            "--dynamic_dense_probe_steps",
            type=int,
            default=50,
            help=(
                "Dense Q/K/V optimizer updates used only to measure each "
                "dynamic refresh target. Probe updates are restored before "
                "selection and never count as main training steps."
            ),
        )
        parser.add_argument(
            "--dynamic_refresh_lr_warmup_steps",
            type=int,
            default=50,
            help=(
                "Local zero-to-reference LR ramp after every refresh. This "
                "dynamic experiment requires 50 optimizer updates."
            ),
        )
        parser.add_argument(
            "--svd_fullspace_calibration_num_samples",
            type=int,
            default=32,
            help="Number of deterministic training examples used for full-space calibration.",
        )
        parser.add_argument(
            "--svd_fullspace_calibration_sampling",
            type=str,
            choices=["uniform", "balanced_tasks"],
            default="uniform",
            help=(
                "Calibration sample selection: uniform over training examples "
                "or equal quotas for every commonsense_170k task."
            ),
        )
        parser.add_argument(
            "--svd_fullspace_calibration_seed",
            type=int,
            default=None,
            help="Optional calibration sample seed; defaults to --seed.",
        )
        parser.add_argument(
            "--svd_fullspace_cache_dir",
            type=str,
            default=None,
            help="Directory for rank-local calibration activation caches.",
        )
        parser.add_argument(
            "--svd_fullspace_cache_dtype",
            type=str,
            choices=["native", "fp32", "fp16"],
            default="fp32",
            help="Activation cache precision. fp32 is the exact default; fp16 is approximate.",
        )
        parser.add_argument(
            "--svd_fullspace_cache_mode",
            type=str,
            choices=["disk", "memory"],
            default="disk",
            help="Store calibration activations as chunk files or in CPU memory.",
        )
        parser.add_argument(
            "--svd_fullspace_cache_chunk_tokens",
            type=int,
            default=4096,
            help="Maximum valid tokens per cached activation chunk.",
        )
        parser.add_argument(
            "--svd_fullspace_ridge_relative",
            type=float,
            default=1e-4,
            help="Ridge scale times mean full-space activation second moment.",
        )
        parser.add_argument(
            "--svd_fullspace_eps",
            type=float,
            default=1e-12,
            help="Numerical epsilon for full-space selection.",
        )
        parser.add_argument(
            "--svd_fullspace_variance_floor_relative",
            type=float,
            default=1e-10,
            help="Reject conditional variances below this scale times the layer mean diagonal.",
        )
        parser.add_argument(
            "--svd_fullspace_keep_cache",
            action="store_true",
            help="Keep rank-local calibration activation caches after selection.",
        )
        parser.add_argument(
            "--svd_target_layer_start",
            type=int,
            default=None,
            help=(
                "First transformer layer included in SVD channel selection. "
                "Default is 0, i.e. all transformer layers."
            ),
        )
        parser.add_argument(
            "--svd_target_layer_end",
            type=int,
            default=None,
            help=(
                "Exclusive end layer for SVD channel selection. "
                "Default is the final transformer layer."
            ),
        )
        parser.add_argument('--qk_scheduler',
                            action='store_true',
                            help='qk_different scheduler')

        # deepspeed features
        parser.add_argument(
            '--qk_lr_times',
            type=int,
            default=2,
            help=
            "Warm-up learning-rate multiplier for Q/K projection weights.",
        )

        # deepspeed features


        parser.add_argument(
            "--num_attention_channel",
            type=float,
            default=0.0084,
            help=
            "Fraction of total model parameters used as the global attention-channel budget",
        )

        parser.add_argument(
            "--sparse_learning_rate",
            type=float,
            default=5e-5,
            help=
            "Learning rate for the selected weight columns."
        )
        parser.add_argument(
            "--save_interval",
            type=int,
            default=-1,
            help=
            "Checkpoint interval in training updates; -1 disables interval saves."
        )
        parser.add_argument(
            "--enable_tensorboard",
            "--enable_swanlab",
            dest="enable_tensorboard",
            action="store_true",
            help="Backward-compatible flag: write training metrics to SwanLab.",
        )
        parser.add_argument(
            "--tensorboard_log_interval",
            type=int,
            default=10,
            help="How many training steps to aggregate before logging SwanLab scalars.",
        )
        parser.add_argument(
            "--experiment_name",
            type=str,
            default="default",
            help="Experiment name in SwanLab."
        )
        parser = deepspeed.add_config_arguments(parser)
        args = parser.parse_args()

        return args

    args = parse_args()
    dynamic_trainer(args)
