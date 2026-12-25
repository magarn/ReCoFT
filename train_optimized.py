#!/usr/bin/env python3
"""ReCoFT training with randomized SVD and incremental full-space selection."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def _option(argv, name, default=None):
    resolved = default
    for index, value in enumerate(argv):
        if value == name and index + 1 < len(argv):
            resolved = argv[index + 1]
        if value.startswith(name + "="):
            resolved = value.split("=", 1)[1]
    return resolved


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Additional arguments are forwarded to train.py. Use scripts/train.sh for a complete launch.",
    )
    parser.add_argument("--svd_method", choices=("exact", "randomized"), default="randomized")
    parser.add_argument("--selector_impl", choices=("standard", "incremental"), default="incremental")
    parser.add_argument("--svd_power_iterations", type=int, default=5)
    parser.add_argument("--svd_oversampling", type=int, default=16)
    parser.add_argument("--cpu_threads", type=int, default=8)
    parser.add_argument("--covariance_device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--attention_backend", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    options, remaining = parser.parse_known_args()
    if options.cpu_threads < 1:
        parser.error("--cpu_threads must be positive.")
    if options.svd_power_iterations < 0 or options.svd_oversampling < 0:
        parser.error("SVD iteration count and oversampling must be nonnegative.")
    if not _option(remaining, "--output_dir"):
        parser.error("--output_dir is required.")
    os.environ["RECOFT_ATTENTION_IMPLEMENTATION"] = options.attention_backend

    import torch
    from transformers import PreTrainedModel
    from recoft.runtime import install_selection_optimizations, load_training_entry

    torch.set_num_threads(options.cpu_threads)
    # Keep activation checkpointing controlled by this entry's explicit option.
    if not options.gradient_checkpointing:
        def checkpointing_disabled(self, *args, **kwargs):
            return None
        PreTrainedModel.gradient_checkpointing_enable = checkpointing_disabled

    module, main_code = load_training_entry(Path(__file__).with_name("train.py"))
    install_selection_optimizations(
        module, svd_method=options.svd_method, selector_impl=options.selector_impl,
        seed=int(_option(remaining, "--seed", "1234")),
        power_iterations=options.svd_power_iterations,
        oversampling=options.svd_oversampling,
        covariance_device=options.covariance_device,
    )
    original_create = module.create_hf_model

    def create_model(*args, **kwargs):
        model = original_create(*args, **kwargs)
        if options.gradient_checkpointing:
            module.make_model_gradient_checkpointing_compatible(model)
            model.gradient_checkpointing_enable()
        else:
            model.gradient_checkpointing_disable()
        model.config.use_cache = False
        return model

    module.create_hf_model = create_model
    output = Path(_option(remaining, "--output_dir"))
    configuration = {
        **vars(options), "seed": int(_option(remaining, "--seed", "1234")),
        "training_arguments": remaining,
    }
    # Distributed initialization belongs to the trainer, not module imports.
    rank = (torch.distributed.get_rank() if torch.distributed.is_initialized()
            else int(os.environ.get("RANK", "0")))
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / "selection_runtime.json").write_text(
            json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
        print("ReCoFT runtime: " + json.dumps(configuration), flush=True)
    sys.argv = [str(Path(__file__).resolve()), *remaining]
    exec(main_code, module.__dict__)


if __name__ == "__main__":
    main()
