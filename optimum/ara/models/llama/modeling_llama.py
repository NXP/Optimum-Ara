# Copyright (c) 2025, Kinara, Inc. All rights reserved.
# Copyright 2025-2026 NXP
# SPDX-License-Identifier: Apache-2.0
"""Llama model implementation for Ara inference runtime."""

from ...modeling_decoder import AraModelForCausalLM
from .configuration_llama import AraLlamaConfig


class AraLlamaForCausalLM(AraModelForCausalLM):
    """Ara Llama causal language model."""

    config_class = AraLlamaConfig
    pass
