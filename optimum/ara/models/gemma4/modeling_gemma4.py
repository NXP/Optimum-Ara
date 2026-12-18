# Copyright 2026 NXP
# SPDX-License-Identifier: Apache-2.0
"""Gemma4 model implementation for Ara inference runtime."""

from ...modeling_decoder import AraModelForCausalLM
from .configuration_gemma4 import AraGemma4Config


class AraGemma4ForCausalLM(AraModelForCausalLM):
    """Ara Gemma4 causal language model."""

    config_class = AraGemma4Config
    pass
