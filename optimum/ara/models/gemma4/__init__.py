# Copyright 2026 NXP
# SPDX-License-Identifier: Apache-2.0
"""Gemma4 model support for Ara."""

from transformers import AutoConfig, AutoModelForCausalLM

from .configuration_gemma4 import AraGemma4Config
from .modeling_gemma4 import AraGemma4ForCausalLM

AutoConfig.register("ara_gemma4", AraGemma4Config)
AutoModelForCausalLM.register(AraGemma4Config, AraGemma4ForCausalLM)

__all__ = ["AraGemma4Config", "AraGemma4ForCausalLM"]
