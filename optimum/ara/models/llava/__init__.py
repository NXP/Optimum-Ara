# Copyright (c) 2025, Kinara, Inc. All rights reserved.
# Copyright 2025-2026 NXP
# SPDX-License-Identifier: Apache-2.0
"""LLaVA model support for Ara."""

from transformers import AutoConfig, AutoModelForImageTextToText

from .configuration_llava import AraLlava, AraLlavaConfig
from .modeling_llava import AraLlavaForConditionalGeneration

AutoConfig.register("ara_llava", AraLlavaConfig)
AutoModelForImageTextToText.register(AraLlavaConfig, AraLlavaForConditionalGeneration)
__all__ = [
    "AraLlavaConfig",
    "AraLlavaForConditionalGeneration",
]
