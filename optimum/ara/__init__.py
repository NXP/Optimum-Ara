# Copyright (c) 2025, Kinara, Inc. All rights reserved.
# Copyright 2025-2026 NXP
# SPDX-License-Identifier: Apache-2.0
"""Optimum ARA: package-level exports for the Ara model library."""

from .configuration_utils import AraPretrainedConfig
from .generation import CustomLogitsProcessor
from .generation.configuration_utils import AraGenerationConfig
from .modeling_base import AraModel, Event, Status
from .modeling_decoder import AraModelForCausalLM
from .modeling_seq2seq import AraModelForSpeechSeq2Seq
from .modeling_visual_language import AraModelForVisualCausalLM
from .models.llama import AraLlamaConfig, AraLlamaForCausalLM
from .models.llava import AraLlavaConfig, AraLlavaForConditionalGeneration
from .models.qwen import AraQwenConfig, AraQwenForCausalLM
from .models.gemma4 import AraGemma4Config, AraGemma4ForCausalLM
from .models.qwen2_5_vl import (
    AraQwen2_5_ImageForConditionalGeneration,
    AraQwen2_5_MultiModalForConditionalGeneration,
    AraQwen2_5_VLForConditionalGeneration,
    AraQwen2_5ImageConfig,
    AraQwen2_5MultiModalConfig,
    AraQwen2_5VLConfig,
    Qwen2_5_VLProcessor,
    QwenVLProcessor,
)
from .models.qwen3_vl import (
    AraQwen3ImageConfig,
    AraQwen3ImageForConditionalGeneration,
    AraQwen3MultiModalConfig,
    AraQwen3MultiModalForConditionalGeneration,
    AraQwen3VLConfig,
    AraQwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
)
from .models.whisper import AraModelForWhisper, AraWhisperConfig
from .utils.logger import setup_logger

setup_logger()

__all__ = [
    "AraGenerationConfig",
    "AraLlamaConfig",
    "AraLlamaForCausalLM",
    "AraLlavaConfig",
    "AraLlavaForConditionalGeneration",
    "AraModel",
    "AraModelForCausalLM",
    "AraModelForSpeechSeq2Seq",
    "AraModelForVisualCausalLM",
    "AraModelForWhisper",
    "AraPretrainedConfig",
    "AraQwen2_5ImageConfig",
    "AraQwen2_5MultiModalConfig",
    "AraQwen2_5VLConfig",
    "AraQwen2_5_ImageForConditionalGeneration",
    "AraQwen2_5_MultiModalForConditionalGeneration",
    "AraQwen2_5_VLForConditionalGeneration",
    "AraQwen3ImageConfig",
    "AraQwen3ImageForConditionalGeneration",
    "AraQwen3MultiModalConfig",
    "AraQwen3MultiModalForConditionalGeneration",
    "AraQwen3VLConfig",
    "AraQwen3VLForConditionalGeneration",
    "AraQwenConfig",
    "AraQwenForCausalLM",
    "AraWhisperConfig",
    "CustomLogitsProcessor",
    "Event",
    "Qwen2_5_VLProcessor",
    "Qwen3VLProcessor",
    "QwenVLProcessor",
    "Status",
]
