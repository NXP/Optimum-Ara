# Copyright 2026 NXP
# SPDX-License-Identifier: Apache-2.0
"""Gemma4 configuration class for Ara inference runtime."""

from ...configuration_utils import AraPretrainedConfig


class AraGemma4Config(AraPretrainedConfig):
    """Ara configuration class for Gemma4 causal language models."""

    model_type = "ara_gemma4"
    config_class = AraPretrainedConfig
    pass
