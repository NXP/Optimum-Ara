# Copyright (c) 2025, Kinara, Inc. All rights reserved.
# Copyright 2025-2026 NXP
# SPDX-License-Identifier: Apache-2.0
"""Llama configuration class for Ara inference runtime."""

from ...configuration_utils import AraPretrainedConfig


class AraLlamaConfig(AraPretrainedConfig):
    """Ara configuration class for Llama causal language models."""

    model_type = "ara_llama"
    config_class = AraPretrainedConfig
    pass
