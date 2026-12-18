# Copyright (c) 2025, Kinara, Inc. All rights reserved.
# Copyright 2025-2026 NXP
# SPDX-License-Identifier: Apache-2.0
"""Qwen configuration class for Ara inference runtime."""

from ...configuration_utils import AraPretrainedConfig


class AraQwenConfig(AraPretrainedConfig):
    """Ara configuration class for Qwen causal language models."""

    model_type = "ara_qwen"
    config_class = AraPretrainedConfig
    pass
