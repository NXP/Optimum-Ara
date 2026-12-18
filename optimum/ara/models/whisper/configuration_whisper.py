# Copyright (c) 2025, Kinara, Inc. All rights reserved.
# Copyright 2025-2026 NXP
# SPDX-License-Identifier: Apache-2.0
"""Whisper configuration class for Ara inference runtime."""

from ...configuration_utils import AraPretrainedConfig


class AraWhisperConfig(AraPretrainedConfig):
    """Ara configuration class for Whisper speech models."""

    model_type = "ara_whisper"
    config_class = AraPretrainedConfig
    pass
