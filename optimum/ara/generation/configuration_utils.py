# Copyright (c) 2025, Kinara, Inc. All rights reserved.
# Copyright 2025-2026 NXP
# SPDX-License-Identifier: Apache-2.0
"""Generation configuration classes for Ara models, extending HuggingFace GenerationConfig."""

from transformers import PretrainedConfig
from optimum.ara import AraPretrainedConfig
from torch.cuda import temperature
import json
import os
import logging

from typing import Optional, Union
from pydantic import BaseModel, Field, model_validator
from transformers import GenerationConfig

from ..utils.constants import DEFAULT_GENERATION_CONFIG_NAME


class AraHostConfig(BaseModel):
    """
    Ara specific configuration for generation.
    ara_cfg = AraHostConfig(
        target_token_post_mcp=1,
        target_token_pre_mcp=1,
        target_prompt_post_mcp=1,
        target_prompt_pre_mcp=1,
    )
    """
    target_token_post_mcp: int = Field(1, ge=0, le=1)
    target_token_pre_mcp: int = Field(1, ge=0, le=1)
    target_prompt_post_mcp: int = Field(1, ge=0, le=1)
    target_prompt_pre_mcp: int = Field(1, ge=0, le=1)

class AraGenerationConfig(GenerationConfig):
    """
    Generation configuration for Ara models.
    This class extends the GenerationConfig to include Ara specific parameters.
    It contains the AraHostConfig which holds the MCP values for token and prompt generation.
    It can be initialized with default values or loaded from a pretrained model directory.

    Args:
        ara_cfg (AraHostConfig): The Ara-specific configuration.
        **kwargs: Additional keyword arguments for GenerationConfig.
    """

    def __init__(
        self,
        ara_cfg: AraHostConfig,
        **kwargs,
    ) -> None:
        copy_kwargs = kwargs
        super().__init__(**copy_kwargs)
        self.top_k = kwargs.pop("top_k", 1) or 1
        self.top_p = kwargs.pop("top_p", 0.0) or 0.0
        self.temperature = kwargs.pop("temperature", 0.0) or 0.0
        self.repetition_penalty = kwargs.pop("repetition_penalty", 1.0) or 1.0
        self.max_new_tokens = kwargs.pop("max_new_tokens", 0) or 0
        self.max_length = kwargs.pop("max_length", 0) or 0
        self.do_sample = kwargs.pop("do_sample", False) or False
        self.ara = ara_cfg

        if type(self.temperature) is not float:
            self.temperature = float(self.temperature)

        if type(self.top_p) is not float:
            self.top_p = float(self.top_p)

        if self.do_sample == False:
            logging.warning(f"do_sample is False, setting top_k=1, top_p=0.0 and temperature=0.0")
            self.top_k = 1
            self.top_p = 0.0
            self.temperature = 0.0
        else:
            if self.top_k <= 0:
                logging.warning(f"top_k should between [1, vocab_size]")
                logging.warning(f"Updating top_k to 1.")
                self.top_k = 1

            if self.top_p < 0.0 or self.top_p > 1.0:
                logging.warning("top_p out of range, supported range [0.0, 1.0]. 0.0 means disabled!")
                logging.warning(f"Updating top_p to 0.0.")
                self.top_p = 0.0

            if self.temperature <= 0.0:
                logging.warning("temperature should be > 0.0")
                logging.warning(f"Updating temperature to 1.")
                self.temperature = 1

            if self.temperature > 1.2:
                logging.warning("temperature recommended to be between 0.0 and 1.2")

    @classmethod
    def make_ara_config(
        cls,
        target_token_post_mcp: int = 0,
        target_token_pre_mcp: int = 0,
        target_prompt_post_mcp: int = 0,
        target_prompt_pre_mcp: int = 0,
    ) -> AraHostConfig:
        """
        Create an AraHostConfig instance with the specified MCP values.

        Args:
            target_token_post_mcp (int): MCP value for post-processing of next_token generation.
            target_token_pre_mcp (int): MCP value for token pre-processing of next_token generation.
            target_prompt_post_mcp (int): MCP value for prompt post-processing of first_token generation.
            target_prompt_pre_mcp (int): MCP value for prompt pre-processing of first_token generation.
        Setting any of these values to 0 will perform post/pre-processing on the host machine i.e cpu/server.
        Setting any of these values to 1 will perform post/pre-processing on the Ara devices.

        Returns:
            AraHostConfig: The created configuration.
        """
        return AraHostConfig(
            target_token_post_mcp=target_token_post_mcp,
            target_token_pre_mcp=target_token_pre_mcp,
            target_prompt_post_mcp=target_prompt_post_mcp,
            target_prompt_pre_mcp=target_prompt_pre_mcp,
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name: Union[str, os.PathLike],
        config_file_name: Optional[Union[str, os.PathLike]] = None,
        cache_dir: Optional[Union[str, os.PathLike]] = None,
        force_download: bool = False,
        local_files_only: bool = False,
        token: Optional[Union[str, bool]] = None,
        revision: str = "main",
        **kwargs,
    ) -> "AraGenerationConfig":
        """
        Load an AraGenerationConfig from a pretrained model directory or file.

        Args:
            pretrained_model_name (Union[str, os.PathLike]): Path to the model directory or file.
            config_file_name (Optional[Union[str, os.PathLike]]): Name of the config file to load. Defaults to None.
            cache_dir (Optional[Union[str, os.PathLike]]): Cache directory for downloaded files. Defaults to None.
            force_download (bool): Whether to force a re-download. Defaults to False.
            local_files_only (bool): Whether to only use local files. Defaults to False.
            token (Optional[Union[str, bool]]): Token to use for authentication. Defaults to None.
            revision (str): The model revision to load. Defaults to "main".
            **kwargs: Additional keyword arguments.

        Returns:
            AraGenerationConfig: The loaded configuration.
        """
        if os.path.exists(pretrained_model_name):
            json_file = (
                pretrained_model_name
                if os.path.isfile(pretrained_model_name)
                else os.path.join(
                    pretrained_model_name, config_file_name if config_file_name else DEFAULT_GENERATION_CONFIG_NAME
                )
            )
            return cls.from_json_file(json_file, **kwargs)
        else:
            temp = {
                "config_file_name":config_file_name,
                "cache_dir":cache_dir,
                "force_download":force_download,
                "local_files_only":local_files_only,
                "token":token,
                "revision":revision
            }
            ara_cfg = cls.make_ara_config()
            return cls(ara_cfg=ara_cfg, **temp)

    def to_json_string(self, use_diff: bool = False, ignore_metadata: bool = False) -> str:
        """
        Serialize the configuration to a JSON-formatted string.

        Args:
            use_diff (bool): Whether to use diff dict.
            ignore_metadata (bool): Whether to ignore metadata.

        Returns:
            str: The JSON string representation.
        """
        combined_dict = self.to_diff_dict()
        combined_dict.update({"ara": self.ara.model_dump()})
        return json.dumps(combined_dict, indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json_file(
        cls, json_file: Union[str, os.PathLike], **kwargs
    ) -> "AraGenerationConfig":
        """
        Load an AraGenerationConfig from a JSON file.

        Args:
            json_file (Union[str, os.PathLike]): Path to the JSON file.
            **kwargs: Additional keyword arguments.

        Returns:
            AraGenerationConfig: The loaded configuration.
        """
        if os.path.isdir(json_file):
            json_file = os.path.join(json_file, DEFAULT_GENERATION_CONFIG_NAME)
        if not os.path.exists(json_file):
            logging.warning(f"Failed to find f{json_file}, Initializing default generation_config!")
            ara_cfg = cls.make_ara_config()
            return cls(ara_cfg=ara_cfg)
        config_dict = cls._dict_from_json_file(json_file)
        merged_kwargs = config_dict | kwargs
        ara_dict = config_dict.pop("ara", {})
        ara_cfg = cls.make_ara_config(**ara_dict)
        return cls(ara_cfg=ara_cfg, **merged_kwargs)

    @classmethod
    def from_model_config(
        cls, model_config: Union[PretrainedConfig, AraPretrainedConfig], **kwargs
    ) -> "AraGenerationConfig":
        """
        Create an AraGenerationConfig from a model configuration.

        Args:
            model_config (Union[PretrainedConfig, AraPretrainedConfig]): The model configuration.
            **kwargs: Additional keyword arguments.

        Returns:
            AraGenerationConfig: The created configuration.
        """
        gen_cfg = model_config.to_dict()
        
        ara_kwargs = {
            k: kwargs[k] for k in list(AraHostConfig.model_fields.keys()) if k in kwargs
        }
        ara_cfg = cls.make_ara_config(**ara_kwargs)
        return cls(ara_cfg=ara_cfg, **gen_cfg)
