# Copyright (c) 2025, Kinara, Inc. All rights reserved.
# Copyright 2025-2026 NXP
# SPDX-License-Identifier: Apache-2.0
"""Base model classes for Ara inference, embedding loading, and device mapping."""

from transformers.utils import ModelOutput
from copy import deepcopy
import logging
from abc import ABC
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any, cast, Callable
import time
import os
import threading

import numpy as np
import torch
import torch as t
import ctypes as c
from enum import Enum

from huggingface_hub import hf_hub_download

import transformers
from transformers import AutoConfig, AutoModel, GenerationConfig, PretrainedConfig, PreTrainedModel as HFPreTrainedModel
from transformers.generation import GenerationMixin
from .api.core import Core

from .configuration_utils import AraConfig, AraPretrainedConfig, InterfaceType
from .generation.configuration_utils import AraGenerationConfig, AraHostConfig
from .utils.constants import (
    DVM_DDR_BASE_ADDR,
    ADDITION_SPACE_REQUIRED_TO_LOAD_MODEL,
    DEFAULT_CONFIG_NAME,
    DEFAULT_GENERATION_CONFIG_NAME,
)
from .utils.file_utils import find_files_matching_pattern
from .utils.utils import QEmbedding, human_readable_size


np.set_printoptions(threshold=5000)

class Status(Enum):
    """Generation status states."""

    IDLE = 0
    RUNNING = 1


class Event(Enum):
    """Generation lifecycle events."""

    START = 0
    STOP = 1


class PreTrainedModel(ABC):
    """Abstract base class for Ara models, used for HuggingFace pipeline compatibility."""
    pass


class AraModel(PreTrainedModel):
    """Base class for all Ara models.

    Manages session, endpoint, embedding loading, and device mapping.
    Extend for specific model types (e.g., AraModelForCausalLM).

    Attributes:
        model_type: The model type identifier string.
        auto_model_class: The AutoModel class used for automatic
            configuration resolution.
        config_class (type[AraPretrainedConfig]): The config class used
            for automatic configuration resolution.
        use_merged (bool): Whether the model uses a merged DVM.
        use_fp16 (bool): Whether the model uses FP16.

    Args:
        model_path (Union[Path, str]): Path to the model file.
        config (AraPretrainedConfig): Model configuration.
        generation_config (AraGenerationConfig): Generation configuration.
        preprocessors (Optional[List]): List of preprocessors to apply.
    """

    model_type = "ara_model"
    auto_model_class = AutoModel
    config_class: type[AraPretrainedConfig] = AraPretrainedConfig
    use_merged: bool = False
    use_fp16: bool = False
    _token_generation_time: float = 0.0
    _num_input_tokens: Optional[torch.Tensor] = None
    _ttft: float = 0.0
    _generated_tokens_count: int = 0
    _stop_event: threading.Event
    _status_lock: threading.Lock
    _generation_status: Status = Status.IDLE

    def __init__(
        self,
        model_path: Union[Path, str],
        config: "AraPretrainedConfig",
        generation_config: "AraGenerationConfig",
        preprocessors: Optional[List] = None,
    ):
        super().__init__()
        self._token_generation_time = 0
        self._num_input_tokens: torch.Tensor = torch.tensor(0)		
        self._ttft = 0
        self._generated_tokens_count = 0
        self._stop_event = threading.Event()
        self._status_lock = threading.Lock()
        # Don't try to set this variable manually outside __init__, use process_event() instead.
        self._generation_status = Status.IDLE
        self.core = Core(model_path, config.ara, config.model_type)
        self.config = config
        self.generation_config = generation_config
        self.preprocessors = preprocessors
        self.device = "cpu"
        self.embedding: Optional[QEmbedding] = None
        self.embedding_scales: Optional[QEmbedding] = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate to forward for model inference."""
        return self.forward(*args, **kwargs)

    def forward(self,
        input_ids: Optional[np.ndarray] = None,
        input_embeds: Optional[np.ndarray] = None,
        **kwargs
    ) -> ModelOutput:
        """Subclasses must override. Base implementation is not callable."""
        raise NotImplementedError("AraModel.forward must be overridden by subclass")

    def __del__(self):
        """Clean up the underlying Core SDK session."""
        core = getattr(self, "core", None)
        if core is not None:
            core.__del__()

    @classmethod
    def download_model(
        cls,
        pretrained_model_name_or_path: str,
        config: Optional["AraPretrainedConfig"] = None,
        revision: str = "main"
    ) -> Optional[Path]:
        """Download a .dvm model file from the Hugging Face Hub.

        Args:
            pretrained_model_name_or_path (str): Hugging Face model ID
                (must start with nxp/).
            config (Optional["AraPretrainedConfig"]): Optional model
                configuration for deriving local directory.
            revision (str): Model revision to download.

        Returns:
            Optional[Path]: Path to the downloaded .dvm file, or
                None if model ID is invalid.
        """
        if not pretrained_model_name_or_path.startswith("nxp/"):
            logging.warning(f"Use nxp hf hub model id to dowload from HF Hub!")
            return None

        local_dir = None
        if config and "ara" in config:
            if str(config.ara.dvm_path).endswith(".dvm"):
                local_dir = (config.ara.dvm_path).rsplit("/",1)[0]

        if local_dir is None:
            # remove NXP/ and - Ara240
            model_name = pretrained_model_name_or_path.split("/", 1)
            model_name = model_name[1]
            model_name = model_name.rsplit("-",1)
            model_name = model_name[0]
            local_dir = "/usr/share/llm/" + model_name

        model_dvm_path = hf_hub_download(
            repo_id=pretrained_model_name_or_path,
            filename="model.dvm",
            local_dir=local_dir,
            revision=revision
        )
        logging.info(f"Weights saved to: {model_dvm_path}")
        return Path(model_dvm_path)


    @classmethod
    def _get_llm_dvm_path(
        cls,
        pretrained_model_name_or_path: Union[str, Path, os.PathLike],
        config: Optional["AraPretrainedConfig"] = None,
        file_name: Optional[str] = None,
        subfolder: str = "",
        revision: str = "main",
    ) -> Path:
        """Locate or download the LLM DVM file.

        Args:
            pretrained_model_name_or_path (Union[str, Path, os.PathLike]): Path
                or Hugging Face model ID.
            config (Optional["AraPretrainedConfig"]): Optional model
                configuration containing dvm_path.
            file_name (Optional[str]): Direct path to a .dvm file.
            subfolder (str): Subfolder within the model directory.
            revision (str): Model revision for Hugging Face downloads.

        Returns:
            Path: Resolved Path to the .dvm file.

        Raises:
            FileNotFoundError: If no DVM file can be located or downloaded.
        """
        dvm_file = None
        if file_name:
            if os.path.exists(file_name) and file_name.endswith(".dvm"):
                dvm_file = Path(file_name)
            else:
                logging.warning("file_name provided should be path to *.dvm file")

        if dvm_file is None and config:
            if "ara" in config:
                if os.path.exists(config.ara.dvm_path) and str(
                    config.ara.dvm_path
                ).endswith(".dvm"):
                    dvm_file = Path(config.ara.dvm_path)
                else:
                    logging.warning(
                        f"incorrect dvm file path in config : {config.ara.dvm_path}"
                    )
                    logging.warning("dvm_path should be a path to *.dvm file")
            else:
                logging.warning("'ara' is not present in config object")

        if dvm_file is None and os.path.exists(pretrained_model_name_or_path):
            if str(pretrained_model_name_or_path).endswith(".dvm"):
                dvm_file = Path(pretrained_model_name_or_path)
            else:
                # If it's a directory, search for .dvm files (legacy behavior)
                logging.info(
                    f"Searching for DVM file in Dir : {pretrained_model_name_or_path}"
                )
                dvm_files = find_files_matching_pattern(
                    str(pretrained_model_name_or_path),
                    pattern=r".*\.dvm",
                    glob_pattern="**/*.dvm",
                    subfolder=subfolder,
                )
                if len(dvm_files) > 1:
                    logging.warning(
                        f"Found more than one DVM file in Dir : {pretrained_model_name_or_path}"
                    )
                if len(dvm_files) < 1:
                    logging.warning(
                        f"Warn: Didn't found any DVM file in Dir : {pretrained_model_name_or_path}"
                    )
                if len(dvm_files) == 1:
                    dvm_file = dvm_files[0]

        if dvm_file is None and type(pretrained_model_name_or_path) == str:
            dvm_file = cls.download_model(pretrained_model_name_or_path, config, revision)

        if dvm_file is None:
            raise FileNotFoundError(
                f"Could not find any DVM model file here {pretrained_model_name_or_path}"
            )
        else:
            logging.info(f"Found dvm_file, {dvm_file}")

        dvm_file = dvm_file.resolve()
        return dvm_file

    @classmethod
    def _get_config(
        cls,
        pretrained_model_name_or_path: Union[str, Path, os.PathLike],
        config: Optional["AraPretrainedConfig"] = None,
    ) -> Union["PretrainedConfig", "AraPretrainedConfig"]:
        """Load or create a model configuration.

        Args:
            pretrained_model_name_or_path (Union[str, Path, os.PathLike]): Path
                to model directory or file.
            config (Optional["AraPretrainedConfig"]): Pre-loaded configuration.
                If provided, returned as-is.

        Returns:
            Union[PretrainedConfig, AraPretrainedConfig]: A model
                configuration instance.
        """
        if config:
            return config

        model_path = Path(pretrained_model_name_or_path)

        if model_path.is_file():
            return AutoConfig.from_pretrained(model_path)

        if model_path.is_dir():
            config_path = model_path / DEFAULT_CONFIG_NAME
            if config_path.exists():
                return AutoConfig.from_pretrained(config_path)
            logging.warning(
                f"Failed to find {DEFAULT_CONFIG_NAME} file in provided directory path, {pretrained_model_name_or_path}"
            )
        else:
            logging.warning(
                f"Failed to load config, provided str is not a directory path, {pretrained_model_name_or_path}"
            )

        # Note: Following code can return a config object which is not of type AraPretrainedConfig which can cause other issues.
        # thats why disabling following code for now.
        # try:
        #     if not model_path.exists():
        #         logging.info(
        #             f"Try downloading {DEFAULT_CONFIG_NAME} from hugging_face hub for model_id, {pretrained_model_name_or_path}"
        #         )
        #         return AutoConfig.from_pretrained(pretrained_model_name_or_path)  # pyrefly: ignore=bad-override
        # except OSError as e:
        #     logging.warning(
        #         f"Failed to load config due to OS error: {e}. Creating default config."
        #     )

        logging.info("create default config object")
        cfg_cls = cls.config_class
        return cfg_cls(ara=cfg_cls.make_ara_config())


    @classmethod
    def _get_generation_config(
        cls,
        pretrained_model_name_or_path: Union[str, Path, os.PathLike],
        model_config: "AraPretrainedConfig",
        config: Optional["AraGenerationConfig"] = None,
    ) -> "AraGenerationConfig":
        """Load or create a generation configuration.

        Args:
            pretrained_model_name_or_path (Union[str, Path, os.PathLike]): Path
                to model directory or Hugging Face ID.
            model_config (AraPretrainedConfig): Model configuration for
                deriving defaults.
            config (Optional["AraGenerationConfig"]): Pre-loaded generation
                config. If provided, returned as-is.

        Returns:
            AraGenerationConfig: AraGenerationConfig instance.
        """
        if config:
            return config

        model_path = Path(pretrained_model_name_or_path)
        logging.debug(f"Reading generation config from following path {model_path=}")

        if model_path.is_file() and model_path.suffix == ".json":
            return AraGenerationConfig.from_pretrained(model_path)

        if model_path.is_dir():
            config_path = model_path / DEFAULT_GENERATION_CONFIG_NAME
            if config_path.exists():
                return AraGenerationConfig.from_pretrained(config_path)
            logging.warning(
                f"Failed to find {DEFAULT_GENERATION_CONFIG_NAME} file in provided "
                f"directory path, {pretrained_model_name_or_path}"
            )
        else:
            logging.warning(
                f"Failed to load config, provided str is not a directory path, "
                f"{pretrained_model_name_or_path}"
            )

        try:
            if not model_path.exists():
                logging.info(
                    f"Try downloading {DEFAULT_GENERATION_CONFIG_NAME} "
                    f"from hugging_face hub for model_id, "
                    f"{pretrained_model_name_or_path}"
                )
                return AraGenerationConfig.from_pretrained(
                    pretrained_model_name_or_path
                )
        except OSError as e:
            logging.warning(
                f"Failed to load config due to OS error: {e}. Creating default config."
            )

        logging.info("Creating default generation config object from model config")
        return AraGenerationConfig.from_model_config(model_config)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, Path, os.PathLike],
        config: Optional[Union["PretrainedConfig", AraPretrainedConfig]] = None,
        *args,
        **kwargs,
    ) -> "AraModel":
        """Load a model from a pretrained checkpoint.

        Args:
            pretrained_model_name_or_path (Union[str, Path, os.PathLike]): Path
                to model directory or Hugging Face ID.
            config (Optional[Union["PretrainedConfig", AraPretrainedConfig]]):
                Pre-loaded configuration.
            *args: Additional positional arguments for subclasses.
            **kwargs: Additional keyword arguments for subclasses.

        Returns:
            AraModel: Loaded model instance.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        raise NotImplementedError

    def _prepare_output_buffer(self, model, output_shape: Tuple[int], output_name: str):
        """Prepare the output buffer for inference. Subclasses must override."""
        raise NotImplementedError

    def _output_shape_inference(
        self, axis_name: Union[str, int], dimensions: Dict[str, int]
    ) -> Union[str, int]:
        """Infer output shape from axis name and dimensions. Subclasses must override."""
        raise NotImplementedError

    def can_generate(self) -> bool:
        """Return whether this model supports sequence generation."""
        return isinstance(self, GenerationMixin)

    @property
    def generation_status(self) -> str:
        """Return the current generation status. Thread-safe."""
        with self._status_lock:
            return self._generation_status.name

    # @generation_status.setter
    # def generation_status(self, value: Status) -> None:
    #     """Direct setter — use _try_set_status for conditional transitions."""
    #     with self._status_lock:
    #         self._generation_status = value

    def _process_event(self, event: Event) -> bool:
        """Atomically transition generation status based on the given event.

        Prevents TOCTOU races on status transitions.

        Args:
            event (Event): The event triggering the transition (START or STOP).

        Returns:
            bool: True if the status changed, False otherwise.
        """
        state_changed = False
        with self._status_lock:
            if event == Event.START:
                if self._generation_status == Status.IDLE:
                    self._generation_status = Status.RUNNING
                    state_changed = True
                elif self._generation_status == Status.RUNNING:
                    logging.warning("generation is already running but got Event.START!")
            elif event == Event.STOP:
                if self._generation_status == Status.RUNNING:
                    self._generation_status = Status.IDLE
                    state_changed = True
                elif self._generation_status == Status.IDLE:
                    logging.warning("generation is already Idle but got Event.STOP!")
            else:
                logging.warning(f"Unknown Event: {event.name}!")
            return state_changed

    def stop(self) -> None:
        """Signal the active generate() loop to stop early.

        Thread-safe. Only one thread must call generate() at a time.

        Calling stop() after generate() has finished is safe and has no effect.
        """
        self._stop_event.set()
        # Only move to 'stopped' if generation is still in progress.
        # This prevents overwriting 'completed' when stop() is called late.
        # self._process_event(Event.STOP)

    def display_perf_statistics(self):
        """Print performance statistics including token rate, TTFT, and temperature."""
        token_rate = 0
        if self._num_input_tokens is None:
            num_tokens = 0
        elif isinstance(self._num_input_tokens, torch.Tensor):
            num_tokens = self._num_input_tokens.numel()  # total elements
        else:
            num_tokens = self._num_input_tokens.size  # numpy array

        if self._token_generation_time > 0 and self._generated_tokens_count > 0:
            token_rate = (
                self._generated_tokens_count - 1
            ) / self._token_generation_time

        vit_time = getattr(self, "_vision_inference_time", 0)
        prefill_time = getattr(self, "_prefill_time", 0)
        print("############### Performance Statistics #################")
        if hasattr(self, "_vision_inference_time") and self._vision_inference_time is not None:
            print("Vision Inference Time (ViT)    :", str(round(vit_time, 2)) + " sec ")
        if prefill_time:
            print("Prefill time                   :", str(round(prefill_time, 2)) + " sec")
            if prefill_time > 0:
                prefill_rate = round(num_tokens/prefill_time, 2)
            else:
                prefill_rate = 0.0
            print("Prefill rate                   :",str(prefill_rate) + " tokens/sec")
        print("Time to first token (TTFT)     :", str(round(self._ttft, 2)) + " sec")
        print("Generation time (without TTFT) :",str(round(self._token_generation_time, 2)) + " sec",)
        print("Number of input tokens         :",str(round(num_tokens,2)) + " tokens",)
        print("Number of tokens generated     :",str(round(self._generated_tokens_count, 2)) + " tokens",)
        print("Token Rate                     :",str(round(token_rate, 2)) + " tokens/sec",)
        print("Temperature                    :",str(round(self.core.get_device_temperature(), 2)) + " °C",)
        print("\n")

    def _prepare_generation_config( # type: ignore
        self,
        generation_config: Optional[
            Union[GenerationConfig, AraGenerationConfig]
        ] = None,
        use_model_defaults: Optional[bool] = None,
        **kwargs,
    ) -> Tuple[AraGenerationConfig, Dict[str, Any]]:
        """Merge user-provided generation parameters into a generation config.

        Args:
            generation_config (Optional[Union[GenerationConfig, AraGenerationConfig]]):
                User-provided generation config. Falls back to model defaults.
            use_model_defaults (Optional[bool]): Whether to use model defaults.
            **kwargs: Additional generation parameters to override.

        Returns:
            Tuple[AraGenerationConfig, Dict[str, Any]]: Tuple of
                (AraGenerationConfig, remaining unused kwargs).
        """
        # Ensure we always have a concrete AraGenerationConfig instance to return.
        if generation_config is None:
            gen_config = self.generation_config
        else:
            if isinstance(generation_config, AraGenerationConfig):
                gen_config = deepcopy(generation_config)
            else:
                # If it's a base GenerationConfig, wrap it into AraGenerationConfig
                gen_config = AraGenerationConfig.from_model_config(self.config)
                for key, value in generation_config.to_dict().items():
                    if hasattr(gen_config, key):
                        setattr(gen_config, key, value)
            
        for key, value in kwargs.items():
            if key in AraHostConfig.model_fields.keys():
                setattr(gen_config.ara, key, value)
            elif hasattr(gen_config, key):
                setattr(gen_config, key, value)
        return gen_config, kwargs

    def prepare_past_key_values(
        self,
        input_ids: np.ndarray,
        past_key_values: Union[None, tuple[tuple[np.ndarray]]],
        use_torch: bool = False,
    ):
        """Prepare past key/value cache structures for generation.

        Args:
            input_ids (np.ndarray): Input token IDs shaped (batch, seq_len).
            past_key_values (Union[None, tuple[tuple[np.ndarray]]]): Existing
                past key/value tensors or None.
            use_torch (bool): If True, prefer torch tensors; otherwise use NumPy.
        """
        pass

    def _handle_device_map(
        self,
        model_path: Union[str, Path],
        device_map: Optional[Union[str, dict[str, Union[int, str, torch.device]], int, torch.device]],
        max_memory: Optional[dict],
        vision_model: bool = False,
    ) -> list[int]:
        """Resolve device_map to a list of endpoint IDs for model loading.

        Args:
            model_path (Union[str, Path]): Path to the model file for size checks.
            device_map (Optional[Union[str, dict[str, Union[int, str, torch.device]], int, torch.device]]):
                None uses "auto". "auto" checks endpoints for free DRAM.
                An int or "ara:<int>" loads on that endpoint. A list is
                used for MCS models.
            max_memory (Optional[dict]): Reserved for future per-endpoint
                memory limits.
            vision_model (bool): If True, skips LLM-specific shard detection.

        Returns:
            list[int]: List of endpoint IDs to load the model on.
        """
        logging.debug(f"_handle_device_map called with device_map : {device_map}")
        endpoint = None
        if device_map is None:
            device_map = "auto"

        # device_map dict, torch.device for layer level control not supported
        if type(device_map) in [None, torch.device]:
            logging.warning(f"device map : {device_map} , not supported")
            device_map = "auto"
            logging.debug(f"Update device map is : {device_map}")
        
        if type(device_map) in [dict]:
            # pyrefly: ignore [bad-assignment, missing-attribute]
            device_map = list(dict.fromkeys(device_map.values()))
        
        # Handle device_map = "", "0", "cuda" etc
        if type(device_map) is str and device_map != "auto":
            if "ara:" not in device_map:
                logging.warning(f"device map : {device_map} , not supported. Using auto")
                device_map = "auto"
                logging.debug(f"Update device map is : {device_map}")
            elif "ara:" == device_map:
                device_map = "auto"

        # Convert "ara:<int>" to <int>
        if type(device_map) is str:
            if "ara:" in device_map:
                device_map = int(device_map.split(':')[1])
                logging.debug(f"Update device map is : {device_map}, type : {type(device_map)}")
        
        # model dvm size in bytes
        model_size_in_bytes = os.path.getsize(model_path)
        dram_stats = self.core.get_endpoint_dram_stats()
        ep_list = self.core.get_endpoint_list()

        if vision_model == False:
            # load llm params from model.dvm
            self.core.model_get_parameters_from_file(str(model_path))
            no_of_shards = self.core.get_num_shards()
        else:
            no_of_shards = 1

        if no_of_shards > len(ep_list):
            logging.error(f"Shards {no_of_shards} are more then availble endpoints {len(ep_list)}")
            assert no_of_shards > len(ep_list)
 
        # Handle device map = "auto"
        if device_map == "auto":
            if dram_stats is None:
                logging.warning("Failed to get DRAM stats for Endpoint, Using default Endpoint 0")
                endpoint = [i for i in range(0, no_of_shards)]
            else:
                total_memory_required = model_size_in_bytes//no_of_shards + ADDITION_SPACE_REQUIRED_TO_LOAD_MODEL
                logging.info(f"Model size: {human_readable_size(model_size_in_bytes)}, Additional required memory: {human_readable_size(ADDITION_SPACE_REQUIRED_TO_LOAD_MODEL)}")
                logging.info(f"Total size required for Model: {human_readable_size(total_memory_required)}")
                endpoint = []
                for index in range(len(dram_stats)):
                    logging.info(f"Endpoint : {index} has free space : {human_readable_size(dram_stats[index].ep_total_free_size)}")
                    if dram_stats[index].ep_total_free_size > total_memory_required:
                        endpoint.append(index)
                    if len(endpoint) == no_of_shards:
                        break
                if no_of_shards == 1 and len(endpoint) <  no_of_shards:
                    logging.error("No Available Endpoint has enough free space.")
                elif no_of_shards > 1 and len(endpoint) <  no_of_shards:
                    logging.error(f"Only {len(endpoint)} Endpoints has enough free space. Required {no_of_shards}!")


        # Handle device map of type int
        if type(device_map) is int:
            if device_map < 0:
                logging.warning(f"device specified : {device_map} , not available")
                device_map = 0
            if device_map >= len(ep_list):
                logging.warning(f"provided device_map {device_map} is not supported, max device_map supported is upto {len(ep_list)-1}")
                logging.warning("setting device_map to default 0")
                device_map = 0
            if dram_stats is None:
                logging.warning("Failed to get DRAM stats for Endpoint")
                endpoint = device_map
            else:
                total_memory_required = model_size_in_bytes + ADDITION_SPACE_REQUIRED_TO_LOAD_MODEL
                logging.info(f"Model size: {human_readable_size(model_size_in_bytes)}, Additional required memory: {human_readable_size(ADDITION_SPACE_REQUIRED_TO_LOAD_MODEL)}")
                logging.info(f"Total size required for Model: {human_readable_size(total_memory_required)}")
                if device_map < len(dram_stats):
                    logging.info(f"Endpoint : {device_map} has free space : {human_readable_size(dram_stats[device_map].ep_total_free_size)}")
                    if dram_stats[device_map].ep_total_free_size > total_memory_required:
                        endpoint = device_map
                    else:
                        logging.warning(f"Provided Endpoint:{device_map} Don't have enough free space.")
                else:
                    logging.warning(f"provided device_map {device_map} is not supported, max device_map supported is upto {len(dram_stats)-1}")

        if type(device_map) is list:
            if len(device_map) > len(ep_list):
                logging.error(f" provided endpoint count {len(device_map)} is more then endpoints available {len(ep_list)}")
                assert len(device_map) <= len(ep_list)
            
            for ep_id in device_map:
                if ep_id >= len(ep_list) or ep_id < 0:
                    logging.error(f"provided endpoint {ep_id} does exist!")
                    assert ep_id < len(ep_list)
            
            if dram_stats is None:
                endpoint = device_map
            else:
                total_memory_required = model_size_in_bytes//no_of_shards + ADDITION_SPACE_REQUIRED_TO_LOAD_MODEL
                logging.info(f"Model size: {human_readable_size(model_size_in_bytes)}, Additional required memory: {human_readable_size(ADDITION_SPACE_REQUIRED_TO_LOAD_MODEL)}")
                logging.info(f"Total size required for Model: {human_readable_size(total_memory_required)}")
                for ep in device_map:
                    if ep < len(dram_stats):
                        logging.info(f"Endpoint : {ep} has free space : {human_readable_size(dram_stats[ep].ep_total_free_size)}")
                        if dram_stats[ep].ep_total_free_size <= total_memory_required:
                            logging.error(f"Provided Endpoint:{ep} Don't have enough free space.")
                            assert dram_stats[ep].ep_total_free_size > total_memory_required
                endpoint = device_map

        assert endpoint is not None

        endpoint_list = endpoint
        if type(endpoint_list) is int:
            endpoint_list = [endpoint_list]
        elif type(endpoint_list) is list:
            endpoint_list = endpoint_list
        
        # pyrefly: ignore [bad-argument-type]
        assert len(endpoint_list) == no_of_shards

        # pyrefly: ignore [bad-return]
        return endpoint_list

    def load_model(
        self,
        path: Union[str, Path],
        device_map: Optional[Union[str, dict[str, Union[int, str, torch.device]], int, torch.device]],
        max_memory: Optional[dict]
    ) :
        """Instantiate an Ara inference session and load a model from a .dvm file.

        Args:
            path (Union[str, Path]): Path to the .dvm model file.
            device_map (Optional[Union[str, dict[str, Union[int, str, torch.device]], int, torch.device]]):
                Endpoint assignment strategy (auto, int, or list).
            max_memory (Optional[dict]): Reserved for per-endpoint memory limits.
        """
        endpoint_list: list[int] = self._handle_device_map(path, device_map, max_memory)
        self.core.load_model(path, endpoint_list)

        self.core.get_endpoint_dram_stats()
        

    def to(self, device: Union[str, int, torch.device]) -> "AraModel":
        """Bypass device-setting in HuggingFace pipelines.

        Args:
            device (Union[str, int, torch.device]): Device identifier (ignored).

        Returns:
            AraModel: Self, unchanged.
        """
        return self

    def _load_embedding_table(self, dvm_path: Union[str, Path]):
        """Load the quantized embedding table and scales from a DVM file.

        Args:
            dvm_path (Union[str, Path]): Path to the .dvm file.

        Raises:
            RuntimeError: If the DVM file path is missing or data cannot be read.
        """
        # Get the DVM file path from config
        if not dvm_path:
            raise RuntimeError("DVM file path not found in config")


        # Create embedding table
        # cls.embedding = t.nn.Embedding(
        #     llm_params['vocab_size'], llm_params['embedding_size']
        # )

        # Load embedding data from DVM file (counterpart to C++ load_embedding_lookup_from_model_dvm)
        self._load_embedding_lookup_from_model_dvm(dvm_path)

    def _load_embedding_lookup_from_model_dvm(self, dvm_path):
        """Read raw embedding data from a DVM file and create QEmbedding layers."""        
        # Convert device memory address to file offset by subtracting DVM_DDR_BASE_ADDR
        # This matches the C++ code: embedding_lookup_addr = llm_params->embedding_lookup_addr - AraCore::DVM_DDR_BASE_ADDR

        if self.core.is_mcs_model() == True:
            embedding_lookup_addr = self.core.get_embedding_lookup_addr()
            scale_lookup_addr = self.core.get_scale_lookup_addr()
        else:
            embedding_lookup_addr = self.core.get_embedding_lookup_addr() - DVM_DDR_BASE_ADDR
            scale_lookup_addr = self.core.get_scale_lookup_addr() - DVM_DDR_BASE_ADDR

        vocab_size = self.core.get_vocab_size()
        embedding_size = self.core.get_embedding_size()
        # Calculate table size: vocab_size * embedding_size * bytes_per_element
        # input_precision is in bits, so divide by 8 to get bytes per element
        input_precision = self.core.get_input_precision()
        bytes_per_element = input_precision // 8
        table_size_bytes = vocab_size * embedding_size * bytes_per_element
        
        # Calculate scales size: (vocab_size * embedding_size) / 64
        # Scales are one int8 value per group of 64 elements
        scale_size_bytes = vocab_size * embedding_size // 64
        
        logging.debug(f"Loading embedding table: addr={embedding_lookup_addr}, size={table_size_bytes}")
        logging.debug(f"Loading embedding scales: addr={scale_lookup_addr}, size={scale_size_bytes}")
        logging.debug(f"LLM params: vocab_size={vocab_size}, embedding_size={embedding_size}, input_precision={self.core.get_input_precision()}")
        logging.debug(f"Raw LLM params: embedding_lookup_addr={self.core.get_embedding_lookup_addr()}, embedding_lookup_scale_addr={ self.core.get_scale_lookup_addr()}")

        # Check file size 
        file_size = os.path.getsize(dvm_path)
        
        # Load embedding table from file
        table_raw = self._load_from_file_with_offset_size(dvm_path, embedding_lookup_addr, table_size_bytes)
        if table_raw is None:
            raise RuntimeError("Failed to read embedding data from DVM file")
        
        # Load embedding scales from file
        scales_raw = self._load_from_file_with_offset_size(dvm_path, scale_lookup_addr, scale_size_bytes)
        if scales_raw is None:
            raise RuntimeError("Failed to read embedding scales from DVM file")
        
        # Keep raw quantized table and scales for get_embeddings
        embedding_lookup_quantized = t.frombuffer(table_raw.copy(), dtype=t.int8)
        embedding_lookup_scales = t.frombuffer(scales_raw.copy(), dtype=t.int8)

        # Convert quantized embedding lookup to torch tensor and reshape
        embedding_data = embedding_lookup_quantized.reshape(
            vocab_size, embedding_size
        )
        embedding_scales_data = embedding_lookup_scales.reshape(
            vocab_size, embedding_size // 64
        )

        self.embedding = QEmbedding(embedding_data)

        self.embedding_scales = QEmbedding(embedding_scales_data)


    def _load_from_file_with_offset_size(
        self, file_path: Union[str, Path, os.PathLike], offset: int, read_size: int
    ) -> Optional[bytearray]:
        """Read a byte range from a file.

        Args:
            file_path (Union[str, Path, os.PathLike]): Path to the file.
            offset (int): Byte offset to start reading.
            read_size (int): Number of bytes to read (-1 for entire file).

        Returns:
            Optional[bytearray]: Bytearray with the file contents, or None on error.
        """
        # Open file in binary mode
        try:
            with open(file_path, "rb") as in_file:
                # Get file size
                in_file.seek(0, os.SEEK_END)
                file_size = in_file.tell()
                
                # Handle read_size = -1 (read entire file)
                if read_size == -1:
                    read_size = file_size
                
                # Check bounds
                if file_size < offset + read_size:
                    logging.error(f"Provided file {file_path} doesn't have embedding lookup of size {read_size} from position {offset}")
                    return None
                
                # Seek to offset
                in_file.seek(offset, os.SEEK_SET)
                
                # Read data
                buffer = bytearray(in_file.read(read_size))
                
                return buffer
                
        except Exception as e:
            logging.error(f"Reading file {file_path}: {e}")
            return None

    def get_llm_params(self) -> dict[str, Any]:
        """Return the LLM model parameters from the underlying Core.

        Returns:
            dict[str, Any]: Dict of model parameters.
        """
        return self.core.get_llm_params()
