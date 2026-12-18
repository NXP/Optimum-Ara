# Copyright (c) 2025, Kinara, Inc. All rights reserved.
# Copyright 2025-2026 NXP
# SPDX-License-Identifier: Apache-2.0
"""Visual language model base class for Ara, supporting image and video multimodal inference."""

from torch import Tensor
import os
import logging
import time
from pathlib import Path
from typing import Optional, Union, Any, cast, Dict, Tuple, Callable
from time import perf_counter

import numpy as np
import torch
from transformers import GenerationConfig, PretrainedConfig
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.stopping_criteria import StoppingCriteriaList
from transformers.utils.generic import ModelOutput
from transformers.generation.utils import GenerateDecoderOnlyOutput
from transformers.generation.streamers import BaseStreamer
from transformers.generation.utils import GenerateDecoderOnlyOutput

from .configuration_utils import AraConfig, AraPretrainedConfig, InterfaceType
from .generation.configuration_utils import AraGenerationConfig
from .generation import CustomLogitsProcessor
from .modeling_decoder import AraModelForCausalLM, Status, Event
from .utils.constants import DEFAULT_GENERATION_CONFIG_NAME

# Configure logging
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logging.getLogger("qwen_vl_utils").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)
logging.getLogger("torchvision").setLevel(logging.WARNING)


class AraModelForVisualCausalLM(AraModelForCausalLM):
    """Base class for visual language models (LLaVA, Qwen-VL, etc.).

    Provides common functionality for vision-language models including:
    - Image processing and feature extraction
    - Vision-language fusion
    - Quantization utilities

    Attributes:
        NUM_TKNS_PER_FRAME (int): Number of tokens generated per video frame.
        PATCH_SIZE (int): Size of a vision patch.
        vision_token_id (int): Token ID used to mark vision content.
        is_image_model (bool): Whether the model processes image inputs.
        is_multimodal_model (bool): Whether the model handles multimodal inputs.

    Args:
        model_path (Any): Path to the model directory.
        config (Any): Model configuration.
        generation_config (Any): Generation configuration.
        **kwargs (Any): Additional arguments passed to parent class.
    """

    NUM_TKNS_PER_FRAME: int = 0
    PATCH_SIZE: int = 28
    vision_token_id: int = 0
    is_image_model: bool = False
    is_multimodal_model: bool = False

    def __init__(
        self,
        model_path: Any,
        config: Any,
        generation_config: Any,
        **kwargs: Any,
    ):
        super().__init__(
            model_path=model_path,
            config=config,
            generation_config=generation_config,
            **kwargs,
        )
        self.is_image_model = kwargs.get("is_image_model", False)
        self.is_multimodal_model = kwargs.get("is_multimodal_model", False)
        self._token_generation_time: float = 0.0
        self._ttft: float = 0.0
        self._prefill_time: float = 0.0
        self._vision_inference_time: float = 0.0
        self._generated_tokens_count: int = 0
        self._vision_encoder_cache: Optional[Tuple[int, torch.Tensor, Any]] = None

    def load_components(self):
        """Load model components including quantization constants, embeddings, and vision model inputs."""
        # Load components
        self._load_quantization_constants()
        # Load embeddings
        self._load_embedding_table(self.dvm_path)
        self._load_vision_model_inputs()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, Path, os.PathLike],
        config: Optional[Union[PretrainedConfig, AraPretrainedConfig]] = None,
        *args,
        **kwargs,
    ) -> "AraModelForVisualCausalLM":
        """Load both LLM and vision DVM models for VLM inference.

        Args:
            pretrained_model_name_or_path (Union[str, Path, os.PathLike]):
                Model identifier or path with config.json and generation_config.json.
            config (Optional[Union[PretrainedConfig, AraPretrainedConfig]]):
                Optional model configuration override.
            *args: Additional positional arguments forwarded to parent.
            **kwargs: Additional arguments including device_map, max_memory, revision.

        Returns:
            AraModelForVisualCausalLM: Loaded model instance.

        Raises:
            TypeError: If config is not an AraPretrainedConfig.
            ValueError: If config.ara is None.
        """
        device_map = kwargs.pop("device_map", None)
        max_memory = kwargs.pop("max_memory", None)
        use_cache = kwargs.pop("use_cache", True)
        file_name = kwargs.pop("file_name", None)
        revision = kwargs.pop("revision", None)

        # Load config using parent class method
        config_result = cls._get_config(
            pretrained_model_name_or_path,
            cast(Optional[AraPretrainedConfig], config)
        )
        if not isinstance(config_result, AraPretrainedConfig):
            raise TypeError(f"Expected AraPretrainedConfig, got {type(config_result)}")
        config_ara = config_result

        # Load generation config use parent class method
        gen_config = cls._get_generation_config(
            pretrained_model_name_or_path,
            config_ara,
            kwargs.pop("generation_config", None)
        )

        # Get LLM DVM path using parent class method
        llm_path = cls._get_llm_dvm_path(
            pretrained_model_name_or_path,
            config_ara,
            file_name,
            revision
        )

        if config_ara.ara is None:
            raise ValueError("config.ara cannot be None")
        # Get vision DVM path using new method
        vision_path = cls._get_vision_dvm_path(config_ara)

        # Create VLM instance
        init_cls = cls(
            model_path=llm_path,
            config=config_ara,
            use_cache=use_cache,
            generation_config=gen_config,
            **kwargs
        )

        # VLM-specific: Load both LLM and vision models
        init_cls.load_model(str(llm_path), device_map, max_memory)
        init_cls.load_vision_model(str(vision_path), device_map, max_memory)
        init_cls.load_components()

        return init_cls

    @classmethod
    def _get_vision_dvm_path(
        cls,
        config: "AraPretrainedConfig"
    ) -> Path:
        """Resolve the path to the vision model DVM file from the model config.

        Args:
            config (AraPretrainedConfig): The model configuration containing the
                ``vision_model_path``.

        Returns:
            Path: The resolved path to the vision DVM file.

        Raises:
            ValueError: If the config is missing or no valid vision DVM path is found.
        """
        if config is None:
            raise ValueError("config cannot be None")
        if config.ara is None:
            raise ValueError("config.ara cannot be None")
        vision_path = ""
        if hasattr(config.ara, 'vision_model_path'):
            vision_model_path = config.ara.vision_model_path
            if vision_model_path is not None and os.path.exists(str(vision_model_path)) and str(vision_model_path).endswith(".dvm"):
                vision_path = Path(vision_model_path)
            else:
                logging.warning(f"incorrect vision model dvm file path provided in config {vision_model_path}")
                logging.warning("vision_model_path should is a path to *.dvm file")
        else:
            logging.warning("'vision_model_path' is not present in config.ara")

        if vision_path == "":
            raise ValueError("Failed to find vision model dvm path")

        logging.info(f"Found vision dvm_file {vision_path}")
        return vision_path.resolve()

    def load_vision_model(
        self,
        model_path: str,
        device_map: Optional[Union[str, dict, int, torch.device]],
        max_memory: Optional[dict],
    ) -> Any:
        """Load vision model from file.

        Args:
            model_path (str): Path to the vision model file.
            device_map (Optional[Union[str, dict, int, torch.device]]):
                Device mapping for model loading.
            max_memory (Optional[dict]): Maximum memory limit for model loading.

        Returns:
            Any: Result from loading the vision model.
        """
        endpoint_id = self._handle_device_map(model_path, device_map, max_memory, vision_model=True)
        ret = self.core.load_vision_model(model_path, endpoint_id)

        return ret

    def _load_quantization_constants(self):
        """Load quantization constants if available."""
        # This will be implemented by subclasses if needed
        pass

    def _load_vision_model_inputs(self):
        """Load specific vision model inputs."""
        # This will be implemented by subclasses if needed
        pass

    def _get_num_image_tokens(self, pixel_values: torch.Tensor):
        """Get the number of image tokens for the given pixel values.

        Args:
            pixel_values (torch.Tensor): Image pixel values.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        # This will be implemented by subclasses
        raise NotImplementedError

    def process(
        self, image: Any, conversation: list, new_image: bool = True, **kwargs
    ):
        """Process image and conversation for inference.

        Args:
            image (Any): PIL Image to process.
            conversation (list): Conversation turns for chat template.
            new_image (bool): Whether this is a new image.
            **kwargs: Additional processing arguments.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        # This will be implemented by subclasses
        raise NotImplementedError

    def encode(self):
        """Encode the processed inputs.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        # This will be implemented by subclasses
        raise NotImplementedError

    def _get_image_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Extract image features using the vision model.

        Args:
            pixel_values (torch.Tensor): Image pixel values.

        Returns:
            torch.Tensor: Extracted image features.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        # This will be implemented by subclasses
        raise NotImplementedError

    def _merge_input_image_embeds(
        self, image_features: torch.Tensor, inputs_embeds: torch.Tensor
    ) -> torch.Tensor:
        """Merge image features with input embeddings.

        Args:
            image_features (torch.Tensor): Image features tensor.
            inputs_embeds (torch.Tensor): Input embeddings tensor.

        Returns:
            torch.Tensor: Merged embeddings tensor.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        # This will be implemented by subclasses
        raise NotImplementedError

    def merge_features(
        self,
        mask_unsqueezed: torch.Tensor,
        feature_embeds: Union[torch.Tensor, "np.ndarray"],
        text_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Merge feature embeddings into text embeddings using masked scatter.

        Args:
            mask_unsqueezed (torch.Tensor):
                Boolean mask indicating positions to replace.
            feature_embeds (Union[torch.Tensor, np.ndarray]):
                Feature embeddings (torch.Tensor or np.ndarray).
            text_embeds (torch.Tensor): Base text embeddings to merge into.

        Returns:
            torch.Tensor: Merged embeddings tensor.
        """
        mask_expanded = mask_unsqueezed.expand_as(text_embeds)
        if isinstance(feature_embeds, np.ndarray):
            feature_embeds = torch.from_numpy(feature_embeds).to(text_embeds.device)
        feature_embeds = feature_embeds.to(text_embeds.dtype)
        text_embeds = text_embeds.masked_scatter(mask_expanded, feature_embeds)
        return text_embeds

    def merge_multi_modal_features(
        self, 
        input_ids: torch.Tensor, 
        feature_embeds: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], 
        text_embeds: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        vision_token_id: Any,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Merge multi-modal features.

        Args:
            input_ids (torch.Tensor): Input token IDs tensor.
            feature_embeds (Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]):
                Feature embeddings (torch.Tensor or np.ndarray).
            text_embeds (Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]):
                Text embeddings tensor.
            vision_token_id (Any): Vision token ID for masking.

        Returns:
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
                Merged embeddings tensor.

        Raises:
            ValueError: If vision features and tokens do not match.
        """
        n_video_tokens = (input_ids == vision_token_id).sum().item()
        n_video_features = feature_embeds[0].shape[0]

        if n_video_tokens != n_video_features:
            if n_video_tokens > n_video_features:
                # The processor generated more image tokens than the DVM produced features.
                # This happens with LLaVA-Next tiling: the processor tiles the image
                # into multiple sub-images, but the DVM only processes the first tile.
                # Fix: keep only n_video_features image tokens, replace the rest with pad.
                logging.warning(
                    f"Trimming image tokens: processor generated {n_video_tokens} "
                    f"but DVM produced {n_video_features} features. "
                    f"Keeping first {n_video_features} image tokens."
                )
                pad_token_id = getattr(self.config, "pad_token_id", 0)

                # Find all positions of the vision token
                vision_positions = (input_ids == vision_token_id).nonzero(as_tuple=True)
                # Keep only the first n_video_features, replace the rest with pad
                if len(vision_positions) == 2:  # [batch, seq]
                    excess_positions = vision_positions[1][n_video_features:]
                    input_ids[vision_positions[0][n_video_features:], excess_positions] = pad_token_id
                else:  # [seq]
                    excess_positions = vision_positions[0][n_video_features:]
                    input_ids[excess_positions] = pad_token_id

                # Also need to re-embed the modified input_ids
                if self.embedding is not None and self.embedding_scales is not None:
                    text_embeds = (self.embedding(input_ids), self.embedding_scales(input_ids))
                else:
                    raise ValueError("embedding or embedding_scales is None")

                # Verify the count now matches
                n_video_tokens = (input_ids == vision_token_id).sum().item()

            if n_video_tokens != n_video_features:
                unique_tokens = torch.unique(input_ids)
                possible_image_tokens = [t for t in unique_tokens.tolist() if t > vision_token_id]
                error_msg = (
                    f"Video features and video tokens do not match:\n"
                    f"  Expected token ID: {vision_token_id}\n"
                    f"  Found {n_video_tokens} occurrences in input_ids\n"
                    f"  But have {n_video_features} vision features\n"
                    f"  Possible image tokens (>32000): {possible_image_tokens}"
                )
                raise ValueError(error_msg)

        mask = input_ids == vision_token_id
        mask_unsqueezed = mask.unsqueeze(-1)

        # merging embeddings
        inputs_embeds = self.merge_features(
            mask_unsqueezed, feature_embeds[0], text_embeds[0]
        )

        # merging scales
        inputs_embeds_scales = self.merge_features(
            mask_unsqueezed, feature_embeds[1], text_embeds[1]
        )

        return inputs_embeds, inputs_embeds_scales

    def get_embeddings(self, ids: torch.LongTensor):
        """Get embeddings for token IDs.

        Args:
            ids (torch.LongTensor): Token IDs.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        # This will be implemented by subclasses
        raise NotImplementedError

    def vision_inference(
        self, vision_inputs: torch.Tensor, num_frames: int
    ) -> Any:
        """Perform vision inference.

        Args:
            vision_inputs (torch.Tensor): Vision input tensor.
            num_frames (int): Number of frames in the video.

        Returns:
            Any: The vision inference results.

        Raises:
            NotImplementedError: Must be implemented by subclasses.
        """
        # This will be implemented by subclasses
        raise NotImplementedError

    def _cached_vision_inference(
        self, vision_inputs: torch.Tensor, num_frames: int
    ) -> Any:
        """Run vision inference with an encoder-side cache to skip identical inputs.

        Args:
            vision_inputs (torch.Tensor): The vision input tensor.
            num_frames (int): The number of video frames.

        Returns:
            Any: The vision encoder output, served from cache when the inputs match.
        """
        vision_inputs_for_cache = vision_inputs.detach().cpu().contiguous()
        cached = self._vision_encoder_cache
        if (
            cached is not None
            and cached[0] == num_frames
            and cached[1].shape == vision_inputs_for_cache.shape
            and cached[1].dtype == vision_inputs_for_cache.dtype
            and torch.equal(cached[1], vision_inputs_for_cache)
        ):
            logging.info("Vision Encoder Cache: HIT")
            return cached[2]

        logging.info("Vision Encoder Cache: MISS")
        result = self.vision_inference(vision_inputs, num_frames)
        self._vision_encoder_cache = (num_frames, vision_inputs_for_cache.clone(), result)
        return result

    # TODO: Not needed, naveen to confirm
    def forward(  # pyrefly: ignore[bad-override]
        self,
        input_ids: np.ndarray,
        output_ids: np.ndarray,
        active_tokens: int,
        valid_tokens: int,
        infer_type: Any,
        tokens_to_skip: int = 0,
        **kwargs,
    ) -> tuple[Any, Optional[ModelOutput], float]:  # pyrefly: ignore
        """Process a forward pass through the VLM with logits processing.

        Overrides the generic base class method to handle logits processing.

        Args:
            input_ids (np.ndarray): Input token IDs array.
            output_ids (np.ndarray): Output array for inference results.
            active_tokens (int): Number of active tokens in the context.
            valid_tokens (int): Number of valid tokens for this inference step.
            infer_type (Any): Inference type (prompt processing or token generation).
            tokens_to_skip (int): Number of tokens to skip in processing.
            **kwargs: Additional arguments forwarded to core.forward.

        Returns:
            tuple[Any, Optional[ModelOutput], float]:
                Tuple of (status, inference request, inference time).
        """
        # Call the parent's forward method to get the raw inference
        status, inf_req, infer_time = self.core.forward(
            input_ids=input_ids,
            output_ids=output_ids,
            active_tokens=active_tokens,
            valid_tokens=valid_tokens,
            infer_type=infer_type,
            tokens_to_skip=tokens_to_skip,
            **kwargs
        )
        status, inf_req = self.core.process_inference_output(status, output_ids, inf_req)
        return status, inf_req, infer_time

    def _generate_first_token(
        self,
        input_array: np.ndarray,
        output_array: np.ndarray,
        num_valid_tokens: int,
        num_active_tokens: int,
        generation_config: Optional[GenerationConfig] = None,
        **kwargs,
) -> float:
        """Generate the first token using prompt processing.

        VLM-specific implementation with tokens_to_skip calculation.

        Args:
            input_array (np.ndarray): Input array for inference.
            output_array (np.ndarray): Output array for inference results.
            num_valid_tokens (int): Number of valid tokens.
            num_active_tokens (int): Number of active tokens.
            generation_config (Optional[GenerationConfig]): Generation configuration.
            **kwargs: Additional arguments including tokens_to_skip.

        Returns:
            float: Inference time in seconds.
        """
        # VLM-specific tokens_to_skip calculation
        # This should be overridden by specific VLM implementations
        tokens_to_skip = kwargs.pop('tokens_to_skip', 0)

        infer_type = (
            self.core.infer_type.DV_INFER_TYPE_LLM_FOLLOWUP_PROMPT_PROCESSING
            if tokens_to_skip != 0
            else self.core.infer_type.DV_INFER_TYPE_LLM_PROMPT_PROCESSING
        )

        status, inf_req, infer_time = self.forward(
            input_array,
            output_array,
            infer_type=infer_type,
            active_tokens=num_active_tokens,
            valid_tokens=num_valid_tokens,
            tokens_to_skip=tokens_to_skip
        )

        return infer_time

    def _compute_video_num_frames(self, vision_inputs: torch.Tensor) -> int:
        """Compute the number of video frames represented by the vision input tensor.

        Args:
            vision_inputs (torch.Tensor): The vision input tensor.

        Returns:
            int: The number of frames grouped in the input tensor.
        """
        # patch_divisor = getattr(self, "PATCH_SIZE", 28)
        # Video models group frames (e.g. by 2)
        return vision_inputs.shape[0] // (self.NUM_TKNS_PER_FRAME * 2)

    def _pad_until_vision_starts_at_multiple_of(
        self, input_ids: Tensor, vision_token_id: int, multiple: int = 128
    ) -> Tensor:
        """Pad input_ids so the first vision token starts at a multiple of 128.

        RoPE tables require vision tokens to start at multiples of 128.

        Args:
            input_ids (Tensor): Input token IDs tensor.
            vision_token_id (int): Token ID marking vision content.
            multiple (int): Alignment multiple (default 128).

        Returns:
            Tensor: Padded input IDs tensor.
        """
        if not vision_token_id:
            return input_ids
        
        # system prompt needs to be padded with 220 (space_token_id) instead of pad_token_id.
        # sys_pad_token_id is 220 for qwen2.5 and qwem3 models
        pad_token_id = self.config.sys_pad_token_id

        # Find first occurrence of tkn_id (e.g., vision token)
        first_idx = (input_ids == vision_token_id).nonzero(as_tuple=True)[1][0].item()

        # Calculate padding needed to align first_idx to multiple
        pad = multiple - (first_idx % multiple) if (first_idx % multiple) else 0

        # Find im_end_token index
        system_end_tkn_index = (
            (input_ids == self.core.get_eos_token_id()).nonzero(as_tuple=True)[1][0].item()
        )
        sys_prompt_len = system_end_tkn_index + pad

        # Insert pad_token_id's before system_end_tkn_index
        padded = torch.cat(
            [
                input_ids[:, :system_end_tkn_index],
                torch.full((1, pad), pad_token_id, dtype=input_ids.dtype, device=input_ids.device), # pyrefly: ignore [no-matching-overload]
                input_ids[:, system_end_tkn_index:],
            ],
            dim=-1,
        )

        return padded

    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        generation_config: Optional[Union[GenerationConfig, AraGenerationConfig]] = None,
        logits_processor: Optional[LogitsProcessorList] = None,
        stopping_criteria: Optional[StoppingCriteriaList] = None,
        prefix_allowed_tokens_fn: Optional[Any] = None,
        synced_gpus: Optional[bool] = None,
        assistant_model: Optional[Any] = None,
        streamer: Optional[BaseStreamer] = None,
        negative_prompt_ids: Optional[torch.Tensor] = None,
        negative_prompt_attention_mask: Optional[torch.Tensor] = None,
        use_model_defaults: Optional[bool] = None,
        custom_generate: Optional[Union[str, Callable]] = None,
        **kwargs
    ) -> Union[GenerateDecoderOnlyOutput, torch.LongTensor, Any]:
        """Generate text from video and/or text input using a custom generation loop.

        Args:
            inputs (Optional[torch.Tensor]): Input tensor.
            generation_config (Optional[Union[GenerationConfig, AraGenerationConfig]]):
                Generation configuration.
            logits_processor (Optional[LogitsProcessorList]): Custom logits processors.
            stopping_criteria (Optional[StoppingCriteriaList]):
                Custom stopping criteria.
            prefix_allowed_tokens_fn (Optional[Any]):
                Function to constrain generation.
            synced_gpus (Optional[bool]): Whether to sync GPUs.
            assistant_model (Optional[Any]): Assistant model for speculative decoding.
            streamer (Optional[BaseStreamer]): Streamer for output tokens.
            negative_prompt_ids (Optional[torch.Tensor]): Negative prompt IDs.
            negative_prompt_attention_mask (Optional[torch.Tensor]): Negative prompt mask.
            use_model_defaults (Optional[bool]): Whether to use model defaults.
            custom_generate (Optional[Union[str, Callable]]):
                Custom generation mode or callable.
            **kwargs: Additional parameters including input_ids, pixel_values_videos,
                pixel_values.

        Returns:
            Union[GenerateDecoderOnlyOutput, torch.LongTensor, Any]:
                Generated sequences including input tokens or a
                GenerateDecoderOnlyOutput dict.

        Raises:
            ValueError: If neither inputs nor input_ids is provided.
        """
        self._ttft = 0
        self._prefill_time = 0
        self._token_generation_time = 0
        self._generated_tokens_count = 0
        self._vision_inference_time = 0
        self._stop_event.clear()
        self._process_event(Event.START)

        input_ids = kwargs.pop("input_ids", None)
        pixel_values_videos = kwargs.pop("pixel_values_videos", None)
        pixel_values = kwargs.pop("pixel_values", None)

        input_ids = inputs if inputs is not None else cast(torch.Tensor, input_ids)
        if input_ids is None:
            raise ValueError("Either inputs or input_ids must be provided")
        
        if streamer is not None:
            # put input token ids, as expected from HF
            # if skip prompt is true, first put will be ignored.
            streamer.put(input_ids.detach().cpu().numpy().astype(np.int64))

        # Video models must not receive image-only inputs; raise before any other path
        if not self.is_image_model and not self.is_multimodal_model and pixel_values is not None:
            logging.warning("This is a video model and won't work on image inputs, ignoring image inputs")

        # Determine num_frames based on actual inputs used
        if self.is_image_model:
            # Default for Qwen image models (processes as 1 group of 2)
            # LLava only works with num_frames = 1
            if self.config.model_type == "ara_llava":
                num_frames = 1
            else:
                num_frames = 2
            vision_inputs = pixel_values
            vision_token_id = self.config.image_token_id
        elif self.is_multimodal_model:
            if (input_ids == self.config.image_token_id).sum() > 0:
                vision_token_id = self.config.image_token_id
                vision_inputs = pixel_values
                num_frames = 2
            elif (input_ids == self.config.video_token_id).sum() > 0:
                vision_token_id = self.config.video_token_id
                vision_inputs = pixel_values_videos
                num_frames = self._compute_video_num_frames(vision_inputs)
            else:
                vision_token_id = None
                vision_inputs = None
                num_frames = None
            # multimodal model requires vision token id to start at multiple of 128
            if vision_token_id is not None:
                input_ids = self._pad_until_vision_starts_at_multiple_of(
                    input_ids, vision_token_id
                )
        else:
            # assuming video model
            vision_inputs = pixel_values_videos
            vision_token_id = self.config.video_token_id
            if vision_inputs is not None and vision_inputs.numel() > 0:
                num_frames = self._compute_video_num_frames(vision_inputs)
            else:
                num_frames = 0

        tokens_to_skip = 0
        new_image = True
        if vision_inputs is not None:
            vision_inputs_for_cache = vision_inputs.detach().cpu().contiguous()
            cached = self._vision_encoder_cache
            reuse_vision = (
                cached is not None
                and cached[0] == num_frames
                and torch.equal(cached[1], vision_inputs_for_cache)
            )
            if reuse_vision:
                logging.info("Vision Encoder Cache: HIT")
                logging.debug("Reusing old vision embeddings")
                new_image = False
                device = input_ids.device if isinstance(input_ids, torch.Tensor) else None
                vision_token_tensor = torch.tensor(vision_token_id, device=device)
                
                # Base skip: system prompt + vision tokens (end of vision token range)
                prefix_to_skip = 0
                if isinstance(input_ids, torch.Tensor) and vision_token_id is not None:
                    vis_indices = (input_ids == vision_token_tensor).nonzero(as_tuple=True)
                    if len(vis_indices[1]) > 0:
                        last_vision_idx = vis_indices[1][-1].item() + 1
                        prefix_to_skip = last_vision_idx

                # Align to 128-token hardware chunk boundaries
                seq_len = input_ids.shape[1] if isinstance(input_ids, torch.Tensor) else len(input_ids)
                aligned_skip = 128 * (prefix_to_skip // 128)
                tokens_to_skip = min(aligned_skip, max(0, seq_len - 1))
                logging.debug(f"Num of tokens to skip: {tokens_to_skip} (prefix_to_skip: {prefix_to_skip})")


        mcp_dict = {
            "target_prompt_pre_mcp": 0,
            "target_prompt_post_mcp": 0,
            "target_token_pre_mcp": 0,
            "target_token_post_mcp": 0,
        }

        # Update generation config with user parameters BEFORE setting up processors
        generation_config, _ = self._prepare_generation_config(
            generation_config, **kwargs
        )
        ara_cfg = generation_config.ara
        if (
            ara_cfg.target_prompt_post_mcp != mcp_dict["target_prompt_post_mcp"]
            or ara_cfg.target_prompt_pre_mcp != mcp_dict["target_token_pre_mcp"] 
            or ara_cfg.target_token_post_mcp != mcp_dict["target_token_post_mcp"]
            or ara_cfg.target_token_pre_mcp != mcp_dict["target_token_pre_mcp"]
        ):
            logging.warning(f"Suggested mcp values for good results are {mcp_dict}")

            if ara_cfg.target_prompt_pre_mcp != mcp_dict["target_token_pre_mcp"]:
                # setting prompt pre mcp to 0
                generation_config.ara.target_prompt_pre_mcp = 0
                logging.info(
                    "Setting prompt_pre_mcp to run on host since VLMs only "
                    "run with mcp on host."
                )

        self.core.update_llm_params(generation_config)

        # VLM-specific preprocessing
        if isinstance(input_ids, list) or isinstance(input_ids, tuple):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        elif isinstance(input_ids, np.ndarray):
            input_ids = torch.from_numpy(input_ids).long()

        numpy_inputs = input_ids.detach().cpu().numpy().astype(np.int64)
        input_ids_seq_length = numpy_inputs.size

        # Retrieve the device correctly
        device = None
        if hasattr(self, "embedding") and hasattr(self.embedding, "weight"):
             device = str(self.embedding.weight.device)

        self.logits_processor = self._get_logits_processor(
            generation_config=generation_config,
            input_ids_seq_length=input_ids_seq_length,
            device=device,
            model_kwargs=kwargs,
        )

        # start_time = perf_counter()

        # VLM-specific preprocessing

        self._num_input_tokens = torch.from_numpy(numpy_inputs)
        num_max_tokens = self.core.get_max_num_tokens()
        eos_token_ls = (
            generation_config.eos_token_id
            if isinstance(generation_config.eos_token_id, list)
            else [generation_config.eos_token_id]
        )
        if self.embedding is None or self.embedding_scales is None:
            raise ValueError("embedding or embedding_scales is None")

        input_embeds = (self.embedding(input_ids), self.embedding_scales(input_ids))
        if vision_inputs is not None:
            assert num_frames is not None
            if new_image:
                start_vit = time.perf_counter()
                logging.debug("Running vision inference")
                video_embeds = self._cached_vision_inference(vision_inputs, num_frames)
                self._vision_inference_time = time.perf_counter() - start_vit
            else:
                self._vision_inference_time = 0.0
                assert self._vision_encoder_cache is not None
                video_embeds = self._vision_encoder_cache[2]
            input_embeds = self.merge_multi_modal_features(input_ids, video_embeds, input_embeds, vision_token_id)
        else:
            self._vision_inference_time = 0.0

        prepared_inputs = self.prepare_inputs_for_generation(
            input_ids=cast(torch.LongTensor, input_ids),
            inputs_embeds=input_embeds,
            generation_config=generation_config
        )
        self.input_token_ids = input_ids.detach().cpu().numpy().flatten().astype(np.int64).copy()

        # Initialize generation variables
        input_array = prepared_inputs["input_array"]
        output_array = prepared_inputs["output_array"]

        generated_list = []
        num_tokens = numpy_inputs.size
        next_token_index = num_tokens
        active_tokens = num_tokens
        num_valid_tokens = num_tokens

        logging.debug(f"input_array size: {len(input_array)}")
        logging.debug(f"output_array size: {len(output_array)}")
        
        # Measure Time to First Token (TTFT)
        # First token generation
        self._prefill_time = self._generate_first_token(
            input_array,
            output_array,
            num_valid_tokens=num_valid_tokens,
            num_active_tokens=active_tokens,
            generation_config=generation_config,
            tokens_to_skip=tokens_to_skip,
        )
        self._ttft = self._prefill_time + self._vision_inference_time
        self._subsequent_start = time.time()
        # Extract next tokens
        next_tokens = self._extract_next_tokens(
            output_array, 
            self.input_token_ids, 
            generation_config, 
            num_valid_tokens=1,
            is_first_token=True
        )

        # Apply unfinished sequences logic
        unfinished_sequences = np.ones(1, dtype=np.float32)
        next_tokens = (
            next_tokens * unfinished_sequences
            + generation_config.pad_token_id * (1 - unfinished_sequences)
        )
        # Update input token IDs for next iteration
        next_tokens = next_tokens.astype(np.int64)

        self.input_token_ids = np.concatenate([
            self.input_token_ids.astype(np.int64),
            next_tokens.flatten().astype(np.int64)
        ])
        generated_list.append(next_tokens[0])

        if streamer is not None:
            streamer.put(next_tokens.astype(np.int64))

        if generation_config.max_new_tokens is not None and generation_config.max_new_tokens > 0:
            user_max_new_tokens = generation_config.max_new_tokens + numpy_inputs.size
            if user_max_new_tokens > num_max_tokens:
                user_max_new_tokens = num_max_tokens
        elif generation_config.max_length > 0:
            user_max_new_tokens = generation_config.max_length + numpy_inputs.size
            if user_max_new_tokens > num_max_tokens:
                user_max_new_tokens = num_max_tokens
        else:
            user_max_new_tokens = num_max_tokens

        while True:
            if self._stop_event.is_set():
                logging.info("Stop Called!")
                break
            if (
                len(generated_list) + numpy_inputs.size >= user_max_new_tokens
                or any(token in eos_token_ls for token in next_tokens)
            ):
                break
            next_tokens_tensor = torch.from_numpy(next_tokens[:, None]).long()
            if self.embedding is None:
                raise ValueError("embedding is None")
            embeds = self.embedding(next_tokens_tensor).flatten()
            if self.embedding_scales is None:
                raise ValueError("embedding_scales is None")
            embed_sclaes = self.embedding_scales(next_tokens_tensor).flatten()
            token_ids = next_tokens.astype(np.int32).view(np.int8)
            input_array = np.concatenate((token_ids, embeds, embed_sclaes))

            status, model_output, infer_time = self.core.forward(
                input_ids=input_array,
                output_ids=output_array,
                active_tokens=next_token_index,
                valid_tokens=1,
                infer_type=self.core.infer_type.DV_INFER_TYPE_LLM_TOKEN_GENERATION,
                tokens_to_skip=0,
            )
            self._token_generation_time += infer_time
            next_token_index += 1

            # Extract next tokens using _extract_next_tokens
            next_tokens = self._extract_next_tokens(
                output_array, 
                self.input_token_ids, 
                generation_config, 
                num_valid_tokens=1,
                is_first_token=False
            )

            self.input_token_ids = np.concatenate([self.input_token_ids, next_tokens.flatten()])
            generated_list.append(next_tokens[0])

            if streamer is not None:
                streamer.put(next_tokens.astype(np.int64))

        if streamer is not None:
            streamer.end()
        generated_list = torch.LongTensor(generated_list)
        # Plus one for EOS token
        self._generated_tokens_count = len(generated_list)+1
        
        output_torch = torch.cat(
            [torch.from_numpy(numpy_inputs), generated_list.unsqueeze(0)], dim=1
        )
        output_torch = cast(torch.LongTensor, output_torch)

        self._process_event(Event.STOP)
        if generation_config.return_dict_in_generate:
            return GenerateDecoderOnlyOutput(sequences=output_torch)
        return output_torch
    
    def prepare_inputs_for_generation(
        self,
        input_ids: Union[torch.LongTensor, np.ndarray],
        past_key_values: Optional[Any] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
        cache_position: Optional[torch.LongTensor] = None,
        generation_config: Optional[AraGenerationConfig] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Prepare input/output arrays for VLM generation.

        Args:
            input_ids (Union[torch.LongTensor, np.ndarray]): Input token IDs.
            past_key_values (Optional[Any]): Past key values (unused).
            attention_mask (Optional[torch.LongTensor]): Attention mask (unused).
            inputs_embeds (Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]):
                Precomputed embeddings tuple.
            cache_position (Optional[torch.LongTensor]): Cache position (unused).
            generation_config (Optional[AraGenerationConfig]): Generation configuration.
            **kwargs: Additional arguments.

        Returns:
            Dict[str, Any]: Dict with input_array and output_array keys.

        Raises:
            ValueError: If inputs_embeds is None when required.
        """
        logging.debug("called from modeling visual prepare_inputs_for_generation!")
        # Handle text-only generation call from super().generate()
        # where signature is (input_ids, generation_config)
        if inputs_embeds is None:
            # We are likely called from AraModelForCausalLM.generate with token IDs
            # Delegate to AraModelForCausalLM's implementation
            return super(AraModelForVisualCausalLM, self).prepare_inputs_for_generation(
                 input_ids=input_ids,
                 past_key_values=past_key_values,
                 attention_mask=attention_mask,
                 inputs_embeds=inputs_embeds,
                 cache_position=cache_position,
                 generation_config=generation_config,
                 **kwargs
              )

        # Prepare input/output arrays for VLM generation path.
        num_max_tokens = self.core.get_max_num_tokens()
        embedding_dim = self.core.get_embedding_size()

        if inputs_embeds is None:
            raise ValueError("inputs_embeds is required")

        embeds, embeds_scales = inputs_embeds

        # Ensure input_ids is a tensor for size checks
        input_ids_tensor = input_ids if isinstance(input_ids, torch.Tensor) else torch.from_numpy(np.array(input_ids))
        valid_tokens = embeds.shape[1]
        padding_amt = num_max_tokens - valid_tokens
        embeds = torch.nn.functional.pad(
            embeds, (0, 0, 0, padding_amt), value=0
        ).flatten()
        assert embeds.shape[0] == (num_max_tokens * embedding_dim), (
            f"Expected ({num_max_tokens * embedding_dim}), got {embeds.shape}"
        )

        scales_padding_amt = (
            (num_max_tokens * embedding_dim) // 64
        ) - (embeds_scales.shape[1] * embeds_scales.shape[2]) 

        embeds_scales = torch.nn.functional.pad(
            embeds_scales.flatten(), (0, scales_padding_amt), value=0
        )
        assert embeds_scales.shape[0] == (num_max_tokens * embedding_dim // 64), (
            f"Expected ({num_max_tokens * embedding_dim // 64}), got {embeds_scales.shape}"
        )

        # raw_pad_token_id = getattr(self.config, "pad_token_id", 0)
        # pad_token_id = 0 if raw_pad_token_id is None else int(raw_pad_token_id)
        pad_token_id = self.core.get_pad_token_id()

        token_ids = (
            torch.nn.functional.pad(
                input_ids_tensor.squeeze(0),
                (0, int(num_max_tokens - input_ids_tensor.size(1))),
                value=pad_token_id,
            )
            .cpu()
            .numpy()
            .astype(np.int32)
            .view(np.int8)
        )

        input_array = np.concatenate((
            token_ids, 
            embeds.cpu().numpy().flatten(), 
            embeds_scales.cpu().numpy().flatten()
        ))
        output_array = np.zeros(
            (self.core.get_vocab_size() * 4), dtype=np.int32
        )  # 608256 elements
        return {
            "input_array": input_array,
            "output_array": output_array,
        }

    def __del__(self):
        """Clean up resources on deletion."""
        super().__del__()
