# Copyright 2026 NXP
# Licensed under the NXP License (LA_OPT_EVAL_DEMO_ONLY)

# Streaming Whisper using cross-attention to detect sentence boundaries and
# trim audio buffer progressively.  Audio is ingested in 3-second slices,
# padded to the 10-second model window, and the cross-attention output from
# each generation step is analysed to decide whether enough audio has been
# consumed to advance the buffer.

import argparse
import os

import librosa
import numpy as np
import soundfile as sf
from transformers import WhisperProcessor, TextStreamer

from optimum.ara import AraModelForWhisper

MODEL_PATH = "models/whisper_10sec"
MODEL_ID = "openai/whisper-medium"
PROMPT = "Transcribe to english"
AUDIO_CLIP = "/users/skolipara/samples_jfk.wav"

# Time constants
SR = 16000
INITIAL_CHUNK_S = 3
FULL_WINDOW_S = 10
INCREMENTAL_CHUNK_S = 1

# Punctuation / sentence-boundary tokens for Whisper tokenizer
PUNCTUATION_TOKENS = {
    498,   # .
    13,    # \n
    81,    # !
    304,   # ?
    2638,  # ,
    19,    # ( often appears in Whisper output
}

def load_model(modelpath, model_config="openai/whisper-medium"):
    processor = WhisperProcessor.from_pretrained(model_config)
    model = AraModelForWhisper.from_pretrained(modelpath)
    return model, processor


# ---- Cross-attention helpers ----

def compute_audio_consumption(
    cross_attn: np.ndarray,
    audio_frames: int,
    num_decoder_tokens: int,
) -> float:
    """Estimate what fraction of the audio buffer has been consumed.

    cross_attn shape: (num_decode_steps, num_attention_heads * audio_frames).
    Values are already dequantized (float32).  We average across all steps
    to get a single (num_heads * frames) vector, then further average across
    heads to get per-frame attention.  Walking from the last frame backwards,
    when average attention drops below the threshold that frame marks the
    consumed boundary.

    Returns a fraction in [0, 1.0].
    """
    if cross_attn.size == 0:
        return 0.0

    if cross_attn.ndim == 1:
        cross_attn = cross_attn.reshape(1, -1)

    avg_across_steps = cross_attn.mean(axis=0)

    avg_across_steps = avg_across_steps.reshape(-1, audio_frames)
    attn_per_frame = avg_across_steps.mean(axis=0)

    threshold = 0.02
    consumed_frames = audio_frames

    for i in range(audio_frames - 1, -1, -1):
        if attn_per_frame[i] < threshold:
            consumed_frames = i + 1
            break

    return consumed_frames / audio_frames


def has_sentence_boundary(tokens: list, tokenizer) -> bool:
    """Return True if the last generated token is a punctuation mark."""
    if not tokens:
        return False
    return tokens[-1] in PUNCTUATION_TOKENS


# ---- Audio buffer management ----

class StreamBuffer:
    """Sliding audio buffer that grows by incremental chunks and shrinks
    when the model has consumed enough audio."""

    def __init__(self, full_audio: np.ndarray):
        self.full = full_audio
        self.pos = 0
        self.buffer = np.array([], dtype=np.float32)
        self.total_transcribed_s = 0.0

    def has_more(self) -> bool:
        return self.pos < len(self.full)

    def refill_to(self, target_samples: int):
        """Append incremental slices until buffer reaches target_samples."""
        while len(self.buffer) < target_samples and self.pos < len(self.full):
            remaining = target_samples - len(self.buffer)
            chunk_end = min(self.pos + remaining, len(self.full))
            chunk = self.full[self.pos:chunk_end]
            self.pos += len(chunk)
            self.buffer = np.concatenate([self.buffer, chunk])

        pad_len = target_samples - len(self.buffer)
        if pad_len > 0:
            self.buffer = np.pad(self.buffer, (0, pad_len), mode="constant")

        assert len(self.buffer) == target_samples

    def trim_consumed(self, consumed_fraction: float):
        """Remove the portion of the buffer that the model has already
        transcribed."""
        consumed_samples = int(len(self.buffer) * consumed_fraction)
        self.total_transcribed_s += consumed_samples / SR
        if consumed_samples >= len(self.buffer):
            self.buffer = np.array([], dtype=np.float32)
        else:
            self.buffer = self.buffer[consumed_samples:]

    def get_chunk(self, window_samples: int) -> np.ndarray:
        """Return current buffer padded to window_samples."""
        chunk = self.buffer[:window_samples]
        if len(chunk) < window_samples:
            chunk = np.pad(chunk, (0, window_samples - len(chunk)), mode="constant")
        return chunk


# ---- Main streaming loop ----

def stream_transcribe(model, processor, audio: np.ndarray):
    """Transcribe audio in a streaming fashion using cross-attention.

    1. Fill buffer with INITIAL_CHUNK_S seconds of audio.
    2. Pad to FULL_WINDOW_S and run generation with cross_attention_output=True.
    3. Analyse cross-attention to find consumed audio fraction.
    4. If a sentence boundary was reached, trim the consumed audio.
    5. Otherwise refill the buffer by INCREMENTAL_CHUNK_S and repeat.
    """
    forced_decoder_ids = [
        tid
        for _, tid in processor.get_decoder_prompt_ids(
            language="english", task="transcribe", no_timestamps=True
        )
    ]
    forced_decoder_ids = [50258, *forced_decoder_ids]

    window_samples = int(FULL_WINDOW_S * SR)
    initial_samples = int(INITIAL_CHUNK_S * SR)
    incremental_samples = int(INCREMENTAL_CHUNK_S * SR)

    audio_frames = 1024  # mel-spectrogram steps for 10s model

    buf = StreamBuffer(audio)
    buf.refill_to(initial_samples)

    full_text_parts = []
    step = 0

    while buf.has_more() or len(buf.buffer) > 0:
        step += 1
        if len(buf.buffer) < incremental_samples:
            buf.refill_to(initial_samples)

        if len(buf.buffer) < incremental_samples:
            break

        chunk = buf.get_chunk(window_samples)
        inputs = processor(chunk, sampling_rate=SR, return_tensors="pt")
        input_features = inputs.input_features[:, :, :audio_frames]

        streamer = TextStreamer(processor.tokenizer, skip_prompt=True)

        result = model.generate(
            input_features=input_features,
            streamer=streamer,
            target_prompt_pre_mcp=0,
            prompt_ids=processor.tokenizer(PROMPT, return_tensors="pt").input_ids,
            forced_decoder_ids=forced_decoder_ids,
            cross_attention_output=True,
        )

        if isinstance(result, list):
            generated_ids, cross_attn = result
        else:
            generated_ids = result
            cross_attn = None

        text = processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()

        if cross_attn is not None:
            tokens = generated_ids[0].tolist()
            num_tokens = len(tokens)

            consumed_frac = compute_audio_consumption(
                # pyrefly: ignore [bad-argument-type]
                cross_attn,
                audio_frames, num_tokens,
            )

            boundary = has_sentence_boundary(tokens, processor.tokenizer)

            print(
                f"\n[Step {step}] consumed={consumed_frac:.2%}, "
                f"boundary={boundary}, tokens={num_tokens}"
            )

            if boundary and consumed_frac > 0.3:
                buf.trim_consumed(consumed_frac)
                full_text_parts.append(text)
            else:
                consumed_frac = 0.05
                buf.trim_consumed(min(consumed_frac, 0.02))
        else:
            full_text_parts.append(text)
            break

        if len(full_text_parts) > 0 and len(buf.buffer) == 0 and not buf.has_more():
            break

        remaining_s = (len(audio) - buf.pos) / SR
        consumed_s = buf.total_transcribed_s

        print(
            f"  Buffer: {len(buf.buffer)/SR:.1f}s, "
            f"Transcribed: {consumed_s:.1f}s, "
            f"Remaining: {remaining_s:.1f}s"
        )

    full_text = " ".join(full_text_parts)
    model.display_perf_statistics()
    print(f"\nFinal transcript:\n{full_text}")
    return full_text


def generateResponses(model, processor):
    while True:
        audio_path = input("Enter audio file path (or 'quit' to exit): ").strip()
        if audio_path.lower() == "quit":
            break

        if not os.path.exists(audio_path):
            print(f"Error: File not found at {audio_path}, using {AUDIO_CLIP}.")
            audio_path = AUDIO_CLIP

        input_prompt = input(
            "Enter transcription prompt (optional, default 'Transcribe to english'): "
        ).strip()
        if not input_prompt:
            input_prompt = PROMPT

        audio_input, sr = sf.read(audio_path)

        if sr != SR:
            print(f"Resampling from {sr}Hz to {SR}Hz")
            audio_input = librosa.resample(audio_input, orig_sr=sr, target_sr=SR)

        if len(audio_input.shape) > 1:
            audio_input = audio_input.mean(axis=1)

        audio_input = audio_input.astype(np.float32)
        duration = len(audio_input) / SR
        print(f"Audio Duration: {duration:.1f}s")

        print("\n--- Streaming Transcription ---")
        stream_transcribe(model, processor, audio_input)

        print("\n" + "=" * 60)
        tps = model._generated_tokens_count / max(
            model._token_generation_time, 0.001
        )
        print(f"TTFT: {model._ttft:.2f}s, TPS: {tps:.2f} tokens/s")
        print("=" * 60)


if __name__ == "__main__":
    argumentParser = argparse.ArgumentParser(
        description="Streaming Whisper with cross-attention-based audio trimming"
    )
    argumentParser.add_argument(
        "--model_id",
        default=MODEL_ID,
        help="Model identifier (processor from Hf Hub)",
    )
    argumentParser.add_argument(
        "--model_path", default=MODEL_PATH, help="Path to model DVM"
    )
    args = argumentParser.parse_args()
    model, processor = load_model(args.model_path, args.model_id)
    generateResponses(model, processor)
    del model
