# Copyright 2026 NXP
# Licensed under the NXP License (LA_OPT_EVAL_DEMO_ONLY)

from transformers import WhisperProcessor
import soundfile as sf
import os
import librosa
import numpy as np
import argparse
from optimum.ara import AraModelForWhisper
from transformers import (
    TextStreamer,
)

MODEL_PATH = "models/whisper_10sec"
MODEL_ID = "openai/whisper-medium"
PROMPT = "Transcribe to english"
AUDIO_CLIP = "/users/skolipara/samples_jfk.wav"

def load_model(modelpath, model_config="openai/whisper-medium"):
    # setup
    processor = WhisperProcessor.from_pretrained(model_config)
    model = AraModelForWhisper.from_pretrained(modelpath)  # Fixed loading
    return model, processor


def chunk_long_audio(audio, sr=16000, chunk_length_s=10.0, overlap_s=0.0):
    """Production-ready chunking for >30s"""
    chunk_samples = int(chunk_length_s * sr)
    overlap_samples = int(overlap_s * sr)
    step_samples = chunk_samples - overlap_samples

    chunks = []
    timestamps = []

    for i in range(0, len(audio), step_samples):
        start = i
        end = min(i + chunk_samples, len(audio))
        chunk = audio[start:end]

        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)), mode="constant")

        chunks.append(chunk)
        timestamps.append((start / sr, end / sr))

    return chunks, timestamps


def stitch_transcripts(chunks_text):
    """Smart stitching - removes overlap duplicates"""
    if len(chunks_text) == 1:
        return chunks_text[0]

    result = [chunks_text[0]]
    for curr in chunks_text[1:]:
        # Remove overlap (find sentence boundary)
        overlap_end = curr[:100].rfind(".")
        if overlap_end > 20:
            new_part = curr[overlap_end + 1 :].strip()
        else:
            new_part = curr[50:].strip()

        if new_part:
            result.append(new_part)

    return " ".join(result)

def callGenerate(audio_input, inputPrompt, forced_decoder_ids):
    inputs = processor(audio_input, sampling_rate=16000, return_tensors="pt")
    # crop to [:,:,:1024] for 10sec whisper
    input_features = inputs.input_features[:,:,:1024]
    
    streamer = TextStreamer(processor.tokenizer, skip_prompt=True)

    generated_ids = model.generate(
        input_features=input_features,
        streamer=streamer,
        target_prompt_pre_mcp=0,
        prompt_ids=processor.tokenizer(
            inputPrompt, return_tensors="pt"
        ).input_ids,
        forced_decoder_ids=forced_decoder_ids,
    )
    final_result = processor.batch_decode(
        generated_ids, skip_special_tokens=True
    )[0]

    model.display_perf_statistics()
    return final_result


def generateResponses(model, processor):

    forced_decoder_ids = [
        tid
        for _, tid in processor.get_decoder_prompt_ids(
            language="english", task="transcribe", no_timestamps=True
        )
    ]
    forced_decoder_ids = [50258] + forced_decoder_ids
    while True:
        audio_path = input("Enter audio file path (or 'quit' to exit): ").strip()
        if audio_path.lower() == "quit":
            break
        # Check that path to audio exists
        if not os.path.exists(audio_path):
            print(f"Error: File not found at {audio_path} using {AUDIO_CLIP}.")
            audio_path = AUDIO_CLIP

        inputPrompt = input(
                "Enter transcription prompt (optional, default to 'Transcribe to English'): "
            ).strip()

        if not inputPrompt:
            inputPrompt = PROMPT

        # Load your audio
        audio_input, sr = sf.read(audio_path)

        if sr != 16000:
            print(
                f"WARNING: Audio sample rate is {sr}Hz, expected 16000Hz for faster processing"
            )
            print(f"Resampling from {sr}Hz to 16000Hz")
            audio_input = librosa.resample(audio_input, orig_sr=sr, target_sr=16000)
        if len(audio_input.shape) > 1:
            audio_input = audio_input.mean(axis=1)

        duration = len(audio_input) / 16000
        print(f"Audio Duration: {duration:.1f}s")

        # AUTO-CHUNK >30s
        if duration > 10:
            print("Long audio detected - auto-chunking...")
            chunks, timestamps = chunk_long_audio(audio_input)

            all_transcripts = []
            for i, chunk in enumerate(chunks):
                print(f"\n--- Chunk {i + 1}/{len(chunks)} ---")
                print(f"Chunk Audio Duration: {len(chunk)/16000:.1f}s")

                text = callGenerate(chunk, inputPrompt, forced_decoder_ids).strip()
                all_transcripts.append(text)

            # Perfect stitching
            final_result = stitch_transcripts(all_transcripts)

        else:
            final_result = callGenerate(audio_input, inputPrompt, forced_decoder_ids)

        print("\n" + "=" * 60)
        print("FINAL RESULT:")
        print("=" * 60)
        print(final_result)

        print("=" * 60)
        print(
            f"TTFT: {model._ttft:.2f}s, TPS: {model._generated_tokens_count / model._token_generation_time:.2f} tokens/s"
        )


if __name__ == "__main__":
    argumentParser = argparse.ArgumentParser()
    argumentParser.add_argument(
        "--model_id",
        default=MODEL_ID,
        help="Model identifier(used to fetch the processor from Hf Hub)",
    )
    argumentParser.add_argument(
        "--model_path", default=MODEL_PATH, help="Path to model weights"
    )
    args = argumentParser.parse_args()
    model, processor = load_model(args.model_path, args.model_id)
    generateResponses(model, processor)

    del model
