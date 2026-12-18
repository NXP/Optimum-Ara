# Copyright 2026 NXP
# SPDX-License-Identifier: Apache-2.0

import os
import sys

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor, AutoConfig
import optimum.ara
from optimum.ara import AraGenerationConfig
from transformers import TextStreamer

MODEL_PATH = "./models/gemma4/"
TOKENIZER_PATH = "/mnt/SE/abhishek.rai/gemma4-baremetal/gemma4-text-app/gemma_hadi_tokenizer/"

INPUT_PROMPT = "Hello, how are you?"


config = AutoConfig.from_pretrained(MODEL_PATH)
print(config)

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

streamer = TextStreamer(tokenizer, stream=sys.stdout)

INPUT_PROMPT = "tell me a joke" # input ("prompt : ")

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": INPUT_PROMPT},
]

inputs = tokenizer.apply_chat_template(
    conversation=messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(inputs)

# inputs = processor.apply_chat_template(
#     messages,
#     tokenize=True,
#     add_generation_prompt=True,
#     return_dict=True,
#     return_tensors="pt",
#     enable_thinking=False
# )
# inputs_len = inputs["input_ids"].shape[-1]

generation_config = AraGenerationConfig.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)

output = model.generate(**inputs, streamer=streamer, generation_config=generation_config)
generated_text = tokenizer.decode(output[0])

print("\n" + "="*50)
print("GENERATED TEXT:")
print("="*50)
print(generated_text)
print("="*50)

del model
