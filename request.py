# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import requests
from transformers import AutoTokenizer


os.environ["LMCACHE_USE_EXPERIMENTAL"] = "True"
os.environ["VLLM_USE_V1"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["VLLM_FLASH_ATTN_VERSION"] = "3"

long_context = ""
with open("/home/wxt/open_sources/vllm/examples/offline_inference/basic/man-bash.txt", "r") as f:
    long_context = f.read()

# a truncation of the long context for the --max-model-len 16384
# if you increase the --max-model-len, you can decrease the truncation i.e.
# use more of the long context
long_context = long_context[:155000]

tokenizer = AutoTokenizer.from_pretrained(
    "/data/models/Llama-3.1-8B-Instruct")
question = "Summarize bash in 2 sentences."

prompt = f"{long_context}\n\n{question}"
prompt1 = f"{long_context[1:]}\n\n{question}"
prompt2 = f"{long_context[2:]}\n\n{question}"
prompt3 = f"{long_context[3:]}\n\n{question}"
prompt7 = f"{long_context[4:]}\n\n{question}"
prompt8 = f"{long_context[5:]}\n\n{question}"
prompt9 = f"{long_context[6:]}\n\n{question}"
prompt10 = f"{long_context[7:]}\n\n{question}"
prompt4 = f"{long_context[:75000]} {long_context[:75000]}\n\n{question}"

prompt5 = f"{long_context[:75000]}\n\n{question}"
prompt6 = f"{long_context[:75000]} {long_context[2:75000]}\n\n{question}"

print(f"Prompt length: {len(tokenizer.encode(prompt))} tokens")

cutoff_index = int(len(long_context) * 0.95)
prompt_ = f"{long_context[:cutoff_index]}\n\n{question}"
# prompts = [
#     prompt,
#     prompt,
#     prompt,
#     prompt3
# ]
# Sample prompts.
prompts = [
    prompt,
    prompt1,
    prompt2,
    prompt3,
    # prompt4,
    # prompt5,
    # prompt6,
]
# 0% 复用

prompts2 = [
    prompt,
    prompt1,
    prompt2,
    prompt5,
]
# 100% 复用

# prompts3 = [
#     prompt7,
#     prompt8,
#     prompt9,
#     prompt10,
#     # prompt4,
#     # prompt5,
#     # prompt6,
# ]
# Create a sampling params object.
sampling_params = {
    "temperature": 0.8,
    "top_p": 0.95,
    # "max_tokens": 1024,
}


def online_generate(prompts: list[str], sampling_params: dict):
    base_url = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8123/v1")
    model = os.getenv("VLLM_MODEL", "Llama-3.1-8B-Instruct")
    api_key = os.getenv("VLLM_API_KEY", "EMPTY")
    timeout = int(os.getenv("VLLM_REQUEST_TIMEOUT", "600"))

    payload = {
        "model": model,
        "prompt": prompts,
        **sampling_params,
    }
    resp = requests.post(
        f"{base_url}/completions",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def main():
    # Generate texts from prompts through online vLLM serve API.
    result = online_generate(prompts, sampling_params)
    print("\nGenerated Outputs (prompts):\n" + "-" * 60)
    for choice in sorted(result["choices"], key=lambda x: x["index"]):
        generated_text = choice["text"]
        print(f"Output:    {generated_text!r}")
        print("-" * 60)

    result2 = online_generate(prompts2, sampling_params)
    print("\nGenerated Outputs (prompts2):\n" + "-" * 60)
    for choice in sorted(result2["choices"], key=lambda x: x["index"]):
        generated_text = choice["text"]
        print(f"Output:    {generated_text!r}")
        print("-" * 60)


if __name__ == "__main__":
    main()
