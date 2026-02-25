export TARDIS_CONFIG_FILE="/home/wxt/open_sources/scripts/tardis_config_ol.yaml"
export VLLM_FLASH_ATTN_VERSION=3
export VLLM_USE_V1=1
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# sudo -E /usr/local/cuda/bin/nsys launch \
#     --session-new=mysession \
#     --trace-fork-before-exec=true \
sudo -E /home/wxt/miniconda3/envs/infinikv/bin/vllm serve \
/data/models/Llama-3.1-8B-Instruct/ \
--port 8123 \
--disable-log-requests \
--disable-uvicorn-access-log \
--served-model-name Llama-3.1-8B-Instruct \
--max-model-len 128K \
--max-num-batched-tokens 131072 \
--gpu-memory-utilization 0.7 \
--block-size 128 \
--kv-transfer-config \
    '{"kv_connector":"TardisConnectorV1", "kv_role":"kv_both"}' \