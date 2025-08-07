#!/bin/bash

##########
# Configuration variables
GPU_IDS=(0)

MASTER_PORT=29451

# Arrays of tasks and generation lengths
TASKS=("gsm8k")
GEN_LENGTHS=(256)
DIFF_STEPS=(128)
MODEL_PATHS=("/home/work/jihoon_wombat_storage/JIHOON/d1_jihoon_grpo_test/diffu-grpo/merged_models/instruct_1epoch_parallel_factor") 
DECODINGS=("low_confidence") # currently top-kmargin not possible for kv caching
KV_CACHINGS=("parallel_factor") 


# if kv_caching == "baseline" : out, nfe = generate(model, input_ids, tokenizer, steps=steps, gen_length=gen_length, block_length=block_length, temperature=temperature, cfg_scale=cfg_scale, remasking=decoding)
# elif kv_caching == "prefix_cache" : out, nfe = generate_with_prefix_cache(model, input_ids, tokenizer, steps=steps, gen_length=gen_length, block_length=block_length, temperature=temperature, cfg_scale=cfg_scale, remasking=decoding)
# elif kv_caching == "parallel" : out, nfe = generate(model, input_ids, tokenizer, steps=steps, gen_length=gen_length, block_length=block_length, temperature=temperature, remasking=decoding, threshold=0.9)
# elif kv_caching == "parallel_factor" : out, nfe = generate(model, input_ids, tokenizer, steps=steps, gen_length=gen_length, block_length=block_length, temperature=temperature, remasking=decoding, factor=1.0)
# elif kv_caching == "prefix_cache_parallel" : out, nfe = generate_with_prefix_cache(model, input_ids, tokenizer, steps=steps, gen_length=gen_length, block_length=block_length, temperature=temperature, remasking=decoding, threshold=0.9)
# elif kv_caching == "dual_cache_parallel" : out, nfe = generate_with_dual_cache(model, input_ids, tokenizer, steps=steps, gen_length=gen_length, block_length=block_length, temperature=temperature, remasking=decoding, threshold=0.9)
# elif kv_caching == "prefix_cache_parallel_factor" : out, nfe = generate_with_prefix_cache(model, input_ids, tokenizer, steps=steps, gen_length=gen_length, block_length=block_length, temperature=temperature, remasking=decoding, factor=1.0)
# elif kv_caching == "dual_cache_parallel_factor" : out, nfe = generate_with_dual_cache(model, input_ids, tokenizer, steps=steps, gen_length=gen_length, block_length=block_length, temperature=temperature, remasking=decoding, factor=1.0)



# Set GPU IDs from command line if provided
if [ $# -gt 0 ]; then
  # Clear default GPU list and add provided GPUs
  GPU_IDS=()
  for arg in "$@"; do
    GPU_IDS+=("$arg")
  done
fi

GPU_LIST=$(IFS=,; echo "${GPU_IDS[*]}")
NUM_GPUS=${#GPU_IDS[@]}
echo "Using GPUs: $GPU_LIST (nproc_per_node=$NUM_GPUS)"

for task in "${TASKS[@]}"; do
  for gen_length in "${GEN_LENGTHS[@]}"; do
    for diffusion_step in "${DIFF_STEPS[@]}"; do
      for model in "${MODEL_PATHS[@]}"; do
        for decoding in "${DECODINGS[@]}"; do
          for caching in "${KV_CACHINGS[@]}"; do
            # Set batch size based on generation length
            if [ "$gen_length" -eq 512 ]; then
            batch_size=4
            else
            batch_size=8
            fi
            
            echo "Running evaluation on $task with gen_length=$gen_length, batch_size=$batch_size"
            
            CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun \
            --nproc_per_node $NUM_GPUS \
            --master_port $MASTER_PORT \
            eval.py \
            --dataset $task \
            --batch_size $batch_size \
            --gen_length $gen_length \
            --diffusion_steps $diffusion_step \
            --decoding $decoding \
            --output_dir "/home/work/jihoon_wombat_storage/JIHOON/d1_jihoon_grpo_test/eval/eval_results_20250730" \
            --model_path $model \
            --seed 42 \
            --block_length 32 \
            --kv_caching $caching
          done
        done
      done
    done
  done
done


echo "All evaluations completed!"
