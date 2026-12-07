#!/bin/bash
# usage: prio_ab.sh VARIANT [scenarios]    VARIANT: stock | devoff | devon      (Studio 2, test box; production settings otherwise)
#   stock  = the installed fork tag as-is           devoff = dev tree, new env knobs unset (must equal stock)
#   devon  = dev tree with the production recipe: priority queue, reserve 1, bg K=4, 3 checkpoints/request, 24 entries
set -u
V=${1:-stock}; SC=${2:-replay,two,flood,protect,alone}
PY=~/llm/current/bin/python
M=/Users/adam.durham/.exo/models/mlx-community--Qwen4-35B-A3B-oQ8e-mtp
D=/Users/adam.durham/.exo/models/qwen4-35b-a3b-oQ8e-mtp-drafter
PORT=52610
pkill -f "mlx_vlm.server.*$PORT"; for i in $(seq 1 60); do pgrep -f "mlx_vlm.server.*$PORT" >/dev/null || break; sleep 1; done
for i in $(seq 1 30); do f=$(memory_pressure | awk '/free percentage/ {gsub("%","",$5); print $5}'); [ "${f:-0}" -ge 90 ] && break; sleep 2; done
PP=""; EXTRA=""; ENTRIES=8
case $V in
  devoff) PP="$HOME/llm/dev-fork" ;;
  devon)  PP="$HOME/llm/dev-fork"; ENTRIES=24; EXTRA="MLX_VLM_PRIORITY_QUEUE=1 MLX_VLM_INTERACTIVE_RESERVE=1 MLX_VLM_BG_DECODE_PER_PREFILL=4 MLX_VLM_APC_CHECKPOINTS_PER_REQUEST=3" ;;
  devon2) PP="$HOME/llm/dev-fork"; ENTRIES=24; EXTRA="MLX_VLM_PRIORITY_QUEUE=1 MLX_VLM_INTERACTIVE_RESERVE=1 MLX_VLM_BG_DECODE_PER_PREFILL=4 MLX_VLM_APC_CHECKPOINTS_PER_REQUEST=3 MLX_VLM_SMALL_PROMPT_TOKENS=1500 MLX_VLM_BG_MAX_WAIT_S=25 MLX_VLM_CANCEL_ON_DISCONNECT=1" ;;
  devon3) PP="$HOME/llm/dev-fork"; ENTRIES=24; EXTRA="MLX_VLM_PRIORITY_QUEUE=1 MLX_VLM_INTERACTIVE_RESERVE=1 MLX_VLM_SHORT_RESERVE=1 MLX_VLM_BG_DECODE_PER_PREFILL=4 MLX_VLM_APC_CHECKPOINTS_PER_REQUEST=3 MLX_VLM_SMALL_PROMPT_TOKENS=1500 MLX_VLM_BG_MAX_WAIT_S=25 MLX_VLM_CANCEL_ON_DISCONNECT=1" ;;
  devon4) PP="$HOME/llm/dev-fork"; ENTRIES=24; EXTRA="MLX_VLM_PRIORITY_QUEUE=1 MLX_VLM_INTERACTIVE_RESERVE=1 MLX_VLM_SHORT_RESERVE=1 MLX_VLM_BG_DECODE_PER_PREFILL=4 MLX_VLM_APC_CHECKPOINTS_PER_REQUEST=3 MLX_VLM_SMALL_PROMPT_TOKENS=4000 MLX_VLM_BG_MAX_WAIT_S=25 MLX_VLM_CANCEL_ON_DISCONNECT=1 MLX_VLM_PROTECT_SHORT=1" ;;
  devon5) PP="$HOME/llm/dev-fork"; ENTRIES=24; EXTRA="MLX_VLM_PRIORITY_QUEUE=1 MLX_VLM_INTERACTIVE_RESERVE=1 MLX_VLM_SHORT_RESERVE=1 MLX_VLM_BG_DECODE_PER_PREFILL=4 MLX_VLM_APC_CHECKPOINTS_PER_REQUEST=3 MLX_VLM_SMALL_PROMPT_TOKENS=4000 MLX_VLM_BG_MAX_WAIT_S=25 MLX_VLM_CANCEL_ON_DISCONNECT=1 MLX_VLM_PROTECT_SHORT=1 MLX_VLM_PROTECT_SHORT_MAX_TOKENS=600" ;;
  devon6) PP="$HOME/llm/dev-fork"; ENTRIES=24; EXTRA="MLX_VLM_CANCEL_ON_DISCONNECT=1" ;;
  devon8) PP="$HOME/llm/dev-fork"; ENTRIES=24; EXTRA="MLX_VLM_BG_LABEL_STORE=1 MLX_VLM_PRIORITY_QUEUE=1 MLX_VLM_INTERACTIVE_RESERVE=1 MLX_VLM_SHORT_RESERVE=1 MLX_VLM_BG_DECODE_PER_PREFILL=4 MLX_VLM_APC_CHECKPOINTS_PER_REQUEST=3 MLX_VLM_SMALL_PROMPT_TOKENS=1500 MLX_VLM_BG_MAX_WAIT_S=25 MLX_VLM_CANCEL_ON_DISCONNECT=1" ;;  # devon7 + labelled-background loops keep their prefix
  devon9) PP="$HOME/llm/dev-fork"; ENTRIES=24; EXTRA="MLX_VLM_BG_LABEL_STORE=1 MLX_VLM_BG_ENTRY_MAX=8 MLX_VLM_PRIORITY_QUEUE=1 MLX_VLM_INTERACTIVE_RESERVE=1 MLX_VLM_SHORT_RESERVE=1 MLX_VLM_BG_DECODE_PER_PREFILL=4 MLX_VLM_APC_CHECKPOINTS_PER_REQUEST=3 MLX_VLM_SMALL_PROMPT_TOKENS=1500 MLX_VLM_BG_MAX_WAIT_S=25 MLX_VLM_CANCEL_ON_DISCONNECT=1" ;;  # devon8 + background quota: 8 of the 24 entries
  devon10) PP="$HOME/llm/dev-fork"; ENTRIES=24; EXTRA="MLX_VLM_TOOL_PARSER_DEFAULT=qwen3_coder MLX_VLM_BG_LABEL_STORE=1 MLX_VLM_BG_ENTRY_MAX=8 MLX_VLM_PRIORITY_QUEUE=1 MLX_VLM_INTERACTIVE_RESERVE=1 MLX_VLM_SHORT_RESERVE=1 MLX_VLM_BG_DECODE_PER_PREFILL=4 MLX_VLM_APC_CHECKPOINTS_PER_REQUEST=3 MLX_VLM_SMALL_PROMPT_TOKENS=1500 MLX_VLM_BG_MAX_WAIT_S=25 MLX_VLM_CANCEL_ON_DISCONNECT=1" ;;  # devon9 + default tool parser (production recipe as of .6)
  devon7) PP="$HOME/llm/dev-fork"; ENTRIES=24; EXTRA="MLX_VLM_PRIORITY_QUEUE=1 MLX_VLM_INTERACTIVE_RESERVE=1 MLX_VLM_SHORT_RESERVE=1 MLX_VLM_BG_DECODE_PER_PREFILL=4 MLX_VLM_APC_CHECKPOINTS_PER_REQUEST=3 MLX_VLM_SMALL_PROMPT_TOKENS=1500 MLX_VLM_BG_MAX_WAIT_S=25 MLX_VLM_CANCEL_ON_DISCONNECT=1" ;;  # the production recipe
esac
env ${PP:+PYTHONPATH=$PP} $EXTRA MLX_VLM_PIN_MODEL="$M" MLX_VLM_DECODE_PER_PREFILL=16 MLX_VLM_PREFILL_CAP_ACTIVE=512 \
  APC_CHECKPOINT_ENTRIES=$ENTRIES APC_EXACT_MIN_TOKENS=1024 APC_ENABLED=1 APC_DISK_ENABLED=0 APC_MEMORY_MAX_GB=16 HF_HUB_OFFLINE=1 \
  $PY -m mlx_vlm.server --model "$M" --host 127.0.0.1 --port $PORT --max-tokens 8192 --max-num-seqs 3 --trust-remote-code \
  --draft-model "$D" --draft-kind mtp --draft-block-size 3 > ~/llm/logs/prio-$V.log 2>&1 &
for i in $(seq 1 90); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"model_ready":true' && break; sleep 3; done
echo "variant=$V  entries=$ENTRIES  code=$(env ${PP:+PYTHONPATH=$PP} $PY -c 'import mlx_vlm,sys; print(mlx_vlm.__file__)')  knobs=[${EXTRA:-none}]"
$PY ~/llm/qeval/prio_ab.py $PORT "$M" "$V" "$SC"
echo "--- server log: class/queue_wait lines"; tr -d '\000' < ~/llm/logs/prio-$V.log | grep -a "Prefill started" | sed -E 's/^[0-9-]+ ([0-9:]+),[0-9]+ - INFO - Prefill started: request=(\S+) .*prompt_tokens=([0-9]+).*(class=\S+ queue_wait=\S+)?/\1 \2 \3 \4/' | tail -14
pkill -f "mlx_vlm.server.*$PORT"
echo "PRIO_AB_DONE $V"
