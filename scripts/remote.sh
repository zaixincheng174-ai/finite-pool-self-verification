#!/usr/bin/env bash
set -eo pipefail
stage="$1"
if [[ "${4:-}" != worker ]]; then
    cd "/workspace/jmlr4-s2$stage"
    mkdir -p remote-logs
    exec >>"remote-logs/stage_$stage.log" 2>&1
    trap 'rc=$?; echo "$rc" > "remote-logs/stage_$stage.exit.part"; mv "remote-logs/stage_$stage.exit.part" "remote-logs/stage_$stage.exit"' EXIT
    max_secs=$(( $3 - $(date +%s) ))
    (( max_secs > 0 )) || exit 124
    timeout --kill-after=10s "${max_secs}s" bash scripts/remote.sh "$stage" "$2" "$3" worker
    exit $?
fi
source /etc/rp_environment
export HF_HOME=/workspace/stage2-hf HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_XET=1
export STAGE2_RATE="$2" STAGE2_STOP_AT="$3"
export VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
nvidia-smi
python -m pip install --disable-pip-version-check 'vllm==0.11.0' 'transformers==4.56.2' 'huggingface-hub==0.35.3' 'math-verify[antlr4_13_2]==0.8.0'
python -m pip freeze >"remote-logs/packages_$stage.txt"
if [[ "$stage" == e ]]; then
    # Reserve time for the final Qwen batch and the separate Hermes process.
    export STAGE2_STOP_AT="$(( $3 - 900 ))"
    python scripts/stage_e.py
    cp repair/semantic_answer_forms.json scripts/semantic_answer_forms.json
    cp repair/hermes.sqlite runs/hermes.sqlite
    python scripts/repair_hermes_pools.py --score-approved --work repair \
        --inputs repair/inputs --cache runs/hermes.sqlite --output runs/hermes_repair_summary.json \
        | tee remote-logs/hermes_repair.log
else
    python "scripts/run_stage2$stage.py"
fi
