#!/usr/bin/env bash
# Linux/Colab version of start_training.ps1: builds the Java trainer, then starts
# the emulator bridge and the trainer in the background.
# Usage (from the project root):  bash colab/run_colab.sh [all|1-1] [budget] [cuda|cpu]
set -euo pipefail
LEVEL="${1:-all}"
BUDGET="${2:-5000000}"
BACKEND="${3:-cuda}"
# How often the network learns (every N game steps) and how many past steps it remembers.
TRAIN_EVERY="${TRAIN_EVERY:-2}"   # a GPU keeps up; the PC uses 8
REPLAY="${REPLAY:-250000}"      # ~2 GB of heap
cd "$(dirname "$0")/.."
mkdir -p logs

echo "Building the trainer ($BACKEND backend)..."
mvn -q -B -P"$BACKEND" -Djavacpp.platform=linux-x86_64 \
    compile dependency:build-classpath -Dmdep.outputFile=target/cp.txt

stamp=$(date +%Y%m%d-%H%M%S)
for f in train bridge; do [ -f "logs/$f.log" ] && mv "logs/$f.log" "logs/$f-$stamp.log"; done

# Stop anything left over from an earlier run of this script in the same session.
pkill -f com.mario.rl.Trainer || true
pkill -f "python -u server.py" || true
sleep 2

cd gym_bridge
nohup venv/bin/python -u server.py > ../logs/bridge.log 2> ../logs/bridge.err.log &
echo $! > ../logs/bridge.pid
cd ..
for i in $(seq 1 60); do
  curl -s -o /dev/null -X POST localhost:5000/reset -H 'Content-Type: application/json' -d '{}' && break
  sleep 1
done

# No rest breaks on Colab (-Dmario.rest=0); 6 GB heap fits the free tier's ~12 GB RAM.
nohup java -Xmx6g -Dmario.rest=0 -Dmario.trainEvery="$TRAIN_EVERY" -Dmario.replay="$REPLAY" -Djavacpp.platform=linux-x86_64 \
    -cp "target/classes:$(cat target/cp.txt)" com.mario.rl.Trainer "$LEVEL" "$BUDGET" \
    > logs/train.log 2> logs/train.err.log &
echo $! > logs/train.pid
echo "bridge pid $(cat logs/bridge.pid), trainer pid $(cat logs/train.pid)"
