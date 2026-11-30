#!/usr/bin/env bash
# Run a command with the environment the ZED SDK backend (NEURAL depth) needs on Macchiato:
#   LD_PRELOAD      the DQBUF/STREAMON shim (zed_dqbuf_wait.c) that works around the SDK 5.4 capture race with
#                   this original ZED; without it, open fails with "Corrupted frames were detected".
#   LD_LIBRARY_PATH our SDK copy's TensorRT libs; without it the SDK rejects the cached NEURAL engine and tries
#                   (and fails) to rebuild it ("NEURAL CORRUPTED MODEL").
# Builds the shim into $ZED_HOME/shim on first use.
#   scripts/zed_sdk/zed_env.sh .venv/bin/python scripts/zed_capture.py --backend sdk --depth-mode NEURAL
set -euo pipefail
ZED_HOME=${FEEDING_ZED_HOME:-/pub0/rohan/zed}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SHIM=$ZED_HOME/shim/libzed_dqbuf_wait.so
if [[ ! -f $SHIM || $HERE/zed_dqbuf_wait.c -nt $SHIM ]]; then
  mkdir -p "$ZED_HOME/shim"
  gcc -O2 -Wall -shared -fPIC -o "$SHIM" "$HERE/zed_dqbuf_wait.c" -ldl
fi
export ZED_DIR=${ZED_DIR:-$ZED_HOME/extract}
export LD_PRELOAD=$SHIM${LD_PRELOAD:+:$LD_PRELOAD}
export LD_LIBRARY_PATH=$ZED_HOME/extract/dependencies/ai_dependencies/lib:$ZED_HOME/extract/lib:$ZED_HOME/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
exec "$@"
