#!/bin/sh
# Builds the native library (experiments) and the WebAssembly module (browser) from the same source.
set -e; cd "$(dirname "$0")"; mkdir -p build
cc -O3 -march=native -ffp-contract=off -fno-math-errno -shared -fPIC -fno-semantic-interposition -Wl,-Bsymbolic -fvisibility=hidden -o build/engine.so engine/engine.c
if python3 -m ziglang version >/dev/null 2>&1; then
python3 -m ziglang cc -target wasm32-freestanding -O3 -ffp-contract=off -fno-math-errno -msimd128 -mbulk-memory -fvisibility=hidden -nostdlib -Wl,--strip-all -Wl,--no-entry -Wl,--export-dynamic -Wl,--export=__heap_base -Wl,--initial-memory=67108864 -o build/engine.wasm engine/engine.c
else echo "ziglang not installed: skipping wasm"; fi
ls -la build
