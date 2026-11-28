#!/usr/bin/env bash
set -euo pipefail
gcc -O3 -fPIC -shared -nostdlib -fno-stack-protector -fno-asynchronous-unwind-tables \
    -fno-unwind-tables -fno-ident -fvisibility=hidden -Wl,--gc-sections -Wl,-s \
    -Wl,--export-dynamic-symbol=napi_register_module_v1 \
    -o d.node diff.c
ls -lh d.node
readelf -d d.node | head -n 20 || true
