#!/usr/bin/env bash
set -euo pipefail
gcc -O3 -fno-plt -fomit-frame-pointer -fno-builtin -fno-tree-loop-distribute-patterns \
  -fno-stack-protector -fno-asynchronous-unwind-tables -fvisibility=hidden \
  -shared -fPIC -nostdlib -Wl,--build-id=none -Wl,-z,noexecstack -s \
  -DUSE_MAP_POPULATE=1 \
  diff.c -o d.node
nm -D -u d.node || true
ls -la d.node
