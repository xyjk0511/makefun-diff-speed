#!/usr/bin/env bash
set -euo pipefail
CFLAGS="-O3 -fno-plt -fomit-frame-pointer -fno-builtin -fno-tree-loop-distribute-patterns -fno-ipa-cp-clone -fno-stack-protector -fno-asynchronous-unwind-tables -fvisibility=hidden -fPIC"
LDFLAGS="-shared -nostdlib -Wl,--build-id=none -Wl,-z,noexecstack -Wl,-z,noseparate-code -Wl,-z,norelro -s"
if [ -n "${PGO_TRAIN_FILES:-}" ]; then
  PGO_DIR="$(mktemp -d)"
  trap 'rm -rf "$PGO_DIR"' EXIT
  printf 'extern int pgo_run_file(const char*,const char*);int main(int c,char**v){for(int i=1;i<c;i++)for(int r=0;r<3;r++)pgo_run_file(v[i],"/dev/null");return 0;}\n' > "$PGO_DIR/t.c"
  gcc $CFLAGS -DPGO_TRAIN_BUILD -fprofile-generate="$PGO_DIR" -c diff.c -o "$PGO_DIR/diff.o"
  gcc -O2 -fprofile-generate="$PGO_DIR" "$PGO_DIR/t.c" "$PGO_DIR/diff.o" -o "$PGO_DIR/t"
  "$PGO_DIR/t" $PGO_TRAIN_FILES
  gcc $CFLAGS -DUSE_MAP_POPULATE=1 -fprofile-use="$PGO_DIR" -fprofile-correction -c diff.c -o "$PGO_DIR/diff.o"
  gcc $LDFLAGS "$PGO_DIR/diff.o" -o d.node
else
  gcc $CFLAGS $LDFLAGS -DUSE_MAP_POPULATE=1 diff.c -o d.node
fi
nm -D -u d.node || true
ls -la d.node
