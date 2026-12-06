#!/bin/bash
# build.sh BASE_TREE CAND_TREE OUT : link two libzstd builds into one A/B driver.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$1; cand=$2; out=$3
work=$(mktemp -d)
for side in base cand; do
  tree=${!side}
  make -s -C "$tree/lib" clean >/dev/null
  make -s -j4 -C "$tree/lib" libzstd.a MOREFLAGS="-g" ZSTD_LIB_DEPRECATED=0 >/dev/null
  cp "$tree/lib/libzstd.a" "$work/$side.a"
  nm --defined-only -g "$work/$side.a" | awk 'NF==3 && $2 ~ /[TDBRVW]/ {print $3" '"$side"'_"$3}' | sort -u > "$work/$side.syms"
  objcopy --redefine-syms="$work/$side.syms" "$work/$side.a" "$work/${side}_p.a"
done
if [ "${SWAP:-0}" = 1 ]; then libs=("$work/cand_p.a" "$work/base_p.a"); else libs=("$work/base_p.a" "$work/cand_p.a"); fi
gcc -O2 -o "$out" "$here/abzstd.c" "${libs[@]}" -lm -lpthread
rm -rf "$work"
echo "built $out"
