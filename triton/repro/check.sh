#!/usr/bin/env bash
# Run in a throwaway directory. Existing Triton checkouts are never used.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"

checkout() {
  local name=$1 sha=$2
  git init -q "$name"
  git -C "$name" fetch -q --depth=1 "https://github.com/triton-inference-server/$name.git" "$sha"
  git -C "$name" checkout -q --detach FETCH_HEAD
  test "$(git -C "$name" rev-parse HEAD)" = "$sha"
}
checkout backend 3901aa5e51a86ada253ae9ce44f82bcb81fe08b2
checkout core 0e256c102549aeffac4c795ae3ec531fb970ac61
checkout common c09e98a47d721fea51913eb3737d37a45d34b431

# Only JSON declarations are referenced by the headers on this test path.
mkdir -p stub/triton/common
echo 'namespace triton::common { struct TritonJson { class Value; }; }' >stub/triton/common/triton_json.h
compile() {
  "${CXX:-g++}" -std=c++17 -O1 -ffunction-sections -fdata-sections -Wl,--gc-sections \
    -include atomic -include cstring -Istub -Icore/include -Ibackend/include -Icommon/include \
    backend/src/backend_input_collector.cc "$here/test.cc" -o "$1"
}

git -C backend apply --check "$here/../skip-empty.patch"
compile original
status=0
./original > original.log || status=$?
cat original.log
test "$status" = 1
grep -qx '28/72 mismatches' original.log
grep -qx 'provided coalesce=0 AEB expected 101 202 got 101 -11' original.log
grep -qx 'provided coalesce=0 AEB expected 101 202 got 101 -22' original.log

git -C backend apply "$here/../skip-empty.patch"
git -C backend diff --check
compile patched
./patched | tee patched.log
grep -qx '0/72 mismatches' patched.log
./patched --exhaustive | tee extended.log
grep -qx '0/26232 mismatches' extended.log
