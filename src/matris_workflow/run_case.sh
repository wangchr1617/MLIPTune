#!/bin/sh
# Usage: sh run_case.sh CASE_ID /absolute/result-directory launcher args... cp2k.psmp
set -eu
case "$1" in ''|*[!a-zA-Z0-9_.-]*|.|..) exit 2;; esac
case_id=$1
result=$2
shift 2
[ "$#" -gt 0 ] || exit 2
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
[ -d "$here/assets" ] || { echo 'Real CP2K assets were not supplied' >&2; exit 2; }
mkdir -p -- "$result"
result=$(CDPATH= cd -- "$result" && pwd)
lock="$result/.$case_id.lock"
mkdir "$lock" || { echo "Case already running: $case_id" >&2; exit 2; }
trap 'rmdir "$lock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [ -e "$result/$case_id" ]; then
    echo "Result already exists: $result/$case_id" >&2
    exit 2
fi
attempt=$(mktemp -d "$result/.attempt.XXXXXX")
mkdir -p "$attempt/assets" "$attempt/work/case"
cp "$here/assets/"* "$attempt/assets/"
cp "$here/cases/$case_id/input.inp" "$attempt/work/case/input.inp"
cd "$attempt/work/case"
for path in input.inp ../../assets/*; do
    # POSIX launch hosts may provide either of these hash tools.
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$path"
    else
        shasum -a 256 "$path"
    fi
done > "$attempt/input-hashes"
code=0
"$@" -i input.inp > "$attempt/output.log" 2>&1 || code=$?
printf '%s\n' "$code" > "$attempt/exit-code"
cd "$result"
# Unique attempt paths preserve old evidence. No scheduler APIs are called here.
mv "$attempt" "$result/$case_id"
exit "$code"
