#!/bin/sh
# Usage: sh run_case.sh CASE_ID RESULT_DIRECTORY launcher args... vasp_std
set -eu
umask 077
[ "$#" -ge 3 ] || exit 2
case "$1" in ''|*[!a-zA-Z0-9_.-]*|.|..) exit 2;; esac
case_id=$1
results=$2
shift 2
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
inputs="$here/cases/$case_id"
mkdir -p -- "$results"
results=$(CDPATH= cd -- "$results" && pwd)
lock="$results/.$case_id.lock"
mkdir "$lock" || { echo "Case already running: $case_id" >&2; exit 2; }
attempt=
work=
cleanup() {
    if [ -n "$work" ]; then rm -rf -- "$work"; fi
    if [ -n "$attempt" ]; then rm -rf -- "$attempt"; fi
    rmdir "$lock"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
test ! -e "$results/$case_id" || { echo "Result already exists: $results/$case_id" >&2; exit 2; }

# The execution directory is private node-local scratch. The result directory
# receives only stdout, XML, the exit code, and the input checksum ledger.
work=$(mktemp -d /tmp/mliptune-vasp.XXXXXX)
attempt=$(mktemp -d "$results/.attempt.XXXXXX")

checksum() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

cd "$work"
for name in INCAR KPOINTS POSCAR; do
    cp "$inputs/$name" "$name"
    printf '%s  %s\n' "$(checksum "$name")" "$name"
done > "$attempt/input-hashes"
: > POTCAR
tab=$(printf '\t')
while IFS="$tab" read -r name expected source; do
    case "$name" in
        POTCAR)
            source=${MLIPTUNE_VASP_POTCAR:-$source}
            ;;
        */POTCAR)
            symbol=${name%/POTCAR}
            case "$symbol" in ''|*[!A-Za-z]*) exit 2;; esac
            if [ -n "${MLIPTUNE_VASP_ASSET_ROOT:-}" ]; then
                source="$MLIPTUNE_VASP_ASSET_ROOT/$name"
            fi
            ;;
        *) exit 2;;
    esac
    test -f "$source" || { echo "Missing external VASP asset: $name" >&2; exit 2; }
    cp "$source" component
    actual=$(checksum component)
    test "$actual" = "$expected" || { echo "External VASP asset hash mismatch: $name" >&2; exit 2; }
    cat component >> POTCAR
    rm -f component
    printf '%s  external/%s\n' "$actual" "$name" >> "$attempt/input-hashes"
done < "$inputs/external-assets.tsv"
test -s POTCAR || { echo "Empty VASP POTCAR" >&2; exit 2; }

code=0
"$@" > "$attempt/output.log" 2>&1 || code=$?
if [ -f vasprun.xml ]; then cp vasprun.xml "$attempt/vasprun.xml"; fi
printf '%s\n' "$code" > "$attempt/exit-code"
cd "$results"
mv "$attempt" "$results/$case_id"
attempt=
exit "$code"
