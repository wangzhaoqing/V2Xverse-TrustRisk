#!/usr/bin/env bash
# Run an inherited command with its frozen model and dataset paths available.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd -P)
legacy=/media/ubuntu/D0DA6771DA6752B0/V2Xverse
cd "$root"
if [[ "$root" -ef "$legacy" ]]; then
    exec "$@"
fi
# /media is private to the child process. The host mount tree is untouched.
# Recreate the original layout on the private mount, including dated packages.
mounts=()
for path in "$root"/* "$root"/.git "$root"/.gitignore "$root"/experiments/* "$root"/vendor/*; do
    mounts+=(--bind "$path" "$legacy/${path##*/}")
done
exec bwrap --bind / / --dev-bind /dev /dev --tmpfs /media --dir "$legacy" \
    "${mounts[@]}" --chdir "$root" -- "$@"
