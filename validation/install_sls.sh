#!/bin/sh
# Run with the new conda environment active. Only a private clone is patched.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
vendor=$(mktemp -d)
git clone https://github.com/trustworthyrobotics/adaptive_sls.git "$vendor/adaptive_sls"
git -C "$vendor/adaptive_sls" checkout --detach 3df1ca509d9b5684f31edc911ac07fabe0c737ee
git -C "$vendor/adaptive_sls" apply "$root/validation/admm_index.patch"
python -m pip install --no-deps --no-build-isolation "$vendor/adaptive_sls"
