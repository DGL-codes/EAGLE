#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY_DIR="${THIRD_PARTY_DIR:-${ROOT_DIR}/third_party}"

mkdir -p "${THIRD_PARTY_DIR}"

clone_at_commit() {
  local name="$1"
  local url="$2"
  local commit="$3"
  local dest="${THIRD_PARTY_DIR}/${name}"

  if [[ ! -d "${dest}/.git" ]]; then
    git clone "${url}" "${dest}"
  else
    echo "[backbone] ${name} already exists; reusing ${dest}"
  fi

  git -C "${dest}" fetch --tags --prune
  git -C "${dest}" checkout "${commit}"
}

clone_at_commit "BERT4ETH" "https://github.com/git-disl/BERT4ETH.git" "9513ea4"
clone_at_commit "ZipZap" "https://github.com/git-disl/ZipZap.git" "9943615"
clone_at_commit "IGT4ETH" "https://github.com/Camus-Code/IGT4ETH.git" "f671061"

cat <<'MSG'

Backbone repositories were cloned into third_party/.
Please follow each upstream repository's license and citation requirements.
MSG
