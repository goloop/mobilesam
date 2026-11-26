#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
: "${ORT_ROOT:?set ORT_ROOT to the ONNX Runtime SDK for this machine}"
: "${MOBILESAM_MODEL_DIR:?set MOBILESAM_MODEL_DIR to the model directory}"
: "${MOBILESAM_MODEL_SHA256:?set MOBILESAM_MODEL_SHA256 to the model checksum file}"
if [[ "$(cat "$ORT_ROOT/VERSION_NUMBER")" != "1.31.1" ]]; then
  echo "ONNX Runtime 1.31.1 is required" >&2
  exit 1
fi
manifest="$(realpath "$MOBILESAM_MODEL_SHA256")"
(cd "$MOBILESAM_MODEL_DIR" && sha256sum encoder.onnx decoder.onnx | cmp - "$manifest")
export GOWORK=off CGO_ENABLED=1
export CGO_CFLAGS="-I$ORT_ROOT/include"
export CGO_LDFLAGS="-L$ORT_ROOT/lib"
export LD_LIBRARY_PATH="$ORT_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
go build -mod=readonly ./...
go vet -mod=readonly ./...
go test -mod=readonly -race -count=1 ./...
