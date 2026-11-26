# Contributing

Open pull requests against `v0`. Include your Go version, platform and ONNX
Runtime version when reporting adapter issues.

Follow the [build instructions](README.md#segment-an-image) to configure CGO.
Set `MOBILESAM_MODEL_DIR` to the directory containing both exported models to
exercise the encoder and decoder during tests.

```sh
GOWORK=off go vet ./...
GOWORK=off go test -race ./...
```

See the [code of conduct](CODE_OF_CONDUCT.md).
