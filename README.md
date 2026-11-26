[![deps.dev](https://img.shields.io/badge/deps.dev-insights-4c8dbc)](https://deps.dev/go/github.com%2Fgoloop%2Fmobilesam) [![Go Reference](https://img.shields.io/badge/godoc-reference-blue)](https://pkg.go.dev/github.com/goloop/mobilesam) [![License](https://img.shields.io/badge/license-MIT-brightgreen)](https://github.com/goloop/mobilesam/blob/v0/LICENSE) [![Stay with Ukraine](https://img.shields.io/static/v1?label=Stay%20with&message=Ukraine%20♥&color=ffD700&labelColor=0057B8&style=flat)](https://u24.gov.ua/)

# mobilesam

A MobileSAM adapter for `github.com/goloop/segment`, using the ONNX Runtime C
API. Image embeddings are immutable. Separate requests can decode different
images concurrently without replacing shared predictor state.

## Installation

With Go 1.26 or later, add the module to your project.

```sh
go get github.com/goloop/mobilesam
```

Building the adapter also requires a C compiler and ONNX Runtime 1.31.1.
Set the compiler and linker paths as shown below before building or testing.

## Segment an image

```go
engine, err := mobilesam.New("encoder.onnx", "decoder.onnx", 4)
if err != nil {
    return err
}
defer engine.Close()
encoded, err := engine.Encode(ctx, img)
if err != nil {
    return err
}
masks, err := encoded.Segment(ctx, segment.Prompt{
    Points: []segment.Point{{X: 120, Y: 80, Foreground: true}},
    Multiple: true,
})
```

The decoder accepts foreground/background points and a box hint. Multiple mode
returns decoder slots 1-3; single mode returns slot 0. Scores are the model's
quality estimates, not field probabilities. Masks retain original image size.
Context cancellation interrupts the native run. Closing an engine waits for
active calls and invalidates its encoded images. Caller-owned source images
must not be modified while encoding.

Build with CGO, a C compiler and ONNX Runtime 1.31.1 headers/libraries:

```sh
export CGO_CFLAGS="-I/path/to/onnxruntime/include"
export CGO_LDFLAGS="-L/path/to/onnxruntime/lib -Wl,-rpath,/path/to/onnxruntime/lib"
go test ./...
```

Set `MOBILESAM_MODEL_DIR` for tests with actual encoder/decoder models. Without
it, native model tests skip; HTTP handler tests still run. Model exports require
an image encoder with `[1,3,1024,1024]` input and `[1,256,64,64]` embeddings, plus
a decoder exported with dynamic prompt count and all four masks. See
[THIRD_PARTY.md](THIRD_PARTY.md) for model provenance and attribution.

## Checking a release

On Linux, use the ONNX Runtime 1.31.1 SDK for the target architecture and the
trusted encoder and decoder exports. Keep their expected sums from the export
step with the build inputs. The manifest format is the output of
`sha256sum encoder.onnx decoder.onnx`, run in the model directory.

```sh
ORT_ROOT=/absolute/path/to/onnxruntime \
MOBILESAM_MODEL_DIR=/absolute/path/to/models \
MOBILESAM_MODEL_SHA256=/absolute/path/to/models.sha256 \
./scripts/check-release.sh
```

This builds the sidecar, checks the code and runs the real encoder, decoder
and HTTP tests without relying on a local Go workspace.

## HTTP service

`cmd/segment` runs a reusable sidecar on port 8000. Supply `SEGMENT_SECRET`; a
blank secret is permitted only with `APP_ENV=dev` and is logged at startup. Flags include `--threads`,
`--encoder`, `--decoder`, `--addr` and `--timeout`. `segment healthcheck` probes
the default port. Readiness starts after both model sessions have loaded.

`POST /segment` requires `X-Segment-Secret`. Send a base64 PNG/JPEG image with
integer `x` and `y`, or a `points` array of `{X,Y,Foreground}`. Optional `box` and
`clip` use `[minX,minY,maxX,maxY]` with exclusive maxima. `box` is a model hint;
`clip` removes pixels outside that rectangle. `multiple` defaults to true.

Responses have `schema_version:1`, `coordinate_space:"pixel-edges"`, and
`candidates`, each containing `polygons:[{outer:{points:[[x,y],...]},holes:[]}]`,
`score` and `pixels`. Rings omit the repeated closing vertex. The first
foreground point selects its eight-connected component; a background click
returns no candidate. With only a box or background prompts, all predicted
foreground is traced. Candidates sort by selected pixel count. Contours are
exact and are never simplified by the service.

One inference is active at a time; excess work returns 503 with Retry-After.
One image embedding is cached by content hash. JSON is limited to 12 MiB;
images to 1048576 pixels and 2048 per side; prompts to 64 points. Invalid input
returns 400 (oversized JSON: 413), invalid authentication 401, and inference
cancellation/deadline 504. The default model deadline is 60 seconds. Health is
available at `GET /health`. Runtime telemetry is disabled after env creation.

The Dockerfile consumes two named build contexts, `native` and `models`.
`native` contains the official architecture-specific ONNX Runtime directory.
`models` contains encoder.onnx, decoder.onnx, MobileSAM-LICENSE and
Pillow-LICENSE. Weights and native binaries are not included in this repository.

Build the sidecar from the module root.

```sh
docker buildx build --load -t mobilesam \
  --build-context native=/path/to/native \
  --build-context models=/path/to/models .
```

MIT - see [LICENSE](LICENSE).
