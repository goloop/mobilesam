# syntax=docker/dockerfile:1.7
FROM golang:1.26.10-bookworm AS build
ARG TARGETARCH
COPY --from=native / /native/
RUN case "$TARGETARCH" in amd64) ort_arch=x64;; arm64) ort_arch=aarch64;; *) exit 1;; esac && \
    cp -a "/native/onnxruntime-linux-${ort_arch}-1.31.1" /ort
COPY --from=segmentcore / /src/segment/
COPY . /src/mobilesam/
WORKDIR /src/mobilesam
RUN go work init . ../segment && \
    go work edit -replace=github.com/goloop/segment@v0.0.0=../segment && \
    CGO_ENABLED=1 CGO_CFLAGS=-I/ort/include CGO_LDFLAGS=-L/ort/lib \
    go build -trimpath -o /out/segment ./cmd/segment

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libstdc++6 && \
    apt-get clean
COPY --from=build /ort/lib/libonnxruntime.so* /usr/local/lib/
COPY --from=build /ort/LICENSE /usr/share/doc/onnxruntime/LICENSE
COPY --from=build /ort/ThirdPartyNotices.txt /usr/share/doc/onnxruntime/ThirdPartyNotices.txt
RUN ldconfig
COPY --from=build /out/segment /usr/local/bin/segment
COPY --from=models /encoder.onnx /models/encoder.onnx
COPY --from=models /decoder.onnx /models/decoder.onnx
COPY THIRD_PARTY.md LICENSE /usr/share/doc/mobilesam/
COPY --from=models /MobileSAM-LICENSE /usr/share/doc/mobilesam/MobileSAM-LICENSE
COPY --from=models /Pillow-LICENSE /usr/share/doc/mobilesam/Pillow-LICENSE
USER 65532:65532
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=10s CMD ["segment", "healthcheck"]
ENTRYPOINT ["segment"]
