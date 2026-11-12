# Dependencies and model provenance

- ONNX Runtime 1.31.1 uses the MIT license. Obtain native libraries from the
  official microsoft/onnxruntime release. Retain its LICENSE and
  ThirdPartyNotices.txt when distributing a runtime image.
- MobileSAM uses the Apache-2.0 license. The model architecture and checkpoint
  come from ChaoningZhang/MobileSAM, revision
  f706ad9c4eb7f219c00d9050e46328518ffb65d2. Retain the upstream license when
  distributing exported encoder and decoder models.
- The bilinear resampling algorithm follows Pillow's Resample.c (11.3.0),
  using its triangle filter, pixel centers and 22-bit coefficient quantization.
  This Go implementation was written for RGB tensors. Retain Pillow's license
  with distributions. The Docker build requires a Pillow-LICENSE artifact.

The Go module does not include native binaries, Python packages or model weights.
The container build consumes verified native and model artifact contexts.
