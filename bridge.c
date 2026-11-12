#include "bridge.h"

static char* status_error(const OrtApi* api, OrtStatus* status) {
 if (!status) return NULL;
 char* message = strdup(api->GetErrorMessage(status));
 api->ReleaseStatus(status);
 return message;
}
#define TRY(call) do { char* e = status_error(s->api, (call)); if (e) return e; } while (0)

char* segment_new(const char* path, int threads, SegmentSession** out) {
 SegmentSession* s = calloc(1, sizeof(*s));
 *out = s;
 if (!s) return strdup("cannot allocate session");
 s->api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
 if (!s->api) return strdup("ONNX Runtime API unavailable");
 TRY(s->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "mobilesam", &s->env));
 TRY(s->api->DisableTelemetryEvents(s->env));
 TRY(s->api->CreateSessionOptions(&s->options));
 TRY(s->api->SetIntraOpNumThreads(s->options, threads));
 TRY(s->api->SetInterOpNumThreads(s->options, 1));
 TRY(s->api->SetSessionGraphOptimizationLevel(s->options, ORT_ENABLE_ALL));
 TRY(s->api->CreateSession(s->env, path, s->options, &s->session));
 TRY(s->api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &s->memory));
 return NULL;
}
void segment_close(SegmentSession* s) {
 if (!s) return;
 if (s->memory) s->api->ReleaseMemoryInfo(s->memory);
 if (s->session) s->api->ReleaseSession(s->session);
 if (s->options) s->api->ReleaseSessionOptions(s->options);
 if (s->env) s->api->ReleaseEnv(s->env);
 free(s);
}
char* segment_options(SegmentSession* s, OrtRunOptions** out) {
 return status_error(s->api, s->api->CreateRunOptions(out));
}
void segment_terminate(SegmentSession* s, OrtRunOptions* options) {
 OrtStatus* status = s->api->RunOptionsSetTerminate(options);
 if (status) s->api->ReleaseStatus(status);
}
void segment_options_release(SegmentSession* s, OrtRunOptions* options) {
 if (options) s->api->ReleaseRunOptions(options);
}
char* segment_run(SegmentSession* s, OrtRunOptions* options, const char** names, float** data, size_t* lengths, int64_t** shapes, size_t* ranks, size_t n, const char** outputs, size_t m, OrtValue** out) {
 OrtValue** inputs = calloc(n, sizeof(*inputs));
 if (!inputs) return strdup("cannot allocate inputs");
 char* err = NULL;
 for (size_t i = 0; i < n; i++) {
  err = status_error(s->api, s->api->CreateTensorWithDataAsOrtValue(s->memory, data[i], lengths[i]*sizeof(float), shapes[i], ranks[i], ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inputs[i]));
  if (err) goto done;
 }
 err = status_error(s->api, s->api->Run(s->session, options, names, (const OrtValue* const*)inputs, n, outputs, m, out));
 done:
 for (size_t i = 0; i < n; i++) if (inputs[i]) s->api->ReleaseValue(inputs[i]);
 free(inputs);
 return err;
}
char* segment_output(SegmentSession* s, OrtValue* value, float** data, int64_t** shape, size_t* rank, size_t* length) {
 OrtTensorTypeAndShapeInfo* info = NULL;
 TRY(s->api->GetTensorTypeAndShape(value, &info));
 ONNXTensorElementDataType kind;
 char* err = status_error(s->api, s->api->GetTensorElementType(info, &kind));
 if (err) goto done;
 if (kind != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) { err = strdup("expected float32 output"); goto done; }
 err = status_error(s->api, s->api->GetDimensionsCount(info, rank));
 if (err) goto done;
 if (*rank == 0 || *rank > 8) { err = strdup("unexpected output rank"); goto done; }
 *shape = calloc(*rank, sizeof(int64_t));
 if (!*shape) { err = strdup("cannot allocate output shape"); goto done; }
 err = status_error(s->api, s->api->GetDimensions(info, *shape, *rank));
 if (err) goto done;
 err = status_error(s->api, s->api->GetTensorShapeElementCount(info, length));
 if (err) goto done;
 err = status_error(s->api, s->api->GetTensorMutableData(value, (void**)data));
 done:
 if (err) { free(*shape); *shape = NULL; }
 s->api->ReleaseTensorTypeAndShapeInfo(info);
 return err;
}
void segment_release(SegmentSession* s, OrtValue* value) { if (value) s->api->ReleaseValue(value); }
