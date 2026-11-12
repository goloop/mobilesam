#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "onnxruntime_c_api.h"
typedef struct {
 const OrtApi *api;
 OrtEnv *env;
 OrtSessionOptions *options;
 OrtSession *session;
 OrtMemoryInfo *memory;
} SegmentSession;
char* segment_new(const char*, int, SegmentSession**);
void segment_close(SegmentSession*);
char* segment_options(SegmentSession*, OrtRunOptions**);
void segment_terminate(SegmentSession*, OrtRunOptions*);
void segment_options_release(SegmentSession*, OrtRunOptions*);
char* segment_run(SegmentSession*, OrtRunOptions*, const char**, float**, size_t*, int64_t**, size_t*, size_t, const char**, size_t, OrtValue**);
char* segment_output(SegmentSession*, OrtValue*, float**, int64_t**, size_t*, size_t*);
void segment_release(SegmentSession*, OrtValue*);
