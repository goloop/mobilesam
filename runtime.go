package mobilesam

/*
#cgo LDFLAGS: -lonnxruntime
#include "bridge.h"
*/
import "C"
import (
	"context"
	"errors"
	"unsafe"
)

type tensor struct {
	Name  string
	Shape []int64
	Data  []float32
}
type session struct{ handle *C.SegmentSession }

func cerror(v *C.char) error {
	if v == nil {
		return nil
	}
	defer C.free(unsafe.Pointer(v))
	return errors.New("mobilesam: " + C.GoString(v))
}
func newSession(path string, threads int) (*session, error) {
	p := C.CString(path)
	defer C.free(unsafe.Pointer(p))
	s := &session{}
	if err := cerror(C.segment_new(p, C.int(threads), &s.handle)); err != nil {
		s.close()
		return nil, err
	}
	return s, nil
}
func (s *session) close() {
	if s.handle != nil {
		C.segment_close(s.handle)
		s.handle = nil
	}
}
func mallocSlice[T any](n int, allocs *[]unsafe.Pointer) ([]T, error) {
	var value T
	if n <= 0 || n > 256*1024*1024 {
		return nil, errors.New("mobilesam: invalid allocation size")
	}
	p := C.malloc(C.size_t(n) * C.size_t(unsafe.Sizeof(value)))
	if p == nil {
		return nil, errors.New("mobilesam: cannot allocate tensor")
	}
	*allocs = append(*allocs, p)
	return unsafe.Slice((*T)(p), n), nil
}
func (s *session) run(ctx context.Context, inputs []tensor, outputs []string) ([]tensor, error) {
	return s.runOutput(ctx, inputs, outputs, nil)
}
func (s *session) runOutput(ctx context.Context, inputs []tensor, outputs []string, consume func(int, []int64, []float32)) ([]tensor, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	n, m := len(inputs), len(outputs)
	if n < 1 || n > 16 || m < 1 || m > 16 {
		return nil, errors.New("mobilesam: invalid tensor count")
	}
	allocs := []unsafe.Pointer{}
	defer func() {
		for _, p := range allocs {
			C.free(p)
		}
	}()
	names, err := mallocSlice[*C.char](n, &allocs)
	if err != nil {
		return nil, err
	}
	data, err := mallocSlice[*C.float](n, &allocs)
	if err != nil {
		return nil, err
	}
	shapes, err := mallocSlice[*C.int64_t](n, &allocs)
	if err != nil {
		return nil, err
	}
	sizes, err := mallocSlice[C.size_t](n, &allocs)
	if err != nil {
		return nil, err
	}
	ranks, err := mallocSlice[C.size_t](n, &allocs)
	if err != nil {
		return nil, err
	}
	for i, t := range inputs {
		count := int64(1)
		if len(t.Shape) == 0 || len(t.Shape) > 8 {
			return nil, errors.New("mobilesam: invalid tensor rank")
		}
		for _, d := range t.Shape {
			if d <= 0 || d > 256*1024*1024/count {
				return nil, errors.New("mobilesam: invalid tensor shape")
			}
			count *= d
		}
		if count != int64(len(t.Data)) {
			return nil, errors.New("mobilesam: tensor size mismatch")
		}
		names[i] = C.CString(t.Name)
		allocs = append(allocs, unsafe.Pointer(names[i]))
		sizes[i], ranks[i] = C.size_t(len(t.Data)), C.size_t(len(t.Shape))
		floats, err := mallocSlice[float32](len(t.Data), &allocs)
		if err != nil {
			return nil, err
		}
		copy(floats, t.Data)
		data[i] = (*C.float)(unsafe.Pointer(&floats[0]))
		dims, err := mallocSlice[int64](len(t.Shape), &allocs)
		if err != nil {
			return nil, err
		}
		copy(dims, t.Shape)
		shapes[i] = (*C.int64_t)(unsafe.Pointer(&dims[0]))
	}
	outnames, err := mallocSlice[*C.char](m, &allocs)
	if err != nil {
		return nil, err
	}
	values, err := mallocSlice[*C.OrtValue](m, &allocs)
	if err != nil {
		return nil, err
	}
	clear(values)
	for i, name := range outputs {
		outnames[i] = C.CString(name)
		allocs = append(allocs, unsafe.Pointer(outnames[i]))
	}
	defer func() {
		for _, v := range values {
			if v != nil {
				C.segment_release(s.handle, v)
			}
		}
	}()
	var options *C.OrtRunOptions
	if err := cerror(C.segment_options(s.handle, &options)); err != nil {
		return nil, err
	}
	defer C.segment_options_release(s.handle, options)
	done, joined := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(joined)
		select {
		case <-ctx.Done():
			C.segment_terminate(s.handle, options)
		case <-done:
		}
	}()
	runErr := cerror(C.segment_run(s.handle, options, &names[0], &data[0], &sizes[0], &shapes[0], &ranks[0], C.size_t(n), &outnames[0], C.size_t(m), &values[0]))
	close(done)
	<-joined
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if runErr != nil {
		return nil, runErr
	}
	out := make([]tensor, m)
	for i, v := range values {
		var p *C.float
		var dims *C.int64_t
		var rank, length C.size_t
		if err := cerror(C.segment_output(s.handle, v, &p, &dims, &rank, &length)); err != nil {
			return nil, err
		}
		if length > 256*1024*1024 {
			C.free(unsafe.Pointer(dims))
			return nil, errors.New("mobilesam: output too large")
		}
		out[i] = tensor{Name: outputs[i], Shape: append([]int64(nil), unsafe.Slice((*int64)(unsafe.Pointer(dims)), int(rank))...)}
		C.free(unsafe.Pointer(dims))
		floats := unsafe.Slice((*float32)(unsafe.Pointer(p)), int(length))
		if consume == nil {
			out[i].Data = append([]float32(nil), floats...)
		} else {
			consume(i, out[i].Shape, floats)
		}
	}
	return out, nil
}
