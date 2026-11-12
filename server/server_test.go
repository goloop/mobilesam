package server

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"image"
	"image/png"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/goloop/segment"
)

type fakeEngine struct {
	calls   atomic.Int32
	entered chan struct{}
	release chan struct{}
}

func (e *fakeEngine) Close() error { return nil }
func (e *fakeEngine) Encode(ctx context.Context, img image.Image) (segment.EncodedImage, error) {
	e.calls.Add(1)
	return &fakeImage{e: e, bounds: img.Bounds()}, nil
}

type fakeImage struct {
	e      *fakeEngine
	bounds image.Rectangle
}

func (i *fakeImage) Bounds() image.Rectangle { return i.bounds }
func (i *fakeImage) Segment(ctx context.Context, p segment.Prompt) ([]segment.Mask, error) {
	if i.e.entered != nil {
		select {
		case i.e.entered <- struct{}{}:
		default:
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-i.e.release:
		}
	}
	pixels := make([]byte, i.bounds.Dx()*i.bounds.Dy())
	for y := 1; y <= 2; y++ {
		for x := 1; x <= 2; x++ {
			pixels[y*i.bounds.Dx()+x] = 1
		}
	}
	pixels[3*i.bounds.Dx()+3] = 1
	return []segment.Mask{{Width: i.bounds.Dx(), Height: i.bounds.Dy(), Pixels: pixels, Score: .9}}, nil
}
func payload(x, y int) string {
	var buf bytes.Buffer
	_ = png.Encode(&buf, image.NewNRGBA(image.Rect(0, 0, 8, 8)))
	body, _ := json.Marshal(map[string]any{"image": base64.StdEncoding.EncodeToString(buf.Bytes()), "x": x, "y": y})
	return string(body)
}
func call(h http.Handler, body, secret string) *httptest.ResponseRecorder {
	req := httptest.NewRequest("POST", "/segment", bytes.NewBufferString(body))
	req.Header.Set("X-Segment-Secret", secret)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}
func TestAuthenticationCacheAndPixelEdges(t *testing.T) {
	e := &fakeEngine{}
	if _, err := New(e, Options{Timeout: time.Second}); err == nil {
		t.Fatal("blank production secret accepted")
	}
	h, err := New(e, Options{Secret: "test", Timeout: time.Second})
	if err != nil {
		t.Fatal(err)
	}
	body := payload(1, 1)
	if got := call(h, body, ""); got.Code != 401 {
		t.Fatal(got.Code)
	}
	for repeat := 0; repeat < 2; repeat++ {
		got := call(h, body, "test")
		if got.Code != 200 {
			t.Fatal(got.Code, got.Body.String())
		}
		var out Response
		if err := json.Unmarshal(got.Body.Bytes(), &out); err != nil {
			t.Fatal(err)
		}
		if out.SchemaVersion != 1 || out.CoordinateSpace != "pixel-edges" || len(out.Candidates) != 1 || len(out.Candidates[0].Polygons) != 2 || out.Candidates[0].Pixels != 5 {
			t.Fatal(got.Body.String())
		}
	}
	if e.calls.Load() != 1 {
		t.Fatal("same image encoded twice")
	}
	got := call(h, payload(0, 0), "test")
	var out Response
	_ = json.Unmarshal(got.Body.Bytes(), &out)
	if got.Code != 200 || len(out.Candidates) != 0 {
		t.Fatal("background selected unrelated component", got.Body.String())
	}
	for _, body := range []string{`{}`, `{"image":"bad"}`, payload(9, 9), body + ` {}`} {
		if got := call(h, body, "test"); got.Code != 400 {
			t.Fatal(got.Code, got.Body.String())
		}
	}
}
func TestBusyAndInferenceDeadline(t *testing.T) {
	e := &fakeEngine{entered: make(chan struct{}, 1), release: make(chan struct{})}
	h, err := New(e, Options{Development: true, Timeout: 80 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan *httptest.ResponseRecorder, 1)
	go func() { done <- call(h, payload(1, 1), "") }()
	select {
	case <-e.entered:
	case <-time.After(time.Second):
		t.Fatal("request did not start")
	}
	if got := call(h, payload(1, 1), ""); got.Code != 503 {
		t.Fatal("busy request accepted", got.Code)
	}
	select {
	case got := <-done:
		if got.Code != 504 {
			t.Fatal(got.Code)
		}
	case <-time.After(time.Second):
		t.Fatal("deadline did not stop request")
	}
	close(e.release)
	if got := call(h, payload(1, 1), ""); got.Code != 200 {
		t.Fatal("gate retained after cancellation", got.Code)
	}
}
func TestCancelledClient(t *testing.T) {
	e := &fakeEngine{entered: make(chan struct{}, 1), release: make(chan struct{})}
	h, _ := New(e, Options{Development: true, Timeout: time.Second})
	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest("POST", "/segment", bytes.NewBufferString(payload(1, 1))).WithContext(ctx)
	done := make(chan struct{})
	go func() { h.ServeHTTP(httptest.NewRecorder(), req); close(done) }()
	<-e.entered
	cancel()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal(errors.New("client cancellation ignored"))
	}
}
