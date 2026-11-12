package mobilesam

import (
	"context"
	"crypto/sha256"
	"errors"
	"image"
	"image/color"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/goloop/segment"
)

func testImage(size int) image.Image {
	out := image.NewNRGBA(image.Rect(5, 7, 5+size, 7+size))
	for y := 7; y < 7+size; y++ {
		for x := 5; x < 5+size; x++ {
			out.SetNRGBA(x, y, color.NRGBA{R: uint8(x * 3), G: uint8(y * 3), B: 80, A: 255})
		}
	}
	return out
}
func TestRuntimeIsolationCancellationAndClose(t *testing.T) {
	root := os.Getenv("MOBILESAM_MODEL_DIR")
	if root == "" {
		t.Skip("set MOBILESAM_MODEL_DIR to the verified encoder and decoder directory")
	}
	engine, err := New(filepath.Join(root, "encoder.onnx"), filepath.Join(root, "decoder.onnx"), 2)
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	var inputs []segment.EncodedImage
	var hashes [][32]byte
	p := segment.Prompt{Points: []segment.Point{{X: 30, Y: 30, Foreground: true}}, Multiple: true}
	for _, size := range []int{64, 96} {
		encoded, err := engine.Encode(context.Background(), testImage(size))
		if err != nil {
			t.Fatal(err)
		}
		masks, err := encoded.Segment(context.Background(), p)
		if err != nil {
			t.Fatal(err)
		}
		if len(masks) != 3 || masks[0].Width != size {
			t.Fatal("unexpected outputs")
		}
		inputs = append(inputs, encoded)
		hashes = append(hashes, sha256.Sum256(masks[0].Pixels))
	}
	var wg sync.WaitGroup
	for k, input := range inputs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for n := 0; n < 3; n++ {
				masks, err := input.Segment(context.Background(), p)
				if err != nil {
					t.Error(err)
					return
				}
				if sha256.Sum256(masks[0].Pixels) != hashes[k] {
					t.Error("another request replaced immutable embedding")
				}
			}
		}()
	}
	wg.Wait()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := inputs[0].Segment(ctx, p); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	// Cancellation while native inference is running must interrupt OrtRun itself.
	input, _, _ := preprocess(testImage(1024))
	ctx, cancel = context.WithCancel(context.Background())
	timer := time.AfterFunc(20*time.Millisecond, cancel)
	started := time.Now()
	_, err = engine.encoder.run(ctx, []tensor{{Name: "image", Shape: []int64{1, 3, 1024, 1024}, Data: input}}, []string{"embeddings"})
	timer.Stop()
	cancel()
	if !errors.Is(err, context.Canceled) {
		t.Fatal("in-flight cancellation ignored", err)
	}
	if time.Since(started) > 3*time.Second {
		t.Fatal("cancelled inference took too long")
	}
	if _, err := inputs[0].Segment(context.Background(), p); err != nil {
		t.Fatal("cancel poisoned later runs", err)
	}
	if err := engine.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := inputs[0].Segment(context.Background(), p); err == nil {
		t.Fatal("closed engine accepted inference")
	}
}
