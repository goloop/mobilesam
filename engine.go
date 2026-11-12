package mobilesam

import (
	"context"
	"fmt"
	"github.com/goloop/segment"
	"image"
	"sync"
)

type Engine struct {
	encoder, decoder *session
	mu               sync.RWMutex
}
type encoded struct {
	engine       *Engine
	embeddings   []float32
	w, h, nw, nh int
}

func New(encoderPath, decoderPath string, threads int) (*Engine, error) {
	if threads < 1 || threads > 64 {
		return nil, segment.ErrInvalid
	}
	e := &Engine{}
	var err error
	e.encoder, err = newSession(encoderPath, threads)
	if err != nil {
		return nil, err
	}
	e.decoder, err = newSession(decoderPath, threads)
	if err != nil {
		e.encoder.close()
		return nil, err
	}
	return e, nil
}
func (e *Engine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.encoder.close()
	e.decoder.close()
	return nil
}
func (e *Engine) Encode(ctx context.Context, img image.Image) (segment.EncodedImage, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if e.encoder.handle == nil {
		return nil, fmt.Errorf("mobilesam: engine is closed")
	}
	if img == nil {
		return nil, segment.ErrInvalid
	}
	w, h := img.Bounds().Dx(), img.Bounds().Dy()
	if w < 1 || h < 1 || w > 16384 || h > 16384 || w > segment.MaxPixels/h {
		return nil, segment.ErrInvalid
	}
	input, nw, nh := preprocess(img)
	out, err := e.encoder.run(ctx, []tensor{{"image", []int64{1, 3, 1024, 1024}, input}}, []string{"embeddings"})
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(out) != 1 || len(out[0].Shape) != 4 || out[0].Shape[0] != 1 || out[0].Shape[1] != 256 || out[0].Shape[2] != 64 || out[0].Shape[3] != 64 {
		return nil, fmt.Errorf("mobilesam: unexpected embedding dimensions")
	}
	return &encoded{e, out[0].Data, w, h, nw, nh}, nil
}
func (i *encoded) Bounds() image.Rectangle { return image.Rect(0, 0, i.w, i.h) }
func (i *encoded) Segment(ctx context.Context, p segment.Prompt) ([]segment.Mask, error) {
	e := i.engine
	e.mu.RLock()
	defer e.mu.RUnlock()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := p.Validate(i.Bounds()); err != nil {
		return nil, err
	}
	if e.decoder.handle == nil {
		return nil, fmt.Errorf("mobilesam: engine is closed")
	}
	coords, labels := []float32{}, []float32{}
	add := func(x, y float32, label float32) {
		coords = append(coords, float32(float64(x)*float64(i.nw)/float64(i.w)), float32(float64(y)*float64(i.nh)/float64(i.h)))
		labels = append(labels, label)
	}
	for _, point := range p.Points {
		label := float32(0)
		if point.Foreground {
			label = 1
		}
		add(point.X, point.Y, label)
	}
	if p.Box != nil {
		add(float32(p.Box.Min.X), float32(p.Box.Min.Y), 2)
		add(float32(p.Box.Max.X), float32(p.Box.Max.Y), 3)
	} else {
		add(0, 0, -1)
	}
	inputs := []tensor{{"image_embeddings", []int64{1, 256, 64, 64}, i.embeddings}, {"point_coords", []int64{1, int64(len(labels)), 2}, coords}, {"point_labels", []int64{1, int64(len(labels))}, labels}, {"mask_input", []int64{1, 1, 256, 256}, make([]float32, 256*256)}, {"has_mask_input", []int64{1}, []float32{0}}, {"orig_im_size", []int64{2}, []float32{float32(i.h), float32(i.w)}}}
	first, last := 0, 1
	if p.Multiple {
		first, last = 1, 4
	}
	masks := make([]segment.Mask, 0, last-first)
	var scores []float32
	valid := true
	_, err := e.decoder.runOutput(ctx, inputs, []string{"masks", "iou_predictions"}, func(index int, shape []int64, values []float32) {
		if index == 1 {
			scores = append([]float32(nil), values...)
			return
		}
		if len(shape) != 4 || shape[0] != 1 || shape[1] != 4 || shape[2] != int64(i.h) || shape[3] != int64(i.w) || len(values) != 4*i.w*i.h {
			valid = false
			return
		}
		for k := first; k < last; k++ {
			pixels := make([]byte, i.w*i.h)
			for j, v := range values[k*i.w*i.h : (k+1)*i.w*i.h] {
				if v > 0 {
					pixels[j] = 1
				}
			}
			masks = append(masks, segment.Mask{Width: i.w, Height: i.h, Pixels: pixels})
		}
	})
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !valid || len(scores) != 4 {
		return nil, fmt.Errorf("mobilesam: unexpected output dimensions")
	}
	for k := range masks {
		masks[k].Score = scores[k+first]
	}
	return masks, nil
}
