// Package server exposes an authenticated image segmentation sidecar.
package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/json"
	"errors"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"log/slog"
	"math"
	"net/http"
	"sort"
	"time"

	"github.com/goloop/mux"
	"github.com/goloop/resp/v2"
	"github.com/goloop/segment"
)

// Options bounds model work. A blank secret requires an explicit development mode.
type Options struct {
	Secret      string
	Development bool
	Timeout     time.Duration
}
type handler struct {
	engine  segment.Engine
	options Options
	gate    chan struct{}
	hash    [32]byte
	cached  segment.EncodedImage
}
type request struct {
	Image    string          `json:"image"`
	X        *int            `json:"x,omitempty"`
	Y        *int            `json:"y,omitempty"`
	Points   []segment.Point `json:"points,omitempty"`
	Box      *[4]int         `json:"box,omitempty"`
	Clip     *[4]int         `json:"clip,omitempty"`
	Multiple *bool           `json:"multiple,omitempty"`
}
type Ring struct {
	Points [][2]int `json:"points"`
}
type Polygon struct {
	Outer Ring   `json:"outer"`
	Holes []Ring `json:"holes"`
}
type Candidate struct {
	Polygons []Polygon `json:"polygons"`
	Score    float32   `json:"score"`
	Pixels   int       `json:"pixels"`
}
type Response struct {
	SchemaVersion   int         `json:"schema_version"`
	CoordinateSpace string      `json:"coordinate_space"`
	Candidates      []Candidate `json:"candidates"`
	ElapsedMS       int64       `json:"elapsed_ms"`
}

// New returns a handler with one active inference and one immutable cached image.
// Excess work receives 503 immediately. The caller owns and closes the engine.
func New(engine segment.Engine, options Options) (http.Handler, error) {
	if engine == nil || (options.Secret == "" && !options.Development) || options.Timeout <= 0 || options.Timeout > 5*time.Minute {
		return nil, segment.ErrInvalid
	}
	h := &handler{engine: engine, options: options, gate: make(chan struct{}, 1)}
	router := mux.New()
	router.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		_ = resp.JSON(w, map[string]string{"status": "ok", "engine": "mobilesam-onnx"})
	})
	router.HandleFunc("POST /segment", h.segment)
	return router, nil
}
func (h *handler) segment(w http.ResponseWriter, r *http.Request) {
	if subtle.ConstantTimeCompare([]byte(r.Header.Get("X-Segment-Secret")), []byte(h.options.Secret)) != 1 {
		_ = resp.Error(w, http.StatusUnauthorized, "unauthorized")
		return
	}
	select {
	case h.gate <- struct{}{}:
		defer func() { <-h.gate }()
	default:
		w.Header().Set("Retry-After", "1")
		_ = resp.Error(w, http.StatusServiceUnavailable, "segmentation is busy")
		return
	}
	started := time.Now()
	ctx, cancel := context.WithTimeout(r.Context(), h.options.Timeout)
	defer cancel()
	r.Body = http.MaxBytesReader(w, r.Body, 12*1024*1024)
	decoder := json.NewDecoder(r.Body)
	decoder.DisallowUnknownFields()
	var in request
	if err := decoder.Decode(&in); err != nil {
		var limit *http.MaxBytesError
		code := http.StatusBadRequest
		if errors.As(err, &limit) {
			code = http.StatusRequestEntityTooLarge
		}
		_ = resp.Error(w, code, "invalid request")
		return
	}
	if decoder.Decode(new(any)) != io.EOF {
		_ = resp.Error(w, http.StatusBadRequest, "trailing request data")
		return
	}
	raw, err := base64.StdEncoding.DecodeString(in.Image)
	if err != nil {
		_ = resp.Error(w, http.StatusBadRequest, "invalid image encoding")
		return
	}
	config, format, err := image.DecodeConfig(bytes.NewReader(raw))
	if err != nil || (format != "png" && format != "jpeg") || config.Width < 1 || config.Height < 1 || config.Width > 2048 || config.Height > 2048 || config.Width > 1024*1024/config.Height {
		_ = resp.Error(w, http.StatusBadRequest, "image must be PNG or JPEG, at most 1048576 pixels and 2048 per side")
		return
	}
	prompt := segment.Prompt{Points: in.Points, Multiple: true}
	if in.Multiple != nil {
		prompt.Multiple = *in.Multiple
	}
	if in.X != nil || in.Y != nil {
		if in.X == nil || in.Y == nil || len(in.Points) != 0 {
			_ = resp.Error(w, http.StatusBadRequest, "use x and y together, or points")
			return
		}
		prompt.Points = []segment.Point{{X: float32(*in.X), Y: float32(*in.Y), Foreground: true}}
	}
	if in.Box != nil {
		b := image.Rectangle{Min: image.Pt(in.Box[0], in.Box[1]), Max: image.Pt(in.Box[2], in.Box[3])}
		prompt.Box = &b
	}
	bounds := image.Rect(0, 0, config.Width, config.Height)
	if prompt.Validate(bounds) != nil {
		_ = resp.Error(w, http.StatusBadRequest, "invalid prompt")
		return
	}
	var clip *image.Rectangle
	if in.Clip != nil {
		box := image.Rectangle{Min: image.Pt(in.Clip[0], in.Clip[1]), Max: image.Pt(in.Clip[2], in.Clip[3])}
		if box.Empty() || !box.In(bounds) {
			_ = resp.Error(w, http.StatusBadRequest, "invalid clip")
			return
		}
		clip = &box
	}
	var seed *image.Point
	for _, p := range prompt.Points {
		if p.Foreground {
			s := image.Pt(int(math.Floor(float64(p.X))), int(math.Floor(float64(p.Y))))
			seed = &s
			break
		}
	}
	key := sha256.Sum256(raw)
	encoded := h.cached
	if encoded == nil || key != h.hash {
		img, _, err := image.Decode(bytes.NewReader(raw))
		if err != nil {
			_ = resp.Error(w, http.StatusBadRequest, "invalid image")
			return
		}
		encoded, err = h.engine.Encode(ctx, img)
		if err != nil {
			h.failure(w, ctx, err)
			return
		}
		h.cached, h.hash = encoded, key
	}
	masks, err := encoded.Segment(ctx, prompt)
	if err != nil {
		h.failure(w, ctx, err)
		return
	}
	out := Response{SchemaVersion: 1, CoordinateSpace: "pixel-edges", Candidates: []Candidate{}}
	for _, mask := range masks {
		if clip != nil {
			mask, err = segment.Clip(mask, *clip)
			if err != nil {
				h.failure(w, ctx, err)
				return
			}
		}
		region, err := segment.Trace(mask, seed, 0)
		if errors.Is(err, segment.ErrNoRegion) {
			continue
		}
		if err != nil {
			h.failure(w, ctx, err)
			return
		}
		candidate := Candidate{Pixels: region.Pixels, Score: mask.Score, Polygons: make([]Polygon, 0, len(region.Polygons))}
		for _, p := range region.Polygons {
			polygon := Polygon{Outer: ring(p.Outer), Holes: make([]Ring, 0, len(p.Holes))}
			for _, hole := range p.Holes {
				polygon.Holes = append(polygon.Holes, ring(hole))
			}
			candidate.Polygons = append(candidate.Polygons, polygon)
		}
		out.Candidates = append(out.Candidates, candidate)
	}
	if err := ctx.Err(); err != nil {
		h.failure(w, ctx, err)
		return
	}
	sort.SliceStable(out.Candidates, func(i, j int) bool { return out.Candidates[i].Pixels > out.Candidates[j].Pixels })
	out.ElapsedMS = time.Since(started).Milliseconds()
	_ = resp.JSON(w, out)
}
func ring(points []image.Point) Ring {
	out := Ring{Points: make([][2]int, len(points))}
	for i, p := range points {
		out.Points[i] = [2]int{p.X, p.Y}
	}
	return out
}
func (h *handler) failure(w http.ResponseWriter, ctx context.Context, err error) {
	if ctx.Err() != nil {
		_ = resp.Error(w, http.StatusGatewayTimeout, "segmentation timed out or was cancelled")
		return
	}
	slog.Error("segmentation failed", "error", err)
	_ = resp.Error(w, http.StatusInternalServerError, "segmentation failed")
}
