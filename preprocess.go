package mobilesam

import (
	"image"
	"image/color"
	"math"
)

// Bilinear resampling uses pixel centres, a triangle antialias filter and
// 22-bit rounded coefficients compatible with Pillow's RGB resize path.
// See THIRD_PARTY.md for the resampling algorithm attribution.
type weights struct {
	start int
	coeff []int64
}

func filter(in, out int) []weights {
	result := make([]weights, out)
	scale := float64(in) / float64(out)
	support := math.Max(1, scale)
	for i := range result {
		center := (float64(i) + .5) * scale
		lo := max(0, int(center-support+.5))
		hi := min(in, int(center+support+.5))
		c := make([]float64, hi-lo)
		sum := 0.0
		for j := range c {
			c[j] = math.Max(0, 1-math.Abs((float64(lo+j)-center+.5)/support))
			sum += c[j]
		}
		result[i] = weights{start: lo, coeff: make([]int64, len(c))}
		for j, v := range c {
			result[i].coeff[j] = int64(v/sum*(1<<22) + .5)
		}
	}
	return result
}
func rgb(img image.Image) []byte {
	b := img.Bounds()
	out := make([]byte, b.Dx()*b.Dy()*3)
	for y := 0; y < b.Dy(); y++ {
		for x := 0; x < b.Dx(); x++ {
			c := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
			i := (y*b.Dx() + x) * 3
			out[i], out[i+1], out[i+2] = c.R, c.G, c.B
		}
	}
	return out
}
func resized(img image.Image, nw, nh int) []byte {
	w, h := img.Bounds().Dx(), img.Bounds().Dy()
	src := rgb(img)
	tmp := make([]byte, nw*h*3)
	dst := make([]byte, nw*nh*3)
	if w == nw {
		copy(tmp, src)
	} else {
		for x, k := range filter(w, nw) {
			for y := 0; y < h; y++ {
				for c := 0; c < 3; c++ {
					sum := int64(1 << 21)
					for j, v := range k.coeff {
						sum += int64(src[(y*w+k.start+j)*3+c]) * v
					}
					tmp[(y*nw+x)*3+c] = byte(max(0, min(255, sum>>22)))
				}
			}
		}
	}
	if h == nh {
		copy(dst, tmp)
	} else {
		for y, k := range filter(h, nh) {
			for x := 0; x < nw; x++ {
				for c := 0; c < 3; c++ {
					sum := int64(1 << 21)
					for j, v := range k.coeff {
						sum += int64(tmp[((k.start+j)*nw+x)*3+c]) * v
					}
					dst[(y*nw+x)*3+c] = byte(max(0, min(255, sum>>22)))
				}
			}
		}
	}
	return dst
}
func preprocess(img image.Image) ([]float32, int, int) {
	w, h := img.Bounds().Dx(), img.Bounds().Dy()
	scale := 1024.0 / float64(max(w, h))
	nw, nh := max(1, int(float64(w)*scale+.5)), max(1, int(float64(h)*scale+.5))
	pixels := resized(img, nw, nh)
	out := make([]float32, 3*1024*1024)
	mean := [3]float32{123.675, 116.28, 103.53}
	std := [3]float32{58.395, 57.12, 57.375}
	for y := 0; y < nh; y++ {
		for x := 0; x < nw; x++ {
			for c := 0; c < 3; c++ {
				out[c*1024*1024+y*1024+x] = (float32(pixels[(y*nw+x)*3+c]) - mean[c]) / std[c]
			}
		}
	}
	return out, nw, nh
}
