package collection

import (
	"image"
	"math"
)

// detectFaceFocal estimates a portrait/face focal point (x%, y% in 0..100) on
// an already-upright thumbnail image using pure CPU in <1ms (downsampled to
// <=64px, YCbCr skin-tone + internal facial detail saliency via 2D integral
// images). Returns ok=false when no confident face candidate is found so
// non-portrait / uncertain images keep their default framing.
func detectFaceFocal(src *image.RGBA) (fx, fy int, ok bool) {
	if src == nil {
		return 0, 0, false
	}
	b := src.Bounds()
	sw, sh := b.Dx(), b.Dy()
	if sw < 16 || sh < 16 {
		return 0, 0, false
	}

	// Downsample to <=64px on the longest side (~2k-4k pixels total -> <0.3ms).
	const maxDim = 64
	w, h := sw, sh
	if w > maxDim || h > maxDim {
		if w >= h {
			w, h = maxDim, max(16, h*maxDim/w)
		} else {
			w, h = max(16, w*maxDim/h), maxDim
		}
	}

	n := w * h
	luma := make([]float64, n)
	skin := make([]float64, n)

	for y := 0; y < h; y++ {
		sy := b.Min.Y + (y*sh+sh/2)/h
		if sy >= b.Max.Y {
			sy = b.Max.Y - 1
		}
		for x := 0; x < w; x++ {
			sx := b.Min.X + (x*sw+sw/2)/w
			if sx >= b.Max.X {
				sx = b.Max.X - 1
			}
			off := src.PixOffset(sx, sy)
			r := float64(src.Pix[off])
			g := float64(src.Pix[off+1])
			bl := float64(src.Pix[off+2])

			// BT.601 YCbCr
			Y := 0.299*r + 0.587*g + 0.114*bl
			Cb := 128.0 - 0.168736*r - 0.331264*g + 0.5*bl
			Cr := 128.0 + 0.5*r - 0.418688*g - 0.081312*bl

			idx := y*w + x
			luma[idx] = Y / 255.0
			skin[idx] = skinScore(Y, Cb, Cr)
		}
	}

	// Compute local luminance gradient (eyes, eyebrows, mouth, nose create
	// strong internal contrast inside a face, unlike flat arms/legs/walls).
	// Also track skin-adjacent contrast (eyes/brows are dark pixels right inside
	// a skin region, so compute gradient over all pixels in the window).
	edge := make([]float64, n)
	for y := 1; y < h-1; y++ {
		row := y * w
		for x := 1; x < w-1; x++ {
			gx := math.Abs(luma[row+x+1] - luma[row+x-1])
			gy := math.Abs(luma[row+w+x] - luma[row-w+x])
			e := gx + gy
			if e > 1.0 {
				e = 1.0
			}
			edge[row+x] = e
		}
	}

	// 2D summed-area tables (size (w+1) x (h+1)) for O(1) window sums.
	stride := w + 1
	satSkin := make([]float64, (h+1)*stride)
	satEdge := make([]float64, (h+1)*stride)
	for y := 0; y < h; y++ {
		var rs, re float64
		for x := 0; x < w; x++ {
			idx := y*w + x
			rs += skin[idx]
			re += edge[idx]
			satSkin[(y+1)*stride+x+1] = satSkin[y*stride+x+1] + rs
			satEdge[(y+1)*stride+x+1] = satEdge[y*stride+x+1] + re
		}
	}
	boxSum := func(sat []float64, x0, y0, x1, y1 int) float64 {
		if x0 < 0 {
			x0 = 0
		}
		if y0 < 0 {
			y0 = 0
		}
		if x1 > w {
			x1 = w
		}
		if y1 > h {
			y1 = h
		}
		if x1 <= x0 || y1 <= y0 {
			return 0
		}
		return sat[y1*stride+x1] - sat[y0*stride+x1] - sat[y1*stride+x0] + sat[y0*stride+x0]
	}

	minSide := min(w, h)
	scales := []float64{0.14, 0.21, 0.30, 0.42}
	var bestScore float64
	bestCX, bestCY := 0.5, 0.5

	for _, sc := range scales {
		win := max(5, int(math.Round(float64(minSide)*sc)))
		if win > w || win > h {
			continue
		}
		area := float64(win * win)
		pad := max(2, win/2)
		step := max(1, win/4)
		for y0 := 0; y0 <= h-win; y0 += step {
			y1 := y0 + win
			cy := (float64(y0+y1) * 0.5) / float64(h)
			// Gentle upper-frame preference for heads over bare legs/arms.
			upperPrior := 1.0
			if cy > 0.45 {
				upperPrior = math.Max(0.50, 1.0-(cy-0.45)*0.9)
			}
			for x0 := 0; x0 <= w-win; x0 += step {
				x1 := x0 + win
				sSum := boxSum(satSkin, x0, y0, x1, y1)
				skinMean := sSum / area
				if skinMean < 0.25 || skinMean > 0.94 {
					continue
				}
				// Require internal detail (eyes/mouth/nose), rejecting flat walls/legs.
				edgeMean := boxSum(satEdge, x0, y0, x1, y1) / area
				if edgeMean < 0.045 {
					continue
				}
				// Surround contrast: a face is surrounded by hair/clothes/background
				// rather than sitting inside an expanse of uniform skin-colored wall.
				ox0, oy0, ox1, oy1 := max(0, x0-pad), max(0, y0-pad), min(w, x1+pad), min(h, y1+pad)
				outerArea := float64((ox1-ox0)*(oy1-oy0)) - area
				surroundSkin := 0.0
				if outerArea > 0 {
					surroundSkin = (boxSum(satSkin, ox0, oy0, ox1, oy1) - sSum) / outerArea
				}
				if skinMean-surroundSkin < 0.06 {
					continue
				}
				contrast := 1.0 + math.Min(1.0, (skinMean-surroundSkin)*2.0)
				// Cap skinMean contribution around 0.65 so partial face+eyes scores
				// as strongly as solid skin.
				sTerm := math.Min(skinMean, 0.70)
				eTerm := math.Min(edgeMean, 0.30)
				score := sTerm * eTerm * contrast * upperPrior
				if score > bestScore {
					bestScore = score
					bestCX = (float64(x0+x1) * 0.5) / float64(w)
					bestCY = cy
				}
			}
		}
	}

	// Confidence gate: if nothing clearly resembles a face, leave framing alone.
	if bestScore < 0.025 {
		return 0, 0, false
	}

	fx = min(90, max(10, int(math.Round(bestCX*100))))
	fy = min(90, max(10, int(math.Round(bestCY*100))))
	return fx, fy, true
}

// skinScore returns a soft [0..1] human skin-tone probability in YCbCr.
func skinScore(Y, Cb, Cr float64) float64 {
	if Y < 40 || Cr-Cb < 12 {
		return 0
	}
	// Standard YCbCr skin locus: Cb in [77..127], Cr in [133..173] with soft margin.
	cb := band(Cb, 77, 127, 6)
	if cb == 0 {
		return 0
	}
	cr := band(Cr, 133, 173, 6)
	if cr == 0 {
		return 0
	}
	return cb * cr
}

func band(v, lo, hi, soft float64) float64 {
	if v >= lo && v <= hi {
		return 1
	}
	if v < lo && v > lo-soft {
		return (v - (lo - soft)) / soft
	}
	if v > hi && v < hi+soft {
		return (hi + soft - v) / soft
	}
	return 0
}
