package photocheck

// The crop op: each photo cut to a window (fractions of the upright photo)
// and optionally scaled, like a bulk crop tool. It goes through rewrite, so
// the original is kept in .set_aside/ (restore {files: [it]} puts it back),
// the caption stays paired and the thumbs and trainer caches are purged.

import (
	"fmt"
	"image"
	"math"
	"path"
	"strings"

	xdraw "golang.org/x/image/draw"
)

// cropMaxSide bounds a crop's output side (the trainer buckets far below it).
const cropMaxSide = 8192

func (f *fixer) crop(crops []Crop) error {
	if len(crops) == 0 {
		return badRequest("crop needs crops: [{file, x, y, w, h, width?, height?}]")
	}
	seen := map[string]bool{}
	for _, c := range crops {
		if c.File == "" {
			return badRequest("crop: every crop needs a file")
		}
		if seen[c.File] {
			return badRequest("crop: %s is listed twice", c.File)
		}
		seen[c.File] = true
		if !(c.X >= 0 && c.Y >= 0 && c.W > 0 && c.H > 0 && c.X+c.W <= 1.0001 && c.Y+c.H <= 1.0001) {
			return badRequest("crop: %s: x, y, w and h are fractions of the photo (0..1) and the window must fit inside it", c.File)
		}
		if c.Width < 0 || c.Height < 0 || c.Width > cropMaxSide || c.Height > cropMaxSide {
			return badRequest("crop: %s: width and height must be 0 to %d", c.File, cropMaxSide)
		}
		e := f.item(c.File)
		if e == nil {
			return badRequest("crop: %s is not a photo in this dataset", c.File)
		}
		ext := strings.ToLower(path.Ext(c.File))
		switch ext {
		case ".jpg", ".jpeg", ".png":
		default: // webp, bmp, gif, ...: written as JPEG, or PNG when it has transparency
			ext = ".jpg"
			if e.m != nil && e.m.Alpha > 0 {
				ext = ".png"
			}
		}
		c := c
		write := func(src, dst string) error {
			defer analysis.holdBig(src)()
			img, ex, err := decodeUpright(src)
			if err != nil {
				return err
			}
			out := cropImage(img, c)
			ex.Orientation = 1
			return writeImage(dst, out, ex)
		}
		var outW, outH int
		if e.m != nil && e.m.Width > 0 && e.m.Height > 0 {
			w, h := e.m.Width, e.m.Height
			if e.m.Orientation >= 5 { // stored sideways: the upright photo is h x w
				w, h = h, w
			}
			outW, outH = cropSize(w, h, c)
		}
		patch := func(m *Metrics) {
			if outW > 0 {
				m.Width, m.Height, m.Orientation = outW, outH, 1
			}
		}
		reason := "cropped"
		if outW > 0 {
			reason = fmt.Sprintf("cropped to %dx%d", outW, outH)
		}
		if err := f.rewrite(e, ext, "crop", reason, write, patch); err != nil {
			return err
		}
	}
	return nil
}

// windowRect is c's window in pixels of a w x h photo, clamped to at least 1 px.
func windowRect(w, h int, c Crop) image.Rectangle {
	if w <= 0 || h <= 0 {
		return image.Rectangle{}
	}
	x0 := min(max(0, int(math.Round(c.X*float64(w)))), w-1)
	y0 := min(max(0, int(math.Round(c.Y*float64(h)))), h-1)
	x1 := min(max(x0+1, int(math.Round((c.X+c.W)*float64(w)))), w)
	y1 := min(max(y0+1, int(math.Round((c.Y+c.H)*float64(h)))), h)
	return image.Rect(x0, y0, x1, y1)
}

// cropSize is the output size of c on a w x h photo.
func cropSize(w, h int, c Crop) (int, int) {
	r := windowRect(w, h, c)
	cw, ch := r.Dx(), r.Dy()
	switch {
	case c.Width > 0 && c.Height > 0:
		return c.Width, c.Height
	case c.Width > 0:
		return c.Width, max(1, int(math.Round(float64(ch)*float64(c.Width)/float64(cw))))
	case c.Height > 0:
		return max(1, int(math.Round(float64(cw)*float64(c.Height)/float64(ch)))), c.Height
	}
	return cw, ch
}

// cropImage cuts c out of img (already upright) and scales it (Catmull-Rom).
func cropImage(img image.Image, c Crop) image.Image {
	b := img.Bounds()
	r := windowRect(b.Dx(), b.Dy(), c).Add(b.Min)
	w, h := cropSize(b.Dx(), b.Dy(), c)
	out := image.NewRGBA(image.Rect(0, 0, w, h))
	if w == r.Dx() && h == r.Dy() {
		xdraw.Draw(out, out.Bounds(), img, r.Min, xdraw.Src)
		return out
	}
	xdraw.CatmullRom.Scale(out, out.Bounds(), img, r, xdraw.Src, nil)
	return out
}
