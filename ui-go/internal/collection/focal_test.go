package collection

import (
	"image"
	"image/color"
	"testing"
	"time"
)

func fillRect(img *image.RGBA, x0, y0, x1, y1 int, c color.RGBA) {
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			img.SetRGBA(x, y, c)
		}
	}
}

func drawSyntheticFace(img *image.RGBA, cx, cy, r int) {
	skin := color.RGBA{225, 175, 145, 255}
	dark := color.RGBA{40, 28, 24, 255}
	mouth := color.RGBA{170, 85, 80, 255}
	fillRect(img, cx-r, cy-r, cx+r, cy+r, skin)
	// eyes + brows + mouth (internal facial detail)
	eyeY := cy - r/4
	fillRect(img, cx-r/2, eyeY-r/8, cx-r/5, eyeY+r/8, dark)
	fillRect(img, cx+r/5, eyeY-r/8, cx+r/2, eyeY+r/8, dark)
	fillRect(img, cx-r/3, cy+r/3, cx+r/3, cy+r/2, mouth)
}

func TestDetectFaceFocal(t *testing.T) {
	t.Run("full-body portrait locks onto upper face rather than smooth legs", func(t *testing.T) {
		img := image.NewRGBA(image.Rect(0, 0, 320, 480))
		fillRect(img, 0, 0, 320, 480, color.RGBA{55, 110, 65, 255}) // green foliage background
		// white outfit in middle
		fillRect(img, 100, 140, 220, 320, color.RGBA{240, 240, 240, 255})
		// smooth bare legs near bottom
		fillRect(img, 115, 320, 150, 450, color.RGBA{225, 175, 145, 255})
		fillRect(img, 170, 320, 205, 450, color.RGBA{225, 175, 145, 255})
		// face near top-center (50%, 21%)
		drawSyntheticFace(img, 160, 100, 36)

		start := time.Now()
		fx, fy, ok := detectFaceFocal(img)
		elapsed := time.Since(start)
		if !ok {
			t.Fatal("expected face focal point on portrait")
		}
		if fx < 35 || fx > 65 || fy < 10 || fy > 35 {
			t.Fatalf("focal (%d%%, %d%%) missed face around (50%%, 21%%)", fx, fy)
		}
		if elapsed > 50*time.Millisecond {
			t.Fatalf("detectFaceFocal too slow: %v", elapsed)
		}
	})

	t.Run("off-center face in landscape locks onto face x", func(t *testing.T) {
		img := image.NewRGBA(image.Rect(0, 0, 480, 320))
		fillRect(img, 0, 0, 480, 320, color.RGBA{70, 120, 180, 255}) // blue sky background
		drawSyntheticFace(img, 360, 110, 40)                         // (75%, 34%)

		fx, fy, ok := detectFaceFocal(img)
		if !ok {
			t.Fatal("expected face focal point on landscape portrait")
		}
		if fx < 62 || fx > 88 || fy < 20 || fy > 50 {
			t.Fatalf("focal (%d%%, %d%%) missed face around (75%%, 34%%)", fx, fy)
		}
	})

	t.Run("non-portrait scenery returns ok=false", func(t *testing.T) {
		img := image.NewRGBA(image.Rect(0, 0, 400, 300))
		fillRect(img, 0, 0, 400, 150, color.RGBA{80, 140, 220, 255})
		fillRect(img, 0, 150, 400, 300, color.RGBA{40, 120, 50, 255})
		if fx, fy, ok := detectFaceFocal(img); ok {
			t.Fatalf("scenery should not return a face focal point, got (%d%%, %d%%)", fx, fy)
		}
	})

	t.Run("solid flat skin-colored wall returns ok=false", func(t *testing.T) {
		img := image.NewRGBA(image.Rect(0, 0, 300, 300))
		fillRect(img, 0, 0, 300, 300, color.RGBA{220, 175, 145, 255})
		if fx, fy, ok := detectFaceFocal(img); ok {
			t.Fatalf("flat wall should not return a face focal point, got (%d%%, %d%%)", fx, fy)
		}
	})
}
