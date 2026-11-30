package httpx

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestAllowIPs(t *testing.T) {
	t.Setenv("AITK_ALLOWED_IPS", "203.0.113.7, 198.51.100.0/24")
	ok := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(200) })
	h := AllowIPs(ok)
	cases := []struct {
		name, method, path, peer string
		hdr                      map[string]string
		want                     int
	}{
		{"listed address", "GET", "/v1/jobs", "203.0.113.7:5000", nil, 200},
		{"in the range", "POST", "/mcp", "198.51.100.42:5000", nil, 200},
		{"other address", "POST", "/mcp", "192.0.2.1:5000", nil, 403},
		{"studio page too", "GET", "/studio/", "192.0.2.1:5000", nil, 403},
		{"public peer's header is ignored", "GET", "/v1/jobs", "192.0.2.1:5000", map[string]string{"X-Forwarded-For": "203.0.113.7"}, 403},
		{"behind the proxy", "GET", "/v1/jobs", "172.18.0.3:5000", map[string]string{"X-Forwarded-For": "203.0.113.7"}, 200},
		{"spoofed left hop", "GET", "/v1/jobs", "172.18.0.3:5000", map[string]string{"X-Forwarded-For": "203.0.113.7, 192.0.2.1"}, 403},
		{"proxy chain", "GET", "/v1/jobs", "172.18.0.3:5000", map[string]string{"X-Forwarded-For": "203.0.113.7, 10.0.0.2"}, 200},
		{"proxy without header", "GET", "/v1/jobs", "172.18.0.3:5000", nil, 403},
		{"this machine", "GET", "/v1/jobs", "127.0.0.1:5000", nil, 200},
		{"health", "GET", "/v1/health", "192.0.2.1:5000", nil, 200},
		{"worker tunnel", "GET", "/v1/fleet/tunnel", "192.0.2.1:5000", nil, 200},
	}
	for _, c := range cases {
		r := httptest.NewRequest(c.method, c.path, nil)
		r.RemoteAddr = c.peer
		for k, v := range c.hdr {
			r.Header.Set(k, v)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != c.want {
			t.Errorf("%s: got %d, want %d", c.name, w.Code, c.want)
		}
	}
}

func TestAllowIPsHeaderAndBadList(t *testing.T) {
	ok := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(200) })
	t.Setenv("AITK_ALLOWED_IPS", "203.0.113.7")
	t.Setenv("AITK_CLIENT_IP_HEADER", "CF-Connecting-IP")
	r := httptest.NewRequest("GET", "/v1/jobs", nil)
	r.RemoteAddr = "172.18.0.3:5000"
	r.Header.Set("CF-Connecting-IP", "203.0.113.7")
	r.Header.Set("X-Forwarded-For", "192.0.2.1")
	w := httptest.NewRecorder()
	AllowIPs(ok).ServeHTTP(w, r)
	if w.Code != 200 {
		t.Fatalf("CF-Connecting-IP: got %d", w.Code)
	}

	t.Setenv("AITK_ALLOWED_IPS", "203.0.113.7, nope")
	r = httptest.NewRequest("GET", "/v1/jobs", nil)
	r.RemoteAddr = "203.0.113.7:5000"
	w = httptest.NewRecorder()
	AllowIPs(ok).ServeHTTP(w, r)
	if w.Code != http.StatusServiceUnavailable {
		t.Fatalf("a list it cannot read must refuse: got %d", w.Code)
	}

	t.Setenv("AITK_ALLOWED_IPS", "")
	w = httptest.NewRecorder()
	r.RemoteAddr = "192.0.2.1:5000"
	AllowIPs(ok).ServeHTTP(w, r)
	if w.Code != 200 {
		t.Fatalf("unset is unrestricted: got %d", w.Code)
	}
}
