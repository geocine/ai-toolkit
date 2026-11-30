package httpx

// AITK_ALLOWED_IPS: the addresses this server answers at all. Unset, anyone
// may connect (and still needs the token). Set, every other address gets 403
// on every route, the studio UI and /mcp included, so a leaked token or API
// key is useless from anywhere else.
//
// Still answered from any address:
//   - this machine (a loopback peer with no proxy header);
//   - GET /v1/health (load balancer checks);
//   - GET /v1/fleet/tunnel: GPU servers dial in from their provider's
//     addresses, and the tunnel's handshake is its credential;
//   - a signed link (internal/links), which grants only the GET it signs.

import (
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"strings"

	"github.com/geocine/aitoolkit/internal/links"
)

// ParseAllowedIPs reads AITK_ALLOWED_IPS: addresses or CIDR ranges, separated
// by commas or spaces. nil means unrestricted.
func ParseAllowedIPs() ([]*net.IPNet, error) {
	raw := strings.TrimSpace(os.Getenv("AITK_ALLOWED_IPS"))
	if raw == "" {
		return nil, nil
	}
	var out []*net.IPNet
	for _, f := range strings.FieldsFunc(raw, func(r rune) bool { return r == ',' || r == ' ' || r == ';' }) {
		if _, n, err := net.ParseCIDR(f); err == nil {
			out = append(out, n)
			continue
		}
		ip := net.ParseIP(f)
		if ip == nil {
			return nil, fmt.Errorf("AITK_ALLOWED_IPS: %q is not an IP address or a CIDR range", f)
		}
		bits := 128
		if v4 := ip.To4(); v4 != nil {
			ip, bits = v4, 32
		}
		out = append(out, &net.IPNet{IP: ip, Mask: net.CIDRMask(bits, bits)})
	}
	return out, nil
}

// AllowedIPs is AITK_ALLOWED_IPS as written (empty: unrestricted).
func AllowedIPs() []string {
	return strings.FieldsFunc(os.Getenv("AITK_ALLOWED_IPS"), func(r rune) bool { return r == ',' || r == ' ' || r == ';' })
}

// ClientIP is the address a request came from. A peer on a private or
// loopback address is a reverse proxy (Dokploy's Traefik, a Docker network):
// then the address is AITK_CLIENT_IP_HEADER when set (CF-Connecting-IP
// behind Cloudflare), else the last X-Forwarded-For hop that is not itself
// private, read from the right, since hops further left were written by
// the client and can say anything. A public peer is the client itself and
// its headers are ignored.
func ClientIP(r *http.Request) net.IP {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		host = r.RemoteAddr
	}
	ip := net.ParseIP(host)
	if ip == nil || !internalIP(ip) {
		return ip
	}
	if h := os.Getenv("AITK_CLIENT_IP_HEADER"); h != "" {
		if v := net.ParseIP(strings.TrimSpace(r.Header.Get(h))); v != nil {
			return v
		}
	}
	var hops []string
	for _, v := range r.Header.Values("X-Forwarded-For") {
		hops = append(hops, strings.Split(v, ",")...)
	}
	if len(hops) == 0 {
		if v := r.Header.Get("X-Real-Ip"); v != "" {
			hops = []string{v}
		}
	}
	for i := len(hops) - 1; i >= 0; i-- {
		v := net.ParseIP(strings.TrimSpace(hops[i]))
		if v == nil {
			break
		}
		ip = v
		if !internalIP(v) {
			break
		}
	}
	return ip
}

func internalIP(ip net.IP) bool {
	return ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast()
}

// AllowIPs refuses requests from addresses outside AITK_ALLOWED_IPS. A list
// it cannot read refuses everything (and says why) rather than leaving the
// server open.
func AllowIPs(next http.Handler) http.Handler {
	nets, err := ParseAllowedIPs()
	if err != nil {
		log.Printf("%v: refusing every request until it is fixed", err)
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if loopbackPeer(r) {
				next.ServeHTTP(w, r)
				return
			}
			http.Error(w, err.Error(), http.StatusServiceUnavailable)
		})
	}
	if nets == nil {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if ipAllowed(nets, r) {
			next.ServeHTTP(w, r)
			return
		}
		msg := "this server does not accept requests from your address"
		if p := r.URL.Path; strings.HasPrefix(p, "/v1/") || p == "/mcp" || strings.HasPrefix(p, "/api/") {
			JSON(w, http.StatusForbidden, map[string]any{"error": map[string]string{"code": "forbidden", "message": msg}})
			return
		}
		http.Error(w, msg, http.StatusForbidden)
	})
}

func ipAllowed(nets []*net.IPNet, r *http.Request) bool {
	if loopbackPeer(r) {
		return true
	}
	get := r.Method == http.MethodGet || r.Method == http.MethodHead
	if get && (r.URL.Path == "/v1/health" || r.URL.Path == tunnelPath) {
		return true
	}
	if get && links.Valid(r) {
		return true
	}
	ip := ClientIP(r)
	if ip == nil {
		return false
	}
	for _, n := range nets {
		if n.Contains(ip) {
			return true
		}
	}
	return false
}
