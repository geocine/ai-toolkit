package server

import (
	"regexp"
	"strings"
	"testing"

	"github.com/geocine/aitoolkit/internal/codemode"
	"github.com/geocine/aitoolkit/internal/httpx"
)

// notOps are /v1 routes the code-mode client deliberately has no op for.
var notOps = map[string]string{
	"GET /v1/events/stream": "an SSE stream never ends inside one sandboxed call; events.list with wait_ms long-polls the same events",
	"GET /v1/openapi.json":  "describes the HTTP API; agents read the client's declaration from aitk_api instead",
	"GET /v1/mcp/info":      "how to connect an MCP client; an agent calling it is already connected",
	"POST /v1/mcp/token":    "hands a person the server token for an MCP client; an agent already holds one",

	"GET /v1/fleet/tunnel": "a worker's own connection to this server (a WebSocket with its handshake), never a client call",

	"GET /v1/media/img/{path...}":            "what <img> tags load without a token; agents read the same files with files.readText or hand them on with files.link",
	"GET /v1/media/files/{path...}":          "a browser download; agents use files.link (or files.readText) on the same file",
	"GET /v1/collection/raw":                 "what <img> tags load for a collection image; agents use the signed url collection.gallery returns",
	"PUT /v1/collection/uploads/{id}":        "a browser's raw upload chunk; agents put a LoRA on the remote with uploads.create from a GPU server, then collection.add",
	"GET /v1/portable/jobs/{name}/files/raw": "what <img> tags and browser downloads load for a run kept on a remote; agents use portable.file_link on the same file",
	"GET /v1/media/art/{path...}":            "an audio file's cover for an <img> tag; agents read the audio itself with files.link",
	"GET /v1/inference/stream/{request_id}":  "a generation's progress stream never ends inside one sandboxed call; inference.generate with wait: true returns the result",
	"GET /v1/datasets/{name}/photos/faces":   "a studio API reading back the face check it ran on its GPU server (rows by sha256, the face matrix); agents read the outcome with datasets.checkPhotos",
	"POST /v1/loras/upload":                  "the studio's chunked, resumable browser upload of a LoRA file; agents put one on the server with files.fetch from a URL",

	"GET /v1/auth/session":         "browser sign-in to the studio (a session cookie); agents use bearer credentials",
	"POST /v1/auth/login":          "browser sign-in to the studio (a session cookie); agents use bearer credentials",
	"POST /v1/auth/logout":         "browser sign-in to the studio (a session cookie); agents use bearer credentials",
	"GET /v1/auth/github/start":    "browser sign-in to the studio (a session cookie); agents use bearer credentials",
	"GET /v1/auth/github/callback": "browser sign-in to the studio (a session cookie); agents use bearer credentials",
}

var param = regexp.MustCompile(`\{[^}]*\}`)

func normalize(method, path string) string { return method + " " + param.ReplaceAllString(path, "{}") }

// Every /v1 route has a codemode op (MCP parity: what a UI can do, an agent
// can do), and every op names a route that exists.
func TestEveryV1RouteHasAnOp(t *testing.T) {
	NewMux()
	ops := map[string]bool{}
	for _, o := range codemode.Ops {
		ops[normalize(o.Method, o.Path)] = true
	}
	routes := map[string]bool{}
	for _, pattern := range httpx.Routes() {
		method, path, ok := strings.Cut(pattern, " ")
		if !ok || !strings.HasPrefix(path, "/v1/") {
			continue
		}
		key := normalize(method, path)
		routes[key] = true
		if ops[key] {
			continue
		}
		if why, ok := notOps[pattern]; ok {
			t.Logf("no op for %s: %s", pattern, why)
			continue
		}
		t.Errorf("route %s has no codemode op (internal/codemode/ops.go); add one or list it in notOps with a reason", pattern)
	}
	for key := range ops {
		if !routes[key] {
			t.Errorf("codemode op %s names no registered route", key)
		}
	}
	for pattern := range notOps {
		method, path, _ := strings.Cut(pattern, " ")
		if !routes[normalize(method, path)] {
			t.Errorf("notOps lists %s, which is not a route any more", pattern)
		}
	}
}
