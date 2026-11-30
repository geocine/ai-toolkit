package v1

// GET /v1/mcp/info and POST /v1/mcp/token: what an MCP client (Claude Code,
// Claude Desktop, Cursor, Codex) needs to connect to this server's /mcp.
// Behind the usual auth: a signed-in browser of this origin or a bearer.

import (
	"net/http"
	"os"

	"github.com/geocine/aitoolkit/internal/httpx"
	"github.com/geocine/aitoolkit/internal/links"
	"github.com/geocine/aitoolkit/internal/state"
	"github.com/geocine/aitoolkit/internal/v1api"
)

func mcpInfo(w http.ResponseWriter, r *http.Request) {
	origin := links.Origin(r, os.Getenv("AITK_PUBLIC_URL"))
	keys, err := state.ListKeys(r.Context())
	if err != nil {
		v1api.Internal(w, r, err)
		return
	}
	ip := ""
	if v := httpx.ClientIP(r); v != nil {
		ip = v.String()
	}
	v1api.OK(w, map[string]any{
		"url":       origin + "/mcp",
		"transport": "streamable-http",
		// open: no AI_TOOLKIT_AUTH and no API keys, so /mcp needs no header
		"open":      httpx.IsOpen(),
		"token_set": os.Getenv("AI_TOOLKIT_AUTH") != "",
		"keys":      len(keys),
		// AITK_ALLOWED_IPS, and the address this request came from
		"allowed_ips": httpx.AllowedIPs(),
		"your_ip":     ip,
	})
}

// mcpToken answers AI_TOOLKIT_AUTH itself. An API key (POST /v1/keys) is the
// better thing to give a client: named, and revocable on its own.
func mcpToken(w http.ResponseWriter, r *http.Request) {
	if !httpx.Authenticated(r) {
		v1api.Fail(w, v1api.CodeUnauthorized, "sign in first")
		return
	}
	tok := os.Getenv("AI_TOOLKIT_AUTH")
	if tok == "" {
		v1api.Fail(w, v1api.CodeNotFound, "This server has no AI_TOOLKIT_AUTH. Create an API key for the client instead.")
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	v1api.OK(w, map[string]string{"token": tok})
}
