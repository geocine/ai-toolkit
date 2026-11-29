package v1

// Browser sign-in to the studio (handlers/v1auth). These act on the session
// cookie or a token in the body, never on a bearer token; agents use bearer
// credentials and need none of them.
func init() {
	ops = append(ops,
		op{"GET", "/v1/auth/session", "Sign-in", "Whether this browser is signed in, whether the server is open, and whether GitHub sign-in is set up", nil, "", 200, "object"},
		op{"POST", "/v1/auth/login", "Sign-in", "Trade AI_TOOLKIT_AUTH or an API key ({token}) for a session cookie (browsers; same origin only)", nil, "object", 200, "object"},
		op{"POST", "/v1/auth/logout", "Sign-in", "End this browser's session (all=1 ends every session)", []string{"all:boolean"}, "", 204, ""},
		op{"GET", "/v1/auth/github/start", "Sign-in", "Redirect to GitHub sign-in (AITK_GITHUB_CLIENT_ID, _SECRET, _USERS)", nil, "", 302, ""},
		op{"GET", "/v1/auth/github/callback", "Sign-in", "GitHub's redirect back; starts a session for an allowed account and redirects to /studio/", []string{"code:string", "state:string"}, "", 302, ""},
	)
}
