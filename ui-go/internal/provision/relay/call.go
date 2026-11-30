package relay

// Call: this server talking to a machine itself (not a browser relayed through
// it), with the machine's token, over the same guarded transport as Serve.
// The dataset tools use it to copy a dataset onto a GPU server and to caption
// it there.

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/geocine/aitoolkit/internal/provision"
)

// Call sends method path (with its query) to the machine and decodes a JSON
// answer into out (nil skips it). A status outside 2xx is an error carrying
// the machine's message.
func Call(ctx context.Context, t provision.RelayTarget, method, path string, body io.Reader, contentType string, out any) error {
	res, err := Do(ctx, t, method, path, body, contentType)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	data, err := io.ReadAll(io.LimitReader(res.Body, 64<<20))
	if err != nil {
		return err
	}
	if res.StatusCode < 200 || res.StatusCode > 299 {
		var e struct {
			Error struct {
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		}
		msg := strings.TrimSpace(string(data))
		if json.Unmarshal(data, &e) == nil && e.Error.Message != "" {
			msg = e.Error.Message
		}
		if len(msg) > 300 {
			msg = msg[:300] + "…"
		}
		return &CallError{Status: res.StatusCode, Code: e.Error.Code, Message: msg}
	}
	if out == nil || len(data) == 0 {
		return nil
	}
	return json.Unmarshal(data, out)
}

// CallJSON is Call with a JSON body.
func CallJSON(ctx context.Context, t provision.RelayTarget, method, path string, in, out any) error {
	var body io.Reader
	ct := ""
	if in != nil {
		b, err := json.Marshal(in)
		if err != nil {
			return err
		}
		body, ct = bytes.NewReader(b), "application/json"
	}
	return Call(ctx, t, method, path, body, ct, out)
}

// Do sends the request and returns the machine's response as it is.
func Do(ctx context.Context, t provision.RelayTarget, method, path string, body io.Reader, contentType string) (*http.Response, error) {
	if t.BaseURL == "" {
		return nil, fmt.Errorf("the GPU server has no address yet")
	}
	base := strings.TrimRight(t.BaseURL, "/")
	if err := provision.CheckBase("", base, t.MachineID, t.Simulated); err != nil {
		return nil, fmt.Errorf("the GPU server's address is not one this server may dial")
	}
	req, err := http.NewRequestWithContext(ctx, method, base+path, body)
	if err != nil {
		return nil, err
	}
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	if t.Token != "" {
		req.Header.Set("Authorization", "Bearer "+t.Token)
	}
	// like a relayed request: the machine never takes it for a local one
	req.Header.Set("X-Forwarded-For", "127.0.0.1")
	return (&http.Client{Transport: transport(t.Simulated)}).Do(req)
}

// CallError is a machine's answer outside 2xx.
type CallError struct {
	Status  int
	Code    string
	Message string
}

func (e *CallError) Error() string {
	return fmt.Sprintf("the GPU server answered %d: %s", e.Status, e.Message)
}
