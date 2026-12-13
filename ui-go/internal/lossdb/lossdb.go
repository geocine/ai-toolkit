// Package lossdb reads the trainer's loss log (loss_log.db, a sqlite file the
// trainer writes next to its checkpoints): for a run on this server and for a
// run kept on a remote alike.
package lossdb

import (
	"context"
	"database/sql"
	"fmt"
	"net/url"
	"os"
	"strconv"
	"strings"

	"github.com/geocine/aitoolkit/internal/store"
)

// Point is one logged value.
type Point struct {
	Step     int      `json:"step"`
	Value    float64  `json:"value"`
	WallTime *float64 `json:"wall_time"`
}

// Series is GET /v1/jobs/{id}/loss: the keys logged, the one read, its points.
type Series struct {
	Keys   []string `json:"keys"`
	Key    *string  `json:"key"`
	Points []Point  `json:"points"`
}

// Query picks the key and window; an empty Key means the default loss key.
type Query struct {
	Key       string
	AfterStep int
	Limit     int
	Stride    int
}

// ParseQuery reads ?key, after_step, limit and stride.
func ParseQuery(v url.Values) (Query, error) {
	q := Query{Key: v.Get("key"), AfterStep: -1, Limit: 2000, Stride: 1}
	for name, dst := range map[string]*int{"after_step": &q.AfterStep, "limit": &q.Limit, "stride": &q.Stride} {
		if s := v.Get(name); s != "" {
			n, err := strconv.Atoi(s)
			if err != nil {
				return q, fmt.Errorf("%s must be an integer", name)
			}
			*dst = n
		}
	}
	return q, nil
}

// Empty is the series of a run that has logged nothing yet.
func Empty() Series { return Series{Keys: []string{}, Points: []Point{}} }

// Read reads path (missing or not yet initialized: an empty series).
func Read(ctx context.Context, path string, q Query) (Series, error) {
	if _, err := os.Stat(path); err != nil {
		return Empty(), nil
	}
	db, err := sql.Open("sqlite", store.FileURI(path)+"?mode=ro&_pragma=busy_timeout(5000)")
	if err != nil {
		return Series{}, err
	}
	defer db.Close()
	keys, err := Keys(ctx, db)
	if err != nil {
		return Empty(), nil // a log the trainer has not initialized yet
	}
	key := q.Key
	if key == "" {
		key = DefaultKey(keys)
	}
	if key == "" {
		return Series{Keys: keys, Points: []Point{}}, nil
	}
	limit := max(1, min(q.Limit, 20000))
	if q.Limit == 0 {
		limit = 2000
	}
	stride := max(1, q.Stride)
	rows, err := db.QueryContext(ctx, `SELECT m.step, m.value_real, s.wall_time FROM metrics m
		LEFT JOIN steps s ON s.step = m.step
		WHERE m.key = ? AND m.step > ? AND m.value_real IS NOT NULL AND (m.step % ?) = 0
		ORDER BY m.step LIMIT ?`, key, q.AfterStep, stride, limit)
	if err != nil {
		return Series{}, err
	}
	defer rows.Close()
	points := []Point{}
	for rows.Next() {
		var p Point
		var wall sql.NullFloat64
		if err := rows.Scan(&p.Step, &p.Value, &wall); err != nil {
			return Series{}, err
		}
		if wall.Valid {
			p.WallTime = &wall.Float64
		}
		points = append(points, p)
	}
	return Series{Keys: keys, Key: &key, Points: points}, rows.Err()
}

// Keys lists the logged metric keys.
func Keys(ctx context.Context, db *sql.DB) ([]string, error) {
	rows, err := db.QueryContext(ctx, `SELECT key FROM metric_keys ORDER BY key`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	keys := []string{}
	for rows.Next() {
		var k string
		if err := rows.Scan(&k); err != nil {
			return nil, err
		}
		keys = append(keys, k)
	}
	return keys, rows.Err()
}

// DefaultKey prefers "loss", then the first key naming a loss (ai-toolkit
// logs "loss/loss"), then the first key.
func DefaultKey(keys []string) string {
	for _, k := range keys {
		if k == "loss" {
			return k
		}
	}
	for _, k := range keys {
		if strings.Contains(strings.ToLower(k), "loss") {
			return k
		}
	}
	if len(keys) > 0 {
		return keys[0]
	}
	return ""
}
