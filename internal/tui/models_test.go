package tui

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/oscar1223/kiwi/internal/config"
)

func TestFetchModelsOpenAICompatible(t *testing.T) {
	var gotAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/models" {
			t.Errorf("path = %q, want /models", r.URL.Path)
		}
		gotAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "application/json")
		// Unsorted on purpose, plus an empty id to drop: the fetch must
		// return the rest sorted.
		w.Write([]byte(`{"data":[{"id":"z-ai/glm-5.2"},{"id":"anthropic/claude-sonnet-5"},{"id":""}]}`))
	}))
	defer srv.Close()

	models, err := fetchModels(context.Background(), config.KindOpenAI, srv.URL+"/", "test-key")
	if err != nil {
		t.Fatalf("fetchModels: %v", err)
	}
	if gotAuth != "Bearer test-key" {
		t.Errorf("Authorization = %q, want Bearer test-key", gotAuth)
	}
	want := []string{"anthropic/claude-sonnet-5", "z-ai/glm-5.2"}
	if strings.Join(models, ",") != strings.Join(want, ",") {
		t.Errorf("models = %v, want %v", models, want)
	}
}

func TestFetchModelsEmptyKeySendsNoAuthHeader(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if auth := r.Header.Get("Authorization"); auth != "" {
			t.Errorf("Authorization = %q, want none", auth)
		}
		w.Write([]byte(`{"data":[{"id":"local-model"}]}`))
	}))
	defer srv.Close()

	if _, err := fetchModels(context.Background(), config.KindOpenAI, srv.URL, ""); err != nil {
		t.Fatalf("fetchModels: %v", err)
	}
}

func TestFetchModelsAnthropicHeaders(t *testing.T) {
	var gotKey, gotVersion string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotKey = r.Header.Get("x-api-key")
		gotVersion = r.Header.Get("anthropic-version")
		w.Write([]byte(`{"data":[{"id":"claude-sonnet-5"}]}`))
	}))
	defer srv.Close()

	models, err := fetchModels(context.Background(), config.KindAnthropic, srv.URL, "sk-test")
	if err != nil {
		t.Fatalf("fetchModels: %v", err)
	}
	if gotKey != "sk-test" {
		t.Errorf("x-api-key = %q, want sk-test", gotKey)
	}
	if gotVersion == "" {
		t.Errorf("anthropic-version header missing")
	}
	if len(models) != 1 || models[0] != "claude-sonnet-5" {
		t.Errorf("models = %v, want [claude-sonnet-5]", models)
	}
}

func TestFetchModelsHTTPError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
		w.Write([]byte(`{"error":"invalid key"}`))
	}))
	defer srv.Close()

	_, err := fetchModels(context.Background(), config.KindOpenAI, srv.URL, "bad")
	if err == nil || !strings.Contains(err.Error(), "401") {
		t.Errorf("err = %v, want a 401 mention", err)
	}
}
