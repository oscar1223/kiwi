package tui

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/oscar1223/kiwi/internal/config"
)

// modelListTimeout bounds the /models fetch: a provider that hangs must not
// park the flow forever, and the manual path is always one pick away.
const modelListTimeout = 15 * time.Second

// manualModelOptionValue is the picker entry for typing a model by hand.
const manualModelOptionValue = "__manual_model__"

// statusError is an answer other than 200, kept typed so the caller can tell a
// rejected key from everything else.
type statusError struct {
	code   int
	status string
	body   string
}

func (e *statusError) Error() string {
	if e.body == "" {
		return e.status
	}
	return e.status + ": " + e.body
}

// fetchModels queries the provider's model-list endpoint and returns the
// model IDs, sorted. It covers the two shapes kiwi's own providers use: the
// OpenAI-compatible GET {base_url}/models (OpenAI itself, OpenRouter, Groq,
// DeepSeek, Ollama, ...) and Anthropic's GET /v1/models.
//
// An empty apiKey is allowed: local servers (Ollama, LM Studio) ignore the
// header, and a remote one simply answers 401 with a clear message.
func fetchModels(ctx context.Context, kind config.ProviderKind, baseURL, apiKey string) ([]string, error) {
	var endpoint string
	switch kind {
	case config.KindAnthropic:
		if baseURL == "" {
			baseURL = "https://api.anthropic.com/v1"
		}
		endpoint = strings.TrimRight(baseURL, "/") + "/models"
	default:
		if baseURL == "" {
			baseURL = "https://api.openai.com/v1"
		}
		endpoint = strings.TrimRight(baseURL, "/") + "/models"
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, err
	}
	if kind == config.KindAnthropic {
		req.Header.Set("x-api-key", apiKey)
		req.Header.Set("anthropic-version", "2023-06-01")
	} else if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	req.Header.Set("Accept", "application/json")

	resp, err := (&http.Client{Timeout: modelListTimeout}).Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 200))
		return nil, &statusError{
			code: resp.StatusCode, status: resp.Status,
			body: strings.Join(strings.Fields(string(body)), " "),
		}
	}

	type entry struct {
		ID string `json:"id"`
	}
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	var payload struct {
		Data []entry `json:"data"`
	}
	if err := json.Unmarshal(raw, &payload); err != nil {
		// Together answers with the bare list, without the "data" wrapper.
		if json.Unmarshal(raw, &payload.Data) != nil {
			return nil, err
		}
	}
	if len(payload.Data) == 0 {
		return nil, fmt.Errorf("the provider returned no models")
	}
	ids := make([]string, 0, len(payload.Data))
	for _, m := range payload.Data {
		if m.ID != "" {
			// Gemini lists "models/gemini-…" but takes the short name.
			ids = append(ids, strings.TrimPrefix(m.ID, "models/"))
		}
	}
	sort.Strings(ids)
	return ids, nil
}
