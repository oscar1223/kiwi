package tui

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/oscar1223/kiwi/internal/config"
)

// modelListTimeout bounds the /models fetch: a provider that hangs must not
// park the flow forever, and the manual path is always one pick away.
const modelListTimeout = 15 * time.Second

// Pick values for the two ways of naming a new model.
const (
	fetchModelsOptionValue = "__fetch_models__"
	manualModelOptionValue = "__manual_model__"
)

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
		return nil, fmt.Errorf("%s: %s", resp.Status, strings.TrimSpace(string(body)))
	}

	var payload struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return nil, err
	}
	if len(payload.Data) == 0 {
		return nil, fmt.Errorf("the provider returned no models")
	}
	ids := make([]string, 0, len(payload.Data))
	for _, m := range payload.Data {
		if m.ID != "" {
			ids = append(ids, m.ID)
		}
	}
	sort.Strings(ids)
	return ids, nil
}

// pickModel asks which model a new profile uses: fetched from the provider's
// model-list endpoint when possible — so the user picks from what actually
// exists instead of typing an ID from memory — or typed manually otherwise.
// It returns the model name and whether the flow should go on; ok is false
// both when the user cancelled and when no name came out of it.
func (m *Model) pickModel(ctx context.Context, provider config.ProviderKind, baseURL, apiKeyEnv string) (string, bool) {
	how, ok := m.events.Pick(ctx, "Model", []pickOption{
		{"Fetch the list from the API", fetchModelsOptionValue},
		{"Type the model name manually", manualModelOptionValue},
	})
	if !ok {
		return "", false
	}

	if how == fetchModelsOptionValue {
		key := ""
		if apiKeyEnv != "" {
			key = os.Getenv(apiKeyEnv)
		}
		if key == "" {
			m.events.send(ctx, systemMsg{fmt.Sprintf(
				"no key in %s yet — trying anyway (local servers need none)", apiKeyEnv)})
		}
		m.events.send(ctx, systemMsg{"fetching model list…"})

		models, err := fetchModels(ctx, provider, baseURL, key)
		if err != nil {
			m.events.send(ctx, errMsg{fmt.Errorf("could not fetch models: %v", err)})
		} else {
			if len(models) > 12 {
				if filter, ok := m.events.Text(ctx, "Filter models (substring, empty for all):", "e.g. claude, gpt, sonnet", ""); ok {
					if f := strings.ToLower(strings.TrimSpace(filter)); f != "" {
						filtered := make([]string, 0, len(models))
						for _, id := range models {
							if strings.Contains(strings.ToLower(id), f) {
								filtered = append(filtered, id)
							}
						}
						models = filtered
					}
				}
			}
			if len(models) > 0 {
				opts := make([]pickOption, 0, len(models))
				for _, id := range models {
					opts = append(opts, pickOption{id, id})
				}
				if id, ok := m.events.Pick(ctx, fmt.Sprintf("Model — %d available", len(models)), opts); ok {
					return id, true
				}
				return "", false
			}
			m.events.send(ctx, errMsg{fmt.Errorf("no models matched — enter it manually")})
		}
	}

	name, ok := m.events.Text(ctx, "Model name:", "e.g. gpt-5.5, claude-opus-5, qwen3-coder", "")
	if !ok {
		return "", false
	}
	name = strings.TrimSpace(name)
	if name == "" {
		m.events.send(ctx, errMsg{fmt.Errorf("a model name is required")})
		return "", false
	}
	return name, true
}
