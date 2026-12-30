package tui

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"strings"
	"unicode"

	"github.com/oscar1223/kiwi/internal/config"
)

// The provider setup shared by the first-run wizard and /model's "new
// profile": pick a provider by name, paste its key, choose a model from what
// the provider actually offers. The user never has to know a base URL unless
// they pick "Other".

// listModels and checkKey reach the network, so tests replace them.
var (
	listModels = fetchModels
	checkKey   = checkAPIKey
)

const otherProviderValue = "__other__"

// setupProvider asks everything a profile needs. esc inside a provider goes
// back to the list; esc on the list gives up, which is what ok reports.
//
// Nothing is written until a provider is complete, so backing out halfway
// leaves no half-configured key behind.
func (m *Model) setupProvider(ctx context.Context, title string) (id string, p config.Profile, ok bool) {
	catalogue := config.Providers()
	byID := make(map[string]config.ProviderInfo, len(catalogue))
	var ready, rest []pickOption
	for _, info := range catalogue {
		byID[info.ID] = info
		label := info.Label
		if info.Hint != "" {
			label += " — " + info.Hint
		}
		// A key already in the environment is the likeliest answer.
		if env := info.Profile.APIKeyEnv; env != "" && os.Getenv(env) != "" {
			ready = append(ready, pickOption{label + "  ✓ " + env + " found", info.ID})
			continue
		}
		rest = append(rest, pickOption{label, info.ID})
	}
	options := append(ready, rest...)
	options = append(options, pickOption{"Other — any OpenAI-compatible API", otherProviderValue})

	for {
		choice, picked := m.events.PickFiltered(ctx, title, options)
		if !picked {
			return "", config.Profile{}, false
		}
		info, known := byID[choice]
		if !known {
			if info, known = m.askOtherProvider(ctx); !known {
				continue
			}
		}

		var env map[string]string
		if len(info.Env) > 0 {
			p, env, ok = m.setupCloud(ctx, info)
		} else {
			p, env, ok = m.setupAPI(ctx, info)
		}
		if !ok {
			if ctx.Err() != nil {
				return "", config.Profile{}, false
			}
			continue
		}
		if err := saveEnv(env); err != nil {
			m.events.send(ctx, errMsg{err})
			return "", config.Profile{}, false
		}
		return info.ID, p, true
	}
}

// askOtherProvider builds an entry for an API that is not in the catalogue.
func (m *Model) askOtherProvider(ctx context.Context) (config.ProviderInfo, bool) {
	var none config.ProviderInfo
	name, ok := m.required(ctx, "A short name for it:", "my-provider", "", false)
	if !ok {
		return none, false
	}
	base, ok := m.askURL(ctx, "")
	if !ok {
		return none, false
	}
	return config.ProviderInfo{
		ID:    name,
		Label: name,
		Profile: config.Profile{
			Provider: config.KindOpenAI, BaseURL: base, APIKeyEnv: customKeyEnv(name),
		},
	}, true
}

// customKeyEnv names the key variable of a hand-typed provider. The prefix
// keeps it away from the well-known ones: calling a custom server "groq" must
// not send it the real GROQ_API_KEY.
func customKeyEnv(name string) string {
	clean := strings.Map(func(r rune) rune {
		if r < unicode.MaxASCII && (unicode.IsLetter(r) || unicode.IsDigit(r)) {
			return unicode.ToUpper(r)
		}
		return '_'
	}, name)
	return "KIWI_" + clean + "_API_KEY"
}

// setupAPI covers every provider that is an endpoint plus, usually, one key.
func (m *Model) setupAPI(ctx context.Context, info config.ProviderInfo) (config.Profile, map[string]string, bool) {
	p := info.Profile
	keyEnv := p.APIKeyEnv
	custom := info.KeyURL == "" && !info.Local

	key := ""
	if keyEnv != "" {
		key = os.Getenv(keyEnv)
	}
	fromEnv := key != ""
	if fromEnv {
		m.events.send(ctx, systemMsg{"Using the key in " + keyEnv + "."})
	}

	for {
		if keyEnv != "" && key == "" {
			if info.KeyURL != "" {
				m.events.send(ctx, systemMsg{"Get your " + info.Label + " key at " + info.KeyURL})
			}
			title := "Paste your " + info.Label + " API key:"
			if custom {
				title = "API key (empty if it needs none):"
			}
			var ok bool
			if key, ok = m.events.SecretText(ctx, title, ""); !ok {
				return p, nil, false
			}
			key = strings.TrimSpace(key)
			fromEnv = false
			if key == "" && !custom {
				m.events.send(ctx, systemMsg{"A key is needed here — esc goes back to the list."})
				continue
			}
			if key == "" {
				keyEnv = ""
			}
		}

		m.events.send(ctx, systemMsg{"Checking " + info.Label + "…"})
		var err error
		if info.KeyCheckURL != "" {
			err = checkKey(ctx, info.KeyCheckURL, key)
		}
		var models []string
		if !keyRejected(err) {
			listURL := info.ListURL
			if listURL == "" {
				listURL = p.BaseURL
			}
			models, err = listModels(ctx, p.Provider, listURL, key)
		}

		switch {
		case ctx.Err() != nil:
			return p, nil, false

		case keyRejected(err) && key != "":
			m.events.send(ctx, errMsg{fmt.Errorf("%s did not accept that key", info.Label)})
			next, ok := m.events.Pick(ctx, "What now?", []pickOption{
				{"Paste another key", "retry"},
				{"Use it anyway", "keep"},
				{"Choose another provider", "back"},
			})
			if !ok || next == "back" {
				return p, nil, false
			}
			if next == "retry" {
				key = ""
				continue
			}

		case err != nil && info.Local:
			m.events.send(ctx, errMsg{fmt.Errorf("%s is not ready at %s: %w", info.Label, p.BaseURL, err)})
			m.events.send(ctx, systemMsg{info.Start})
			next, ok := m.events.Pick(ctx, "What now?", []pickOption{
				{"Try again", "retry"},
				{"Change the address", "address"},
				{"Choose another provider", "back"},
			})
			if !ok || next == "back" {
				return p, nil, false
			}
			if next == "address" {
				if base, ok := m.askURL(ctx, p.BaseURL); ok {
					p.BaseURL = base
				}
			}
			continue

		case err != nil:
			m.events.send(ctx, systemMsg{"Could not get the model list (" + err.Error() + "), so type the model name."})
		}

		model, ok := m.chooseModel(ctx, models, p.Model)
		if !ok {
			return p, nil, false
		}
		p.Model = model
		p.APIKeyEnv = keyEnv
		env := map[string]string{}
		if keyEnv != "" && !fromEnv {
			env[keyEnv] = key
		}
		return p, env, true
	}
}

// setupCloud covers the providers that authenticate with an account rather
// than with one key. They have no model list Kiwi can read, so the model is
// typed.
func (m *Model) setupCloud(ctx context.Context, info config.ProviderInfo) (config.Profile, map[string]string, bool) {
	p := info.Profile
	if info.Note != "" {
		m.events.send(ctx, systemMsg{info.Note})
	}
	env := map[string]string{}
	for _, v := range info.Env {
		if os.Getenv(v.Name) != "" {
			m.events.send(ctx, systemMsg{"Using " + v.Name + " from your environment."})
			continue
		}
		var value string
		var ok bool
		if v.Optional {
			value, ok = m.events.Text(ctx, v.Name+":", v.Example, "")
			value = strings.TrimSpace(value)
		} else {
			value, ok = m.required(ctx, v.Name+":", v.Example, "", v.Secret)
		}
		if !ok {
			return p, nil, false
		}
		if value != "" {
			env[v.Name] = value
		}
	}
	title := "Model name:"
	if p.Provider == config.KindAzureOpenAI {
		title = "Deployment name:"
	}
	model, ok := m.required(ctx, title, "", p.Model, false)
	if !ok {
		return p, nil, false
	}
	p.Model = model
	return p, env, true
}

// chooseModel picks from the provider's own list, with Kiwi's suggestion first
// when the provider really has it, or asks for a name when there is no list.
func (m *Model) chooseModel(ctx context.Context, models []string, suggested string) (string, bool) {
	if len(models) > 0 {
		options := make([]pickOption, 0, len(models)+1)
		for _, id := range models {
			if id == suggested {
				options = append([]pickOption{{id + "  (suggested)", id}}, options...)
				continue
			}
			options = append(options, pickOption{id, id})
		}
		options = append(options, pickOption{"Type another name", manualModelOptionValue})
		choice, ok := m.events.PickFiltered(ctx, fmt.Sprintf("Model — %d available", len(models)), options)
		if !ok {
			return "", false
		}
		if choice != manualModelOptionValue {
			return choice, true
		}
		suggested = ""
	}
	return m.required(ctx, "Model name:", "", suggested, false)
}

// required is Text, or SecretText, that insists on an answer.
func (m *Model) required(ctx context.Context, title, example, value string, secret bool) (string, bool) {
	for {
		var got string
		var ok bool
		if secret {
			got, ok = m.events.SecretText(ctx, title, example)
		} else {
			got, ok = m.events.Text(ctx, title, example, value)
		}
		if !ok {
			return "", false
		}
		if got = strings.TrimSpace(got); got != "" {
			return got, true
		}
		m.events.send(ctx, systemMsg{"This one cannot be empty — esc goes back."})
	}
}

func (m *Model) askURL(ctx context.Context, current string) (string, bool) {
	for {
		raw, ok := m.required(ctx, "Base URL:", "https://api.example.com/v1", current, false)
		if !ok {
			return "", false
		}
		u, err := url.Parse(raw)
		if err == nil && (u.Scheme == "http" || u.Scheme == "https") && u.Host != "" {
			return raw, true
		}
		m.events.send(ctx, errMsg{errors.New("that is not a web address: it has to start with http:// or https://")})
		current = raw
	}
}

// saveEnv writes the answers to .env and to this process, so the rebuild that
// follows sees them without a restart.
func saveEnv(values map[string]string) error {
	if len(values) == 0 {
		return nil
	}
	f, err := config.OpenEnvFile()
	if err != nil {
		return err
	}
	for k, v := range values {
		if err := f.Set(k, v); err != nil {
			return err
		}
		os.Setenv(k, v)
	}
	return nil
}

// checkAPIKey asks an endpoint that requires a valid key.
func checkAPIKey(ctx context.Context, endpoint, key string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+key)
	resp, err := (&http.Client{Timeout: modelListTimeout}).Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return &statusError{code: resp.StatusCode, status: resp.Status}
	}
	return nil
}

// keyRejected reports whether the provider said the key itself is wrong. 403
// is left out on purpose: it is also what a valid key without permission to
// list models gets.
func keyRejected(err error) bool {
	var s *statusError
	if !errors.As(err, &s) {
		return false
	}
	return s.code == http.StatusUnauthorized ||
		// Gemini answers 400 to a bad key.
		s.code == http.StatusBadRequest && strings.Contains(strings.ToLower(s.body), "api key")
}
