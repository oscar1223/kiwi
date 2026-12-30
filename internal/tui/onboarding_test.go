package tui

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/oscar1223/kiwi/internal/agent"
	"github.com/oscar1223/kiwi/internal/config"
	"github.com/oscar1223/kiwi/internal/llm/llmtest"
	"github.com/oscar1223/kiwi/internal/permission"
	"github.com/oscar1223/kiwi/internal/tools"
)

// isolateSetup points the wizard at an empty config, with no key inherited
// from whoever runs the tests, and stops it reaching the network.
func isolateSetup(t *testing.T) {
	t.Helper()
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	for _, info := range config.Providers() {
		names := []string{info.Profile.APIKeyEnv}
		for _, v := range info.Env {
			names = append(names, v.Name)
		}
		for _, name := range names {
			if name != "" {
				t.Setenv(name, "") // restores the real value afterwards
			}
		}
	}
	oldList, oldCheck := listModels, checkKey
	t.Cleanup(func() { listModels, checkKey = oldList, oldCheck })
	checkKey = func(context.Context, string, string) error { return nil }
	listModels = func(context.Context, config.ProviderKind, string, string) ([]string, error) {
		return nil, errors.New("no network in tests")
	}
}

func runWizard(t *testing.T, keys ...string) (string, *config.Config) {
	t.Helper()
	out, _ := runProgramOpts(t, programOpts{
		needsOnboarding: true,
		rebuild: func() (*agent.Agent, string, error) {
			return &agent.Agent{Provider: &llmtest.Fake{}, Tools: tools.NewRegistry()}, "test", nil
		},
		mode: permission.ModeAsk,
		keys: keys,
	})
	cfg, err := config.Load()
	if err != nil {
		t.Fatal(err)
	}
	return out, cfg
}

func savedKey(t *testing.T, name string) string {
	t.Helper()
	f, err := config.OpenEnvFile()
	if err != nil {
		t.Fatal(err)
	}
	v, _ := f.Get(name)
	return v
}

// The bug this wizard replaced: choosing anything but Anthropic configured
// OpenAI, and sent it whatever key the user had pasted.
func TestOnboardingSetsUpTheProviderThatWasChosen(t *testing.T) {
	isolateSetup(t)
	var gotURL, gotKey string
	listModels = func(_ context.Context, _ config.ProviderKind, url, key string) ([]string, error) {
		gotURL, gotKey = url, key
		return []string{"a/one", "z/glm"}, nil
	}

	out, cfg := runWizard(t, "openr", "\r", "or-key\r", "glm", "\r")

	want := config.Profile{
		Provider: config.KindOpenAI, Model: "z/glm",
		BaseURL: "https://openrouter.ai/api/v1", APIKeyEnv: "OPENROUTER_API_KEY",
	}
	if cfg.Current != "openrouter" || cfg.Profiles["openrouter"] != want {
		t.Errorf("current = %q, profile = %+v, want %+v\n%s", cfg.Current, cfg.Profiles["openrouter"], want, out)
	}
	if gotURL != want.BaseURL || gotKey != "or-key" {
		t.Errorf("models were asked of %q with %q", gotURL, gotKey)
	}
	if savedKey(t, "OPENROUTER_API_KEY") != "or-key" || savedKey(t, "OPENAI_API_KEY") != "" {
		t.Error("the key was not saved under the chosen provider's variable")
	}
	if strings.Contains(out, "or-key") {
		t.Error("the key is readable in the transcript")
	}
}

func TestOnboardingAsksAgainWhenTheKeyIsRejected(t *testing.T) {
	isolateSetup(t)
	listModels = func(_ context.Context, _ config.ProviderKind, _, key string) ([]string, error) {
		if key != "good" {
			return nil, &statusError{code: http.StatusUnauthorized, status: "401 Unauthorized"}
		}
		return []string{"m"}, nil
	}

	out, cfg := runWizard(t, "groq", "\r", "bad\r", "\r", "good\r", "\r")

	if !strings.Contains(out, "did not accept that key") {
		t.Errorf("the rejection was not explained:\n%s", out)
	}
	if cfg.Current != "groq" || savedKey(t, "GROQ_API_KEY") != "good" {
		t.Errorf("current = %q, saved key = %q", cfg.Current, savedKey(t, "GROQ_API_KEY"))
	}
}

func TestOnboardingHelpsWhenOllamaIsNotRunning(t *testing.T) {
	isolateSetup(t)
	calls := 0
	listModels = func(context.Context, config.ProviderKind, string, string) ([]string, error) {
		if calls++; calls == 1 {
			return nil, errors.New("connection refused")
		}
		return []string{"qwen3-coder:latest"}, nil
	}

	out, cfg := runWizard(t, "ollama", "\r", "\r", "\r")

	if !strings.Contains(out, "ollama serve") {
		t.Errorf("nothing told the user how to start it:\n%s", out)
	}
	p := cfg.Profiles["local"]
	if cfg.Current != "local" || p.Model != "qwen3-coder:latest" || p.APIKeyEnv != "" {
		t.Errorf("current = %q, profile = %+v", cfg.Current, p)
	}
}

func TestOnboardingAcceptsAnyCompatibleAPI(t *testing.T) {
	isolateSetup(t)
	listModels = fetchModels
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer mine" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		w.Write([]byte(`{"data":[{"id":"house-model"}]}`))
	}))
	defer srv.Close()
	// A custom provider must never pick up a well-known provider's key.
	t.Setenv("GROQ_API_KEY", "the-real-groq-key")
	t.Cleanup(func() { os.Unsetenv("KIWI_GROQ_API_KEY") })

	out, cfg := runWizard(t, "other", "\r", "groq\r", srv.URL+"/v1\r", "mine\r", "\r")

	p := cfg.Profiles["groq"]
	if p.Model != "house-model" || p.BaseURL != srv.URL+"/v1" || p.APIKeyEnv != "KIWI_GROQ_API_KEY" {
		t.Errorf("profile = %+v\n%s", p, out)
	}
}

func TestOnboardingUsesAKeyThatIsAlreadyThere(t *testing.T) {
	isolateSetup(t)
	t.Setenv("MISTRAL_API_KEY", "from-the-shell")
	var gotKey string
	listModels = func(_ context.Context, _ config.ProviderKind, _, key string) ([]string, error) {
		gotKey = key
		return []string{"m"}, nil
	}

	// First in the list, because its key is there.
	_, cfg := runWizard(t, "\r", "\r")

	if cfg.Current != "mistral" || gotKey != "from-the-shell" {
		t.Errorf("current = %q, key used = %q", cfg.Current, gotKey)
	}
	if savedKey(t, "MISTRAL_API_KEY") != "" {
		t.Error("a key the user keeps in their shell was copied to .env")
	}
}

func TestOnboardingDoesNotClaimSuccessWhenTheAgentCannotStart(t *testing.T) {
	isolateSetup(t)
	out, _ := runProgramOpts(t, programOpts{
		needsOnboarding: true,
		rebuild: func() (*agent.Agent, string, error) {
			return nil, "", errors.New("no cloud credentials")
		},
		mode: permission.ModeAsk,
		keys: []string{"vertex", "\r", "proj\r", "us-east5\r", "\r"},
	})
	if !strings.Contains(out, "no cloud credentials") || strings.Contains(out, "Setup complete") {
		t.Errorf("a failed setup was not reported as one:\n%s", out)
	}
}

func TestPickFilterNarrowsAndNeverSelectsNothing(t *testing.T) {
	m, _ := newTestModel(t, permission.ModeAsk)
	req := &pickRequest{filter: true, resp: make(chan pickResult, 1),
		options: []pickOption{{"Groq", "groq"}, {"Kimi K3", "kimi"}}}
	m.activePick = &pickState{req: req}

	for _, k := range []string{"k", "j"} { // letters here, not arrows
		m.onPickKey(k)
	}
	m.onPickKey("enter")
	if m.activePick == nil {
		t.Fatal("enter resolved a list with no matches")
	}
	m.onPickKey("backspace")
	m.onPickKey("enter")
	if r := <-req.resp; r.value != "kimi" {
		t.Errorf("picked %q, want kimi", r.value)
	}
}

func TestFetchModelsAcceptsABareListAndShortensGeminiNames(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`[{"id":"models/gemini-x"},{"id":"org/other"}]`))
	}))
	defer srv.Close()
	got, err := fetchModels(context.Background(), config.KindOpenAI, srv.URL, "k")
	if err != nil || strings.Join(got, ",") != "gemini-x,org/other" {
		t.Errorf("models = %v, err = %v", got, err)
	}
}
