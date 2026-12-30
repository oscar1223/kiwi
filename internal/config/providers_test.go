package config

import (
	"strings"
	"testing"
)

func TestProvidersCatalogueIsUsable(t *testing.T) {
	seen := map[string]bool{}
	for _, info := range Providers() {
		if info.ID == "" || info.Label == "" || seen[info.ID] {
			t.Errorf("bad or repeated entry: %+v", info)
		}
		seen[info.ID] = true

		p := info.Profile
		if p.Provider == "" {
			t.Errorf("%s: no provider kind — is its default profile gone?", info.ID)
		}
		switch {
		case len(info.Env) > 0:
			// A cloud: its variables are asked for one by one.
		case info.Local:
			if p.APIKeyEnv != "" || !strings.HasPrefix(p.BaseURL, "http://localhost:") || info.Start == "" {
				t.Errorf("%s: a local server needs an address, a way to start it and no key: %+v", info.ID, p)
			}
		default:
			if p.APIKeyEnv == "" || !strings.HasPrefix(info.KeyURL, "https://") {
				t.Errorf("%s: the user is not told which key to get, or where", info.ID)
			}
			// Only the SDKs' own providers have a built-in endpoint. Without
			// one, the key would be sent to OpenAI.
			if p.BaseURL == "" && info.ID != "sonnet" && info.ID != "gpt" {
				t.Errorf("%s: no base URL", info.ID)
			}
		}
	}
	for name := range Default().Profiles {
		if !seen[name] && name != "opus" { // the other Anthropic model
			t.Errorf("the default profile %q cannot be set up from the wizard", name)
		}
	}
}
