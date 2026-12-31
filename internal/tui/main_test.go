package tui

import (
	"os"
	"path/filepath"
	"testing"
)

// Program tests can persist prompts even when they are testing unrelated UI.
// Never fall back to the developer's data or configuration directories.
func TestMain(m *testing.M) {
	root, err := os.MkdirTemp("", "kiwi-tui-*")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(root)

	if err := os.Setenv("XDG_DATA_HOME", filepath.Join(root, "data")); err != nil {
		panic(err)
	}
	if err := os.Setenv("XDG_CONFIG_HOME", filepath.Join(root, "config")); err != nil {
		panic(err)
	}
	m.Run()
}
