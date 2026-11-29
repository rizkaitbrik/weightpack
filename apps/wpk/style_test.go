package main

import (
	"bytes"
	"os"
	"strings"
	"testing"
)

// TestMain clears the variables that force colour (Nx and CI set
// FORCE_COLOR), so the tests see plain output.
func TestMain(m *testing.M) {
	os.Unsetenv("FORCE_COLOR")
	os.Unsetenv("CLICOLOR_FORCE")
	os.Exit(m.Run())
}

func TestStyleIsPlainUnlessForced(t *testing.T) {
	t.Setenv("FORCE_COLOR", "")
	t.Setenv("CLICOLOR_FORCE", "")
	var out bytes.Buffer
	printDone(&out, "Built", "%s", "sha256:abc")
	if got := out.String(); got != "Built sha256:abc\n" {
		t.Fatalf("plain output %q", got)
	}

	t.Setenv("FORCE_COLOR", "1")
	out.Reset()
	printDone(&out, "Built", "%s", "sha256:abc")
	if got := out.String(); !strings.Contains(got, "\x1b[") || !strings.Contains(got, "sha256:abc") {
		t.Fatalf("forced output %q", got)
	}
}

func TestTableHeaderStyled(t *testing.T) {
	t.Setenv("FORCE_COLOR", "1")
	var out bytes.Buffer
	tw := newTable(&out)
	tw.Write([]byte("REF\tSIZE\nassistant:v1\t1 GB\n"))
	_ = tw.Flush()
	lines := strings.Split(out.String(), "\n")
	if !strings.HasPrefix(lines[0], "\x1b[1m") || lines[1] != "assistant:v1  1 GB" {
		t.Fatalf("table %q", out.String())
	}
}

func TestShortStep(t *testing.T) {
	for in, want := range map[string]string{
		"FROM hf://Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775": "FROM hf://Qwen/Qwen2.5-0.5B-Instruct",
		"EXPERT python":                     "EXPERT python",
		"FROM ghcr.io/acme/base@sha256:abc": "FROM ghcr.io/acme/base@sha256:abc",
		"LAYER a hf://x/y@main":             "LAYER a hf://x/y@main",
	} {
		if got := shortStep(in); got != want {
			t.Errorf("shortStep(%q) = %q, want %q", in, got, want)
		}
	}
}
