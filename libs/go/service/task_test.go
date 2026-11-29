package service

import (
	"bytes"
	"encoding/xml"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestWindowsQuote(t *testing.T) {
	for in, want := range map[string]string{
		"wpkd":                          "wpkd",
		"":                              `""`,
		`C:\Program Files\wpk\wpkd.exe`: `"C:\Program Files\wpk\wpkd.exe"`,
		`say "hi"`:                      `"say \"hi\""`,
		`C:\dir with space\`:            `"C:\dir with space\\"`,
		`a\"b c`:                        `"a\\\"b c"`,
	} {
		if got := windowsQuote(in); got != want {
			t.Errorf("windowsQuote(%q) = %s, want %s", in, got, want)
		}
	}
}

func TestScheduledTask(t *testing.T) {
	home := t.TempDir()
	rec := &recorder{out: map[string]string{
		`schtasks /Query /TN ` + Task + ` /FO CSV /NH`: `"\Weightpack\wpkd","N/A","Running"` + "\r\n",
	}}
	m := Manager{OS: "windows", Home: home, User: `DESKTOP\ada`, Run: rec.run}
	spec := specIn(home)
	spec.Wpkd = filepath.Join(home, "wpk bin", "wpkd.exe")
	unit, err := m.Render(spec)
	if err != nil {
		t.Fatal(err)
	}
	var task struct {
		UserID  string `xml:"Triggers>LogonTrigger>UserId"`
		Command string `xml:"Actions>Exec>Command"`
		Args    string `xml:"Actions>Exec>Arguments"`
	}
	d := xml.NewDecoder(bytes.NewReader(unit))
	d.CharsetReader = func(_ string, r io.Reader) (io.Reader, error) { return r, nil }
	if err := d.Decode(&task); err != nil {
		t.Fatalf("task XML: %v\n%s", err, unit)
	}
	wantArgs := `--headless ` + windowsQuote(spec.Wpkd) + ` --worker "uv run --project /src/my project/python/worker weightpack-worker" --gateway 127.0.0.1:8090 --log ` + windowsQuote(spec.Log)
	if task.UserID != `DESKTOP\ada` || task.Command != "conhost.exe" || task.Args != wantArgs {
		t.Fatalf("task = %+v\nwant args %s", task, wantArgs)
	}

	p, err := m.Install(spec)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.HasPrefix(data, []byte{0xFF, 0xFE, '<', 0}) {
		t.Fatalf("task file is not UTF-16LE with a BOM: % x", data[:8])
	}
	want := []string{
		"schtasks /End /TN " + Task,
		"taskkill /F /T /IM wpkd.exe",
		"schtasks /Create /F /TN " + Task + " /XML " + p,
		"schtasks /Run /TN " + Task,
	}
	if !slices.Equal(rec.lines(), want) {
		t.Fatalf("install ran %q, want %q", rec.lines(), want)
	}

	if st, err := m.Status(); err != nil || !strings.HasPrefix(st, "Running (") {
		t.Fatalf("status = %q, %v", st, err)
	}

	rec.calls = nil
	if _, err := m.Uninstall(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(p); !os.IsNotExist(err) {
		t.Fatalf("task file still there: %v", err)
	}
	want = []string{"schtasks /End /TN " + Task, "taskkill /F /T /IM wpkd.exe", "schtasks /Delete /F /TN " + Task}
	if !slices.Equal(rec.lines(), want) {
		t.Fatalf("uninstall ran %q, want %q", rec.lines(), want)
	}
}
