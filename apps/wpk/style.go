package main

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"strings"
	"text/tabwriter"

	"golang.org/x/term"
)

// style colours output for a terminal. It is off unless the writer is a
// terminal, so piped output, scripts and tests see plain text. NO_COLOR and
// TERM=dumb turn it off; FORCE_COLOR or CLICOLOR_FORCE turn it on.
type style struct {
	on        bool
	truecolor bool
}

func styleOf(w io.Writer) style {
	if forced("FORCE_COLOR") || forced("CLICOLOR_FORCE") {
		return style{on: true, truecolor: truecolor()}
	}
	if os.Getenv("NO_COLOR") != "" || os.Getenv("TERM") == "dumb" {
		return style{}
	}
	f, ok := w.(*os.File)
	if !ok || !term.IsTerminal(int(f.Fd())) {
		return style{}
	}
	return style{on: true, truecolor: truecolor()}
}

func forced(name string) bool {
	v := os.Getenv(name)
	return v != "" && v != "0" && v != "false"
}

func truecolor() bool {
	c := os.Getenv("COLORTERM")
	return c == "truecolor" || c == "24bit"
}

func (s style) wrap(code, text string) string {
	if !s.on {
		return text
	}
	return "\x1b[" + code + "m" + text + "\x1b[0m"
}

// accent is the brand's Ember (#E65032), or the nearest 256-colour shade.
func (s style) accent(t string) string {
	if s.truecolor {
		return s.wrap("38;2;230;80;50", t)
	}
	return s.wrap("38;5;202", t)
}

func (s style) bold(t string) string { return s.wrap("1", t) }

// The colours below all use five-byte codes, so tabwriter columns that mix
// them stay aligned.
func (s style) gray(t string) string   { return s.wrap("90", t) }
func (s style) green(t string) string  { return s.wrap("32", t) }
func (s style) yellow(t string) string { return s.wrap("33", t) }
func (s style) red(t string) string    { return s.wrap("31", t) }

// printErr reports a failed command: "wpk build: <err>".
func printErr(w io.Writer, cmd string, err error) {
	s := styleOf(w)
	if !s.on {
		fmt.Fprintf(w, "wpk %s: %v\n", cmd, err)
		return
	}
	fmt.Fprintf(w, "%s %s %v\n", s.red("✗"), s.bold("wpk "+cmd+":"), err)
}

// printDone reports a finished step: "Built sha256:…: 12 blobs".
func printDone(w io.Writer, verb, format string, args ...any) {
	s := styleOf(w)
	rest := fmt.Sprintf(format, args...)
	if !s.on {
		fmt.Fprintf(w, "%s %s\n", verb, rest)
		return
	}
	fmt.Fprintf(w, "%s%s %s\n", s.check(), s.bold(verb), rest)
}

// check is a green tick and a space on a terminal, else nothing.
func (s style) check() string {
	if !s.on {
		return ""
	}
	return s.green("✓") + " "
}

// table is a tabwriter whose first row is a header, bold on a terminal.
type table struct {
	*tabwriter.Writer
	buf bytes.Buffer
	out io.Writer
}

func newTable(w io.Writer) *table {
	t := &table{out: w}
	t.Writer = tabwriter.NewWriter(&t.buf, 0, 4, 2, ' ', 0)
	return t
}

func (t *table) Flush() error {
	if err := t.Writer.Flush(); err != nil {
		return err
	}
	text := t.buf.String()
	t.buf.Reset()
	if s := styleOf(t.out); s.on {
		if head, rest, ok := strings.Cut(text, "\n"); ok {
			text = s.bold(strings.TrimRight(head, " ")) + "\n" + rest
		}
	}
	_, err := io.WriteString(t.out, text)
	return err
}
