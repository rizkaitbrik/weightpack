// Command wpk is the Weightpack command-line client. It parses commands and
// forwards work to the local wpkd daemon over its Unix socket ($WPK_SOCKET,
// else $WPK_ROOT/wpkd.sock, else ~/.weightpack/wpkd.sock).
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/rizkaitbrik/weightpack/libs/go/spec"
	"github.com/rizkaitbrik/weightpack/libs/go/weightfile"
)

// version is set at build time with -ldflags "-X main.version=...".
var version = "dev"

type command struct {
	group   string
	summary string
	run     func(args []string, stdout, stderr io.Writer) int
}

// groups orders the sections of wpk help.
var groups = []string{"Build", "Images", "Registry", "Trust", "Serve", "System"}

// planned commands from the design doc. They fail clearly until implemented
// and stay out of wpk help.
var planned = map[string]string{
	"diff":   "Show which tensors differ between two images",
	"rebase": "Move layers onto a new base (transfer, gate, distil)",
}

func commands() map[string]command {
	cmds := map[string]command{
		"validate": {"Build", "Check a Weightfile or image config against the composition rules", runValidate},
		"build":    {"Build", "Build an image from a Weightfile", runBuild},
		"import":   {"Build", "Store a full fine-tune as a lossless delta over a parent", runImport},
		"squash":   {"Build", "Bake an image's LoRA layers into a dense image", runSquash},
		"export":   {"Build", "Write an image out as Hugging Face and PEFT files", runExport},
		"images":   {"Images", "List the images in the local store", runImages},
		"inspect":  {"Images", "Print an image's manifest and config as JSON", runInspect},
		"history":  {"Images", "Show an image's layers, parents, sizes and chain IDs", runHistory},
		"tag":      {"Images", "Give a local image another name", runTag},
		"rm":       {"Images", "Untag images (their blobs stay until prune)", runRm},
		"prune":    {"Images", "Delete blobs no tagged image reaches", runPrune},
		"push":     {"Registry", "Push an image, sending only blobs the registry lacks", runPush},
		"pull":     {"Registry", "Pull an image, fetching only missing blobs", runPull},
		"sign":     {"Trust", "Sign an image in a registry with Sigstore (key or keyless)", runSign},
		"verify":   {"Trust", "Check an image's signatures, as wpk pull does", runVerify},
		"trust":    {"Trust", "Show or change which signers wpk pull trusts", runTrust},
		"keygen":   {"Trust", "Make a signing key pair (cosign's format)", runKeygen},
		"run":      {"Serve", "Serve an image on the OpenAI-compatible gateway", runRun},
		"ps":       {"Serve", "List running containers", runPs},
		"stop":     {"Serve", "Stop containers", runStop},
		"logs":     {"Serve", "Print a container's engine log", runLogs},
		"doctor":   {"System", "Check that wpkd, the worker, the device and the engines work", runDoctor},
		"service":  {"System", "Install wpkd as a login service (launchd, systemd or Task Scheduler)", runService},
		"version":  {"System", "Print the wpk version", runVersion},
	}
	for name, summary := range planned {
		cmds[name] = command{"", summary, notImplemented(name)}
	}
	return cmds
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	cmds := commands()
	if len(args) == 0 || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
		usage(stdout, cmds)
		return 0
	}
	if args[0] == "-v" || args[0] == "--version" {
		return runVersion(nil, stdout, stderr)
	}
	cmd, ok := cmds[args[0]]
	if !ok {
		s := styleOf(stderr)
		fmt.Fprintf(stderr, "%s unknown command %q\n\n", s.red("wpk:"), args[0])
		usage(stderr, cmds)
		return 2
	}
	return cmd.run(args[1:], stdout, stderr)
}

func usage(w io.Writer, cmds map[string]command) {
	s := styleOf(w)
	const tagline = "Build and ship composable model weight images"
	if s.on {
		fmt.Fprintf(w, "%s %s  %s\n\n", s.accent("▰▰"), s.bold("wpk"), s.gray(tagline))
	} else {
		fmt.Fprintf(w, "wpk - %s\n\n", tagline)
	}
	fmt.Fprintf(w, "%s  wpk <command> [arguments]\n", s.bold("Usage"))
	for _, g := range groups {
		var names []string
		for n, c := range cmds {
			if c.group == g {
				names = append(names, n)
			}
		}
		sort.Strings(names)
		fmt.Fprintf(w, "\n%s\n", s.bold(g))
		for _, n := range names {
			fmt.Fprintf(w, "  %s %s\n", s.accent(fmt.Sprintf("%-9s", n)), cmds[n].summary)
		}
	}
	fmt.Fprintf(w, "\nRun %s for a command's arguments. Docs: %s\n",
		s.bold("wpk <command> -h"), s.accent("https://github.com/rizkaitbrik/weightpack"))
}

func runVersion(_ []string, stdout, _ io.Writer) int {
	s := styleOf(stdout)
	fmt.Fprintf(stdout, "%s %s %s\n", s.bold("wpk"), s.accent(version), s.gray("(config schema "+spec.SchemaV1+")"))
	return 0
}

func runValidate(args []string, stdout, stderr io.Writer) int {
	if len(args) != 1 {
		fmt.Fprintln(stderr, "usage: wpk validate <Weightfile | directory | config.json>")
		return 2
	}
	path := args[0]
	if info, err := os.Stat(path); err == nil && info.IsDir() {
		path = filepath.Join(path, "Weightfile")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		fmt.Fprintf(stderr, "wpk: %v\n", err)
		return 1
	}
	if trimmed := bytes.TrimSpace(data); len(trimmed) > 0 && trimmed[0] == '{' {
		return validateConfig(path, data, stdout, stderr)
	}
	return validateWeightfile(path, data, stdout, stderr)
}

func validateConfig(path string, data []byte, stdout, stderr io.Writer) int {
	var cfg spec.Config
	if err := json.Unmarshal(data, &cfg); err != nil {
		fmt.Fprintf(stderr, "wpk: parse %s: %v\n", path, err)
		return 1
	}
	if err := cfg.Validate(); err != nil {
		fmt.Fprintf(stderr, "wpk: invalid config: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "%s%s: valid (%d layers)\n", styleOf(stdout).check(), path, len(cfg.Layers))
	return 0
}

func validateWeightfile(path string, data []byte, stdout, stderr io.Writer) int {
	wf, err := weightfile.Parse(bytes.NewReader(data))
	if err == nil {
		_, err = wf.Config()
	}
	if err != nil {
		var we *weightfile.Error
		for _, e := range splitErrors(err) {
			if errors.As(e, &we) {
				we.File = path
			}
			fmt.Fprintf(stderr, "%v\n", e)
		}
		return 1
	}
	s := styleOf(stdout)
	fmt.Fprintf(stdout, "%s%s: valid\n", s.check(), path)
	fmt.Fprintf(stdout, "  %s    %s\n", s.accent("FROM"), wf.From.Source)
	for _, l := range wf.Layers {
		fmt.Fprintf(stdout, "  %s   %-12s %s%s\n", s.accent("LAYER"), l.ID, l.Source, codecNote(l))
	}
	if m := wf.Mix; m != nil {
		blocks := m.Blocks
		if blocks == "" {
			blocks = "all"
		}
		fmt.Fprintf(stdout, "  %s     %-12s targets=%s blocks=%s top_k=%d router=%s\n",
			s.accent("MIX"), m.ID, strings.Join(m.Targets, ","), blocks, m.TopK, m.Router.Kind)
		for _, e := range m.Experts {
			fmt.Fprintf(stdout, "    %s %-12s %s%s\n", s.accent("EXPERT"), e.ID, e.Source, codecNote(e))
		}
	}
	return 0
}

func codecNote(l weightfile.Layer) string {
	if l.Codec == "" || l.Codec == weightfile.CodecLoRA {
		return ""
	}
	return "  (import, codec=" + l.Codec + ")"
}

func splitErrors(err error) []error {
	if joined, ok := err.(interface{ Unwrap() []error }); ok {
		return joined.Unwrap()
	}
	return []error{err}
}

func notImplemented(name string) func([]string, io.Writer, io.Writer) int {
	return func(_ []string, _, stderr io.Writer) int {
		fmt.Fprintf(stderr, "wpk %s: not implemented yet (see docs/design.md)\n", name)
		return 3
	}
}
