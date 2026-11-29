package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"

	"github.com/rizkaitbrik/weightpack/libs/go/api"
	"github.com/rizkaitbrik/weightpack/libs/go/trust"
)

func runPush(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("push", flag.ContinueOnError)
	fs.SetOutput(stderr)
	plain := fs.Bool("plain-http", false, "talk to the registry over HTTP (always on for localhost and 127.0.0.1)")
	sign := fs.Bool("sign", false, "sign the pushed image (with --key, or keyless with Sigstore)")
	sf := addSignFlags(fs)
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: wpk push [--sign [--key FILE]] [--plain-http] <registry/name[:tag]>\n\nSends only the blobs the registry lacks. Credentials come from docker login.\nWith --sign, also signs the image, as wpk sign does.")
		fs.PrintDefaults()
	}
	pos, err := parseInterleaved(fs, args)
	if err != nil {
		return 2
	}
	if len(pos) != 1 {
		fs.Usage()
		return 2
	}
	if !*sign && (*sf.key != "" || *sf.token != "") {
		fmt.Fprintln(stderr, "wpk push: --key and --identity-token go with --sign")
		return 2
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	var signer *trust.Signer
	if *sign {
		if signer, err = sf.signer(ctx, stderr); err != nil {
			printErr(stderr, "push", err)
			return 1
		}
	}
	res, err := client().Push(ctx, api.PushRequest{Ref: pos[0], PlainHTTP: *plain}, printEvent(stdout, stderr))
	if err != nil {
		printErr(stderr, "push", err)
		return 1
	}
	printDone(stdout, "Pushed", "%s (%s): sent %d of %d blobs, %s of %s", res.Ref, res.Digest,
		res.Moved, res.Blobs, api.FormatSize(res.MovedBytes), api.FormatSize(res.Size))
	if signer != nil {
		signed, err := signRemote(ctx, signer, res.Ref, res.Digest, *plain)
		if err != nil {
			fmt.Fprintf(stderr, "wpk push: pushed, but not signed: %v\n", err)
			return 1
		}
		printSigned(stdout, signed, signer.Who)
	}
	return 0
}

func runPull(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("pull", flag.ContinueOnError)
	fs.SetOutput(stderr)
	plain := fs.Bool("plain-http", false, "talk to the registry over HTTP (always on for localhost and 127.0.0.1)")
	exact := fs.Bool("exact", false, "refuse images with lossy layers")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: wpk pull [--exact] [--plain-http] <registry/name[:tag] | registry/name@sha256:…>\n\nFetches only the blobs the local store lacks, after checking the image's\nsignatures against the trust policy (wpk trust) and its manifest and config.")
		fs.PrintDefaults()
	}
	pos, err := parseInterleaved(fs, args)
	if err != nil {
		return 2
	}
	if len(pos) != 1 {
		fs.Usage()
		return 2
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	res, err := client().Pull(ctx, api.PullRequest{Ref: pos[0], PlainHTTP: *plain, Exact: *exact}, printEvent(stdout, stderr))
	if err != nil {
		printErr(stderr, "pull", err)
		return 1
	}
	if res.Verified != "" {
		printDone(stdout, "Verified", "%s: signed by %s", res.Digest, res.Verified)
	}
	printDone(stdout, "Pulled", "%s: fetched %d of %d blobs, %s of %s", res.Digest,
		res.Moved, res.Blobs, api.FormatSize(res.MovedBytes), api.FormatSize(res.Size))
	if res.Tag != "" {
		printDone(stdout, "Tagged", "%s", res.Tag)
	}
	return 0
}

func runTag(args []string, stdout, stderr io.Writer) int {
	if len(args) != 2 {
		fmt.Fprintln(stderr, "usage: wpk tag <source ref | digest> <target name[:tag]>")
		return 2
	}
	res, err := client().Tag(context.Background(), api.TagRequest{Source: args[0], Target: args[1]})
	if err != nil {
		printErr(stderr, "tag", err)
		return 1
	}
	printDone(stdout, "Tagged", "%s (%s)", res.Ref, res.Digest)
	return 0
}

// printEvent prints progress lines to stdout and warnings to stderr.
func printEvent(stdout, stderr io.Writer) func(api.Event) {
	out, errs := styleOf(stdout), styleOf(stderr)
	return func(e api.Event) {
		if e.Warning {
			fmt.Fprintf(stderr, "%s %s: %s\n", errs.yellow("warning:"), e.Step, e.Message)
			return
		}
		if !out.on {
			fmt.Fprintf(stdout, "%-18s %s\n", e.Step, e.Message)
			return
		}
		fmt.Fprintf(stdout, "%s %s %s\n", out.accent("▸"), out.bold(fmt.Sprintf("%-18s", shortStep(e.Step))), e.Message)
	}
}

// shortStep drops a pinned revision from a step's source ("FROM
// hf://org/model\@<sha>") on a terminal: the step's first line already
// names the commit.
func shortStep(step string) string {
	i := strings.LastIndex(step, "@")
	if i < 0 || len(step)-i-1 < 12 {
		return step
	}
	for _, r := range step[i+1:] {
		if !strings.ContainsRune("0123456789abcdef", r) {
			return step
		}
	}
	return step[:i]
}
