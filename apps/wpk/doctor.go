package main

import (
	"context"
	"fmt"
	"io"
	"text/tabwriter"
	"time"

	"github.com/rizkaitbrik/weightpack/libs/go/api"
)

func runDoctor(args []string, stdout, stderr io.Writer) int {
	if len(args) > 0 {
		fmt.Fprintln(stderr, "usage: wpk doctor\n\nChecks wpkd, its build worker, the device and engines it would serve on,\nthe gateway, disk space and Hugging Face access, and says how to fix what\nfails.")
		return 2
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	report, err := client().Doctor(ctx)
	if err != nil {
		report = &api.DoctorReport{Checks: []api.Check{{
			Name: "wpkd", Status: api.CheckFail, Detail: err.Error(),
			Fix: "start it: wpkd --worker weightpack-worker, or install it as a service: wpk service install",
		}}}
	}
	s := styleOf(stdout)
	marks := map[string]string{api.CheckOK: "ok", api.CheckWarn: "warn", api.CheckFail: "FAIL", api.CheckSkip: "-"}
	if s.on {
		// Same-length colour codes keep the tabwriter columns aligned.
		marks = map[string]string{
			api.CheckOK:   s.green("✓ ok"),
			api.CheckWarn: s.yellow("! warn"),
			api.CheckFail: s.red("✗ fail"),
			api.CheckSkip: s.gray("· skip"),
		}
	}
	tw := tabwriter.NewWriter(stdout, 0, 4, 2, ' ', 0)
	failed, warned := 0, 0
	for _, c := range report.Checks {
		fmt.Fprintf(tw, "%s\t%s\t%s\n", marks[c.Status], c.Name, c.Detail)
		if c.Fix != "" {
			fmt.Fprintf(tw, "%s\t\t%s %s\n", s.gray(""), s.accent("fix:"), c.Fix)
		}
		switch c.Status {
		case api.CheckFail:
			failed++
		case api.CheckWarn:
			warned++
		}
	}
	_ = tw.Flush()
	if s.on {
		switch {
		case failed > 0:
			fmt.Fprintf(stdout, "\n%s\n", s.red(plural(failed, "check")+" failed"))
		case warned > 0:
			fmt.Fprintf(stdout, "\n%s\n", s.yellow("Ready, with "+plural(warned, "warning")))
		default:
			fmt.Fprintf(stdout, "\n%s\n", s.green("Ready"))
		}
	}
	if failed > 0 {
		return 1
	}
	return 0
}

func plural(n int, noun string) string {
	if n == 1 {
		return "1 " + noun
	}
	return fmt.Sprintf("%d %ss", n, noun)
}
