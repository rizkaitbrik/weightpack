//go:build !windows

package worker

import (
	"os"
	"syscall"
)

// terminate asks a process to exit.
func terminate(p *os.Process) { _ = p.Signal(syscall.SIGTERM) }
