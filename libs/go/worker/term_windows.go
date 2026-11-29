package worker

import "os"

// terminate ends a process. Windows has no SIGTERM to ask politely with.
func terminate(p *os.Process) { _ = p.Kill() }
