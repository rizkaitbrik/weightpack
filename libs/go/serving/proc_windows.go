package serving

import (
	"os/exec"
	"strconv"
	"syscall"
)

// setProcAttr starts the engine in its own process group. The reference
// engine also exits when its stdin (a pipe from wpkd) closes.
func setProcAttr(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: syscall.CREATE_NEW_PROCESS_GROUP}
}

// signalGroup ends the engine and the processes it started. Windows has no
// SIGTERM, so every signal ends the tree.
func signalGroup(cmd *exec.Cmd, _ syscall.Signal) {
	if cmd == nil || cmd.Process == nil {
		return
	}
	if err := exec.Command("taskkill", "/T", "/F", "/PID", strconv.Itoa(cmd.Process.Pid)).Run(); err != nil {
		_ = cmd.Process.Kill()
	}
}
