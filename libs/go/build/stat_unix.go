//go:build linux || darwin

package build

import (
	"fmt"
	"os"
	"syscall"
)

// statKey names a file's identity and change times: device, inode, size,
// mtime and ctime. Any write or replace changes it.
func statKey(info os.FileInfo) string {
	st, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return ""
	}
	return fmt.Sprintf("%d:%d:%d:%d:%d", st.Dev, st.Ino, info.Size(), info.ModTime().UnixNano(), ctimeNanos(st))
}
