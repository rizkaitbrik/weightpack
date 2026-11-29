//go:build !linux && !darwin

package build

import "os"

// statKey returns "" where there is no inode and ctime to tell a replaced
// file from the original, so builds there read every file.
func statKey(os.FileInfo) string { return "" }
