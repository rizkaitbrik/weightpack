package service

import (
	"encoding/binary"
	"fmt"
	"strings"
	"unicode/utf16"
)

// task renders the Task Scheduler definition that runs wpkd at logon. The
// task has no console, so conhost --headless hosts wpkd (and the worker and
// engines it starts) without opening a window, and wpkd writes to s.Log. A
// task runs with the user's own environment, so s.Env is not needed.
func (m Manager) task(s Spec) []byte {
	args := []string{"--headless", windowsQuote(s.Wpkd)}
	for _, a := range s.Args {
		args = append(args, windowsQuote(a))
	}
	if s.Log != "" {
		args = append(args, "--log", windowsQuote(s.Log))
	}
	var b strings.Builder
	b.WriteString(`<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Weightpack daemon (wpkd)</Description>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
`)
	if m.User != "" {
		fmt.Fprintf(&b, "      <UserId>%s</UserId>\n", xmlText(m.User))
	}
	b.WriteString(`    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <RestartOnFailure>
      <Interval>PT1M</Interval>
      <Count>999</Count>
    </RestartOnFailure>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>conhost.exe</Command>
`)
	fmt.Fprintf(&b, "      <Arguments>%s</Arguments>\n", xmlText(strings.Join(args, " ")))
	b.WriteString("    </Exec>\n  </Actions>\n</Task>\n")
	return []byte(b.String())
}

// windowsQuote quotes one argument of a Windows command line, as the C
// runtime (and Go's os.Args) splits it.
func windowsQuote(s string) string {
	if s != "" && !strings.ContainsAny(s, " \t\"") {
		return s
	}
	var b strings.Builder
	b.WriteByte('"')
	slashes := 0
	for _, r := range s {
		switch r {
		case '\\':
			slashes++
			continue
		case '"':
			b.WriteString(strings.Repeat(`\`, 2*slashes+1))
		default:
			b.WriteString(strings.Repeat(`\`, slashes))
		}
		slashes = 0
		b.WriteRune(r)
	}
	b.WriteString(strings.Repeat(`\`, 2*slashes))
	b.WriteByte('"')
	return b.String()
}

// utf16File encodes text as UTF-16LE with a byte order mark, the encoding
// schtasks /XML reads.
func utf16File(text []byte) []byte {
	units := utf16.Encode([]rune(string(text)))
	out := make([]byte, 2, 2+2*len(units))
	out[0], out[1] = 0xFF, 0xFE
	for _, u := range units {
		out = binary.LittleEndian.AppendUint16(out, u)
	}
	return out
}

// endTask stops the task's wpkd. Ending the task stops only conhost, so
// wpkd and the worker and engines under it are ended too.
func (m Manager) endTask() {
	_, _ = m.Run("schtasks", "/End", "/TN", Task)
	_, _ = m.Run("taskkill", "/F", "/T", "/IM", "wpkd.exe")
}
