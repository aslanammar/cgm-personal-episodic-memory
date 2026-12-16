param([string[]]$files, [int]$n = 6)
foreach ($f in $files) {
  $p = Resolve-Path $f
  $fs = [System.IO.File]::Open($p, 'Open', 'Read', 'ReadWrite'); $sr = New-Object System.IO.StreamReader($fs)
  $lines = $sr.ReadToEnd() -split "`n"; $sr.Close()
  "== $f"; $lines | Where-Object { $_ -match '\S' -and $_ -notmatch 'Warning|warn\(' } | Select-Object -Last $n
}
