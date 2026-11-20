# Label your sheet in the terminal. Runs on any Windows 10 or 11, nothing to install.
# Start it by double-clicking label.bat. Every answer is saved at once, so you can close the
# window and come back later. When every row has a label, send the CSV file back.
# Read labelling-rule.md before you start.
param([string]$Sheet)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not $Sheet) {
    $found = @(Get-ChildItem -Path $here -Filter 'annotation*.csv' | Where-Object { $_.Name -ne 'annotation_key.csv' })
    if ($found.Count -eq 0) {
        Write-Host "No sheet found beside label.bat. If you opened it inside the zip file, right-click the zip,"
        Write-Host "choose 'Extract All...', and start label.bat in the extracted folder."
        exit 1
    }
    if ($found.Count -ne 1) {
        Write-Host "Found $($found.Count) sheets beside label.ps1. Keep exactly one annotation_<NAME>.csv in this folder."
        exit 1
    }
    $Sheet = $found[0].FullName
}
$name = Split-Path -Leaf $Sheet
$rows = @(Import-Csv -Path $Sheet -Encoding UTF8)
$fields = $rows[0].PSObject.Properties.Name

function Save {
    # UTF-8 without BOM, written to a temp file first so a crash never leaves a half-written sheet
    $lines = $rows | Select-Object $fields | ConvertTo-Csv -NoTypeInformation
    $tmp = "$Sheet.tmp"
    [IO.File]::WriteAllLines($tmp, [string[]]$lines, (New-Object Text.UTF8Encoding $false))
    Move-Item -Force -Path $tmp -Destination $Sheet
}

function Done($r) { $r.human_correct.Trim() -in @('0', '1') }

function Show($label, $text, $width) {
    $words = "$text" -split '\s+' | Where-Object { $_ }
    $line, $first = '', $true
    foreach ($w in $words) {
        if ($line -and ($line.Length + 1 + $w.Length) -gt ($width - 11)) {
            Write-Host ($(if ($first) { $label.PadRight(11) } else { ' ' * 11 }) + $line)
            $line, $first = $w, $false
        } else {
            $line = if ($line) { "$line $w" } else { $w }
        }
    }
    Write-Host ($(if ($first) { $label.PadRight(11) } else { ' ' * 11 }) + $line)
}

$width = 80
try { $width = [Math]::Min([Console]::WindowWidth, 100) } catch {}
if ($width -lt 40) { $width = 80 }
$labelled = @($rows | Where-Object { Done $_ }).Count
Write-Host "Sheet: $name  ($labelled of $($rows.Count) labelled)"
Write-Host 'Does the ANSWER state the essential information of the REFERENCE? See labelling-rule.md.'
Write-Host "1 = correct, 0 = incorrect, b = back one item, s = skip for now, q = save and quit`n"

$i = 0
$history = New-Object System.Collections.Generic.List[int]
while ($true) {
    $todo = @(0..($rows.Count - 1) | Where-Object { -not (Done $rows[$_]) })
    if ($todo.Count -eq 0) {
        Write-Host "`nAll $($rows.Count) rows are labelled. Send $name back. Thank you!"
        break
    }
    $next = @($todo | Where-Object { $_ -ge $i })
    $n = if ($next.Count) { $next[0] } else { $todo[0] }
    $r = $rows[$n]
    Write-Host ('=' * $width)
    Write-Host "Item $($r.item)  [$($r.set)]   $($rows.Count - $todo.Count + 1) of $($rows.Count)"
    Show 'QUESTION:' $r.question $width
    Show 'REFERENCE:' $r.reference $width
    Show 'ANSWER:' $r.answer $width
    $v = ''
    while ($v -notin @('1', '0', 'b', 's', 'q')) {
        Write-Host -NoNewline 'correct? [1/0/b/s/q] '
        $v = [Console]::ReadLine()
        if ($null -eq $v) { $v = 'q' }  # input closed
        $v = $v.Trim().ToLower()
    }
    if ($v -eq 'q') {
        Write-Host "Saved $name. Start label.bat again to continue."
        break
    }
    if ($v -eq 'b') {
        if ($history.Count) {
            $i = $history[$history.Count - 1]
            $history.RemoveAt($history.Count - 1)
            $rows[$i].human_correct = ''
            Save
            Write-Host 'Back one item; label it again.'
        } else {
            Write-Host 'Nothing to go back to.'
        }
        continue
    }
    if ($v -eq 's') { $i = $n + 1; continue }
    $r.human_correct = $v
    Save
    $history.Add($n)
    $i = $n + 1
}
