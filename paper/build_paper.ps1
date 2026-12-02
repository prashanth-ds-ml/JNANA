# Build the paper PDF and the Overleaf zip from this folder (needs MiKTeX or TeX Live with XeLaTeX).
# Usage (PowerShell, from the repo root):  & .\paper\build_paper.ps1
# Output: paper/jnana_v1.pdf, paper/jnana_v1_overleaf.zip, paper/build.log
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$src = $here
$bin = Join-Path $env:LOCALAPPDATA "Programs\MiKTeX\miktex\bin\x64"
if (Test-Path $bin) { $env:PATH = "$bin;$env:PATH" }

$files = "paper.tex","numbers.tex","results_table.tex","examples_table.tex","sample_table.tex","formats_appendix.tex","scaling.pdf","references.bib","acl.sty","acl_natbib.bst",
         "fig_raters.pdf","fig_time_by_label.pdf","fonts/NotoSansTelugu-Regular.ttf","fonts/OFL.txt"
$zip = Join-Path $here "jnana_v1_overleaf.zip"
$stage = Join-Path ([System.IO.Path]::GetTempPath()) "jnana_build"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force (Join-Path $stage "fonts") | Out-Null
foreach ($f in $files) { Copy-Item (Join-Path $src $f) (Join-Path $stage $f) }
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $zip

Push-Location $stage
try {
  $log = Join-Path $here "build.log"
  "" | Set-Content $log
  foreach ($step in "xelatex -interaction=nonstopmode -halt-on-error paper.tex", "bibtex paper",
                    "xelatex -interaction=nonstopmode -halt-on-error paper.tex", "xelatex -interaction=nonstopmode -halt-on-error paper.tex") {
    cmd /c "$step >> `"$log`" 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "'$step' failed; see $log" }
    if ($step -like "bibtex*" -and -not (Test-Path "paper.bbl")) { throw "bibtex produced no paper.bbl; see $log" }
  }
  $undef = Select-String -Path "paper.log" -Pattern "(Citation|Reference) .* undefined"
  if ($undef) { Write-Warning "$($undef.Count) undefined citations/references; see paper.log" }
  try { Copy-Item "paper.pdf" (Join-Path $here "jnana_v1.pdf") -Force -ErrorAction Stop }
  catch { Copy-Item "paper.pdf" (Join-Path $here "jnana_v1_new.pdf") -Force
          Write-Warning "jnana_v1.pdf is open in another program; wrote jnana_v1_new.pdf instead" }
  Copy-Item "paper.log" (Join-Path $here "paper.log") -Force
} finally { Pop-Location }
"Built $(Join-Path $here 'jnana_v1.pdf') and $zip"
