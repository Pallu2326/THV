@echo off
REM Runs the whole Route 1 study on Windows and builds the paper assets.
REM Every step can be re-run; finished work is skipped.
setlocal
cd /d "%~dp0"
echo Working folder: %CD%
echo.

set LLM=ollama:llama3:8b
set PER_CELL=25
REM Seconds to wait for one draft (CPU inference of a long contract can take 10+ minutes)
set TIMEOUT=1800
set CUAD=datasets\cuad
set CNLI=datasets\contract-nli\resources\contract-nli.zip

REM ---------- checks: each one says exactly what is missing ----------
if not exist "thv\cli.py" (
  echo [PROBLEM] This file is not in the THV folder. It must sit next to the "thv" folder,
  echo           setup_windows.bat and PAPER.md. If you unzipped to C:\thv-impl, the files
  echo           may be one level deeper, in C:\thv-impl\thv-impl.
  goto :fail
)
if not exist ".venv\Scripts\activate.bat" (
  echo [PROBLEM] Python environment not found in %CD%\.venv
  echo           Run setup_windows.bat in THIS folder first. If you unzipped a new version
  echo           into a new folder, run setup_windows.bat again there.
  goto :fail
)
call ".venv\Scripts\activate.bat" || goto :fail
where thv >nul 2>nul || (
  echo [PROBLEM] The thv command is not installed in this environment. Run setup_windows.bat again.
  goto :fail
)
if not exist "%CUAD%\data.zip" (
  echo [PROBLEM] CUAD not found at %CD%\%CUAD%\data.zip
  echo           In this folder run:
  echo             mkdir datasets
  echo             cd datasets
  echo             git clone --depth 1 https://github.com/TheAtticusProject/cuad
  echo             git clone --depth 1 -b gh-pages https://github.com/stanfordnlp/contract-nli
  echo             cd ..
  echo           No Git? Download data.zip from https://github.com/TheAtticusProject/cuad
  echo           and put it in %CD%\%CUAD%\
  goto :fail
)
if not exist "%CNLI%" (
  echo [PROBLEM] ContractNLI not found at %CD%\%CNLI%
  echo           See the git clone command above, or download contract-nli.zip from
  echo           https://stanfordnlp.github.io/contract-nli/ and put it in
  echo           %CD%\datasets\contract-nli\resources\
  goto :fail
)
echo All checks passed.
echo.

echo === 1/6 Benchmarks against lawyer labels (first run: 3-4 hours on CPU; later runs: minutes) ===
if exist "bench\thresholds.json" (
  echo bench\thresholds.json exists, skipping. Delete it to re-run the benchmark.
) else (
  thv bench --cuad %CUAD% --contractnli %CNLI% --out bench || goto :fail
)

echo === 2/6 Requirement documents ===
if not exist "cases.jsonl" (
  thv init-cases --out cases.jsonl --per-cell %PER_CELL% --dev-per-cell 0 --jurisdictions US || goto :fail
  thv load-cases --db route1.db --cases cases.jsonl || goto :fail
) else ( echo cases.jsonl exists, skipping. )

echo === 3/6 Generating drafts (needs Ollama running; runs overnight on CPU) ===
where ollama >nul 2>nul || (
  echo [PROBLEM] Ollama is not installed or not on PATH. Install it from https://ollama.com/download/windows,
  echo           then run: ollama pull llama3:8b
  echo           Step 1 results are saved; re-run this file afterwards.
  goto :fail
)
thv generate --db route1.db --method THV --kind thv --llm %LLM% --thresholds bench\thresholds.json --timeout %TIMEOUT% || goto :fail
thv generate --db route1.db --method "Llama-3 Direct" --kind direct --llm %LLM% --thresholds bench\thresholds.json --timeout %TIMEOUT% || goto :fail
thv generate --db route1.db --method "THV -StructuredPrompt" --kind thv --ablate structured_prompt --llm %LLM% --thresholds bench\thresholds.json --timeout %TIMEOUT% || goto :fail

echo === 4/6 Re-scoring all drafts with the thresholds tuned in step 1 (no LLM calls) ===
echo If any case was skipped above, it is retried automatically the next time you run this file.
thv reverify --db route1.db --thresholds bench\thresholds.json || goto :fail

echo === 5/6 Automatic evaluation ===
thv evaluate --db route1.db --out results --reference THV --no-review || goto :fail

echo === 6/6 Paper tables, figures and numbers ===
if not exist "paper\main.tex" thv paper-template --out paper
thv paper-assets --bench bench\bench_results.json --results results\results.json --out paper\generated || goto :fail

echo.
echo Done. Upload the whole paper folder to Overleaf, or open paper\main.tex in TeXstudio.
echo Numbers: paper\generated\MACROS.txt.  Tables and figures: paper\generated
pause
exit /b 0

:fail
echo.
echo Stopped. Fix the [PROBLEM] above (or copy any other error message and send it for help).
pause
exit /b 1
