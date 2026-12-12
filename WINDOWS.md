# Running the THV pilot on Windows

Use **Command Prompt** (search "cmd" in the Start menu). All commands below are
written for it. PowerShell differences are noted where they matter.

## 1. Install Python (once)

1. Download Python 3.11 from https://www.python.org/downloads/windows/.
2. In the installer, tick **"Add python.exe to PATH"**, then click *Install Now*.
3. Check: open a new Command Prompt and type `py --version`. It should show 3.11.x.

## 2. Install THV (once, about 10–15 minutes)

1. Unzip `thv-impl.zip`, for example to `C:\thv-impl`. Avoid OneDrive folders and
   paths with spaces, which can cause problems.
2. Double-click **`setup_windows.bat`**, or run it from Command Prompt:
   ```bat
   cd C:\thv-impl
   setup_windows.bat
   ```
   It creates a virtual environment, installs everything and runs the tests. It
   should end with `10 passed` and `Setup complete`.

Every time you open a new Command Prompt to use THV, first run:
```bat
cd C:\thv-impl
.venv\Scripts\activate
```
`(.venv)` appears at the start of the prompt.

> **PowerShell users:** if activation fails with "running scripts is disabled", run
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then
> `.venv\Scripts\Activate.ps1`.

## 3. Install the LLM (Ollama)

1. Download and install Ollama for Windows: https://ollama.com/download/windows.
   It runs in the system tray.
2. In Command Prompt:
   ```bat
   ollama pull llama3:8b
   ollama run llama3:8b "Say hello"
   ```
   If it answers, it works. On a laptop without an NVIDIA GPU, expect 1–3 minutes per
   contract. You need at least 8 GB RAM (16 GB is better) and about 5 GB of free disk.

**Faster alternative: a cloud API** (for example a free Groq key from
https://console.groq.com):
```bat
set OPENAI_BASE_URL=https://api.groq.com/openai/v1
set OPENAI_API_KEY=your_key_here
```
In PowerShell, use `$env:OPENAI_BASE_URL="..."` and `$env:OPENAI_API_KEY="..."`
instead. Set them again in every new window. Then use `--llm openai:llama3-8b-8192`
in step 5.

## 3b. Clause validation by the lawyer (before generating anything)

```bat
thv export-validation --out THV_Clause_Validation.xlsx
```
Email the file to the lawyer. When the signed file comes back, save it in
`C:\thv-impl` and run:
```bat
thv import-validation --form THV_Clause_Validation_signed.xlsx
```
If the form is incomplete, the command lists what is missing and changes nothing.

## 4. Create the cases

```bat
thv init-cases --out cases.jsonl --per-cell 15 --dev-per-cell 0 --jurisdictions IN UK
thv load-cases --db pilot.db --cases cases.jsonl
```
To edit `cases.jsonl`, use Notepad++ or VS Code; plain Notepad can mangle it.

## 5. Generate drafts

Test one case first:
```bat
thv generate --db pilot.db --method THV --kind thv --llm ollama:llama3:8b --limit 1
```
The first run downloads the SBERT and NLI models (about 1 GB). Then run all cases:
```bat
thv generate --db pilot.db --method THV --kind thv --llm ollama:llama3:8b
thv generate --db pilot.db --method "Llama-3 Direct" --kind direct --llm ollama:llama3:8b
```
- Keep the laptop plugged in, and set Power Options so it doesn't sleep.
- If it stops, run the same command again; finished cases are skipped.

## 6. Lawyer review

```bat
thv review --db pilot.db
```
Open http://127.0.0.1:5000 in Chrome or Edge. Keep the Command Prompt window open
while reviewing, and keep Ollama running.

**Lawyers on their own laptops (same Wi-Fi):**
```bat
thv review --db pilot.db --host 0.0.0.0
```
- When Windows Firewall asks, allow access on **Private networks**.
- Find your IP with `ipconfig` (the IPv4 Address, for example 192.168.1.20).
- Give the lawyer `http://192.168.1.20:5000`.
- Campus Wi-Fi often blocks this. If so, have the lawyers review on your laptop.

## 7. Results

```bat
thv evaluate --db pilot.db --out results --reference THV
start results\report.md
```
The CSV files in `results\` open directly in Excel.

## Back up `pilot.db` every day

It holds every draft and every review. Copy it to a USB drive or Google Drive while
`thv review` is **not** running, for example
`copy pilot.db D:\backup\pilot_2026-11-10.db`.

## Common problems

| Problem | Fix |
|---|---|
| `'py' is not recognized` | Reinstall Python and tick "Add python.exe to PATH". |
| `'thv' is not recognized` | Run `.venv\Scripts\activate` first. |
| `Microsoft Visual C++ Redistributable` error on import of torch | Install https://aka.ms/vs/17/release/vc_redist.x64.exe and restart. |
| Warning about symlinks while downloading models | Harmless; ignore it. |
| `Connection refused` during generate | Ollama isn't running. Start it from the Start menu, or run `ollama serve`. |
| Generation very slow | Normal on CPU. Use the Groq API instead, or run overnight. |
| `database is locked` | Close other `thv` windows that use the same `pilot.db`. |
| Proxy errors on campus network | `set HTTPS_PROXY=http://your-proxy:port` before `pip install`, or use a mobile hotspot. |
