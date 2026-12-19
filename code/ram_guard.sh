#!/usr/bin/env bash
# Runs the smoke test, and kills it (only its own pm09.py processes) if free RAM drops below 0.85 GB.
HERE="$(cd "$(dirname "$0")" && pwd)"; LOG="$HERE/../logs/smoke_local.log"
bash "$HERE/smoke_local.sh" > "$LOG" 2>&1 & SPID=$!
while kill -0 $SPID 2>/dev/null; do
  f=$(powershell -NoProfile -c "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,2)" | tr -d '\r')
  if awk "BEGIN{exit !($f<0.85)}"; then
    echo "LOW RAM $f GB - stopping smoke" | tee -a "$LOG"
    powershell -NoProfile -c "Get-CimInstance Win32_Process | ?{ \$_.CommandLine -like '*pm09.py*' -or \$_.CommandLine -like '*smoke_local.sh*' } | %{ Stop-Process -Id \$_.ProcessId -Force }"
    exit 1
  fi
  sleep 20
done
wait $SPID; echo "EXIT $?" | tee -a "$LOG"
