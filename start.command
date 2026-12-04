#!/bin/bash
# AlpArslanBot starten: dubbelklik dit bestand in Finder (of typ ./start.command).
# Start de bot (paper) en het dashboard, en houdt de Mac wakker zolang dit venster open is.
# Stoppen: Ctrl+C of dit venster sluiten.
cd "$(dirname "$0")" || exit 1

if [ ! -x .venv/bin/python ]; then
  PY=$(command -v python3.14 || command -v python3)
  if [ -z "$PY" ]; then echo "Python 3 niet gevonden. Installeer het via python.org."; read -r; exit 1; fi
  echo "Eerste keer: omgeving aanmaken met $PY ..."
  "$PY" -m venv .venv && .venv/bin/pip install -q -r requirements.txt || { echo "Installeren mislukt."; read -r; exit 1; }
fi
source .venv/bin/activate

python -m btcbot dashboard &
DASH=$!
trap 'kill $DASH 2>/dev/null' EXIT
sleep 1

echo
echo "Bot draait. Dashboard: zie het adres hierboven (meestal http://127.0.0.1:8080)."
echo "Laat dit venster open. Stoppen met Ctrl+C."
echo
if command -v caffeinate >/dev/null; then
  caffeinate -i python -m btcbot run      # Mac valt niet in slaap zolang de bot draait
else
  python -m btcbot run
fi
