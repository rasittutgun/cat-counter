#!/usr/bin/env bash
# Make go2rtc and the Cat Counter start automatically at boot (systemd services).
# Run from the project folder:   bash scripts/install_services.sh [period_seconds] [model]
#   e.g.  bash scripts/install_services.sh 60 yolo26n_ncnn_model
set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT="$(pwd)"
PERIOD="${1:-60}"
MODEL="${2:-yolo26n_ncnn_model}"
RUN_AS="$(id -un)"

[ -x "$PROJECT/go2rtc" ] || { echo "go2rtc not found in $PROJECT, run scripts/setup_pi.sh first" >&2; exit 1; }
[ -x "$PROJECT/venv/bin/python" ] || { echo "venv not found, run scripts/setup_pi.sh first" >&2; exit 1; }

sudo tee /etc/systemd/system/go2rtc.service >/dev/null <<EOF
[Unit]
Description=go2rtc camera bridge
After=network-online.target
Wants=network-online.target

[Service]
User=$RUN_AS
WorkingDirectory=$PROJECT
ExecStart=$PROJECT/go2rtc
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo tee /etc/systemd/system/catcounter.service >/dev/null <<EOF
[Unit]
Description=Cat Counter
After=go2rtc.service
Wants=go2rtc.service

[Service]
User=$RUN_AS
WorkingDirectory=$PROJECT
Environment=PYTHONUNBUFFERED=1
ExecStart=$PROJECT/venv/bin/python cat_counter.py --model $MODEL --period $PERIOD
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now go2rtc catcounter
systemctl --no-pager status go2rtc catcounter | grep -E '●|Active'
echo
echo "Installed. Watch the counts with:  journalctl -u catcounter -f"
