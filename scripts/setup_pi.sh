#!/usr/bin/env bash
# One-time setup of the Cat Counter on a Raspberry Pi (64-bit Raspberry Pi OS).
# Run from the project folder:   bash scripts/setup_pi.sh
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1/6 Checking the system"
if [ "$(uname -m)" != "aarch64" ]; then
  echo "This needs 64-bit Raspberry Pi OS (uname -m should say aarch64)." >&2
  exit 1
fi
df -h / | tail -1
free -h | grep -E 'Mem|Swap'

echo "== 2/6 System packages (ffmpeg is needed for go2rtc snapshots)"
sudo apt update
sudo apt install -y ffmpeg python3-venv unzip wget

echo "== 3/6 Python virtual environment"
[ -d venv ] || python3 -m venv venv
# shellcheck disable=SC1091
source venv/bin/activate

# Download into the SD card, not /tmp: on newer Pi OS /tmp lives in RAM and is too small.
mkdir -p "$HOME/piptmp"
export TMPDIR="$HOME/piptmp"

echo "== 4/6 CPU-only PyTorch, then Ultralytics (this takes 10-15 minutes)"
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements.txt
rm -rf "$HOME/piptmp"
python3 -c "import ultralytics; ultralytics.checks()"

echo "== 5/6 YOLO model + faster NCNN version"
[ -d yolo26n_ncnn_model ] || yolo export model=yolo26n.pt format=ncnn

echo "== 6/6 go2rtc"
if [ ! -x go2rtc ]; then
  wget -q https://github.com/AlexxIT/go2rtc/releases/latest/download/go2rtc_linux_arm64 -O go2rtc
  chmod +x go2rtc
fi
./go2rtc -version
[ -f go2rtc.yaml ] || cp go2rtc.example.yaml go2rtc.yaml

echo
echo "Done. Next: run ./go2rtc, open http://$(hostname).local:1984 and add the Xiaomi camera (README step 6)."
