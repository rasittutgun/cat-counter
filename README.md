# 🐱 Cat Counter

**A home project: a Raspberry Pi watches a Xiaomi Mi 360 camera and uses a YOLO neural network to count the cats it sees, at an interval you choose.**

Every *N* seconds the Pi takes one picture from the camera, YOLO finds the cats in it, and the program writes the count to a CSV file.
It also saves a copy of the picture with a box drawn around each cat. A second script turns the log into charts.

It's a small project, but it covers real pieces of an AI system: networking, video streams, a pre-trained neural network, data logging, plotting and services that run by themselves.

---

## Contents
1. [How it works](#1-how-it-works)
2. [What you need](#2-what-you-need)
3. [Project files](#3-project-files)
4. [Prepare the Raspberry Pi](#4-prepare-the-raspberry-pi)
5. [Install the software](#5-install-the-software)
6. [Connect the Xiaomi camera (go2rtc)](#6-connect-the-xiaomi-camera-go2rtc)
7. [Count cats](#7-count-cats)
8. [Run automatically at boot](#8-run-automatically-at-boot)
9. [Results and charts](#9-results-and-charts)
10. [Settings reference](#10-settings-reference)
11. [Troubleshooting](#11-troubleshooting)
12. [Ideas for experiments](#12-ideas-for-experiments)

---

## 1. How it works

```
 Mi 360 camera ──Wi-Fi──► home router ◄──Wi-Fi/LAN── Raspberry Pi
                                                    ├─ go2rtc          talks Xiaomi's own protocol, serves pictures over HTTP/RTSP
                                                    ├─ cat_counter.py  every N s: get 1 picture → YOLO26n → count cats → CSV + snapshot
                                                    └─ cat_chart.py    draws charts from the CSV
```

| Part | What it does | Why it's needed |
|---|---|---|
| **go2rtc** | Connects to the Xiaomi camera and serves a JPEG snapshot at `http://localhost:1984/api/frame.jpeg?src=cat_cam` | Xiaomi cameras don't offer a standard RTSP stream. Since v1.9.13, go2rtc can speak Xiaomi's protocol (the *Xiaomi* source). |
| **YOLO26n** (Ultralytics) | An object-detection neural network trained on the COCO dataset (80 classes, *cat* is one of them) | No training needed, and it's small enough for a Raspberry Pi CPU |
| **NCNN export** | Converts the model to a format optimised for ARM CPUs | Faster and lighter than running through PyTorch |
| **cat_counter.py** | The loop: picture → detection → count → log | The main program |
| **systemd services** | Start go2rtc and the counter at boot and restart them if they crash | So it runs without an SSH session |

The Pi doesn't connect to the camera *directly*. Both join the home Wi-Fi network and talk through the router.
Every time go2rtc connects to the camera, it fetches an encryption key from Xiaomi's servers over the internet. The video itself stays on your home network.

---

## 2. What you need

- **Raspberry Pi 4 or 5.** 2 GB of RAM is enough; this project was built on a 2 GB Pi.
- **microSD card**, 16 GB or larger
- **Xiaomi Mi 360 camera**, already set up in the Mi Home app
- A Mac or PC on the same network, to set things up over SSH
- Optional, if your camera model isn't supported by go2rtc: a USB webcam or a Raspberry Pi Camera Module

---

## 3. Project files

| File | Purpose |
|---|---|
| `cat_counter.py` | Main program: counts cats every *period* seconds |
| `cat_chart.py` | Makes `cat_chart.png` from `cat_log.csv` |
| `go2rtc.example.yaml` | Template for the go2rtc configuration |
| `requirements.txt` | Python packages (install the CPU-only PyTorch first, see below) |
| `scripts/setup_pi.sh` | One-time install of everything on the Pi |
| `scripts/install_services.sh` | Makes go2rtc and the counter start at boot |

---

## 4. Prepare the Raspberry Pi

### 4.1 Flash the SD card
Use **Raspberry Pi Imager**, choose **Raspberry Pi OS (64-bit)**, then click **Edit settings** (OS customisation) and set:
- **Hostname**, for example `catpi`. You'll reach the Pi as `catpi.local`. This README uses `catpi`; replace it with your own hostname, which is `raspberrypi` if you didn't change it.
- **Username and password.** Write them down! Current Pi OS has **no default `pi` user**.
- **Wi-Fi** network name and password, plus your country
- **Services** tab → tick **Enable SSH** (use password authentication)

### 4.2 Find the Pi and log in (from a Mac)
```bash
ping catpi.local                 # shows the IP address
ssh yourusername@catpi.local     # use the username from Imager
```
Other ways to find the IP: run `hostname -I` on the Pi itself, look at your router's "connected devices" list, or use a phone app such as Fing.

**Tips**
- The password prompt doesn't show anything while you type. That's normal.
- Log in without a password from now on: `ssh-copy-id yourusername@catpi.local` (run once, on the Mac).
- Give the Pi a fixed address with a **DHCP reservation** in your router, and do the same for the camera.
- To edit the code comfortably, use **VS Code** with the **Remote - SSH** extension.

---

## 5. Install the software

### 5.1 Get the project onto the Pi
```bash
sudo apt update && sudo apt install -y git
git clone https://github.com/<your-github-user>/cat-counter.git
cd cat-counter
```
If the repository is private, `git clone` asks you to sign in. Alternatively, download the ZIP on your Mac and copy it over with `scp cat-counter.zip yourusername@catpi.local:~`.

### 5.2 Run the setup script
```bash
bash scripts/setup_pi.sh
```
It does the following (each step can also be run by hand, see the script):
1. Checks that the OS is 64-bit (`aarch64`)
2. Installs `ffmpeg`, `python3-venv` and other system packages
3. Creates a Python virtual environment in `venv/`
4. Installs the **CPU-only PyTorch**, then Ultralytics, pandas and matplotlib (10–15 minutes)
5. Downloads YOLO26n and exports it to NCNN (`yolo26n_ncnn_model/`)
6. Downloads go2rtc and creates `go2rtc.yaml` from the template

> ⚠️ **Why the CPU-only PyTorch?** A plain `pip install ultralytics` on a 64-bit Pi pulls the **NVIDIA CUDA** build of PyTorch, several GB of GPU libraries that are useless on a Pi.
> It fails with `OSError: [Errno 28] No space left on device`. The script installs `torch` from `https://download.pytorch.org/whl/cpu` first and sets `TMPDIR` to the SD card, because on newer Pi OS `/tmp` lives in RAM.

### 5.3 Test the AI before connecting the camera
```bash
source venv/bin/activate
mkdir -p test_photos
cp venv/lib/python3*/site-packages/ultralytics/assets/*.jpg test_photos/   # sample photos (people)
python3 cat_counter.py --source test_photos/ --target person               # expect "persons: 4", then "persons: 2"
```
Then copy some real cat photos from your Mac and test again:
```bash
# on the Mac
scp ~/Desktop/cats/*.jpg yourusername@catpi.local:~/cat-counter/test_photos/
# on the Pi
python3 cat_counter.py --source test_photos/ --model yolo26n_ncnn_model
# on the Mac: fetch the annotated pictures
scp -r yourusername@catpi.local:~/cat-counter/snapshots ~/Desktop/
```

> Each time you open a new SSH session, activate the environment first: `cd ~/cat-counter && source venv/bin/activate`

---

## 6. Connect the Xiaomi camera (go2rtc)

1. Start go2rtc from the project folder (it reads `go2rtc.yaml` from the folder you start it in):
   ```bash
   cd ~/cat-counter && ./go2rtc
   ```
2. On the Mac, open **http://catpi.local:1984**.
3. Click **Add** → **Xiaomi** and log in with your **Mi Home** account. You may be asked for an e-mail or SMS verification code, or a captcha.
4. Your cameras are listed with a link like
   `xiaomi://1234567890:de@192.168.1.50?did=...&model=...`. Copy the link for the Mi 360.
5. Click **Config**. Under `streams:`, replace the placeholder line with your link, add `&subtype=sd` at the end, and keep the name `cat_cam`:
   ```yaml
   streams:
     cat_cam: xiaomi://1234567890:de@192.168.1.50?did=...&model=...&subtype=sd
   ```
   Click **Save & Restart**.
6. Test it: **http://catpi.local:1984/api/frame.jpeg?src=cat_cam** should show a picture from the camera.

> **Not every Xiaomi camera model works with go2rtc.** Check the `model=` code against go2rtc's [Xiaomi documentation and device list](https://go2rtc.org/internal/xiaomi/).
> If yours isn't supported, use a USB webcam (`--source 0`) or a camera with built-in RTSP (`--source rtsp://...`). Nothing else in the project changes.

> 🔒 `go2rtc.yaml` holds your Xiaomi account token after login. It's in `.gitignore`, so **don't commit it**.
> go2rtc's web page has no password, so anyone on your home network can open the camera view.

---

## 7. Count cats

With go2rtc running, start the counter in a second SSH session:
```bash
cd ~/cat-counter && source venv/bin/activate
python3 cat_counter.py --model yolo26n_ncnn_model --period 60
```
Output:
```
Counting 'cat' every 60 s from http://127.0.0.1:1984/api/frame.jpeg?src=cat_cam  (Ctrl+C to stop)
21:14:00  cats: 1  [0.83]
21:15:00  cats: 2  [0.91, 0.62]
21:16:00  cats: 0
```

### How the program is built (`cat_counter.py`)
1. **Settings** come from the command line (`argparse`), so the period, model and target are all parameters.
2. **Picture sources** are small classes that each have a `read()` method:
   - `SnapshotURL`: asks go2rtc for one JPEG each time (the default)
   - `LiveStream`: RTSP stream or webcam. A background thread always keeps only the *newest* frame, so the program never gets an old frame stuck in a buffer.
   - `VideoFile`: jumps *period* seconds forward through a recorded video, which is good for fast testing
   - `ImageFiles`: one image or a folder of images
3. **Detection**: `model.predict(frame, classes=[cat_id], conf=...)` returns a box for each cat, and the count is the number of boxes.
4. **Logging**: each measurement adds one row to `cat_log.csv`. When cats are seen, the annotated picture goes to `snapshots/`.
5. **Timing**: the program waits for the rest of the period, so measurements happen at regular intervals even though detection takes time.

---

## 8. Run automatically at boot

Stop any `go2rtc` or `cat_counter.py` you started by hand (**Ctrl+C**), then:
```bash
cd ~/cat-counter
bash scripts/install_services.sh 60 yolo26n_ncnn_model     # period in seconds, model
```
This creates two **systemd** services, `go2rtc` and `catcounter`. They start at boot, restart if they crash, and write their output to the system log.

Test it with `sudo reboot`. A minute later, SSH in and run `journalctl -u catcounter -f`. The counts should appear without you starting anything.

| What you want | Command |
|---|---|
| Watch the live output | `journalctl -u catcounter -f` |
| Status | `systemctl status go2rtc catcounter` |
| Stop / start counting | `sudo systemctl stop catcounter` / `sudo systemctl start catcounter` |
| After editing `cat_counter.py` | `sudo systemctl restart catcounter` |
| Change the period or model | run `bash scripts/install_services.sh <period> <model>` again |
| Turn off auto-start | `sudo systemctl disable --now catcounter go2rtc` |

---

## 9. Results and charts

**`cat_log.csv`** gets one row per measurement:
```
time,target,count,confidences,snapshot
2026-12-20T21:15:00,cat,2,0.91 0.62,snapshots/20261220_211500_2cat.jpg
```
- `confidences`: how sure the model is about each cat (0–1)
- `snapshot`: the saved picture, if one was saved

**Chart:**
```bash
python3 cat_chart.py            # → cat_chart.png: count over time + average per hour of day
```
Copy it to the Mac: `scp yourusername@catpi.local:~/cat-counter/cat_chart.png ~/Desktop/`

---

## 10. Settings reference

| Option | Default | Meaning |
|---|---|---|
| `--source` | `http://127.0.0.1:1984/api/frame.jpeg?src=cat_cam` | Where pictures come from: go2rtc snapshot URL, `rtsp://...`, `0` (webcam), a video file, an image, or a folder of images |
| `--period` | `60` | Seconds between two counts |
| `--model` | `yolo26n.pt` | `yolo26n_ncnn_model` is faster on a Pi. `yolo26s.pt` is more accurate but slower. |
| `--target` | `cat` | Any of the 80 COCO classes: `dog`, `person`, `bird`, ... |
| `--conf` | `0.40` | Minimum confidence. Higher means fewer false cats but more missed ones. |
| `--imgsz` | `640` | Size of the image given to the model |
| `--log` | `cat_log.csv` | CSV file for the results |
| `--snapshots` | `snapshots` | Folder for the annotated pictures |
| `--save` | `cats` | Which pictures to save: `cats` (only when something is seen), `all`, `none` |
| `--once` | off | Do one count and exit |
| `--show` | off | Show the picture in a window (needs a screen) |

---

## 11. Troubleshooting

These are the problems we actually ran into while building the project:

| Message | Cause | Fix |
|---|---|---|
| `ssh: connect to host ... port 22: Connection refused` | The Pi is reachable, but SSH is turned off | On the Pi, run `sudo systemctl enable --now ssh`. Without a screen, put an empty file named `ssh` in the SD card's `bootfs` partition, or re-flash with *Enable SSH* ticked. |
| `Permission denied (publickey,password)` | Wrong username or password. There is no default `pi`/`raspberry` login any more. | Use the user you created in Imager: `ssh yourusername@catpi.local`. If you've forgotten it, re-flash. |
| `WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!` | The SD card was re-flashed, so the Pi has new SSH keys | To check, run `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub` on the Pi and compare the fingerprints. Then on the Mac: `ssh-keygen -R catpi.local` |
| `OSError: [Errno 28] No space left on device` while installing | pip pulled the multi-GB CUDA build of PyTorch and filled `/tmp`, which lives in RAM | Delete `venv`, then use `scripts/setup_pi.sh` (CPU-only torch, `TMPDIR` on the SD card) |
| `Killed` during install or a run | Out of memory | Check `free -h`; a 2 GB Pi needs about 1–2 GB of swap. Close the desktop: `sudo raspi-config` → *System* → *Boot* → *Console*. |
| `could not get a picture: ...` | go2rtc isn't running, or the stream name isn't `cat_cam` | `systemctl status go2rtc`, and open `http://catpi.local:1984` |
| Camera listed in go2rtc but no video | The model isn't supported, or the Pi and camera can't reach each other (guest network or AP/client isolation) | Check the go2rtc log and the device list; put both devices on the main network |
| Cushions counted as cats | Confidence threshold too low | Raise `--conf` (e.g. `0.55`) |
| Cats missed | Threshold too high, or cats too small in the picture | Lower `--conf`, use `subtype=hd` in go2rtc, or try `--model yolo26s.pt` |

---

## 12. Ideas for experiments

1. **Find the best threshold.** Run the counter on the same 30 snapshots with `--conf 0.2 … 0.8`, and count false and missed cats in a table.
2. **Night test.** Does it still find cats in the black-and-white infrared night picture?
3. **Period trade-off.** Compare `--period 10` and `--period 300`. What do you gain and what do you lose?
4. **Smarter count.** Take 3 quick pictures and report the maximum, so a cat walking out of the frame isn't missed.
5. **Notification.** Send a Telegram message when 2 or more cats are seen together.
6. **Which cat is it?** Crop the cats from `snapshots/` and train a small classifier with `yolo classify train`.
7. **Web dashboard.** Use Flask to show the latest snapshot and the chart on a web page.

---

### Credits
- [Ultralytics YOLO](https://docs.ultralytics.com/) for object detection ([Raspberry Pi guide](https://docs.ultralytics.com/guides/raspberry-pi/))
- [go2rtc](https://github.com/AlexxIT/go2rtc) by AlexxIT for the camera bridge ([Xiaomi source](https://go2rtc.org/internal/xiaomi/))
