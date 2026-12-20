# mandelzoom

Make deep Mandelbrot zoom videos on your own computer. Pick a spot in an explorer, then render an MP4 that zooms into it.

## The app (no Terminal needed)

`Mandelzoom.app` is a double-click version for Macs with an Apple chip (M1 or later). It has everything built in, so the Mac doesn't need Python, Homebrew or ffmpeg.

**Installing it on another Mac:**

1. Build it (see [Building the app](#building-the-app)), then zip it: `ditto -c -k --keepParent dist/Mandelzoom.app Mandelzoom.zip`.
2. Copy `Mandelzoom.zip` to the other Mac (AirDrop, USB stick or a shared folder), double-click it to unzip, and drag `Mandelzoom` into Applications.
3. The first time, macOS says it can't check the app, because it isn't signed with a paid Apple developer account. Click **Done**, then open **System Settings > Privacy & Security**, scroll down, click **Open Anyway** next to Mandelzoom and confirm with your password. After that it opens normally.

**Using it:** explore with the mouse (see the controls below), then use the bar at the bottom: choose **Colours**, **How deep**, **Speed** and **Quality**, and press **Make video**. A progress bar shows how long is left, and the explorer keeps working while the video renders. Finished videos go to **Movies > Mandelzoom**; press **Watch video** to play one. *Quick* (640×360) takes a few minutes, *Good* (720p, smoothed) about an hour for a one-minute video, and *Great (slow)* (1080p, smoothed) several hours.

The first launch takes a few extra seconds ("Getting ready...") while the renderer compiles.

Next to **Make video** the panel shows the video's length and how big the file can get (detailed spots come out near that size, smooth ones much smaller). Making a video needs about twice that much free space on the Mac for a while, and **Make video** says so instead of starting if there isn't enough.

**Saving to iCloud Drive (or anywhere else):** choose **Spot > Choose where videos go...** and pick a folder, for example one in iCloud Drive. The app remembers it. To free space on the Mac, turn on **Optimize Mac Storage** (System Settings > your name > iCloud > iCloud Drive); macOS then keeps uploaded videos in iCloud only and downloads them again when opened. Unfinished videos are always kept on the Mac until they're done.

Long videos keep rendering when the screen is locked or turned off: the app keeps the Mac awake until the video is finished. If a render is interrupted anyway (closing a laptop lid, a power cut, quitting the app), the app offers **Resume** the next time it opens and carries on from the last finished 10-second chunk. **Throw it away** deletes the unfinished video instead.

## Setup for the Python version (once)

1. Install Python 3. Anaconda or the installer from [python.org](https://www.python.org) both work. If you use Homebrew's Python, also run `brew install python-tk`, which the explorer window needs.
2. Install [ffmpeg](https://ffmpeg.org) (Mac: `brew install ffmpeg`). Without it, videos come out as a folder of PNG frames instead of an MP4.
3. Get the code and install the Python packages:

```
git clone https://github.com/entre-guillemets/mandelzoom.git
cd mandelzoom
pip install -r requirements.txt
```

If the repository is private, sign in to GitHub on that computer before cloning: `brew install gh`, then `gh auth login`.

To get later changes, run `git pull` in the `mandelzoom` folder.

Saved spots (`location.txt`) and rendered images and videos stay on the computer that made them. They are not in the repository, so copy `location.txt` across by hand if you want to reuse a spot.

## Explore

```
python mandelzoom.py explore
```

| Input | Action |
|---|---|
| drag a box | zoom into the box |
| click / right-click | zoom in / out |
| mouse wheel | zoom at cursor |
| arrow keys | pan |
| `1`-`4` or Presets menu | jump to a ready-made spiral |
| `v` | save this spot for a video (`location.txt`) |
| `c` | change palette |
| `i` / `I` | more / fewer iterations |
| `f` / `Esc` | fullscreen / leave |
| `s` | save a 1920x1080 PNG |
| `r` | reset |
| `q` | quit |

The bar at the bottom of the window makes a video from the current view without typing a command (see [The app](#the-app-no-terminal-needed)). It zooms from the whole set into the spot you're looking at and saves to `~/Movies/Mandelzoom`.

## Make a video

From a spot saved with `v`:

```
python mandelzoom.py video --loc location.txt --ssaa 2 --out zoom.mp4
```

From a preset (1-4):

```
python mandelzoom.py video --preset 3 --end-zoom 1e100 --out zoom.mp4
```

Quick test (a few minutes):

```
python mandelzoom.py video --preset 3 --end-zoom 1e12 --speed 8 --width 640 --height 360 --ssaa 1 --out test.mp4
```

Useful options: `--speed` (zoom multiplier per second), `--fps`, `--width`, `--height`, `--ssaa` (1-3, smoother but slower), `--palette`, `--cycle`, `--interior`, `--hold`. Run `python mandelzoom.py video -h` for all of them.

High quality 1080p takes hours; 720p with `--ssaa 2` is a good middle ground.

## Building the app

On a Mac with an Apple chip, in this folder:

```
./build_app.sh
```

It needs a Python built for Apple chips. By default it uses Anaconda's (`~/anaconda3/bin/python3`); point it at another with `PYTHON=/path/to/python3 ./build_app.sh`. The script makes its own environment in `.build-venv`, renders the icon, and writes `dist/Mandelzoom.app` (about 225 MB). Rebuild after changing `mandelzoom.py`.

## Tips

- Presets and spots saved with `v` that snap to a spiral target never run out of detail. A plain saved view may go flat if you zoom much deeper.
- The first run is slower while numba compiles.
