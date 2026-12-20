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

**Saving to iCloud Drive (or anywhere else):** choose **Videos > Choose where videos go...** and pick a folder, for example one in iCloud Drive. The app remembers it. To free space on the Mac, turn on **Optimize Mac Storage** (System Settings > your name > iCloud > iCloud Drive); macOS then keeps uploaded videos in iCloud only and downloads them again when opened. Unfinished videos are always kept on the Mac until they're done.

Long videos keep rendering when the screen is locked or turned off: the app keeps the Mac awake until the video is finished. If a render is interrupted anyway (closing a laptop lid, a power cut, quitting the app), the app offers **Resume** the next time it opens and carries on from the last finished 10-second chunk. **Throw it away** deletes the unfinished video instead.

**Spiral or mini Mandelbrot:** *Zoom into* chooses how the video ends. *Spiral* dives into an endless spiral that never runs out of detail. *Mini Mandelbrot* looks near your spot for a tiny copy of the whole set, at about the depth chosen in *How deep*, and ends with it filling the screen. The shapes change in stages on the way down. Finding one takes up to a minute or two before the video starts, and the last part of the video renders more slowly, because the edges of a mini Mandelbrot need many more iterations.

**Changing colours along the way:** the video starts with the *Colours* scheme. *Then colours* → → picks up to three more, and the video blends into each in turn, spread evenly through the zoom. For example *fire → ocean → bio* goes red, then blue, then green. Leave a box on *No change* to skip it. *Blend* sets how each change happens:

- *Fade:* the whole picture changes evenly.
- *Ripple:* the new colours flow along the fractal's bands, from the outer ones in towards the set.
- *Radial out:* the new colours spread from the middle of the screen.
- *Radial in:* the new colours close in from the edges.

Colours are mixed so the in-between shades stay bright instead of turning grey. A blend takes 5 seconds and adds almost nothing to the render time.

**Continuing a video:** **Videos > Continue a video...** makes a new video that starts exactly on the last frame of one you pick, and keeps zooming into the same spot (*How deep* sets how much further it goes). It keeps that video's Quality, so the two can be joined. Pick a different *Colours* scheme first to have the new video blend into it as it starts moving; any *Then colours* follow after. This works for videos made with this version or later, and not for videos that end on a mini Mandelbrot. **Videos > Join videos...** glues videos together in date order (pick several while holding ⌘) without re-encoding, so it takes seconds and loses no quality. The join keeps each video's short pause on its last frame.

**Updates:** choose **Mandelzoom > Check for updates...** (the menu next to the Apple menu). If there's a newer version, the app downloads it, swaps it in and opens again, with no Terminal and no "can't be opened" warnings. It also checks quietly when it opens and says so in the status line when a new version is out. Updating needs Mandelzoom to be in a folder it can change, such as Applications in the home folder (**Home > Applications**). If it's somewhere it can't change, the new version goes into Home > Applications instead and the app says so. Versions before 1.1 don't have the update option, so version 1.1 has to be copied over by hand once.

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

End on a mini Mandelbrot near the spot, at about the given depth:

```
python mandelzoom.py video --preset 1 --minibrot --end-zoom 1e50 --out mini.mp4
```

Change colours partway (`@half` is the middle of the zoom, or give a time in seconds; repeat `--then` for several changes):

```
python mandelzoom.py video --preset 1 --end-zoom 1e30 --palette classic --then fire@half --blend-style ripple --out blend.mp4
```

`--blend-style` is `fade`, `ripple`, `radial-out` or `radial-in`, and `--blend-time` sets how many seconds a change takes (default 5).

High quality 1080p takes hours; 720p with `--ssaa 2` is a good middle ground.

## Building the app

On a Mac with an Apple chip, in this folder:

```
./build_app.sh
```

It also writes `dist/Mandelzoom.zip`. It needs a Python built for Apple chips. By default it uses Anaconda's (`~/anaconda3/bin/python3`); point it at another with `PYTHON=/path/to/python3 ./build_app.sh`. The script makes its own environment in `.build-venv`, renders the icon, and writes `dist/Mandelzoom.app` (about 225 MB). Rebuild after changing `mandelzoom.py`.

## Tips

- Presets and spots saved with `v` that snap to a spiral target never run out of detail. A plain saved view may go flat if you zoom much deeper.
- The first run is slower while numba compiles.

## Publishing an update

1. Bump `APP_VERSION` near the top of `mandelzoom.py` (for example `1.1` to `1.2`).
2. Run `./build_app.sh`, then commit and push.
3. Run `./release.sh "What's new"`. This needs the GitHub CLI, signed in once with `brew install gh` then `gh auth login`. Or, on github.com, open the repository's **Releases**, choose **Draft a new release**, make a tag like `v1.2`, attach `dist/Mandelzoom.zip` and publish.

Copies of the app pick it up with **Check for updates**.
