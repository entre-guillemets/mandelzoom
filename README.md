# mandelzoom

Make deep Mandelbrot zoom videos on your own computer. Pick a spot in an explorer, then render an MP4 that zooms into it.

## Setup (once)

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

## Tips

- Presets and spots saved with `v` that snap to a spiral target never run out of detail. A plain saved view may go flat if you zoom much deeper.
- The first run is slower while numba compiles.
