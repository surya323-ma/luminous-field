# Luminous Field

**Webcam-driven generative art: you step into a glowing night landscape made of particles.**

Your silhouette is rebuilt from thousands of spring-driven particles, your hands become controllers
(gust, gather, draw, shockwave), and the world around you - a wind-swept tree, grass, moon, stars and
weather - reacts in real time.

## What's new compared with a basic silhouette-to-particles demo

| Area | Details |
|------|---------|
| **Particle physics** | Each particle is a real point mass with a spring, damping and shimmer. It flies in to form you, scatters when you leave, and reacts to forces. |
| **Gesture control** | Open palm = gust, fist = gather, pinch = draw light, point = orb, clap = shockwave. |
| **Air drawing** | Pinch (or drag the mouse) to leave fading trails of light. |
| **5 palettes** | Electric, Aurora, Ember, Sakura, Moonlight - switch live with `P`. |
| **Weather** | Clear, rain, snow, fireflies - switch live with `W`. |
| **Better UI/UX** | Status bar, key chips, toast messages, camera preview, in-app help (`H`), gesture labels at your hands. |
| **Capture** | `S` saves a clean PNG, `R` records an MP4 (no interface in the output). |
| **No camera? No problem** | `--demo` runs a scripted figure that performs every gesture; the app also falls back to it if the camera is missing. |
| **Robust vision** | Threaded pipeline, automatic inverted-mask detection, background-subtraction fallback if MediaPipe models are unavailable. |

## Install

```bash
pip install -r requirements.txt
python run.py
```

The first run downloads two small MediaPipe models into `models/` (internet needed once).

Try it without a camera: `python run.py --demo`

## Controls

| Key | Action | Key | Action |
|-----|--------|-----|--------|
| `P` | Next palette | `S` | Screenshot |
| `W` | Cycle weather | `R` | Record / stop |
| `G` | Gestures on/off | `C` | Switch camera |
| `N` | Grow a new tree | `M` | Mirror camera |
| `X` | Clear drawings | `V` | Camera preview |
| `+` / `-` | Wind strength | `TAB` | Hide interface |
| `SPACE` | Pause | `H` | Help |
| `F` | Fullscreen | `Q` / `ESC` | Quit |

Mouse: left-drag draws light, hold right button for a gust.

## Gestures

| Gesture | Effect |
|---------|--------|
| Open palm | **Gust** - pushes grass, tree and particles away |
| Fist | **Gather** - pulls particles into your hand |
| Pinch (thumb + index) | **Draw** - trail of light |
| Point (index only) | **Orb** - small attractor at your fingertip |
| Clap (two hands) | **Shockwave** - bursts the silhouette outward |

Stand 1-2 m from the camera with a plain, evenly lit background for the cleanest silhouette.

## Command-line options

```
--demo            scripted figure instead of a camera
--camera N        camera index          --no-mirror   don't mirror the camera
--palette NAME    electric|aurora|ember|sakura|mono
--weather NAME    clear|rain|snow|fireflies
--particles N     silhouette particles (default 9000; lower for slow PCs)
--cell N          pixels per dot (3-6)  --width/--height  window size
--seed N          landscape seed        --fullscreen  --no-hud  --no-preview
--invert          flip the mask if the silhouette looks inverted
--snapshot F:N    render N demo frames offline and save F, e.g. out.png:120
```

## Project layout

```
run.py                entry point
luminous/
  app.py              main loop, keys, mouse, composition
  vision.py           threaded camera pipeline + demo source
  gestures.py         gesture classifier, air-drawing, clap detection
  particles.py        spring-driven silhouette swarm
  world.py            stars, moon, tree, grass, weather, wind
  render.py           palette colouring, dot matrix, bloom, grain
  ui.py               HUD, chips, toasts, help sheet
  capture.py          screenshots and video recording
  config.py           settings, palettes, CLI
tests/test_smoke.py   headless tests
```

## Troubleshooting

- **Black/blank camera** - close other apps using the webcam, or try `--camera 1` / press `C`.
- **Silhouette is the background** - run with `--invert` (auto-detect usually handles it).
- **Low FPS** - lower `--particles 5000`, raise `--cell 5`, or reduce `--width`.
- **Gestures misfire** - keep your whole hand in view with fingers clearly spread or curled.

## Ideas to extend

Audio-reactive particles, multi-person support, OSC/MIDI output, projector calibration mode.

Author: _add your name here_
