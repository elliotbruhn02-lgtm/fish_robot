# Learning Fish Robot

A small reinforcement-learning project where a visible robot fish learns to reach and press a red button.

## What you see

- A simple 2D water tank
- A fish with two articulated tail segments
- A red target button on a random tank wall
- A PPO reinforcement-learning agent controlling the two tail joints

The physics are intentionally simplified. Tail motion produces thrust and turning, which makes this suitable as a first learning project.

## Install

Use Python 3.10 or 3.11 if possible.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Then:

```bash
pip install -r requirements.txt
```

## 1. See the fish immediately

```bash
python fish_robot.py demo
```

This uses random tail actions, so the fish will mostly thrash around. That is expected.

## 2. Train it

```bash
python fish_robot.py train --steps 200000
```

Training runs without graphics because that is much faster. It saves the learned brain as:

```text
fish_brain.zip
```

For a very quick test, try 20,000 steps. For better behavior, try 200,000-1,000,000.

## 3. Watch what it learned

```bash
python fish_robot.py watch
```

The target button is randomized each episode, so the fish has to react to where the button is rather than memorize one fixed path.

## Controls

Press `Esc` to close the display window.

## How learning works

The neural network sees:

- fish position
- fish velocity
- fish heading
- direction to the button

It controls:

- tail joint 1
- tail joint 2

It receives positive reward for reducing its distance to the button and a large bonus for touching it. It gets small penalties for wasting movement and hitting the tank walls.

## Next upgrades

Good next steps are adding obstacles, a third tail joint, currents, energy usage, multiple buttons, or moving this into a 3D physics engine such as PyBullet.
