# Motion Mirror

Move in front of your webcam and a glowing wireframe human copies you in real time: head turns, blinks, mouth, arms, legs, feet and every finger. A camera panel in the corner shows the live tracking: a face mesh, hand skeletons and body points, with a scanning line.

**Live demo:** https://avishekbhagat.github.io/motion-mirror/

Part of the playground on [avishekbhagat.github.io](https://avishekbhagat.github.io/).

## How it works

1. **See.** The webcam feed goes into three [MediaPipe Tasks Vision](https://ai.google.dev/edge/mediapipe/solutions/vision) models running in WebAssembly on the GPU:
   - the pose landmarker (33 body points)
   - the hand landmarker (21 points per hand)
   - the face landmarker (478-point mesh, a head transform and blendshapes)
2. **Smooth.** World landmarks (in metres) are mirrored and filtered, and each hand is attached to the nearest wrist from the pose model. When the hips or legs are out of frame, as they are at a desk, they're placed under the shoulders. Sideways steps and jumps come from the image, and the lowest foot is kept on the floor so squats go down.
3. **Move.** The points drive a wireframe figure in [Three.js](https://threejs.org/):
   - the body is a set of sculpted surfaces stretched between joints, each a dark skin with a glowing contour grid
   - fingers and palms follow the 21 hand points; limbs the camera can't see rest naturally
   - the head follows the face transform
   - face blendshapes move the jaw, lips, smile, eyelids, gaze and brows
   - an Unreal bloom pass adds the glow

Step back until your feet are in view and the camera pulls out to mirror your whole body. Up close it moves in on the face and hands.

## Privacy

The video is processed in the browser. Nothing is uploaded or recorded. The camera only starts when you click **Start camera**, and it stops when you click **Stop camera** or switch tabs.

## Run it locally

You need a local web server, because browsers only allow the camera on `https` or `localhost`.

```bash
git clone https://github.com/avishekbhagat/motion-mirror.git
cd motion-mirror
python3 -m http.server 8000
```

Then open http://localhost:8000. In VS Code you can use the **Live Server** extension instead: right-click `index.html` and choose **Open with Live Server**.

The three models (about 20 MB) download from Google's MediaPipe model storage the first time and are cached after that.

## Project layout

```
index.html                 page
style.css                  styles
js/app.js                  tracking, smoothing, the 3D figure and the camera overlay
vendor/mediapipe/          MediaPipe Tasks Vision 1.5 bundle and WebAssembly (Apache 2.0)
vendor/three/              Three.js r170 and the bloom post-processing add-ons (MIT)
```

No build step and no dependencies to install.

## Licence

MIT for the code in this repo. MediaPipe is Apache 2.0 and Three.js is MIT; see their licence files in `vendor/`.
