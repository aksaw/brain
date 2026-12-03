# Muse 2 web viewer

A dependency-free page that connects to a Muse 2 headband over Web Bluetooth and plots
the four EEG channels (TP9, AF7, AF8, TP10) live, plus battery, accelerometer and gyro.

## Run

Web Bluetooth needs Chrome or Edge and a secure context (`localhost` counts). Serve this
folder with the included server, which tells the browser not to cache, so edits to the
JavaScript (including the audio worklet) are always picked up on reload:

```bash
python web/serve.py
```

Then open http://localhost:8000 (it lists the apps) or go straight to one, turn on the
headband, and click **Connect**:

- http://localhost:8000/dashboard.html – traces, contact quality, band powers and artifacts.
- http://localhost:8000/bineural.html – two parametric (x-y) plots, one per side of the head:
  AF7 against TP9 and AF8 against TP10, after the 1 Hz high-pass and 60 Hz notch.
  Settings sit in a panel on the right, grouped into Plot and Sound; the button in the
  top-right corner hides it (remembered between visits) and the plots grow to fill the space.
- http://localhost:8000/sculpture.html – Bineural's 3D curves built as solid sculpture in a
  black space. Needs an internet connection the first time, for Three.js from a CDN.
- http://localhost:8000/portrait.html – a piece rather than an experiment: a live, mirrored
  webcam portrait in greyscale against black, whose head is replaced by the surface
  between the hemispheres (the per-hemisphere alpha curves over the last 10 s, in white
  bronze), following the head as it turns. With depth estimated from the camera image, the
  body is lit as relief by the same light, blurs with distance from the face, and anything
  in front of the face (a raised hand) passes in front of the head. Click Camera, then
  Connect. While it's in development, a settings panel on the right (hidden with the
  corner button) has the trail, material, head size and lift, colour, and the depth
  effects, with a live readout of drawing and depth speed; the panel, its button and the
  cursor fade after a few still seconds, and F toggles full screen. Until there's enough
  brain data, or when no face is in view, the real head stays. Depth needs WebGPU (Chrome
  or Edge) to be quick, and downloads its model (tens of MB) the first time.

- http://localhost:8000/predict.html – a machine finishing your thoughts: a small model
  learns, live, to predict the whole head's EEG a moment ahead, and its prediction is drawn
  running ahead of the real trace in 3D, with what it predicted a moment ago laid over what
  actually happened. Predictable shows how well it's been doing, Surprise how far reality
  just departed from it; Sound of surprise makes a low hum that opens up, bright and noisy,
  when the prediction breaks.
- http://localhost:8000/temperature.html – the wearer's EEG steers a language model as it
  writes. Three measures, each against the wearer's own last minute (50% is usual): alpha
  (8–13 Hz, as a share of 4–30 Hz power; inward attention, relaxing, mind-wandering),
  beta (13–30 Hz, likewise; engaged, effortful attention) and muscle (70–110 Hz, above
  nearly all brain activity; clenching, frowning, movement). Four short EEG strips show the
  raw signal. The Coupling mode decides what they do, each a different claim, to try side by
  side:
  - Calmness: calm (alpha against beta and muscle) gives a hotter temperature, for looser,
    dreamier text.
  - Arousal: the same direction as Calmness over a wider range (0.2–1.7), so both ends
    reach the model's failure modes: arousal (beta and muscle against alpha) cools the
    text, so agitated or tense gives cold loops (rigid, going in circles) and drowsy or
    relaxed hot noise (associations dissolving), the liveliest text in between. Its scale's
    ends read "stimulated" (cool) and "sedated" (hot).
  - Two axes: alpha sets the temperature (inward drift loosens the associations), beta sets
    how long the model remembers what it writes (focus holds the thread), and a burst of
    muscle is a jolt that breaks the sentence off with a dash and starts a new paragraph.
  In Calmness and Arousal, memory follows coherence: text written in the band of
  temperatures where this model writes coherently (0.7–1.0) is remembered, and memory fades
  outside it, to nothing by 0.45 and 1.25, so both failure modes (cold loops and hot noise)
  are soon forgotten and the text can find its way back from either. Each mode sets its own
  temperature range, shown at the ends of the scale above the text;
  drag "cool" or "hot" sideways (or use the arrow keys on it) to move an end. The current
  temperature is shown under the needle. The temperature is
  applied at every token, and each word is tinted by the temperature it was written at.
  Memory works per piece of text: each stays in the model's context for as much of the
  window as the retention it was written with allows, so text written with little
  retention soon drops out and the model returns to its earlier thread. A Manual source
  sets the three measures with sliders, to try the modes without the headband. Script set to
  Latin only (the default) rules out other scripts when sampling: the model knows Chinese
  especially well, and once a Chinese word slips in at a high temperature it otherwise
  takes over. The model also reads a hidden book-style header ("A Novel / Chapter One")
  before the text, and can't open a line with an option label or exam word (A., B), 1.,
  Question, Answer), because otherwise it drifts into multiple-choice polls. The model
  (Qwen2.5 0.5B, about 500 MB) runs on this computer: from a `models/` folder in this
  project if present (see below), otherwise downloaded once from Hugging Face and cached by
  the browser. Speech: choosing a Voice reads the text aloud as it's written, with Kokoro
  (82M, through kokoro-js; on the GPU at full precision where WebGPU is available, about
  330 MB, else 8-bit on the CPU, about 90 MB; downloaded once and cached). The text is then
  spoken a phrase at a time (a sentence or line, a long clause, or a long stretch cut at a
  space), and each phrase's words appear as it plays; the model waits between bursts while
  more than about a sentence is still to be spoken (phrases not yet started and what's left
  of the one playing; not the phrase the model is partway through, which can't be spoken
  until it's finished), so the voice sets the pace. When the model writes slower than
  speech, there are pauses between phrases. A faint second needle on the scale shows the
  temperature the words being spoken were written at, so the gap to the main needle is the
  lag. Turning the voice off shows whatever was waiting at once.
- http://localhost:8000/surprise.html – a design prototype of organic against artificial
  surprise: a passage shown one word at a time at a fixed point; the language model's
  surprisal for each word (scored beforehand) against the brain's N400 (the mean from
  0.3 to 0.5 s after the word, against the 0.1 s before, four channels averaged, blinks left
  out). The passage builds up with two marks under each word, and plots show the average
  response to the least and most surprising words and a scatter of one against the other.
  Crude: the Muse's electrodes are far from where the N400 is strongest and single words
  are noisy. A Simulated source previews it without the headband.

The headband accepts one connection at a time, so disconnect one page before connecting
another.

## Files

- `muse.js` – BLE client: GATT UUIDs, command framing, packet decoding. Optionally streams
  the Muse 2's heart sensor (PPG, 64 Hz), which switches the headband to preset p50.
- `heartbeat.js` – finds heartbeats in the infrared PPG: band-passed to 0.7–4 Hz, a beat
  wherever the slope crosses half its recent peak in the direction of the pulse's quick
  swing (found from the data), with a refractory gap so each pulse counts once.
- `app.js` – the dashboard: ring buffers, contact quality, and canvas rendering (5 s window, DC offset removed per channel).
- `bineural.js` – the x-y plots: filters each channel and pairs samples by packet sequence number.
  Also feeds the sound each side's trace, AF7/TP9 to the left ear and AF8/TP10 to the right.
  The plots pass a 15 Hz low-pass to smooth the traces; the sound does not, so it keeps
  the full EEG band. Views: 2D; 3D x, y, x delayed by τ; 3D x, y, y delayed by τ; 3D Takens embeddings (one signal
  per side against itself τ and 2τ earlier, for the bipolar x − y or the average
  (x + y)/2); 3D PCA (all four channels on their three principal components). For
  the delay views the Delay setting picks τ: a quarter period of a band's typical
  frequency (delta 2 Hz to gamma 40 Hz), or automatic, the first zero of the embedded
  signal's autocorrelation, re-measured twice a second and glided. The 3D views are shown in
  perspective and turned by the Motion setting: auto-rotate, mouse drag, or head movement
  from the headband's gyroscope (integrated, drift-corrected, amplified 3×). Overlay puts
  both hemispheres in one plot, drawn additively.
- `sculpture.js` – the sculpture page (Three.js). Forms:
  - tube: swept along each side's trail, tapering to nothing at its oldest end (thickness
    None: a plain line);
  - shell between hemispheres: lofted between the left and right curves, with tubes along
    the edges (None: bare surface);
  - shrink-wrap: metaballs spaced evenly along the trail, fusing where it passes close to
    itself. Live controls: Ball size (radius); Blend (how far each ball's field reaches:
    separate strands at low settings, one liquid skin at high); Spacing (distance between
    balls along the curve, in ball radii: smooth cord when close, beads when far); Grid
    (how finely the surface is sampled: faceted at 24, smooth at 72, which is also much
    slower). Balls are thinned out automatically when there'd be too many to compute;
  - recurrence threads: a thread wherever the trajectory returns close to where it was at
    least half a cycle earlier (a recurrence plot in 3D); the Closeness slider sets how
    close counts, live;
  - long exposure: every point the curve passes through is splatted into a slowly fading
    density field, drawn as a surface around where it lingers (Exposure: how long a pass
    lingers; Level: how dense a region must be; Clear starts afresh). A new exposure
    starts from the history there is, older passes faded;
  - spectral vessel (from the measures, not a curve): a pot whose height is time (newest
    at the rim), angle is frequency (left hemisphere 1–30 Hz round one half, right back
    round the other) and wall bulges where a frequency is stronger than usual (Relief);
  Materials: marble, bronze, white bronze, chrome, concrete, white stone (matte,
  unpatterned). Textures are laid out by distance along the form, so they aren't
  stretched, and anchored to the data, so they don't slide. Settings sit in a panel on the
  right, grouped into Signal, Form, Look and Save; the button in the top-right corner hides it
  (remembered between visits). Orbit with the mouse; Freeze
  holds the current form; Save writes the visible sculpture as .glb or .stl (.stl holds
  surfaces only, not lines; tube and shrink-wrap are closed solids; the shell has no
  thickness, so it needs thickening before printing).
- `eeg-stream.js` – the filtered stream (smoothed for the traces, full band for band
  power), delay embeddings and automatic delay used by the sculpture page.
- `alpha-features.js` – the slow alpha curves on the sculpture page's Curve menu:
  - whole head, one curve: x is posterior alpha (relative 8–13 Hz power at TP9/TP10), y
    is frontal asymmetry (ln alpha AF8 − ln alpha AF7), z is the alpha peak frequency
    (followed only while alpha is clear); Side and the shell between hemispheres don't
    apply;
  - per hemisphere, one curve each from that side's own electrodes: x is back alpha
    (relative alpha at TP9 or TP10), y is front alpha (AF7 or AF8), z is that side's
    alpha peak frequency. Both sides share one baseline per axis, so a difference between
    them is kept: the shell between hemispheres widens where they disagree.
  Measured 16 times a second over 2 s windows, smoothed over about a second, and scaled
  against a running one-minute baseline. Their trails run from 5 s to 5 min; Scale and
  Delay don't apply. Also kept: band powers (delta, theta, alpha, beta) and a whitened
  spectrum per hemisphere, for the harmonograph and the spectral vessel.
- `portrait.js` – the portrait piece. MediaPipe (in the browser, from a CDN; no video
  leaves the machine) finds the face's position, size and turn, and splits the image into
  person, hair, face skin and accessories, as soft per-class confidences on a 512-pixel-wide
  copy of each frame, eased over consecutive frames so edges don't chatter. Hair, face and
  anything worn on the head are cut away and the rest of the person is shown in
  greyscale; the coarse masks are refined against the full camera image on the GPU (a
  joint bilateral filter), so the cut follows the real outline. The surface (re-centred
  and scaled to head size, easing as the data moves) is drawn on the head. Head motion
  is smoothed with a One Euro filter: steady when still, quick when moving. Depth comes
  from Depth Anything V2 (small) through Transformers.js, on WebGPU where available,
  running as fast as it can apart from drawing; each estimate is normalised and eased into
  the last. Its depth is anchored to the face's: the relief is lit from the shell's key
  light by the depth's slope, focus blur grows with distance from the face's depth, and
  body nearer than the face writes the depth buffer (Reach sets how far in front a given
  difference places it), so it hides the shell behind it.
- `forecast.js` – the Predict page's model: a vector autoregressive predictor (each
  channel's next value from all four channels' last 12 samples at 64 Hz, about 190 ms),
  fitted continuously by recursive least squares with a forgetting factor (the Memory
  setting), and rolled forward to forecast. Every step it also forecasts 125 ms ahead; when
  that moment comes the error, as a share of the signal's usual spread capped at 1, gives
  Predictable (1 minus that share, over about 3 s) and Surprise (its square root, over
  0.1 s).
- `pca.js` – live principal axes of a stream of vectors (running covariance, axes re-solved
  five times a second and glided), used by Predict.
- `temperature-worker.js` – the Temperature page's language model, in a worker so its CPU
  inference doesn't freeze the page. A logits processor divides the model's scores by the
  current temperature at every token (Transformers.js 3.0.2 doesn't apply its own
  temperature setting when sampling), with the whole vocabulary in play. The page shares
  the temperature with it through shared memory, read at every token, so the text (and its
  colour) follows the temperature smoothly; this needs the page to be cross-origin
  isolated, which `serve.py` arranges for the Temperature page only. Without it, the
  temperature is taken up between bursts of 16 tokens. Stop still waits for the current
  burst. Runs
  8-bit on the CPU: the 4-bit WebGPU build wrote garbage in testing. Takes a hold message
  from the page, which pauses it between bursts while the voice catches up.
- `temperature-speech-worker.js` – the Temperature page's voice: Kokoro, through the
  self-contained kokoro-js 1.2.1 web bundle, turning each phrase into audio in order. It
  hides the page's cross-origin isolation from the bundle so ONNX Runtime stays on one
  thread (the bundle doesn't expose the thread setting).
- `surprise-worker.js` – the Surprise page's model: one pass over the passage, giving
  each word's surprisal in bits (summed over its tokens).
- `generators.js` – geometry for forms with structure of their own, steered by those
  measures: the harmonograph (a Curve option: three pairs of slow, slightly detuned
  pendulums whose amplitudes follow the band powers and whose phase follows frontal
  asymmetry) and the spectral vessel.
- `sonify-worklet.js` – audio-thread processor that turns the two traces into stereo sound.
- `plucks.js` – the Plucks sound mode: imaginary marimba bars in a shell around the plot's
  centre, a sphere divided into chunks, ten around (the note: two octaves of A minor
  pentatonic rising anticlockwise from the right) by three bands of latitude (the octave).
  The trace strikes a chunk as it crosses the shell's inner surface on its way out, once
  per swing (it must come back inside 60% of that radius to strike again). The Sphere size
  slider sets that radius, from 0.15 to 0.95 of the plot's (0.5 to start): a performer's
  control for how dense the hits are, smaller for more. As with a
  mallet, how fast it is moving outwards as it crosses sets how hard. A closer Scale gives
  more strikes. It runs on the page, on the very points drawn, so a strike sounds within a
  frame of the data arriving. In 2D the trace stays on the equator, so the shell is drawn
  as a ring of ten bars around each plot; in the 3D views it is the whole sphere, struck by
  each side's trace in that view (one sphere per side's plot, or one shared in the
  overlay), and in 3D PCA one shell for the whole head, played in both ears. Struck chunks
  light up and fade with the note.
  The shell is invisible at rest: only struck chunks appear, fading out with the note.
- `sonify-trace.js` – the two sound modes that follow the trace as the plot draws it
  (the same smoothed signal, in the plot's coordinates, so the Scale and Trail settings
  shape the sound too), both in A minor pentatonic:
  - drone (trail shape): follows the shape of the trail rather than the fast-moving point.
    The trail's long axis picks the note, half a turn anticlockwise climbing an octave of
    the scale and on round without end (Shepard tones); its size sets loudness and
    brightness; a flat trail is a single tone and a round one adds the fifth; net turning
    makes it shimmer. It plays about 60 ms behind the newest data;
  - plucks (big swings): see `plucks.js`; this file only plays the marimba notes.
  With Plucks, the drone can also play underneath as a layer, an octave lower, at its own
  level (the Drone slider). Each ear gets mostly its own side, with a little of the other.
- `sonify-core.js` – the other sound modes. Except for granular, they treat each side's point as
  a complex signal z = x + iy, so the direction the trace turns is audible:
  - granular: the bipolar difference x − y played back sped up (×25 to ×100) as many short,
    randomly timed, overlapping grains, so a rhythm at f Hz is heard as a band of textured
    noise around speed × f Hz, with no repeating loop; optionally bitcrushed (6 bits,
    held at 8 kHz);
  - layered shift: each band of z rotated onto its note of A in five octaves (55 Hz for
    delta up to 880 Hz for gamma), anticlockwise motion just above the note and clockwise
    just below, each layer at its own level;
  - spectral map: complex FFT peaks mapped log-to-log out from the centre of the audio range,
    anticlockwise up and clockwise down, snapped to harmonics of 55 Hz that fade in and out.

  With any mode on, Heartbeat thump adds a soft, low thump (a sine easing in and gliding
  from 70 Hz to 42 Hz) in both ears on every heartbeat the PPG finds, with the heart rate shown
  beside it. It plays as each beat arrives, up to about 0.1 s after the pulse.

  Levels follow a slow (30 s) running average, so real swells are heard. The page adds a
  generated stereo reverb with an amount slider. The plots always show the newest data;
  the sound runs behind it (layered shift about 0.12 s, spectral map about 0.6 s).
- `filters.js` – streaming high-pass and mains notch filters applied to incoming samples.
- `bands.js` – FFT band power (delta to gamma) for the band chart, and power in any
  frequency ranges (Temperature's alpha, beta and muscle).
- `artifacts.js` – detection of blinks, sideways eye movements, muscle, head movement and
  electrode pops. Drives the shading on the traces, the pausing of band powers, and the eyes.

## Local copy of the language model

The Temperature page looks for its model in `models/` before fetching it, so it can run
from a copy on disk (and offline, apart from the Transformers.js library itself). The
folder is ignored by git. To make the copy (about 500 MB):

```bash
base=https://huggingface.co/onnx-community/Qwen2.5-0.5B/resolve/main
dir=models/onnx-community/Qwen2.5-0.5B
mkdir -p "$dir/onnx"
for f in config.json generation_config.json tokenizer.json tokenizer_config.json onnx/model_quantized.onnx; do
  curl -L --fail -o "$dir/$f" "$base/$f"
done
```
