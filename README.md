# Coronary Artery Quiz 3D

A browser quiz on the coronary arteries: one artery on a 3D heart glows blue, and you pick
its name from four options. The anterior and posterior views are live 3D; drag to rotate,
scroll or pinch to zoom, and use **Reset view** to turn them back.

- `index.html`: the app (three.js r160 and Tailwind from CDNs, with no build step)
- `heart_quiz.glb`: the heart, plus 15 coronary arteries as separate named meshes, each
  carrying its `quiz_id` and `full_name` in glTF extras (Draco-compressed, 4K colour texture)

The anatomy is right-dominant: the PDA comes from the RCA.

Run it locally with any static server, for example `python -m http.server` in this folder.
Opening the file directly from disk won't work, because browsers block loading the model
that way.
