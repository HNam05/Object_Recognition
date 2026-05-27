# Fruit Ninja Mode Assets - Split Sprites

Generated from the uploaded `Fruits.png` and `Slices.png`.

## Structure

- `original_sheets/`: unchanged uploaded sprite sheets and palettes.
- `native_square/`: each sprite cropped from the sheet and padded to a square canvas.
- `game_ready_128/`: each sprite centered on a 128x128 transparent PNG, nearest-neighbor scaled for pixel art.
- `manifest.json`: bounding boxes, row/column positions, and naming metadata.

## Notes

- Whole fruits are sorted and named by visible fruit type.
- Slices are auto-separated and named by row/column with a best-effort fruit/variant guess.
- Because some slice sprites are ambiguous, verify names before training a classifier.
- All exported images have transparent backgrounds and 1:1 aspect ratio.
