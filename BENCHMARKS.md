# Reader V5: the numbers

Reader V3 as released, Reader V5 with its default settings, one pass each. Same surface, same scan, same pixels for both.
`reader-v5.pt` holds two networks that are read together: the 3D reader (80%) and a planar reader (20%).
The better value of each row is bold. Raw values: `results/numbers.json`.

## Ink against papyrus

Pixel ROC AUC against the reference of each page: the team's 2.4 µm ink map for PHerc0841, human ink labels for PHerc1447 and
PHerc0139. Higher is better.

| Page | Reader V3 | Reader V5 |
|---|---|---|
| PHerc0841 w00 | 0.876 | **0.890** |
| PHerc0841 ag1 | 0.804 | **0.844** |
| PHerc0841 ag2 | 0.829 | **0.849** |
| PHerc1447 w058 | 0.852 | **0.883** |
| PHerc1447 w060 | 0.766 | **0.823** |
| Mean of these five, scrolls never trained on | 0.825 | **0.858** |
| PHerc0139 w047, page held out of a training scroll | **0.927** | 0.912 |

## Compressed scan

The same three PHerc0841 pages from Forrest's volcomp q8 copy of the scan.

| Page | Reader V3 | Reader V5 |
|---|---|---|
| PHerc0841 w00 | 0.822 | **0.884** |
| PHerc0841 ag1 | 0.772 | **0.840** |
| PHerc0841 ag2 | 0.811 | **0.842** |

## Letters on PHerc0846B

Against the hand traces of David de Meij, at the same total amount of ink for both readers.

| | Reader V3 | Reader V5 |
|---|---|---|
| Strokes against the gaps between letters (AUC) | 0.735 | **0.785** |
| Traced letter ink found | 44.0% | **51.1%** |

## Blank papyrus

Share of blank papyrus above the level that keeps 80% of the ink on PHerc0139 w047. Lower is better.

| | Reader V3 | Reader V5 |
|---|---|---|
| Blank papyrus marked as ink | **5.6%** | 8.8% |

## Mesh beside the ink

PHerc0841 w00, with the surface moved along its normal by whole layers (9.37 µm each). ROC AUC.

| Layers | -6 | -4 | -3 | -2 | 0 | +2 | +3 | +4 | +6 |
|---|---|---|---|---|---|---|---|---|---|
| Reader V3 | **0.845** | 0.909 | 0.939 | 0.959 | 0.960 | 0.931 | 0.914 | 0.897 | 0.876 |
| Reader V5 | 0.763 | **0.963** | **0.974** | **0.976** | **0.971** | **0.961** | **0.953** | **0.915** | **0.889** |

## Layer order

`--direction auto` on 16 pages: decided on 13, all 13 right. On three PHerc. Paris 3 sheets the two scores are too close, and it
saves both readings. The margin for a decision (0.12) was set on these same pages.

## Settings of the pictures

| Picture | Settings |
|---|---|
| PHerc0846B, PHerc1756p | `--scale 1.2` |
| PHerc0306B | default |
| PHerc. Paris 3 | `--level 1 --view 1 1.2 1.5 --scale 0.625 --passes 4` |
| PHerc0332 | 4.8 µm level, `--view 1 1.5`, `--passes 4`, surface moved by 4 voxels (0.02 mm), map lightly sharpened |
