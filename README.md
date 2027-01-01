# Reader V5: whole rows of letters on sheets it was never trained on

**Where Reader V3 and Reader V4 show blobs and fragments, Reader V5 brings out row after row of writing: many more letters, whole
and easy to tell apart.**

Weights: [huggingface.co/domenicor046/reader-v5](https://huggingface.co/domenicor046/reader-v5)

## What is new

- **It reads in 3D.** V3 flattens the layers around the surface early. V5 takes in 21 layers around the surface and stays in 3D
  while it follows the strokes.
- **Built-in auto-focus.** For every spot of the page V5 finds the depth where the ink sits. It can also save the mesh moved
  onto that depth (`--refine-tifxyz`), ready for the next render.
- **Trained on whole letter strokes.** Standard supervised training, ink against blank papyrus, with BCE + Dice loss.
- **Straight from mesh to ink.** Give it a tifxyz mesh and a scan, local or online. No rendering step in between.

## Sheets it was never trained on

![PHerc0846B, never trained on: Reader V3 and Reader V5](figures/PHerc0846B.jpg)

**PHerc0846B, the full sheet.** Row after row of letters in one reading. Surface by
[David de Meij](https://github.com/daviddemeij/pherc0846b-wsmv3-herculabels).

![PHerc0332, never trained on: Reader V4 + V3 and Reader V5](figures/PHerc0332.jpg)

**PHerc0332, turns 31-30, the upper 4 cm.** Line under line, with letter shapes where Reader V4 + V3 shows fragments. Unrolling and
Reader V4 + V3 map by Forrest.

![NEW sheet of PHerc. Paris 3, r2-s007, never trained on: Reader V4 and Reader V5](figures/PHercParis3_r2s007.jpg)

**NEW SHEET: PHerc. Paris 3, published on 22 December 2026.** Two rows of writing stand out across the whole width where Reader V4
shows fragments. [Sheet r2-s007](https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHercParis3/segments/paris3-ink-candidates-20261222/),
scan mirror and Reader V4 map by Forrest.

![PHerc1756p sheet 000051, never trained on: Reader V3 and Reader V5](figures/PHerc1756p_sheet51.jpg)

**PHerc1756p, a brand new 99 keV scan** of a scroll the reader never saw.
[Sheet 000051](https://dl.ash2txt.org/community-uploads/qual/PHerc1756p/sandwich-v5/segments/000051/) by Qual.

![PHerc0306B, never trained on: Reader V3 and Reader V5](figures/PHerc0306B.jpg)

**PHerc0306B, the First Letters line and the faint rows around it.** Segment by Warner and Bodill.

Reader V3 is always shown exactly as released.

## Get it and run it

```bash
git clone https://github.com/DomRusso2/reader-v5 && pip install ./reader-v5 huggingface_hub
hf download domenicor046/reader-v5 reader-v5.pt --local-dir .
```

For the GPU, install the CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) first (on Windows plain `pip` brings the
CPU build). A GPU with 8 GB is enough; with `--batch-size 2` it also runs on 4 GB.

Read a surface volume you already rendered:

```bash
reader-v5 read-sv --sv segment.zarr --ckpt reader-v5.pt --out ink.png
```

Read straight from a mesh:

```bash
reader-v5 read-tifxyz --tifxyz my_segment/ --zarr https://.../scan.zarr --ckpt reader-v5.pt --out ink.png
```

- **Scans:** made for 8 to 9.4 µm scans. On a 2.4 µm scan add `--level 2`, which reads its 9.6 µm level.
- **Compressed scans:** the new reconstructions of December 2026 (`...vcd3d.zarr`) need `pip install vc-delta3d` and
  Python 3.12 or newer. The [volcomp copies](https://dl.ash2txt.org/community-uploads/forrest/volcomp/) by Forrest need the
  `volcomp-zarr` package from [volume-compressor](https://github.com/SuperOptimizer/volume-compressor/tree/HEAD/python).
- **Layer order:** V5 finds it by itself. When it is not sure it saves both readings, so you can keep the one that shows letters.
- **Askew sheets:** when the rows of writing don't lie level in your mesh, add `--upright`. V5 reads level rows best.

### Without an NVIDIA card

V5 also runs through [OpenVINO](https://github.com/openvinotoolkit/openvino). On an ordinary laptop with Intel graphics it reads five times as
fast as PyTorch on the same laptop: 2.2 instead of 11.2 s per tile. The normal `pip install torch` is enough, no CUDA build.

```bash
pip install "./reader-v5[openvino]"
reader-v5 read-sv --sv segment.zarr --ckpt reader-v5.pt --out ink.png --device openvino
```

The first run makes `reader-v5.onnx` beside the checkpoint (under a minute). `reader-v5 devices --ckpt reader-v5.pt` times one tile on
everything your computer has, so you know which `--device` to take.

**Graphics cards that are not from NVIDIA** can use the same file. OpenVINO takes Intel graphics by itself when the computer has them.
Under Windows `--device dml` runs on any card (`pip install "./reader-v5[directml]"`), on Intel graphics it is slower than OpenVINO. AMD
cards are not tested yet.

Seconds per tile of 384 x 384 pixels:

| Laptop with Windows, Core i5-13420H, Intel UHD graphics | |
|---|---|
| PyTorch on the processor | 11.2 |
| `--device openvino:cpu` | 8.0 to 11.8 |
| `--device dml` | 7.2 |
| `--device openvino` on the Intel graphics | **2.2** |

A traced sheet of 16 cm² took 18 minutes there with `read-folder`, the download included.

| Two cores of a server without graphics | PyTorch | OpenVINO | OpenVINO, 8-bit file |
|---|---|---|---|
| Intel Xeon with AMX | 12.6 (6 with bfloat16 autocast) | **2.4** | not needed |
| Intel Xeon with AVX-512, no AMX | 12.6 | 7.7 | **4.5** |
| The same one held down to AVX2 | 13.8 | 10.1 | **9.2** |

![The same page of PHerc0009B read with PyTorch, OpenVINO and OpenVINO with the 8-bit file](figures/PHerc0009B_without_nvidia.png)

**One page of PHerc0009B, 11 x 11 mm, on two processor cores.** The OpenVINO map differs from the PyTorch map by at most 1 of 255 grey
levels. On processors with AMX, OpenVINO counts in 16 bit, there it was at most 2. Intel graphics count in 16 bit too, a test tile was at
most 4 grey levels off. The map of the 8-bit file differs by 1 grey level on average and by 22 at most.

**The 8-bit file** is for processors without AMX. It counts most of the convolutions in 8 bit and is 87 MB instead of 129. Make it once, that
needs 5 GB of memory:

```bash
pip install nncf
python reader-v5/tools/make_int8.py --ckpt reader-v5.pt --out reader-v5-int8.xml
```

Then give it in place of the checkpoint: `--ckpt reader-v5-int8.xml --device openvino`. The tool learns the number ranges on ten public pages,
without any labels. On eight other pages with known letters of PHerc1447, PHerc0139 and PHerc0009B the file finds them nearly as well: mean AUC
0.889 against 0.890, on the page with the largest loss 0.818 against 0.827.

**Others have done parts of this too.** [cpu-ink](https://github.com/ShadowKingYT444/cpu-ink) by ShadowKingYT444 runs V5 on normal processors with
OpenVINO and its own 8-bit version, tested on 33 pages with labels. [sheetstream](https://github.com/ricardokraft11/sheetstream) by
ricardokraft11 goes through many sheets and fetches every piece of the scan only once. [inkarc](https://github.com/TheSongfeng/inkarc) by
TheSongfeng runs two other ink readers on Intel graphics. New here are Intel graphics and DirectML for V5, reading askew sheets upright, and
the rows.

### Read a whole folder of sheets

`read-folder` goes through many meshes by itself, the largest first. On two processor cores and with the 8-bit file, sheets of 10 and 11 cm²
took 17 and 19 minutes.

```bash
reader-v5 read-folder --folder clean_on_20261223_scan/ --zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1218/volumes \
  --umbilicus PHerc1218_umbilicus.json --ckpt reader-v5.pt --out maps/ --overlap 0.25
```

- **Stop it whenever you like.** Start it again with the same command and it goes on where it was. Finished sheets are in `maps/table.csv`.
- **One page to look through.** `maps/index.html` shows every map beside its papyrus, the clearest strokes first, also while the run
  goes on. The order only helps the eye, it is no proof of letters.
- **Layer order from the shape.** The writing faces the centre line of the scroll. With `--umbilicus` the mesh tells the order, and V5 only
  decides where the mesh does not. The rule is known, [others](https://huggingface.co/datasets/brainiacati/herculaneum-layer-order) have
  measured how well it works. Centre lines: [SharpMeow/vesuvius-center-lines](https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines).
- **Askew sheets are read upright.** Traced sheets often lie turned against the scroll: in the sets of ROSSAAT for six scrolls, 30 to 57% of
  the area is more than 15 degrees off. V5 reads turned writing worse. Four pages with known letters, turned by 30 degrees, lost 0.008 to
  0.024 in AUC, 0.017 on average. So `read-folder` turns such a sheet before it samples the scan, until the long axis of the scroll points
  down. The map still fits the mesh, and `..._upright.png` is the one to look at. `--no-upright` switches it off, `read-tifxyz` does it
  with `--upright`.
- **It says if there is writing.** Writing stands in rows, so a map fits to itself again when it is moved down by one, two or three rows.
  Stains, fibres and cracks don't do that. After every sheet `read-folder` adds up all sheets, and the page says if there are rows, every
  how many mm, and on which sheets they are clearest. That needs no letters and no labels. One small sheet says little: clear writing needs
  about 80 cm² for a sure answer, weak writing more than 300. "Not certain" doesn't mean that nothing is written there. The rows are
  measured by their height in the scroll, so on sheets that lean a lot they can get lost. And the scan itself isn't checked: a surface that a
  program has put together from blocks can bring a pattern of its own. [row-test](https://github.com/umesh0100/row-test) goes further. It
  measures 29 whole scrolls along the flat papyrus, checks the scan too, and finds sure rows in 19, also in four where I know of no published
  letter: PHerc0842, 1451, 0826 and 0332.
- **Every sheet finds its scan.** `--zarr` can be the folder with all scans of the scroll when each mesh names its own as `volume_name` in
  `meta.json`, like the [traced sheets of ROSSAAT](https://huggingface.co/datasets/ROSSAAT/herculaneum-traced-sheets) used here. With a
  single scan give the scan itself.

### Get the best reading out of your sheet

Start with one plain run. Then go through these steps, change one thing at a time, and keep what makes the rows and letters clearer.

1. **Check the layer order first.** `--direction both` saves the sheet read from both sides. The right one shows strokes in rows, the
   wrong one mostly noise. Keep the right one for all the next runs with `--direction forward` or `--direction reverse`.
2. **Try the size of the page.** `--scale 1.2` reads it a little larger, which can separate soft letters that run into each other.
   Compare it with the normal `--scale 1`.
3. **Try the depth.** `--view` sets how far apart the 21 layers are. Smaller values stay on your sheet, larger values look deeper.
   - Sheets packed tightly: `--view 0.5 0.6 0.75` keeps the next sheet out of the picture.
   - Finer 4.8 µm level (step 4): try `--view 1` and `--view 1.5`. Some strokes show up in only one of them, and `--view 1 1.5`
     brings both together in one map.
4. **Use the finer level of a 2.4 µm scan.** `--level 1 --scale 0.625` reads it at 4.8 µm and keeps the letters at the size V5 knows.
   It takes longer than `--level 2` and can bring out finer strokes.
5. **Nudge the surface.** V5 focuses by itself, and a small push can still help where sheets lie close together. Move your mesh by 2 to
   4 voxels along its normal, to one side and to the other, and compare. `--refine-tifxyz moved/` saves the mesh moved onto the ink,
   ready to be read again.
6. **Finish with `--passes 4`.** It also reads turned and mirrored copies and averages them, which makes the final map calmer. It takes
   about four times as long, so keep it for the last run.
7. **Set the display last.** The map is a relative ink score. Stretch it from about its median to its 99.5th percentile, then set the
   contrast you like. The map follows the mesh, so some pages need to be turned or mirrored to read.

Trust the strokes that stay in the same place from run to run. With `read-sv`, steps 1, 2, 6 and 7 work the same way.

A good final run on an 8 to 9.4 µm scan:

```bash
reader-v5 read-tifxyz --tifxyz my_segment/ --zarr https://.../scan.zarr --ckpt reader-v5.pt --out best.png \
  --direction forward --scale 1.2 --passes 4
```

And on a 2.4 µm scan:

```bash
reader-v5 read-tifxyz --tifxyz my_segment/ --zarr https://.../scan.zarr --ckpt reader-v5.pt --out best.png \
  --direction forward --level 1 --scale 0.625 --view 1 1.5 --passes 4
```

Tables for every test page and the settings of the pictures are in [BENCHMARKS.md](BENCHMARKS.md).

## Training data

The Reader V3 corpus, hand labels from [HercuLabels](https://github.com/Dreamskid/herculabels) by Jeff Chen (PHerc0009B, 0139,
0500P2, 0814, 0846A) and [vincentl065's ink labels](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels). An
earlier training stage also used part of [Expanded9](https://huggingface.co/datasets/paranke/vesuvius-expanded9-training-data) by
paranke.

Never used in training: PHerc0332, 0841, 0846B, 0306B, 1447, 1756p, 0211 and Paris 3.

Some of these labels are not allowed for the 3D Ink Detection Prize, so V5 and its maps can't be used as is to train a model for it.
The network itself is free to use there: retrain it from scratch on labels that are allowed.

## Licence and credits

Code MIT. Weights CC BY-NC 4.0, because part of the training labels carry that licence. Scans from the Vesuvius Challenge open
data (CC BY-NC 4.0). The PHerc1447 pages in the tables use surfaces from
[Youssef Nader's 1447 set](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces).

Author: Domenico Russo.
