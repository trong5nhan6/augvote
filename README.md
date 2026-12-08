# AugVote: augmentation-validated layer ensembling for training-free few-shot segmentation

Training-free cross-domain few-shot segmentation (CD-FSS) on frozen DINOv3 / DINOv2 features.

**Problem.** Intermediate DINOv3 layers often segment far better than the last layer. A per-episode
oracle layer gives roughly +7 to +13 mIoU on DeepGlobe, ISIC and COCO (Zakir & Ho, arXiv 2602.07550).
However, every label-free selector tried so far (entropy, Fisher, support self-prediction, ...) does
*worse* than simply taking the last layer. Recent training-free methods (INSID3, RSRM, GRAFT, SCoRe)
all still use a single layer.

**AugVote.** Build pseudo support→query pairs from the support itself. Augment the support image and
mask (crop/flip/rotate/colour/blur) to imitate the support-query shift. Score every layer by how well
the base matcher re-segments these augmented views, then take a softmax(score/T)-weighted average of
the layers' class-score maps. In K-shot, leave-one-out over the supports adds real cross-image pairs.
Nothing is trained.

## Layout
```
augvote/
  backbones.py     frozen HF ViTs -> {layer: (B,C,h,w)} (DINOv3 registers handled)
  data.py          unified dataset format, PATNet-style episode sampling (cached to JSON)
  method.py        ProtoGram: k-means prototypes + Gram map (FSSDINO-style base matcher)
  augvote.py       augmentations, per-layer proxies, fused predictions (one pass per episode)
  eval.py          run one config -> per-episode JSONL (resumable)
  analysis.py      JSONL -> mIoU tables (last / oracle / hard / soft), Kendall tau of proxies
  prepare_data.py  raw datasets -> unified format
scripts/run_all.sh main experiment grid
notebooks/augvote_colab.ipynb   Colab: clone repo, pull data from Google Drive, run, save to Drive
tests/smoke_test.py             CPU end-to-end test with a tiny random ViT (no downloads)
```

## Quick start
```bash
pip install -r requirements.txt
python tests/smoke_test.py                       # should print SMOKE TEST PASSED
# DINOv3 loads from the ungated timm copies of Meta's weights (DINOv3 licence applies); no login needed.
# To use the gated facebook/dinov3-* repos instead: export AUGVOTE_DINOV3_SOURCE=transformers + huggingface-cli login

python -m augvote.prepare_data isic --src raw/ISIC --out data/isic --class-csv class_id.csv
python -m augvote.eval --data-root data --dataset isic --backbone dinov3_vitb16 --shots 1 --episodes 1000
python -m augvote.analysis results
```

## Datasets (5 used in the paper; ISIC optional)
| name | source layout expected by `prepare_data` | classes | images |
|---|---|---|---|
| deepglobe | PATNet pre-processed `Deepglobe/<1..6>/test/{origin,groundtruth}` | 6 | see converter output |
| kvasir | `Kvasir-SEG/{images,masks}` (datasets.simula.no, 46 MB) | 1 | 1,000 |
| chest | `LungSegmentation/{CXR_png,masks}` (Kaggle "Chest X-ray masks and labels") | 1 | PATNet: 566 |
| fss1000 | `FSS-1000/<class>/<n>.{jpg,png}` + HSNet `data/splits/fss/test.txt` | 240 | 2,400 |
| suim | `SUIM/TEST/{images,masks}` (RGB colour codes) | 7 | 110 |
| *isic (optional, 11 GB)* | ISIC 2018 Task 1 Input + GroundTruth + PATNet `data/isic/class_id.csv` | 3 | ~2,594 |

### Prepare data locally, then upload one zip to Drive
Raw downloads go in `datasets/` (git-ignored), converted data in `data/`:
```bash
S=https://raw.githubusercontent.com
curl -sO $S/juhongm999/hsnet/main/data/splits/fss/test.txt
curl -sO $S/juhongm999/hsnet/main/data/splits/fss/val.txt
curl -sO $S/slei109/PATNet/master/data/isic/class_id.csv
P="python -m augvote.prepare_data"
$P deepglobe --src datasets/DeepGlobe-LandCover --out data/deepglobe --max-side 1024
$P isic      --src datasets/ISIC     --out data/isic --class-csv class_id.csv --max-side 1024
$P chest     --src "datasets/ChestXray/Lung Segmentation" --out data/chest --max-side 1024   # 566 (PATNet)
$P fss1000   --src datasets/FSS-1000 --out data/fss1000     --split-file test.txt
$P fss1000   --src datasets/FSS-1000 --out data/fss1000_val --split-file val.txt
$P suim      --src datasets/SUIM     --out data/suim
python -c "import shutil; shutil.make_archive('augvote_data', 'zip', '.', 'data')"   # -> augvote_data.zip
```
Upload `augvote_data.zip` to `MyDrive/augvote/`; the notebook (section 3, option A) unzips it.
`--max-side 1024` only shrinks very large images (ISIC, Chest X-ray). Evaluation runs at 512/400 px,
so the results do not change, and ISIC drops from 11 GB to about 1 GB.

**Tuning protocol.** Choose T, n_aug, aug type and layer set **only on FSS-1000 `val.txt` classes**,
then freeze them for every test dataset. Never tune on the test datasets.

## Logged strategies (all from one pass)
`last`, every fixed layer `L<k>`, `oracle` (uses query GT, upper bound only), `mean`,
`hard_{entropy,self,loo,aug}`, `soft_{self,loo,aug,combo}_T<T>`. AugVote = `soft_aug` (1-shot) /
`soft_combo` (K-shot). `gap%` = share of the oracle-last gap that AugVote recovers.

## Notes / TODO
- `ProtoGram` re-implements FSSDINO from the paper. Check its last-layer numbers against the
  official code (github.com/hussni0997/fssdino) before calling the baseline "FSSDINO".
- Plug-in experiments: wrap GRAFT (github.com/hussni0997/GRAFT) and INSID3 so they expose
  per-layer score maps, then reuse `run_episode`'s fusion.
- Masks are evaluated at 400x400 (nearest), as in PATNet.
