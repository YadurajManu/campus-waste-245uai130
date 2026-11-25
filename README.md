# CampusSort

**Smart Campus Waste Classification using Deep Learning**\
Yaduraj Singh · 245UAI130

CampusSort classifies a photograph of one waste item into cardboard, glass, metal,
paper, plastic, or general trash. It compares a custom CNN with MobileNetV2 transfer
learning. The deployed app runs the selected ONNX model in the browser, keeping
uploaded photos on the device.

[Live Vercel demo](https://campus-waste-245uai130.vercel.app) · [Printable report](public/project-report.pdf) · [Submission PowerPoint](submission/CampusSort-Yaduraj-Singh-245UAI130.pptx)

## Run the demo locally

Use Node.js 22 or later.

```sh
npm ci
npm run dev
```

Open [localhost:8080](http://localhost:8080). Choose a sample photo or upload a
JPG, PNG, or WebP image up to 12 MB. The app shows the predicted category and
the three highest softmax scores. See [the project report](docs/REPORT.md) for the
method, results, limitations, and viva notes.

## Reproduce training

Use Python 3.12. Training downloads pretrained ImageNet weights on its first run.
The trainer selects CUDA, Apple MPS, or CPU based on availability.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r training/requirements.txt
mkdir -p data
curl -fL https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip -o data/trashnet.zip
unzip -q data/trashnet.zip -d data
python training/train.py
npm run build
```

Training writes the selected model to `public/models/waste.onnx`, both models'
test metrics and confusion matrices to `public/metrics.json`, and three held-out
example photos to `public/samples/`. Hardware and package differences may change
the scores slightly. Ready-to-run artifacts are included in the repository.

## Verify and deploy

```sh
npm test
npm run build
npx vercel deploy --prod
```

Vercel builds `dist/` from `public/` and bundles the ONNX WebAssembly runtime.
The project requires a Vercel account to deploy and uses no environment variables,
database, API keys, or server-side image processing.

Run the browser smoke test against the local or live URL after installing Chromium
with `npx playwright install chromium`. Set `CHROME_PATH` to use an existing Chrome
executable.

```sh
node scripts/smoke.mjs http://localhost:8080
```

## Repository map

| Path | Purpose |
| --- | --- |
| `public/` | Demo page, inference code, model, sample images, and evaluation results |
| `training/train.py` | Stratified split, both training pipelines, test evaluation, and export |
| `docs/REPORT.md` | College submission report and viva notes |
| `scripts/` | Build, unit test, and automated browser smoke test |

Dataset and sample photos are credited to Gary Thung and Mindy Yang.
[TrashNet project and source](https://github.com/garythung/trashnet)
