import * as ort from './runtime/ort.wasm.min.mjs';
import { rankedScores } from './scores.js';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('./runtime/', import.meta.url).href;

const file = document.querySelector('#file');
const preview = document.querySelector('#preview');
const status = document.querySelector('#status');
const results = document.querySelector('#results');
const outputPanel = results.closest('.output-panel');
const samples = document.querySelectorAll('[data-sample]');
const metrics = document.querySelector('#metrics');
const settings = fetch('./metrics.json').then(response => {
  if (!response.ok) throw new Error('Could not load the project results.');
  return response.json();
});
const percent = value => `${(value * 100).toFixed(1)}%`;
let model;
let activeRequest = 0;
let previewUrl;

settings.then(report => {
  const summary = document.createElement('p');
  summary.textContent = `${report.split.test} held-out TrashNet images · Browser model: ${report.selectedModel}`;
  const table = document.createElement('table');
  table.innerHTML = '<thead><tr><th scope="col">Model</th><th scope="col">Accuracy</th><th scope="col">Macro F1</th></tr></thead><tbody></tbody>';
  for (const experiment of report.models) {
    const row = table.tBodies[0].insertRow();
    row.dataset.selected = String(experiment.name === report.selectedModel);
    const label = document.createElement('th');
    label.scope = 'row';
    label.textContent = experiment.name;
    row.append(label);
    row.insertCell().textContent = percent(experiment.accuracy);
    row.insertCell().textContent = percent(experiment.macroF1);
  }
  metrics.replaceChildren(summary, table);
}).catch(error => { metrics.textContent = error.message; });

function setStatus(state, message) {
  outputPanel.dataset.state = state;
  status.textContent = message;
}

function revealOutput() {
  if (outputPanel.getBoundingClientRect().top >= window.innerHeight) {
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    outputPanel.scrollIntoView({ behavior: reducedMotion ? 'instant' : 'smooth', block: 'start' });
  }
}

function selectSample(selected) {
  for (const sample of samples) {
    sample.setAttribute('aria-pressed', String(sample === selected));
  }
}

async function classify(url, label) {
  const request = ++activeRequest;
  results.replaceChildren();
  preview.hidden = true;
  setStatus('loading', 'Preparing your image…');
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    if (request !== activeRequest) return;
    preview.src = url;
    preview.alt = label;
    preview.hidden = false;

    setStatus('loading', 'Analyzing the image…');
    const report = await settings;
    model ??= ort.InferenceSession.create('./models/waste.onnx', { executionProviders: ['wasm'] })
      .catch(error => { model = undefined; throw error; });
    const session = await model;
    if (request !== activeRequest) return;

    const size = report.imageSize;
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = size;
    const context = canvas.getContext('2d');
    context.fillStyle = '#fff';
    context.fillRect(0, 0, size, size);
    context.drawImage(image, 0, 0, size, size);
    const rgba = context.getImageData(0, 0, size, size).data;
    const pixels = size * size;
    const data = new Float32Array(3 * pixels);
    for (let index = 0; index < pixels; index += 1) {
      for (let channel = 0; channel < 3; channel += 1) {
        data[channel * pixels + index] =
          (rgba[index * 4 + channel] / 255 - report.mean[channel]) / report.std[channel];
      }
    }
    const output = await session.run({ image: new ort.Tensor('float32', data, [1, 3, size, size]) });
    if (request !== activeRequest) return;
    const scores = rankedScores(output.logits.data, report.classes);
    setStatus('success', `Prediction: ${scores[0].label}`);
    const heading = document.createElement('h3');
    heading.textContent = scores[0].label;
    results.append(heading);
    for (const { label: name, probability } of scores.slice(0, 3)) {
      const row = document.createElement('div');
      row.className = 'score';
      const text = document.createElement('div');
      text.className = 'score-label';
      const material = document.createElement('span');
      material.textContent = name;
      const value = document.createElement('strong');
      value.textContent = percent(probability);
      text.append(material, value);
      const bar = document.createElement('progress');
      bar.max = 1;
      bar.value = probability;
      bar.setAttribute('aria-label', `${name} model score`);
      row.append(text, bar);
      results.append(row);
    }
    const note = document.createElement('p');
    note.className = 'result-note';
    note.textContent = scores[0].probability < 0.65
      ? 'The model is uncertain. Try a closer photo of one item in good light.'
      : 'Scores show how strongly the model favors each material.';
    results.append(note);
    revealOutput();
  } catch (error) {
    if (request !== activeRequest) return;
    console.error(error);
    setStatus('error', 'Could not classify this image. Try another photo or choose a sample.');
    revealOutput();
  }
}

function useFile(selected) {
  if (!selected) return;
  selectSample(null);
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(selected.type) || selected.size > 12 * 1024 * 1024) {
    activeRequest += 1;
    results.replaceChildren();
    preview.hidden = true;
    setStatus('error', 'Choose a JPG, PNG or WebP image under 12 MB.');
    revealOutput();
    return;
  }
  previewUrl = URL.createObjectURL(selected);
  classify(previewUrl, 'Uploaded item');
}

file.addEventListener('change', () => {
  useFile(file.files[0]);
  file.value = '';
});
const drop = file.closest('label');
if (drop) {
  drop.addEventListener('dragover', event => {
    event.preventDefault();
    drop.classList.add('is-dragging');
  });
  drop.addEventListener('dragleave', event => {
    if (!drop.contains(event.relatedTarget)) drop.classList.remove('is-dragging');
  });
  drop.addEventListener('drop', event => {
    event.preventDefault();
    drop.classList.remove('is-dragging');
    useFile(event.dataTransfer.files[0]);
  });
}
for (const sample of samples) {
  sample.addEventListener('click', () => {
    selectSample(sample);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = undefined;
    classify(`./samples/${sample.dataset.sample}.jpg`, `Sample ${sample.dataset.sample} item`);
  });
}
