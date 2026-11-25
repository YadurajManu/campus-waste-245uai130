import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const base = process.argv[2] ?? 'http://localhost:8080';
const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH });
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const response = await page.goto(base);
  assert.equal(response.status(), 200);
  await page.locator('#metrics table tbody tr').first().waitFor();
  for (const label of ['plastic', 'paper', 'metal']) {
    await page.locator(`[data-sample="${label}"]`).click();
    await page.locator('.output-panel[data-state="success"] h3').waitFor();
    assert.equal(await page.locator('#status').textContent(), 'Prediction: ' + label);
    assert.equal(await page.locator('[aria-pressed="true"]').getAttribute('data-sample'), label);
    assert.equal(await page.locator('#results progress').count(), 3);
    console.log(label, '→', await page.locator('#status').textContent());
  }
  await page.locator('#file').setInputFiles(fileURLToPath(new URL('../public/samples/plastic.jpg', import.meta.url)));
  await page.locator('#preview[alt="Uploaded item"]').waitFor();
  await page.locator('.output-panel[data-state="success"] h3').waitFor();
  await page.locator('#file').setInputFiles({ name: 'invalid.txt', mimeType: 'text/plain', buffer: Buffer.from('bad input') });
  await page.locator('#status').filter({ hasText: 'Choose a JPG' }).waitFor();
  assert.equal(await page.locator('.output-panel').getAttribute('data-state'), 'error');
  const dropZone = page.locator('label[for="file"]');
  const dataTransfer = await page.evaluateHandle(bytes => {
    const transfer = new DataTransfer();
    transfer.items.add(new File([new Uint8Array(bytes)], 'sample.jpg', { type: 'image/jpeg' }));
    return transfer;
  }, [...await readFile(new URL('../public/samples/plastic.jpg', import.meta.url))]);
  await dropZone.dispatchEvent('dragover', { dataTransfer });
  assert.ok(await dropZone.evaluate(label => label.classList.contains('is-dragging')));
  await dropZone.dispatchEvent('drop', { dataTransfer });
  await page.locator('.output-panel[data-state="success"] h3').waitFor();
  assert.equal(await page.locator('#status').textContent(), 'Prediction: plastic');
  await dataTransfer.dispose();
  const report = await page.request.get(new URL('/project-report.pdf', base).href);
  assert.equal(report.status(), 200);
  await page.setViewportSize({ width: 390, height: 844 });
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
  assert.deepEqual(errors, []);
  console.log('Browser smoke test passed.');
} finally {
  await browser.close();
}
