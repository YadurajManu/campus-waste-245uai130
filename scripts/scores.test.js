import test from 'node:test';
import assert from 'node:assert/strict';
import { rankedScores } from '../public/scores.js';

test('converts extreme logits into finite probabilities in descending order', () => {
  const ranked = rankedScores(new Float32Array([998, 1000, 999]), ['glass', 'metal', 'paper']);
  assert.deepEqual(ranked.map(score => score.label), ['metal', 'paper', 'glass']);
  assert.ok(ranked.every(score => Number.isFinite(score.probability)));
  assert.ok(Math.abs(ranked.reduce((sum, score) => sum + score.probability, 0) - 1) < 1e-9);
});
