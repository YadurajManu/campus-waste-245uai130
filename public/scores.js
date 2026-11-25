export function rankedScores(logits, labels) {
  const peak = Math.max(...logits);
  const weights = Array.from(logits, logit => Math.exp(logit - peak));
  const total = weights.reduce((sum, value) => sum + value, 0);
  return weights
    .map((weight, index) => ({ label: labels[index], probability: weight / total }))
    .sort((left, right) => right.probability - left.probability);
}
