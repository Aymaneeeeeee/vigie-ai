export function confirm(scores: number[], threshold: number) {
  let first: number | null = null;
  let score = 0;
  for (let i = 1; i < scores.length; i++) {
    const p = Math.min(scores[i - 1], scores[i]);
    score = Math.max(score, p);
    if (first === null && p >= threshold) first = i + 6;
  }
  return { score, first, alert: first !== null };
}
