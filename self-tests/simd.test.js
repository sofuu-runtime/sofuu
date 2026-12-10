// Migrated from tests/simd_test.js (SIMD vector operations).
//
//   ./sofuu test self-tests/simd.test.js

import { test, expect } from "sofuu:test";

function near(a, b, eps = 0.0001) {
  return Math.abs(a - b) < eps;
}

test("SIMD vector kernels", () => {
  const ai = sofuu.ai;

  // dot product
  expect(near(ai.dot(new Float32Array([1, 2, 3, 4]), new Float32Array([4, 3, 2, 1])), 20)).toBe(true);

  // identical vectors -> cosine similarity 1.0
  const x = new Float32Array(128).fill(1.0);
  const y = new Float32Array(128).fill(1.0);
  expect(near(ai.similarity(x, y), 1.0)).toBe(true);

  // orthogonal -> 0.0, opposite -> -1.0
  expect(near(ai.similarity(new Float32Array([1, 0, 0, 0]), new Float32Array([0, 1, 0, 0])), 0.0)).toBe(true);
  expect(near(ai.similarity(new Float32Array([1, 0, 0, 0]), new Float32Array([-1, 0, 0, 0])), -1.0)).toBe(true);

  // L2 distance and self-distance
  expect(near(ai.l2(new Float32Array([0, 0, 0]), new Float32Array([3, 4, 0])), 5.0)).toBe(true);
  const s = new Float32Array([1, 2, 3, 4, 5]);
  expect(near(ai.l2(s, s), 0.0)).toBe(true);

  // large vector (OpenAI embedding size)
  const dim = 1536;
  const va = new Float32Array(dim);
  const vb = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    va[i] = Math.sin(i);
    vb[i] = Math.cos(i);
  }
  const largeSim = ai.similarity(va, vb);
  expect(largeSim >= -1 && largeSim <= 1).toBe(true);

  // plain JS Array fallback
  expect(near(ai.similarity([1, 0, 0], [1, 0, 0]), 1.0)).toBe(true);

  // throughput sanity: 1000 x 1536-dim cosine stays under 1 ms/call
  const RUNS = 1000;
  const t0 = Date.now();
  for (let i = 0; i < RUNS; i++) ai.similarity(va, vb);
  const ms = Date.now() - t0;
  expect(ms).toBeLessThan(RUNS);
});
