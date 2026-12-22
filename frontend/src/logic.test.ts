import { test, expect } from "vitest";
import { confirm } from "./logic";
test("un pic isolé ne confirme pas une alerte", () =>
  expect(confirm([0.1, 0.9, 0.1], 0.5).alert).toBe(false));
test("deux scores au seuil confirment à la huitième observation", () =>
  expect(confirm([0.5, 0.5], 0.5).first).toBe(7));
test("le score extrait est le maximum des minima successifs", () =>
  expect(confirm([0.2, 0.8, 0.6, 0.3], 0.5).score).toBe(0.6));
