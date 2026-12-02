import { describe, expect, it } from "vitest";

import { firstAtOrAfter } from "./rtseries";

describe("firstAtOrAfter", () => {
  it("finds the first value at or after", () => {
    expect(firstAtOrAfter([1, 2, 3], 2)).toBe(1);
    expect(firstAtOrAfter([1, 2, 3], 9)).toBe(3);
    expect(firstAtOrAfter([], 1)).toBe(0);
  });
});
