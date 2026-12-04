import { describe, expect, it } from "vitest";
import { DEFAULT_MIMO, pickMimo, pickSourceMac } from "./filters";

describe("pickMimo", () => {
  it("defaults to 2x1 when the capture offers it", () => {
    expect(pickMimo("all", ["1x1", "2x1"], false)).toBe(DEFAULT_MIMO);
    expect(pickMimo("all", ["2x1", "2x2"], false)).toBe(DEFAULT_MIMO);
  });

  it("falls back to all when the capture has no 2x1", () => {
    expect(pickMimo("all", ["1x1", "2x2"], false)).toBe("all");
    expect(pickMimo("all", [], false)).toBe("all");
  });

  it("does not overrule a choice the user made", () => {
    expect(pickMimo("all", ["1x1", "2x1"], true)).toBe("all");
    expect(pickMimo("2x2", ["2x1", "2x2"], true)).toBe("2x2");
  });

  it("drops a user choice the new capture cannot satisfy", () => {
    // Keeping 2x2 here would filter every frame away and draw an empty plot.
    expect(pickMimo("2x2", ["1x1", "2x1"], true)).toBe("all");
  });
});

describe("pickSourceMac", () => {
  const macs = ["aa:bb:cc:dd:ee:ff", "11:22:33:44:55:66"];

  it("defaults to the capture's dominant sender", () => {
    expect(pickSourceMac("all", macs, "11:22:33:44:55:66", false)).toBe("11:22:33:44:55:66");
    // and follows it to the next capture until the user chooses
    expect(pickSourceMac("11:22:33:44:55:66", macs, "aa:bb:cc:dd:ee:ff", false)).toBe("aa:bb:cc:dd:ee:ff");
  });

  it("falls back to all for a capture with no frames", () => {
    expect(pickSourceMac("aa:bb:cc:dd:ee:ff", [], null, false)).toBe("all");
  });

  it("does not overrule a choice the user made", () => {
    expect(pickSourceMac("all", macs, "aa:bb:cc:dd:ee:ff", true)).toBe("all");
    expect(pickSourceMac("11:22:33:44:55:66", macs, "aa:bb:cc:dd:ee:ff", true)).toBe("11:22:33:44:55:66");
  });

  it("drops a user choice the new capture does not contain", () => {
    expect(pickSourceMac("de:ad:be:ef:00:01", macs, "aa:bb:cc:dd:ee:ff", true)).toBe("aa:bb:cc:dd:ee:ff");
  });
});
