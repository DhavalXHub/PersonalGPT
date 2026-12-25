import { describe, expect, it } from "vitest";
import type { Folder } from "../../api/types";
import { folderStatus } from "./folderStatus";

const folder = (extra: Partial<Folder>): Folder => ({
  id: "f",
  path: "D:\\Notes",
  demo: false,
  added: 0,
  scanned: 0,
  state: "ready",
  message: null,
  indexed_files: 0,
  error_files: 0,
  skipped_files: 0,
  passages: 0,
  ...extra,
});

describe("folderStatus", () => {
  it("counts one of each in the singular", () => {
    // Round 5's people pass: a folder of one short note said "1 file, 1 passages".
    expect(folderStatus(folder({ indexed_files: 1, passages: 1 }))).toBe("1 file, 1 passage");
    expect(folderStatus(folder({ indexed_files: 1214, passages: 3 }))).toBe("1,214 files, 3 passages");
  });

  it("shows the state while a folder is not ready", () => {
    expect(folderStatus(folder({ state: "new" }))).toBe("Waiting to be read");
    expect(folderStatus(folder({ state: "error", message: "The folder is no longer there." }))).toBe(
      "The folder is no longer there.",
    );
  });
});
