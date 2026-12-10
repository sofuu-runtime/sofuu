// Migrated from tests/fs_test.js (async file I/O spec).
//
// The legacy script used a timestamped /tmp path; the migrated spec stays
// inside the worker's temp dir and cleans up in a finally, so a failure
// cannot leave state behind.
//
//   ./sofuu test self-tests/fs.test.js

import { test, expect } from "sofuu:test";

test("async file I/O: write, read, append, exists, readdir, mkdir, rm", async () => {
  const tdir = (globalThis.__sofuuTestTmpDir || ".") + "/fs-" + Date.now();
  const file = tdir + "/data.txt";
  const sub = tdir + "/subdir";
  try {
    await sofuu.fs.mkdir(tdir);
    expect(await sofuu.fs.exists(tdir)).toBe(true);

    await sofuu.fs.writeFile(file, "Hello from Sofuu!\nLine 2\nLine 3");
    expect(await sofuu.fs.readFile(file)).toContain("Hello from Sofuu!");

    await sofuu.fs.appendFile(file, "\nAppended line!");
    expect(await sofuu.fs.readFile(file)).toContain("Appended line!");

    expect(await sofuu.fs.exists(file)).toBe(true);
    expect(await sofuu.fs.exists(tdir + "/definitely_not_here_XYZ.txt")).toBe(false);

    const files = await sofuu.fs.readdir(tdir);
    expect(files.some((f) => f === "data.txt")).toBe(true);

    await sofuu.fs.mkdir(sub);
    expect(await sofuu.fs.exists(sub)).toBe(true);
    await sofuu.fs.rm(sub);
    expect(await sofuu.fs.exists(sub)).toBe(false);
  } finally {
    // rm is file/empty-dir only (no recursive flag): file first, then root.
    if (await sofuu.fs.exists(file)) await sofuu.fs.rm(file);
    if (await sofuu.fs.exists(tdir)) await sofuu.fs.rm(tdir);
  }
  expect(await sofuu.fs.exists(tdir)).toBe(false);
});
