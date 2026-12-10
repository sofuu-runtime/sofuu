// Migrated from tests/tools_edit_literal_test.js (js-6, AUDIT-2026-09-07).
//
// edit_file single-match mode must splice new_string LITERALLY: the old
// implementation ran text.replace(oldS, newS), which interpreted the four
// two-char dollar sequences in new_string as replacement patterns and
// silently corrupted the file.
//
// The legacy driver ran from a scratch cwd with bare filenames; this spec
// uses absolute paths inside the worker's temp dir and cleans up its own files.
//
//   ./sofuu test self-tests/edit_literal.test.js

import { test, expect } from "sofuu:test";

test("edit_file splices new_string literally", async () => {
  // edit_file is jailed to the project cwd, so the scratch dir lives under
  // the runtime's own ignored state dir and is removed in the finally.
  const dir = ".sofuu/self-test-edit-" + Date.now();
  await sofuu.fs.mkdir(dir);
  const ef = sofuu.tools.TOOLS.edit_file.execute;
  // The dollar sign is built at runtime so the replacement-pattern
  // sequences never appear in this source file.
  const D = String.fromCharCode(36);
  const f1 = dir + "/edit_literal_1.txt";
  const f2 = dir + "/edit_literal_2.txt";
  const f3 = dir + "/edit_literal_3.txt";
  const f4 = dir + "/edit_literal_4.txt";

  try {
    // (1) Single match, ALL four dollar sequences in new_string.
    await sofuu.fs.writeFile(f1, "AA-BB-CC\n");
    const pat = D + "&" + " " + D + D + " " + D + "`" + " " + D + "'";
    const r1 = await ef({ path: f1, old_string: "BB", new_string: "[" + pat + "]" });
    expect(await sofuu.fs.readFile(f1, "utf8")).toBe("AA-[" + pat + "]-CC\n");
    expect(String(r1).indexOf("1 replacement") >= 0).toBe(true);

    // (2) The right-context sequence alone.
    await sofuu.fs.writeFile(f2, "one two three\n");
    await ef({ path: f2, old_string: "two", new_string: D + "'" });
    expect(await sofuu.fs.readFile(f2, "utf8")).toBe("one " + D + "' three\n");

    // (3) replace_all stays literal too.
    await sofuu.fs.writeFile(f3, "x y x y\n");
    const r3 = await ef({ path: f3, old_string: "y", new_string: "y " + D + D, replace_all: true });
    expect(await sofuu.fs.readFile(f3, "utf8")).toBe("x y " + D + D + " x y " + D + D + "\n");
    expect(String(r3).indexOf("2 replacements") >= 0).toBe(true);

    // (4) A plain edit still works.
    await sofuu.fs.writeFile(f4, "hello world\n");
    await ef({ path: f4, old_string: "world", new_string: "there" });
    expect(await sofuu.fs.readFile(f4, "utf8")).toBe("hello there\n");

    // (5) Zero matches still throw.
    let threw = false;
    try {
      await ef({ path: f4, old_string: "no-such-text-here", new_string: "x" });
    } catch (e) {
      threw = true;
    }
    expect(threw).toBe(true);
  } finally {
    for (const f of [f1, f2, f3, f4]) {
      try {
        await sofuu.fs.rm(f);
      } catch (e) {
        /* best-effort cleanup: the assertions already decided the verdict */
      }
    }
    try {
      await sofuu.fs.rm(dir);
    } catch (e) {
      /* best-effort cleanup: the assertions already decided the verdict */
    }
  }
});
