// Migrated from tests/node_crypto_vectors.js (JR-053).
//
// Every expected value was produced by Python hashlib/hmac AND node:crypto;
// the node:crypto shim must agree with both. Before the fix,
// createHash("md5"/"sha1"/"sha512") all returned SHA-256 and createHmac
// ignored its key entirely.
//
//   ./sofuu test self-tests/crypto_vectors.test.js

import { test, expect } from "sofuu:test";
import crypto from "node:crypto";

test("node:crypto hash and HMAC vectors agree with hashlib and node", () => {
  const hex = (alg, data) => crypto.createHash(alg).update(data).digest("hex");

  expect(hex("md5", "abc")).toBe("900150983cd24fb0d6963f7d28e17f72");
  expect(hex("sha1", "abc")).toBe("a9993e364706816aba3e25717850c26c9cd0d89d");
  expect(hex("sha256", "abc")).toBe("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  expect(hex("sha512", "abc")).toBe(
    "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a" +
    "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
  );

  // Chunked updates must equal one-shot digests.
  expect(crypto.createHash("sha256").update("a").update("b").update("c").digest("hex"))
    .toBe("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  // Keyed HMAC: the key must change the MAC.
  expect(crypto.createHmac("sha256", "secret").update("abc").digest("hex"))
    .toBe("9946dad4e00e913fc8be8e5d3f7e110a4a9e832f83fb09c345285d78638d8a0e");
  expect(crypto.createHmac("sha256", "not-the-key").update("abc").digest("hex"))
    .toBe("89fe310e016c17833ed855c6ed90d415f6c6a5d3c1e9dc54a439541845edfcc9");
  expect(crypto.createHmac("md5", "secret").update("abc").digest("hex"))
    .toBe("d9bf7c3a63eae7031c4e6d7c9b78ba93");

  // Base64 and Buffer outputs keep node's shapes.
  expect(crypto.createHash("sha256").update("abc").digest("base64"))
    .toBe("ungWv48Bz+pBQUDeXa4iI7ADYaOWF3qctBD/YfIAFa0=");
  expect(crypto.createHash("sha256").update("abc").digest().length).toBe(32);

  // An unknown algorithm must throw, not silently return SHA-256.
  expect(() => crypto.createHash("sha3-256").update("abc").digest("hex"))
    .toThrow(/Digest method not supported/);
});
