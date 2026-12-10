// Migrated from the hermetic half of tests/test_extractor_e2e.js (Phase 2).
//
// Sections 1-2 (heuristic pre-filter, JSON sanitation/parser) need no model,
// so they run here. Section 3 drives live inference against a hardcoded local
// GGUF and brain ingestion; it stays in the legacy corpus because a committed
// test must not depend on one machine's weights path.
//
//   ./sofuu test self-tests/extractor.test.js

import { test, expect } from "sofuu:test";

test("the fact extractor pre-filters and parses model JSON", () => {
  // 1. Heuristic pre-filtering.
  expect(sofuu.extractor.shouldExtract("How does quicksort work in computer science?")).toBe(false);
  expect(sofuu.extractor.shouldExtract("Can you write a poem about trees?")).toBe(false);
  expect(sofuu.extractor.shouldExtract("I am a senior backend engineer and I write all my code in Rust.")).toBe(true);
  expect(sofuu.extractor.shouldExtract("Actually, I just relocated from Seattle to Tokyo.")).toBe(true);

  // 2. JSON sanitation and contradiction detection: the placeholder is
  // dropped, and the UPDATE keeps the fact it supersedes.
  const rawJson = "```json\n[\n  {\"action\": \"UPDATE\", \"fact\": \"User lives in Tokyo\", \"supersedes\": \"User lives in Seattle\"},\n  {\"action\": \"ADD\", \"fact\": \"User writes Rust microservices\"},\n  {\"action\": \"ADD\", \"fact\": \"<placeholder code>\"}\n]\n```";
  const parsed = sofuu.extractor.parseFactsJson(rawJson);
  expect(parsed.length).toBe(2);
  expect(parsed[0].action).toBe("UPDATE");
  expect(parsed[0].fact).toBe("User lives in Tokyo");
  expect(parsed[0].supersedes).toBe("User lives in Seattle");
  expect(parsed[1].action).toBe("ADD");
  expect(parsed[1].fact).toBe("User writes Rust microservices");
});
