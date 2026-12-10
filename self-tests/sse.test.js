// Migrated from tests/sse_test.js (the SSE parser spec).
//
//   ./sofuu test self-tests/sse.test.js

import { test, expect } from "sofuu:test";

test("the SSE parser assembles messages, events and multi-line data", () => {
  expect(typeof sofuu.SSEParser).toBe("function");
  const sse = new sofuu.SSEParser();
  const messages = [];
  sse.onMessage = (evt, data) => {
    messages.push({ event: evt, data: data });
  };

  sse.feed("data: Hello World");
  sse.feed("\n\n");
  sse.feed("data: ChatGPT\n\n");
  sse.feed("event: custom\ndata: line1\ndata: line2\n\n");

  expect(messages.length).toBeGreaterThan(2);
  expect(messages[0].data).toBe("Hello World");
  expect(messages[1].data).toBe("ChatGPT");
  expect(messages[2].event).toBe("custom");
  expect(messages[2].data).toBe("line1\nline2");
});
