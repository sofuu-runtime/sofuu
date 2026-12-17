import { Suspense } from "sofuu/ui";

export const metadata = { title: "Streaming Suspense" };

async function Deferred() {
  await Promise.resolve();
  return <p data-testid="streamed">stream resolved content</p>;
}

export default function StreamingPage() {
  return (
    <main data-testid="stream">
      <h1>Streaming page</h1>
      <Suspense fallback={<p data-testid="fallback">loading boundary</p>}>
        <Deferred />
      </Suspense>
      <p data-testid="after">after boundary</p>
    </main>
  );
}
