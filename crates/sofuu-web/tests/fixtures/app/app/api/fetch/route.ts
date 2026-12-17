export async function GET(request: Request) {
  const url = new URL(request.url);
  const target = url.searchParams.get("u");
  if (!target) return Response.json({ ok: false, error: "missing u" }, { status: 400 });
  const res = await fetch(target);
  const text = await res.text();
  return Response.json({ ok: true, status: res.status, text });
}
