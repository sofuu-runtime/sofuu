export async function GET(request: Request) {
  const url = new URL(request.url);
  return Response.json({ ok: true, hello: "world", path: url.pathname });
}

export async function POST(request: Request) {
  const body = await request.json();
  return Response.json({ ok: true, echo: body }, { status: 201 });
}
