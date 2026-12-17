export async function GET(request: Request, ctx: any) {
  return Response.json({ id: ctx.params.id, q: new URL(request.url).searchParams.get("q") });
}
