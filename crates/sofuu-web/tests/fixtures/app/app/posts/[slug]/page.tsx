export const metadata = { title: "Post" };

export default function Post(props: any) {
  return (
    <main>
      <h1>{`Post: ${props.params.slug}`}</h1>
      <p>{`query: ${props.searchParams.q || "none"}`}</p>
    </main>
  );
}
