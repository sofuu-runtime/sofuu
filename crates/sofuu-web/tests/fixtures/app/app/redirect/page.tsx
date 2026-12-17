import { redirect } from "sofuu/ui";

export default function Go() {
  redirect("/about");
  return <main>unreachable</main>;
}
