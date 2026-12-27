import { redirect } from "next/navigation";

/** The middleware sends "/" on to the dashboard or sign-in before this renders. */
export default function HomePage() {
  redirect("/login");
}
