import { AuthProvider } from "@/lib/AuthProvider";
import BackendWakeupOverlay from "./BackendWakeupOverlay";

/** Firebase and the server check, for the pages that need them. The demo and the privacy page load neither. */
export default function SignInProviders({ children }: { children: React.ReactNode }) {
  return (
    <>
      <AuthProvider>{children}</AuthProvider>
      <BackendWakeupOverlay />
    </>
  );
}
