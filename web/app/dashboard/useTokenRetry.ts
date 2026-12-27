"use client";
import { useCallback } from "react";
import { useAuth } from "@/lib/auth-context";
import { AuthError, ServerUnavailableError } from "@/lib/api";
import { withTimeout } from "@/lib/timeout";

const noSignInService = () => new ServerUnavailableError("The sign-in service is not answering. Check your connection and try again.");
/** A token, or an error in plain words: Firebase's own is "Firebase: Error (auth/network-request-failed)". */
const tokenWithin = (token: Promise<string | null>) =>
  withTimeout(token, 30_000, noSignInService).catch(() => {
    throw noSignInService();
  });

export function useTokenRetry() {
  const { getToken, logout, user } = useAuth();
  return useCallback(
    async <T>(operation: () => Promise<T>): Promise<T> => {
      try {
        if (!(await tokenWithin(getToken()))) throw new AuthError();
        return await operation();
      } catch (e) {
        if (!(e instanceof AuthError)) throw e;
        try {
          if (!(await tokenWithin(getToken(true)))) throw new AuthError();
          return await operation();
        } catch (retry) {
          // Only a signed-in user's rejected token means the session is over; before Firebase has
          // restored the sign-in there is simply no token yet.
          if (retry instanceof AuthError && user) {
            await logout();
            window.location.assign("/login");
          }
          throw retry;
        }
      }
    },
    [getToken, logout, user],
  );
}
