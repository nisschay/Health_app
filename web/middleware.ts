import { NextResponse } from "next/server";
import type { NextRequest } from "next/server";

// Presence hint only, and forgeable by design. It decides whether to render
// or redirect; the backend rejects any request without a valid Firebase token.
const AUTH_PRESENCE_COOKIE = "mra_auth";
const PROTECTED_PREFIXES = ["/dashboard"];

function isProtectedPath(pathname: string): boolean {
  return PROTECTED_PREFIXES.some(
    (prefix) => pathname === prefix || pathname.startsWith(`${prefix}/`),
  );
}

export function middleware(request: NextRequest) {
  const { pathname } = request.nextUrl;

  if (pathname.startsWith("/api")) {
    return NextResponse.next();
  }

  const hasAuthCookie = Boolean(request.cookies.get(AUTH_PRESENCE_COOKIE)?.value);

  // Decided here, so opening the site never waits for Firebase, which can take many seconds on a phone.
  if (pathname === "/") {
    return NextResponse.redirect(new URL(hasAuthCookie ? "/dashboard" : "/login", request.url));
  }

  if (isProtectedPath(pathname) && !hasAuthCookie) {
    const loginUrl = new URL("/login", request.url);
    loginUrl.searchParams.set("next", pathname + request.nextUrl.search);
    return NextResponse.redirect(loginUrl);
  }

  if (pathname === "/login" && hasAuthCookie) {
    return NextResponse.redirect(new URL("/dashboard", request.url));
  }

  return NextResponse.next();
}

export const config = {
  matcher: ["/((?!_next/static|_next/image|favicon.ico).*)"],
};
