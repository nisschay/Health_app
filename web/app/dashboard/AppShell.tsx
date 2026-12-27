"use client";
import { useEffect, useState } from "react";
import { ChevronsUpDown, House, LogOut, Menu, Settings, ShieldCheck, Upload, UserPlus } from "lucide-react";
import type { DashboardSummary } from "@/lib/api";
import { cn } from "cn";
import Brand from "../Brand";
import { buildUserInitials, relationshipLabel } from "./helpers";
import { useMode } from "./mode";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet";

export function Initials({ name, className }: { name: string; className?: string }) {
  return (
    <span
      aria-hidden="true"
      className={cn("flex size-8 shrink-0 items-center justify-center rounded-full bg-muted text-xs font-medium", className)}
    >
      {buildUserInitials(name)}
    </span>
  );
}

function NavLink({ href, active, children }: { href: string; active?: boolean; children: React.ReactNode }) {
  return (
    <a
      href={href}
      aria-current={active ? "page" : undefined}
      className={cn(
        "flex min-h-10 items-center gap-2.5 rounded-md px-2.5 text-sm text-foreground hover:bg-muted [&_svg]:size-4",
        active && "bg-accent font-medium text-accent-foreground hover:bg-accent",
      )}
    >
      {children}
    </a>
  );
}

/** Home, Add reports, and the people you look after, each opening their results. */
function Nav({ summary, params }: { summary: DashboardSummary | null; params: URLSearchParams }) {
  const { path } = useMode();
  const study = params.get("study");
  const view = params.get("view");
  return (
    <nav aria-label="Main" className="grid gap-1 px-3 py-2">
      <NavLink href={path} active={!study && !view && !params.get("analysis")}>
        <House /> Home
      </NavLink>
      <NavLink href={`${path}?view=upload`} active={view === "upload"}>
        <Upload /> Add reports
      </NavLink>
      <p className="mt-5 mb-1 px-2.5 text-xs font-semibold text-muted-foreground">People</p>
      {summary?.profiles.map((p) => {
        const withReports = p.studies.filter((s) => s.report_count > 0);
        const href =
          withReports.length === 1
            ? `${path}?study=${withReports[0]!.id}`
            : withReports.length
              ? `${path}#person-${p.profile_id}`
              : `${path}?view=upload&profile=${p.profile_id}`;
        return (
          <NavLink key={p.profile_id} href={href} active={p.studies.some((s) => s.id === study)}>
            <Initials name={p.full_name} className="size-7" />
            <span className="grid min-w-0 leading-tight">
              <span className="truncate">{p.full_name}</span>
              <span className="truncate text-xs text-muted-foreground">
                {p.relationship === "self" ? "You" : relationshipLabel(p.relationship)}
              </span>
            </span>
          </NavLink>
        );
      })}
      <NavLink href={`${path}?view=upload&newPerson=1`}>
        <UserPlus /> <span className="text-muted-foreground">Add someone</span>
      </NavLink>
    </nav>
  );
}

function AccountMenu({ name, email, logout }: { name: string; email: string; logout: () => void }) {
  const { path } = useMode();
  return (
    <DropdownMenu>
      <DropdownMenuTrigger className="flex w-full items-center gap-2 rounded-md p-2 text-left text-sm hover:bg-muted">
        <Initials name={name || email} />
        <span className="grid min-w-0 flex-1 leading-tight">
          <span className="truncate font-medium">{name}</span>
          <span className="truncate text-xs text-muted-foreground">{email}</span>
        </span>
        <ChevronsUpDown className="size-4 text-muted-foreground" />
      </DropdownMenuTrigger>
      <DropdownMenuContent side="top" align="start" className="w-56">
        <DropdownMenuLabel className="truncate font-normal text-muted-foreground">{email}</DropdownMenuLabel>
        <DropdownMenuSeparator />
        <DropdownMenuItem asChild>
          <a href={`${path}?view=account`}>
            <Settings /> Account and data
          </a>
        </DropdownMenuItem>
        <DropdownMenuItem asChild>
          <a href="/privacy">
            <ShieldCheck /> Privacy
          </a>
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuItem onSelect={logout}>
          <LogOut /> Sign out
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

/** The app frame: a sidebar on wide screens (a drawer on phones) and a header for the current page. */
export default function AppShell({
  name,
  email,
  summary,
  params,
  title,
  actions,
  logout,
  children,
}: {
  name: string;
  email: string;
  summary: DashboardSummary | null;
  params: URLSearchParams;
  title: React.ReactNode;
  actions?: React.ReactNode;
  logout: () => void;
  children: React.ReactNode;
}) {
  const { path, demo } = useMode();
  const [drawer, setDrawer] = useState(false);
  const page = params.toString();
  useEffect(() => setDrawer(false), [page]);
  const sidebar = (
    <div className="flex h-full flex-col">
      <a href={path} className="px-5 py-5">
        <Brand />
      </a>
      <div className="flex-1 overflow-y-auto">
        <Nav summary={summary} params={params} />
      </div>
      <div className="border-t p-2">
        {demo ? (
          <div className="grid gap-2 p-1">
            <Button asChild>
              <a href="/login?mode=register">Create a free account</a>
            </Button>
            <Button variant="ghost" asChild>
              <a href="/login">Sign in</a>
            </Button>
          </div>
        ) : (
          <AccountMenu name={name} email={email} logout={logout} />
        )}
      </div>
    </div>
  );
  return (
    <div className="flex min-h-svh">
      <a
        href="#main-content"
        className="sr-only z-50 rounded-md bg-background px-3 py-2 text-sm shadow focus:not-sr-only focus:fixed focus:top-2 focus:left-2"
      >
        Skip to content
      </a>
      <aside className="sticky top-0 hidden h-svh w-56 shrink-0 border-r bg-card md:block">{sidebar}</aside>
      <Sheet open={drawer} onOpenChange={setDrawer}>
        <SheetContent side="left" className="w-72 p-0">
          <SheetTitle className="sr-only">Menu</SheetTitle>
          {sidebar}
        </SheetContent>
      </Sheet>
      <div data-slot="app-content" className="flex min-w-0 flex-1 flex-col transition-[margin] duration-200">
        <div className="sticky top-0 z-10">
        {demo && (
          <p className="flex min-h-9 flex-wrap items-center justify-center gap-x-2 bg-primary px-4 py-1.5 text-center text-xs text-primary-foreground sm:text-sm">
            <span>Demo: these people and results are made up.</span>
            <a className="font-medium underline underline-offset-4" href="/login?mode=register">
              Use your own reports
            </a>
          </p>
        )}
        <header className="flex h-14 items-center gap-2 border-b bg-card/95 px-4 backdrop-blur md:px-8">
          <Button variant="ghost" size="icon" className="-ml-2 md:hidden" aria-label="Open menu" onClick={() => setDrawer(true)}>
            <Menu />
          </Button>
          <div className="min-w-0 flex-1 truncate text-sm">{title}</div>
          {actions && <div className="flex items-center gap-2">{actions}</div>}
        </header>
        </div>
        <main id="main-content" className="mx-auto w-full max-w-6xl flex-1 p-4 md:p-8">
          {children}
        </main>
      </div>
    </div>
  );
}
