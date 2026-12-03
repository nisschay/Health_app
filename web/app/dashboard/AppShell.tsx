"use client";
import {
  ChevronsUpDown,
  House,
  LogOut,
  Plus,
  Settings,
  ShieldCheck,
  Upload,
  UserPlus,
} from "lucide-react";
import type { DashboardSummary } from "@/lib/api";
import Brand from "../Brand";
import { buildUserInitials, relationshipLabel } from "./helpers";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Separator } from "@/components/ui/separator";
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupAction,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarProvider,
  SidebarRail,
  SidebarTrigger,
} from "@/components/ui/sidebar";

/** The app frame: a sidebar with the people you look after, and a header for the current page. */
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
  const study = params.get("study");
  const view = params.get("view");
  const home = !study && !view && !params.get("analysis");
  return (
    <SidebarProvider>
      <Sidebar>
        <SidebarHeader>
          <SidebarMenu>
            <SidebarMenuItem>
              <SidebarMenuButton size="lg" asChild>
                <a href="/dashboard">
                  <Brand />
                </a>
              </SidebarMenuButton>
            </SidebarMenuItem>
          </SidebarMenu>
        </SidebarHeader>
        <SidebarContent>
          <SidebarGroup>
            <SidebarGroupContent>
              <SidebarMenu>
                <SidebarMenuItem>
                  <SidebarMenuButton asChild isActive={home}>
                    <a href="/dashboard">
                      <House />
                      <span>Home</span>
                    </a>
                  </SidebarMenuButton>
                </SidebarMenuItem>
                <SidebarMenuItem>
                  <SidebarMenuButton asChild isActive={view === "upload"}>
                    <a href="/dashboard?view=upload">
                      <Upload />
                      <span>Add reports</span>
                    </a>
                  </SidebarMenuButton>
                </SidebarMenuItem>
              </SidebarMenu>
            </SidebarGroupContent>
          </SidebarGroup>
          <SidebarGroup>
            <SidebarGroupLabel>People</SidebarGroupLabel>
            <SidebarGroupAction asChild title="Add someone">
              <a href="/dashboard?view=upload&newPerson=1">
                <Plus />
                <span className="sr-only">Add someone</span>
              </a>
            </SidebarGroupAction>
            <SidebarGroupContent>
              <SidebarMenu>
                {summary?.profiles.map((p) => {
                  const first = p.studies.find((s) => s.report_count > 0) ?? p.studies[0];
                  const href = first
                    ? `/dashboard?study=${first.id}`
                    : `/dashboard?view=upload&profile=${p.profile_id}`;
                  return (
                    <SidebarMenuItem key={p.profile_id}>
                      <SidebarMenuButton
                        asChild
                        size="lg"
                        isActive={p.studies.some((s) => s.id === study)}
                      >
                        <a href={href}>
                          <Avatar className="size-7">
                            <AvatarFallback className="text-xs">
                              {buildUserInitials(p.full_name)}
                            </AvatarFallback>
                          </Avatar>
                          <span className="grid leading-tight">
                            <span className="truncate font-medium">{p.full_name}</span>
                            <span className="truncate text-xs text-muted-foreground">
                              {p.relationship === "self"
                                ? "You"
                                : relationshipLabel(p.relationship)}
                            </span>
                          </span>
                        </a>
                      </SidebarMenuButton>
                    </SidebarMenuItem>
                  );
                })}
                <SidebarMenuItem>
                  <SidebarMenuButton asChild className="text-muted-foreground">
                    <a href="/dashboard?view=upload&newPerson=1">
                      <UserPlus />
                      <span>Add someone</span>
                    </a>
                  </SidebarMenuButton>
                </SidebarMenuItem>
              </SidebarMenu>
            </SidebarGroupContent>
          </SidebarGroup>
        </SidebarContent>
        <SidebarFooter>
          <SidebarMenu>
            <SidebarMenuItem>
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <SidebarMenuButton size="lg">
                    <Avatar className="size-8">
                      <AvatarFallback>{buildUserInitials(name, email)}</AvatarFallback>
                    </Avatar>
                    <span className="grid flex-1 text-left leading-tight">
                      <span className="truncate font-medium">{name}</span>
                      <span className="truncate text-xs text-muted-foreground">{email}</span>
                    </span>
                    <ChevronsUpDown className="ml-auto" />
                  </SidebarMenuButton>
                </DropdownMenuTrigger>
                <DropdownMenuContent side="top" align="start" className="w-56">
                  <DropdownMenuLabel className="font-normal">
                    <div className="font-medium">{name}</div>
                    <div className="truncate text-xs text-muted-foreground">{email}</div>
                  </DropdownMenuLabel>
                  <DropdownMenuSeparator />
                  <DropdownMenuItem asChild>
                    <a href="/dashboard?view=account">
                      <Settings />
                      Account and data
                    </a>
                  </DropdownMenuItem>
                  <DropdownMenuItem asChild>
                    <a href="/privacy">
                      <ShieldCheck />
                      Privacy
                    </a>
                  </DropdownMenuItem>
                  <DropdownMenuSeparator />
                  <DropdownMenuItem onSelect={logout}>
                    <LogOut />
                    Sign out
                  </DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
            </SidebarMenuItem>
          </SidebarMenu>
        </SidebarFooter>
        <SidebarRail />
      </Sidebar>
      <SidebarInset>
        <header className="sticky top-0 z-10 flex h-14 shrink-0 items-center gap-2 border-b bg-background/95 px-4 backdrop-blur supports-[backdrop-filter]:bg-background/80">
          <SidebarTrigger className="-ml-1" />
          <Separator orientation="vertical" className="mr-1 data-[orientation=vertical]:h-4" />
          <div className="min-w-0 flex-1 truncate text-sm">{title}</div>
          {actions && <div className="flex items-center gap-2">{actions}</div>}
        </header>
        <div className="mx-auto w-full max-w-6xl flex-1 p-4 md:p-8">{children}</div>
      </SidebarInset>
    </SidebarProvider>
  );
}
