/** Small pure helpers for the dashboard: formatting, chat history, ids. */
import { AuthError, type ChatTurn } from "@/lib/api";
import type { ChatMessage } from "./types";

export function createChatMessageId(prefix: string): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `${prefix}-${crypto.randomUUID()}`;
  }
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}


export function toApiChatHistory(messages: ChatMessage[]): ChatTurn[] {
  return messages
    .filter((message) => !message.isLoading && (message.role === "user" || message.role === "assistant"))
    .map((message) => ({
      role: message.role === "assistant" ? "assistant" : "user",
      content: message.content,
    }));
}




export function relationshipLabel(value: string): string {
  const clean = (value || "").trim();
  if (!clean) return "Family";
  return clean.charAt(0).toUpperCase() + clean.slice(1);
}


/** "study-<uuid>" or "history-<id>": what the assistant answers about. */
export function chatTarget(activeId: string | null): { studyId: string } | { analysisId: number } | null {
  if (activeId?.startsWith("study-")) return { studyId: activeId.slice("study-".length) };
  if (activeId?.startsWith("history-")) {
    const id = Number(activeId.slice("history-".length));
    return Number.isInteger(id) ? { analysisId: id } : null;
  }
  return null;
}



export function splitAssistantResponseForSources(content: string): { body: string; sources: string | null } {
  const normalized = content.replace(/\r\n/g, "\n").trim();
  if (!normalized) {
    return { body: "", sources: null };
  }

  // "Sources:", "**Sources:**", "**Sources**" or a "## Sources" heading, at the start of a line.
  const sourcesHeaderMatch = /^(?:#{1,6}[ \t]*)?(?:\*\*)?Sources(?::\*\*|\*\*:|:|\*\*[ \t]*$|[ \t]*$)/im.exec(normalized);
  if (!sourcesHeaderMatch || sourcesHeaderMatch.index < 0) {
    return { body: normalized, sources: null };
  }

  const body = normalized.slice(0, sourcesHeaderMatch.index).trim();
  const sources = normalized.slice(sourcesHeaderMatch.index).trim();
  return {
    body,
    sources: sources || null,
  };
}

export function buildUserInitials(displayName?: string | null, email?: string | null): string {
  const fallback = (displayName || email || "User").trim();
  if (!fallback) return "U";

  const fromWords = fallback
    .replace(/@.*$/, "")
    .split(/\s+/)
    .filter(Boolean)
    .map((part) => part[0]?.toUpperCase() ?? "")
    .join("");

  const initials = fromWords.slice(0, 2);
  if (initials) {
    return initials;
  }
  return fallback.slice(0, 2).toUpperCase();
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

/** The address of a dashboard view: home, the upload screen, a study's results, or one saved analysis. */
export function dashboardUrl(view: "home" | "analyze" | "result", activeAnalysisId: string | null): string {
  if (view === "analyze") return "/dashboard?view=upload";
  if (view === "result" && activeAnalysisId?.startsWith("study-")) return `/dashboard?study=${activeAnalysisId.slice("study-".length)}`;
  if (view === "result" && activeAnalysisId?.startsWith("history-")) return `/dashboard?analysis=${activeAnalysisId.slice("history-".length)}`;
  return "/dashboard";
}
