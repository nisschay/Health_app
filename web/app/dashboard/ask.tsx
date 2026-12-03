"use client";
import dynamic from "next/dynamic";
import { createContext, useContext, useEffect, useRef, useState } from "react";
import { MessageCircle } from "lucide-react";
import { sendChatMessage, type ChatTurn } from "@/lib/api";
import { displayTestName } from "@/lib/format";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { chatTarget, createChatMessageId } from "./helpers";
import type { ReportLink } from "./reportLinks";

// The panel (and its Markdown renderer) loads the first time Ask opens.
const AssistantPanel = dynamic(() => import("./AssistantPanel"));

const same = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase();

function useAskState({
  person,
  scope,
  target,
  test,
  reportLinks,
  run,
}: {
  person: string;
  scope: string;
  target: string;
  test?: string;
  reportLinks: ReportLink[];
  run: <T>(f: () => Promise<T>) => Promise<T>;
}) {
  const [history, setHistory] = useState<ChatTurn[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [open, setOpen] = useState(false);
  // The answer to scroll to: the newest, or an earlier one when its question is asked again.
  const [focus, setFocus] = useState<{ index: number; n: number } | null>(null);
  const session = useRef(createChatMessageId("session"));
  const lock = useRef(false);
  const first = person.split(" ")[0] ?? person;
  const testName = test && displayTestName(test);
  const asked = history.filter((m) => m.role === "user").map((m) => m.content);
  const suggestions = [
    testName ? `What changed in ${testName}?` : "Which results need attention?",
    "What changed since the last report?",
    "What should I ask the doctor?",
  ].filter((s) => !asked.some((q) => same(q, s)));

  async function send(q: string) {
    const to = chatTarget(target);
    if (!q.trim() || !to || lock.current) return;
    setOpen(true);
    setError("");
    // Asked already: show that answer again instead of asking for the same one twice.
    const earlier = history.findIndex((m, i) => m.role === "user" && same(m.content, q) && history[i + 1]?.role === "assistant");
    if (earlier >= 0) {
      setQuestion("");
      setFocus((f) => ({ index: earlier + 1, n: (f?.n ?? 0) + 1 }));
      return;
    }
    lock.current = true;
    setBusy(true);
    setQuestion("");
    const previous = history;
    setHistory([...previous, { role: "user", content: q }]);
    try {
      const r = await run(() => sendChatMessage({ ...to, question: q, history: previous, sessionId: session.current }));
      setHistory([...previous, { role: "user", content: q }, { role: "assistant", content: r.answer }]);
      setFocus((f) => ({ index: previous.length + 1, n: (f?.n ?? 0) + 1 }));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not answer. Please try again.");
      setQuestion(q);
      setHistory(previous);
    } finally {
      setBusy(false);
      lock.current = false;
    }
  }

  function reset() {
    setHistory([]);
    setError("");
    setQuestion("");
    setFocus(null);
    session.current = createChatMessageId("session");
  }

  return { history, question, setQuestion, busy, error, open, setOpen, focus, first, testName, scope, suggestions, reportLinks, send, reset };
}

export type Ask = ReturnType<typeof useAskState>;
const AskContext = createContext<Ask | null>(null);

export function useAsk() {
  const ask = useContext(AskContext);
  if (!ask) throw new Error("useAsk must be used inside AskProvider");
  return ask;
}

/**
 * Holds one conversation for a study while the person moves between its results, reports and tests,
 * and shows it in a side panel that leaves the page usable.
 */
export function AskProvider({ children, ...props }: Parameters<typeof useAskState>[0] & { children: React.ReactNode }) {
  const ask = useAskState(props);
  const [loaded, setLoaded] = useState(false);
  useEffect(() => {
    if (ask.open) setLoaded(true);
    // Wide screens move the page aside instead of covering it (see globals.css).
    document.documentElement.toggleAttribute("data-ask-open", ask.open);
    return () => document.documentElement.removeAttribute("data-ask-open");
  }, [ask.open]);
  return (
    <AskContext.Provider value={ask}>
      {children}
      {loaded && <AssistantPanel />}
    </AskContext.Provider>
  );
}

/** The prompt on the page: opens the panel, with suggested questions not asked yet. */
export function AskPrompt() {
  const ask = useAsk();
  return (
    <Card>
      <CardContent className="grid gap-3">
        <button
          type="button"
          aria-expanded={ask.open}
          onClick={() => ask.setOpen(true)}
          className="flex h-11 items-center gap-2 rounded-md border border-input bg-muted/40 px-3 text-left text-sm text-muted-foreground transition-colors hover:bg-muted"
        >
          <MessageCircle className="size-4" aria-hidden="true" />
          {ask.testName ? `Ask about ${ask.testName}` : `Ask about ${ask.first}'s results`}
        </button>
        {ask.suggestions.length > 0 && (
          <div className="hidden flex-wrap gap-2 sm:flex">
            {ask.suggestions.map((q) => (
              <Button key={q} variant="outline" size="sm" className="rounded-full" disabled={ask.busy} onClick={() => void ask.send(q)}>
                {q}
              </Button>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
