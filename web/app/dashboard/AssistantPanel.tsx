"use client";
import { useState, useRef, useEffect } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { sendChatMessage, type ChatTurn } from "@/lib/api";
import { chatTarget, createChatMessageId, splitAssistantResponseForSources } from "./helpers";
import { Loader2, MessageCircle, RotateCcw, Send, TriangleAlert } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

/** "Ask about these results": a prompt on the page that opens a chat panel from the side. */
export default function AssistantPanel({
  person,
  target,
  test,
  run,
}: {
  person: string;
  target: string;
  test?: string;
  run: <T>(f: () => Promise<T>) => Promise<T>;
}) {
  const [history, setHistory] = useState<ChatTurn[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [open, setOpen] = useState(false);
  const session = useRef(createChatMessageId("session"));
  const lock = useRef(false);
  const end = useRef<HTMLDivElement>(null);
  const first = person.split(" ")[0];
  const suggestions = [
    test ? `What changed in ${test}?` : "Which results need attention?",
    "What changed since the last report?",
    "What should I ask the doctor?",
  ];
  useEffect(() => {
    end.current?.scrollIntoView({ block: "nearest" });
  }, [history, busy]);
  async function send(q: string) {
    const to = chatTarget(target);
    if (!q.trim() || !to || lock.current) return;
    lock.current = true;
    setOpen(true);
    setBusy(true);
    setError("");
    setQuestion("");
    const previous = history;
    setHistory([...previous, { role: "user", content: q }]);
    try {
      const r = await run(() => sendChatMessage({ ...to, question: q, history: previous, sessionId: session.current }));
      setHistory([...previous, { role: "user", content: q }, { role: "assistant", content: r.answer }]);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not answer. Please try again.");
      setQuestion(q);
      setHistory(previous);
    } finally {
      setBusy(false);
      lock.current = false;
    }
  }
  return (
    <>
      <Card>
        <CardContent className="grid gap-3">
          <button
            onClick={() => setOpen(true)}
            className="flex h-10 items-center gap-2 rounded-md border bg-muted/40 px-3 text-left text-sm text-muted-foreground transition-colors hover:bg-muted"
          >
            <MessageCircle className="size-4" />
            {test ? `Ask about ${test}` : `Ask about ${first}'s results`}
          </button>
          <div className="flex flex-wrap gap-2">
            {suggestions.map((q) => (
              <Button key={q} variant="outline" size="sm" className="rounded-full" onClick={() => void send(q)}>
                {q}
              </Button>
            ))}
          </div>
        </CardContent>
      </Card>
      <Sheet open={open} onOpenChange={setOpen}>
        <SheetContent className="flex w-full flex-col gap-0 sm:max-w-md">
          <SheetHeader className="border-b">
            <SheetTitle>Ask about {first}&apos;s results</SheetTitle>
            <SheetDescription>Answers use only these reports and can be wrong. Not medical advice.</SheetDescription>
          </SheetHeader>
          <div className="flex-1 space-y-4 overflow-y-auto p-4" role="log" aria-live="polite">
            {!history.length && (
              <div className="grid gap-2">
                {suggestions.map((q) => (
                  <Button key={q} variant="outline" className="h-auto justify-start py-2 text-left whitespace-normal" disabled={busy} onClick={() => void send(q)}>
                    {q}
                  </Button>
                ))}
              </div>
            )}
            {history.map((m, i) => {
              const match = m.role === "assistant" ? /\n*_*Not found in your results:([\s\S]*)/i.exec(m.content) : null;
              const parsed = splitAssistantResponseForSources(match ? m.content.slice(0, match.index) : m.content);
              return (
                <div
                  key={i}
                  className={cn(
                    "max-w-[90%] rounded-lg px-3 py-2 text-sm [&_li]:ml-4 [&_ol]:list-decimal [&_p+p]:mt-2 [&_ul]:list-disc",
                    m.role === "user" ? "ml-auto bg-primary text-primary-foreground" : "bg-muted",
                  )}
                >
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>{parsed.body}</ReactMarkdown>
                  {parsed.sources && (
                    <div className="mt-2 border-t pt-2 text-xs text-muted-foreground">
                      <ReactMarkdown>{parsed.sources}</ReactMarkdown>
                    </div>
                  )}
                  {match && (
                    <div className="mt-2 flex gap-2 rounded-md border border-amber-200 bg-amber-50 p-2 text-amber-900 dark:border-amber-900 dark:bg-amber-950 dark:text-amber-200">
                      <TriangleAlert className="size-4 shrink-0" />
                      <div>
                        <strong>Check these numbers</strong>
                        <p>{match[1]?.replace(/_$/, "").trim()}</p>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
            {busy && (
              <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
                <Loader2 className="size-4 animate-spin" /> Reading your question...
              </p>
            )}
            {error && (
              <div role="alert" className="flex items-center justify-between gap-2 rounded-md border border-destructive/30 p-3 text-sm text-destructive">
                {error}
                <Button variant="ghost" size="sm" onClick={() => void send(question)}>
                  Try again
                </Button>
              </div>
            )}
            <div ref={end} />
          </div>
          <form
            className="grid gap-2 border-t p-4"
            onSubmit={(e) => {
              e.preventDefault();
              void send(question);
            }}
          >
            <div className="flex items-end gap-2">
              <Textarea
                aria-label="Your question"
                rows={2}
                className="max-h-32 min-h-10 resize-none"
                placeholder="Type your question"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void send(question);
                  }
                }}
              />
              <Button size="icon" aria-label="Send" disabled={busy || !question.trim()}>
                <Send />
              </Button>
            </div>
            {history.length > 0 && (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                className="justify-self-start text-muted-foreground"
                disabled={busy}
                onClick={() => {
                  setHistory([]);
                  setError("");
                  session.current = createChatMessageId("session");
                }}
              >
                <RotateCcw /> Clear conversation
              </Button>
            )}
          </form>
        </SheetContent>
      </Sheet>
    </>
  );
}
