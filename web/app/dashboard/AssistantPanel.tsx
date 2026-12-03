"use client";
import { useState, useRef, useEffect } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { sendChatMessage, type ChatTurn } from "@/lib/api";
import { displayTestName } from "@/lib/format";
import { chatTarget, createChatMessageId, splitAssistantResponseForSources } from "./helpers";
import { Loader2, MessageCircle, RotateCcw, Send, TriangleAlert } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

/** "Ask about these results": a prompt on the page that opens a chat panel from the side. */
/** Markdown styling for answers: clear headings and lists, tables that scroll sideways instead of squashing. */
const answerComponents = {
  table: (props: React.ComponentProps<"table">) => (
    <div className="my-2 max-w-full overflow-x-auto rounded-md border">
      <table className="w-max min-w-full text-left text-xs [overflow-wrap:normal]" {...props} />
    </div>
  ),
  th: (props: React.ComponentProps<"th">) => <th className="max-w-48 min-w-24 border-b bg-muted px-2 py-1.5 align-bottom font-medium" {...props} />,
  td: (props: React.ComponentProps<"td">) => <td className="max-w-48 min-w-24 border-b px-2 py-1.5 align-top" {...props} />,
};

export default function AssistantPanel({
  person,
  scope,
  target,
  test,
  run,
}: {
  person: string;
  scope: string;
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
  const lastAnswer = useRef<HTMLDivElement>(null);
  const end = useRef<HTMLDivElement>(null);
  const first = person.split(" ")[0];
  const testName = test && displayTestName(test);
  const suggestions = [
    testName ? `What changed in ${testName}?` : "Which results need attention?",
    "What changed since the last report?",
    "What should I ask the doctor?",
  ];
  // A new answer opens at its first line, not its last; while waiting, keep the "reading" line in view.
  useEffect(() => {
    if (busy) end.current?.scrollIntoView({ block: "nearest" });
    else lastAnswer.current?.scrollIntoView({ block: "start" });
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
    <Sheet open={open} onOpenChange={setOpen}>
      <Card>
        <CardContent className="grid gap-3">
          <SheetTrigger asChild>
            <button className="flex h-11 items-center gap-2 rounded-md border border-input bg-muted/40 px-3 text-left text-sm text-muted-foreground transition-colors hover:bg-muted">
              <MessageCircle className="size-4" aria-hidden="true" />
              {testName ? `Ask about ${testName}` : `Ask about ${first}'s results`}
            </button>
          </SheetTrigger>
          <div className="hidden flex-wrap gap-2 sm:flex">
            {suggestions.map((q) => (
              <Button key={q} variant="outline" size="sm" className="rounded-full" disabled={busy} onClick={() => void send(q)}>
                {q}
              </Button>
            ))}
          </div>
        </CardContent>
      </Card>
        <SheetContent className="flex h-dvh w-full flex-col gap-0 sm:max-w-lg">
          <SheetHeader className="border-b">
            <SheetTitle>{testName ? `Ask about ${testName}` : `Ask about ${first}'s results`}</SheetTitle>
            <SheetDescription>
              Uses {first}&apos;s reports in {scope}. Answers can be wrong and are not medical advice.
            </SheetDescription>
          </SheetHeader>
          <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4" role="log" aria-live="polite">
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
                  ref={m.role === "assistant" && i === history.length - 1 ? lastAnswer : undefined}
                  className={cn(
                    "scroll-mt-4 text-sm [overflow-wrap:anywhere]",
                    m.role === "user"
                      ? "ml-auto max-w-[85%] rounded-lg bg-primary px-3 py-2 whitespace-pre-wrap text-primary-foreground"
                      : "rounded-lg border bg-card p-3 leading-relaxed [&_h1]:mt-3 [&_h1]:font-semibold [&_h2]:mt-3 [&_h2]:font-semibold [&_h3]:mt-3 [&_h3]:font-semibold [&_li]:mt-1 [&_ol]:ml-5 [&_ol]:list-decimal [&_p]:mt-2 [&_p:first-child]:mt-0 [&_strong]:font-semibold [&_ul]:ml-5 [&_ul]:list-disc",
                  )}
                >
                  {m.role === "user" ? (
                    m.content
                  ) : (
                    <ReactMarkdown remarkPlugins={[remarkGfm]} components={answerComponents}>
                      {parsed.body}
                    </ReactMarkdown>
                  )}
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
                  if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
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
                  setQuestion("");
                  session.current = createChatMessageId("session");
                }}
              >
                <RotateCcw /> Start a new chat
              </Button>
            )}
          </form>
        </SheetContent>
    </Sheet>
  );
}
