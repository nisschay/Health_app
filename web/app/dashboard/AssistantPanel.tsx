"use client";
import { useEffect, useRef } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Loader2, RotateCcw, Send, TriangleAlert } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "cn";
import { splitAssistantResponseForSources } from "./helpers";
import { useAsk } from "./ask";
import { linkReportDates } from "./reportLinks";

/** Markdown styling for answers: links that work, tables that scroll sideways instead of squashing. */
const answerComponents = {
  a: ({ href = "", ...props }: React.ComponentProps<"a">) =>
    href.startsWith("/") ? (
      <a href={href} className="font-medium text-primary underline underline-offset-2" {...props} />
    ) : (
      <a href={href} target="_blank" rel="noopener noreferrer" className="text-primary underline underline-offset-2" {...props} />
    ),
  table: (props: React.ComponentProps<"table">) => (
    <div className="my-2 max-w-full overflow-x-auto rounded-md border">
      <table className="w-max min-w-full text-left text-xs [overflow-wrap:normal]" {...props} />
    </div>
  ),
  th: (props: React.ComponentProps<"th">) => <th className="max-w-48 min-w-24 border-b bg-muted px-2 py-1.5 align-bottom font-medium" {...props} />,
  td: (props: React.ComponentProps<"td">) => <td className="max-w-48 min-w-24 border-b px-2 py-1.5 align-top" {...props} />,
};

/** The Ask conversation in a side panel. It does not block the page: reading and clicking around stay possible. */
export default function AssistantPanel() {
  const ask = useAsk();
  const { history, busy, focus } = ask;
  const log = useRef<HTMLDivElement>(null);
  const end = useRef<HTMLDivElement>(null);
  // While waiting, keep the "reading" line in view; then open the answer at its first line.
  useEffect(() => {
    if (busy) end.current?.scrollIntoView({ block: "nearest" });
  }, [busy, history]);
  useEffect(() => {
    if (focus) log.current?.querySelector(`[data-turn="${focus.index}"]`)?.scrollIntoView({ block: "start" });
  }, [focus]);
  const title = ask.testName ? `Ask about ${ask.testName}` : `Ask about ${ask.first}'s results`;
  return (
    <Sheet open={ask.open} onOpenChange={ask.setOpen} modal={false}>
      <SheetContent
        overlay={false}
        className="flex h-dvh w-full flex-col gap-0 data-[side=right]:sm:max-w-md"
        // Clicking the page leaves the panel open; Escape or the close button closes it.
        onInteractOutside={(e) => e.preventDefault()}
      >
        <SheetHeader className="border-b">
          <SheetTitle>{title}</SheetTitle>
          <SheetDescription>
            Uses {ask.first}&apos;s reports in {ask.scope}. Answers can be wrong and are not medical advice.
          </SheetDescription>
        </SheetHeader>
        <div ref={log} className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4" role="log" aria-live="polite">
          {!history.length && (
            <div className="grid gap-2">
              {ask.suggestions.map((q) => (
                <Button key={q} variant="outline" className="h-auto justify-start py-2 text-left whitespace-normal" disabled={busy} onClick={() => void ask.send(q)}>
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
                data-turn={i}
                className={cn(
                  "scroll-mt-4 text-sm [overflow-wrap:anywhere]",
                  m.role === "user"
                    ? "ml-auto max-w-[85%] rounded-lg bg-primary px-3 py-2 whitespace-pre-wrap text-primary-foreground"
                    : "rounded-lg border bg-card p-3 leading-relaxed [&_h1]:mt-3 [&_h1]:font-semibold [&_h2]:mt-3 [&_h2]:font-semibold [&_h3]:mt-3 [&_h3]:font-semibold [&_li]:mt-1 [&_ol]:ml-5 [&_ol]:list-decimal [&_p]:mt-2 [&_p:first-child]:mt-0 [&_strong]:font-semibold [&_ul]:ml-5 [&_ul]:list-disc",
                  focus?.index === i && focus.n > 1 && m.role === "assistant" && "ring-2 ring-primary/30",
                )}
              >
                {m.role === "user" ? (
                  m.content
                ) : (
                  <ReactMarkdown remarkPlugins={[remarkGfm]} components={answerComponents}>
                    {linkReportDates(parsed.body, ask.reportLinks)}
                  </ReactMarkdown>
                )}
                {parsed.sources && (
                  <div className="mt-2 border-t pt-2 text-xs text-muted-foreground [&_li]:mt-1 [&_ul]:ml-4 [&_ul]:list-disc">
                    <ReactMarkdown remarkPlugins={[remarkGfm]} components={answerComponents}>
                      {parsed.sources}
                    </ReactMarkdown>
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
          {ask.error && (
            <div role="alert" className="flex items-center justify-between gap-2 rounded-md border border-destructive/30 p-3 text-sm text-destructive">
              {ask.error}
              <Button variant="ghost" size="sm" onClick={() => void ask.send(ask.question)}>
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
            void ask.send(ask.question);
          }}
        >
          <div className="flex items-end gap-2">
            <Textarea
              aria-label="Your question"
              rows={2}
              className="max-h-32 min-h-10 resize-none"
              placeholder="Type your question"
              value={ask.question}
              onChange={(e) => ask.setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  void ask.send(ask.question);
                }
              }}
            />
            <Button size="icon" aria-label="Send" disabled={busy || !ask.question.trim()}>
              <Send />
            </Button>
          </div>
          {history.length > 0 && (
            <Button type="button" variant="ghost" size="sm" className="justify-self-start text-muted-foreground" disabled={busy} onClick={ask.reset}>
              <RotateCcw /> Start a new chat
            </Button>
          )}
        </form>
      </SheetContent>
    </Sheet>
  );
}
