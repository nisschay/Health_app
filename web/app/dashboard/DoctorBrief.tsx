"use client";
import { useMemo, useState } from "react";
import { ClipboardCopy, FileDown } from "lucide-react";
import { doctorList, orderForAttention, type TestSummary } from "@/lib/results";
import { displayTestName, formatDate } from "@/lib/format";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";

/** Starting questions from the flags. The reader edits them; nothing here is advice. */
function suggestedQuestions(tests: TestSummary[]) {
  return orderForAttention(tests.filter((t) => t.needsAttention))
    .slice(0, 5)
    .map((t) => {
      const name = displayTestName(t.name);
      if (t.latest.status === "critical") return `The lab marked ${name} critical. Does it need action now?`;
      if (t.firstTimeOut) return `${name} is outside the lab's range for the first time. Should it be retested?`;
      if (t.verdict === "worse") return `${name} moved further from the range. What could cause this?`;
      if (t.streak >= 3) return `${name} has been outside the range in ${t.streak} reports. Is it being followed up?`;
      return `${name} is outside the lab's range. Does it matter in this case?`;
    });
}

/** A one-page summary to review before sharing: what the lab flagged, with dates, and the questions to ask. */
export default function DoctorBrief({
  open,
  onOpenChange,
  person,
  studyTitle,
  tests,
  latestDate,
  exporting,
  onPdf,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  person: string;
  studyTitle: string;
  tests: TestSummary[];
  latestDate: string | null | undefined;
  exporting: boolean;
  onPdf: () => void;
}) {
  const flagged = useMemo(() => doctorList(tests), [tests]);
  const [questions, setQuestions] = useState(() => suggestedQuestions(tests).join("\n"));
  const [copied, setCopied] = useState("");
  const text = [
    `${person} · ${studyTitle} · latest report ${formatDate(latestDate)}`,
    "",
    "What the lab flagged:",
    ...(flagged.length ? flagged.map((f) => `- ${f}`) : ["- Nothing new or worse to point out."]),
    "",
    "Questions:",
    ...questions
      .split("\n")
      .map((q) => q.trim())
      .filter(Boolean)
      .map((q) => `- ${q}`),
  ].join("\n");
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[90dvh] overflow-y-auto sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>Doctor brief</DialogTitle>
          <DialogDescription>
            Check it before you share it. Values and dates come from {person.split(" ")[0]}&apos;s reports; the
            questions are only a starting point.
          </DialogDescription>
        </DialogHeader>
        <section className="grid gap-2">
          <h3 className="text-sm font-medium">What the lab flagged</h3>
          {flagged.length ? (
            <ul className="grid list-disc gap-1.5 pl-5 text-sm">
              {flagged.map((f) => (
                <li key={f}>{f}</li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-muted-foreground">
              Nothing is critical, new or getting worse. Every flagged result is still listed on the results page.
            </p>
          )}
        </section>
        <div className="grid gap-2">
          <Label htmlFor="brief-questions">Questions to ask (one per line)</Label>
          <Textarea id="brief-questions" rows={5} value={questions} onChange={(e) => setQuestions(e.target.value)} />
        </div>
        <p className="text-xs text-muted-foreground" role="status">
          {copied}
        </p>
        <DialogFooter className="gap-2">
          <Button
            variant="outline"
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(text);
                setCopied("Copied. Paste it into a message or note.");
              } catch {
                setCopied("Could not copy. Select the text above instead.");
              }
            }}
          >
            <ClipboardCopy /> Copy brief
          </Button>
          <Button onClick={onPdf} disabled={exporting}>
            <FileDown /> {exporting ? "Preparing..." : "Download full PDF"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
