"use client";
import { useState } from "react";
import { FileText } from "lucide-react";
import type { AnalysisResponse } from "@/lib/api";
import { normalizeStatus } from "@/lib/results";
import { formatDate } from "@/lib/format";
import { parseMedicalDate } from "@/lib/medicalDate";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { SectionHead } from "./ui";

export default function ReportsList({ analysis }: { analysis: AnalysisResponse }) {
  const [all, setAll] = useState(false);
  const files = Array.from(
    new Set([
      ...(analysis.combined_report_file_names ?? []),
      ...analysis.records.map((r) => r.Source_Filename || "Report"),
    ]),
  )
    .map((file) => ({ file, rows: analysis.records.filter((r) => (r.Source_Filename || "Report") === file) }))
    .sort((a, b) => parseMedicalDate(b.rows[0]?.Test_Date) - parseMedicalDate(a.rows[0]?.Test_Date));
  return (
    <section>
      <SectionHead title="Reports" count={files.length}>
        <span className="text-sm text-muted-foreground">Newest first</span>
      </SectionHead>
      <Card className="gap-0 py-0">
        <ul className="divide-y">
          {(all ? files : files.slice(0, 4)).map(({ file, rows }) => {
            const out = rows.filter((r) => ["critical", "high", "low"].includes(normalizeStatus(r.Status))).length;
            return (
              <li key={file} className="flex items-center gap-4 px-4 py-3 md:px-6">
                <span className="flex size-9 shrink-0 items-center justify-center rounded-md bg-muted">
                  <FileText className="size-4 text-muted-foreground" />
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-medium">{rows[0]?.Lab_Name || file}</span>
                  <span className="block truncate text-xs text-muted-foreground" title={file}>
                    {file}
                  </span>
                </span>
                <span className="text-right text-sm">
                  {formatDate(rows[0]?.Test_Date)}
                  <span className="block text-xs text-muted-foreground">
                    {rows.length} results · {out} outside range
                  </span>
                </span>
              </li>
            );
          })}
        </ul>
        {files.length > 4 && (
          <div className="border-t p-2">
            <Button variant="ghost" className="w-full" onClick={() => setAll(!all)}>
              {all ? "Show the latest 4" : `Show all ${files.length} reports`}
            </Button>
          </div>
        )}
      </Card>
    </section>
  );
}
