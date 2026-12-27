"use client";
import { useEffect, useState } from "react";
import {
  fetchProfiles,
  fetchStudiesForProfile,
  createProfile,
  createStudy,
  type ProfileItem,
  type StudySummary,
} from "@/lib/api";
import type { UploadJobState } from "./useUploadJob";
import { formatFileSize, relationshipLabel } from "./helpers";
import { displayStudyName, plural } from "@/lib/format";
import { Check, FileText, Loader2, Upload, X } from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Field } from "@/components/ui/field";
import { NativeSelect } from "@/components/ui/native-select";
import { cn } from "cn";

function Choice({ selected, onClick, children, dashed = false }: { selected?: boolean; onClick: () => void; children: React.ReactNode; dashed?: boolean }) {
  return (
    <button
      type="button"
      aria-pressed={selected}
      onClick={onClick}
      className={cn(
        "flex min-h-14 flex-col items-start justify-center rounded-lg border px-4 py-2 text-left text-sm transition-colors outline-none hover:bg-muted/50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary",
        selected ? "border-primary bg-accent text-accent-foreground hover:bg-accent" : dashed && "border-dashed text-muted-foreground",
      )}
    >
      {children}
    </button>
  );
}

function Step({ n, title, description, children }: { n: number; title: string; description?: string; children: React.ReactNode }) {
  return (
    <section className="grid gap-4 border-t p-6 first:border-t-0 md:grid-cols-[2rem_1fr]">
      <span className="hidden size-7 items-center justify-center rounded-full bg-muted text-sm font-medium md:flex">{n}</span>
      <div className="grid gap-4">
        <div>
          <h2 className="font-semibold">{title}</h2>
          {description && <p className="text-sm text-muted-foreground">{description}</p>}
        </div>
        {children}
      </div>
    </section>
  );
}

function skipReason(s: string) {
  if (/No extractable text/i.test(s))
    return "No readable text. It looks like a photo or scan. Try the PDF the lab emailed you.";
  if (/Rate limit reached/i.test(s))
    return "Our reading service has reached its limit for today. Try this file again tomorrow.";
  if (/not a lab report|zero results/i.test(s))
    return "This does not look like a lab report, so nothing was read from it.";
  return s;
}
export default function UploadScreen({
  params,
  upload,
  run,
  reload,
}: {
  params: URLSearchParams;
  upload: UploadJobState;
  run: <T>(f: () => Promise<T>) => Promise<T>;
  reload: () => void;
}) {
  const [profiles, setProfiles] = useState<ProfileItem[]>([]);
  const [person, setPerson] = useState(params.get("profile") || "");
  const [studies, setStudies] = useState<StudySummary[]>([]);
  // Whose studies are in `studies`. Until it matches `person`, no study can be chosen or uploaded to.
  const [studiesFor, setStudiesFor] = useState("");
  // With both the person and the study given in the link, steps 1 and 2 fold into one line with a Change button.
  const [editing, setEditing] = useState(!(params.get("profile") && params.get("study")));
  const [study, setStudy] = useState(params.get("study") || "");
  const [newPerson, setNewPerson] = useState(params.has("newPerson"));
  const [name, setName] = useState("");
  const [relation, setRelation] = useState("father");
  const [other, setOther] = useState("");
  // "self" is reserved for the account's own profile.
  const customRelation = other.trim().toLowerCase() === "self" ? "" : other.trim();
  const [dob, setDob] = useState("");
  const [studyName, setStudyName] = useState("");
  const [description, setDescription] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [uploadMode, setUploadMode] = useState<"new" | "append">("new");
  const [existingDataFile, setExistingDataFile] = useState<File | null>(null);
  const [consent, setConsent] = useState(false);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  // The people or their studies did not load: the form cannot be filled in until they do.
  const [loadFailed, setLoadFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const couldNotLoad = (e: Error) => {
    setError(e.message);
    setLoadFailed(true);
  };
  useEffect(() => {
    void run(fetchProfiles)
      .then((p) => {
        setProfiles(p);
        if (p.length === 1 && !params.has("newPerson")) setPerson(p[0]!.id);
      })
      .catch(couldNotLoad);
  }, [run, params, attempt]);
  useEffect(() => {
    if (!person) return;
    let active = true;
    void run(() => fetchStudiesForProfile(person))
      .then((s) => {
        if (!active) return;
        setStudies(s);
        setStudiesFor(person);
        setStudy(
          s.some((x) => x.id === params.get("study"))
            ? params.get("study")!
            : s.length === 1
              ? s[0]!.id
              : "",
        );
      })
      .catch((e) => active && couldNotLoad(e));
    return () => {
      active = false;
    };
  }, [person, run, params, attempt]);
  const selected = profiles.find((p) => p.id === person);
  const studiesReady = !!person && studiesFor === person;
  useEffect(() => {
    if (studiesReady && !editing && !studies.some((x) => x.id === study)) setEditing(true);
  }, [studiesReady, editing, studies, study]);
  function choosePerson(id: string) {
    setNewPerson(false);
    if (id === person) return;
    setPerson(id);
    setStudies([]);
    setStudiesFor("");
    setStudy("");
    setStudyName("");
  }
  const suggested = `${selected?.full_name.split(" ")[0] || "My"}'s reports ${new Date().getFullYear()}`;
  function addFiles(incoming: File[]) {
    const next = [...files];
    const errors: string[] = [];
    for (const f of incoming) {
      if (!/\.pdf$/i.test(f.name)) {
        errors.push(`${f.name} is not a PDF, so it was left out.`);
        continue;
      }
      const limit =
        f.size > 10 * 1024 * 1024
          ? "is larger than 10 MB"
          : next.length >= 20
            ? "would make more than 20 files"
            : next.reduce((n, x) => n + x.size, 0) + f.size > 25 * 1024 * 1024
              ? "would take the total over 25 MB"
              : "";
      if (limit) {
        errors.push(`${f.name} ${limit}, so it was left out.`);
        continue;
      }
      if (next.some((x) => x.name === f.name)) {
        errors.push(`${f.name} is already in the list.`);
        continue;
      }
      next.push(f);
    }
    setFiles(next);
    setError(errors.join(" "));
  }
  async function submit() {
    if (pending || upload.busy || missing) return;
    // The study must belong to the person on screen; never upload into a study left over from another person.
    if (study && !(studiesReady && studies.some((x) => x.id === study))) {
      setError("Choose the study again: the list changed.");
      setStudy("");
      return;
    }
    setPending(true);
    setError("");
    try {
      let id = study;
      if (!id) {
        const s = await run(() =>
          createStudy({
            profile_id: person,
            name: studyName.trim() || suggested,
            description,
          }),
        );
        id = s.id;
        setStudy(id);
        setStudies((prev) => [...prev, s]);
      }
      await upload.start(
        files,
        id,
        uploadMode === "append" ? existingDataFile : null,
      );
      reload();
    } catch (e) {
      setError(
        e instanceof Error ? e.message : "Could not create study. Try again.",
      );
    } finally {
      setPending(false);
    }
  }
  const missing = !person
    ? "Choose who these reports are for"
    : newPerson
      ? "Finish adding the new person first"
      : !studiesReady
        ? "Loading this person's studies..."
        : !files.length && !(uploadMode === "append" && existingDataFile)
      ? "Choose at least one PDF or spreadsheet"
      : !consent
        ? "Confirm that you have permission to upload these reports"
        : "";
  const j = upload.job;
  const finished = j?.status === "done";
  const steps: Record<string, string> = {
    queued: "Waiting",
    extracting: "Reading the report",
    parsing: "Sorting results",
    done: "Done",
    failed: "Skipped",
  };
  return (
    <div className="mx-auto grid max-w-3xl gap-6">
      <div>
        <h1 className="text-3xl font-semibold tracking-tight">
          {finished
            ? (() => {
                const all = Object.values(j.progress.files);
                const added = all.filter((f) => f.step === "done").length;
                const skipped = all.filter((f) => f.step === "failed").length;
                return `${plural(added, "report")} added${skipped ? ` · ${skipped} skipped` : ""}`;
              })()
            : upload.busy
              ? `Reading ${plural(j?.progress.total ?? files.length, "report")}`
              : upload.error
                ? "We could not read these reports"
                : "Add reports"}
        </h1>
        {selected && (
          <p className="mt-1 text-muted-foreground">
            For {selected.full_name}
            {study && ` · ${studies.find((s) => s.id === study)?.name || "your study"}`}
          </p>
        )}
      </div>
      {(error || upload.error) && (
        <Alert variant="destructive">
          <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
            {error || upload.error}
            {loadFailed && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  setError("");
                  setLoadFailed(false);
                  setAttempt((n) => n + 1);
                }}
              >
                Try again
              </Button>
            )}
          </AlertDescription>
        </Alert>
      )}
      {upload.busy || finished ? (
        <Card>
          <p className="sr-only" role="status">
            {finished ? "Finished reading the reports." : `${j?.progress.processed ?? 0} of ${j?.progress.total ?? files.length} reports read.`}
          </p>
          {!finished && (
            <CardHeader>
              <CardTitle>
                {j?.progress.processed ?? 0} of {j?.progress.total ?? files.length} finished
              </CardTitle>
              <CardDescription>
                {j?.progress.eta_seconds != null
                  ? j.progress.eta_seconds < 60
                    ? "Less than a minute left."
                    : `About ${Math.ceil(j.progress.eta_seconds / 60)} minutes left.`
                  : j
                    ? "Starting..."
                    : "Uploading your files. Keep this page open until they are sent."}{" "}
                {j && "Your files are with us now: you can close this page or lock your phone, and the results will be saved to your account."}
              </CardDescription>
              <progress className="mt-2 h-2 w-full accent-primary" max={j?.progress.total || files.length || 1} value={j?.progress.processed ?? 0} />
            </CardHeader>
          )}
          <CardContent>
            <ul className="divide-y rounded-lg border">
              {Object.entries(
                j?.progress.files ?? Object.fromEntries(files.map((f) => [f.name, { step: "queued", percent: 0 }])),
              ).map(([file, f]) => (
                <li className="flex items-center gap-3 px-4 py-3" key={file}>
                  <FileText className="size-4 shrink-0 text-muted-foreground" />
                  <div className="min-w-0 flex-1">
                    <span className="block truncate text-sm font-medium" title={file}>
                      {file}
                    </span>
                    {"error" in f && typeof f.error === "string" && f.error && (
                      <p className="text-xs text-destructive">{skipReason(f.error)}</p>
                    )}
                  </div>
                  <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
                    {f.step === "done" ? (
                      <Check className="size-3.5 text-emerald-600" />
                    ) : f.step !== "failed" ? (
                      <Loader2 className="size-3.5 animate-spin" />
                    ) : null}
                    {!j ? "Uploading" : steps[f.step]}
                  </span>
                </li>
              ))}
            </ul>
            {!!j?.progress.warnings?.length && (
              <div className="mt-4 grid gap-1 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-200">
                <h2 className="font-medium">Check these</h2>
                {j.progress.warnings.map((w) => (
                  <p key={w}>{skipReason(w)}</p>
                ))}
              </div>
            )}
            {!!j?.progress.notes?.length && (
              <div className="mt-4 grid gap-1 text-sm">
                <h2 className="font-medium">Notes about these reports</h2>
                {j.progress.notes.map((n) => (
                  <p key={n} className="text-muted-foreground">{n}</p>
                ))}
              </div>
            )}
          </CardContent>
          {finished && (
            <CardFooter className="gap-2">
              <Button asChild>
                <a href={j.study_id ? `?study=${j.study_id}` : `?analysis=${j.analysis_id}`}>See the results</a>
              </Button>
              <Button
                variant="outline"
                onClick={() => {
                  upload.clear();
                  setFiles([]);
                  setExistingDataFile(null);
                  setUploadMode("new");
                  setConsent(false);
                }}
              >
                Add other files
              </Button>
            </CardFooter>
          )}
        </Card>
      ) : (
        <Card className="gap-0 py-0">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void submit();
            }}
          >
            {!editing && studiesReady && selected ? (
              <section className="flex flex-wrap items-center justify-between gap-3 p-6">
                <div className="min-w-0">
                  <p className="text-sm text-muted-foreground">Adding to</p>
                  <p className="font-medium">
                    {selected.full_name} · {displayStudyName(studies.find((x) => x.id === study)?.name ?? "a new study")}
                  </p>
                </div>
                <Button type="button" variant="outline" size="sm" onClick={() => setEditing(true)}>
                  Change
                </Button>
              </section>
            ) : (
            <>
            <Step n={1} title="Who are these reports for?">
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                {profiles.map((p) => (
                  <Choice
                    key={p.id}
                    selected={person === p.id}
                    onClick={() => choosePerson(p.id)}
                  >
                    <span className="font-medium">{p.full_name}</span>
                    <span className="text-xs text-muted-foreground capitalize">{p.relationship === "self" ? "You" : p.relationship}</span>
                  </Choice>
                ))}
                <Choice
                  dashed
                  selected={newPerson}
                  onClick={() => {
                    setNewPerson(true);
                    setPerson("");
                    setStudies([]);
                    setStudiesFor("");
                    setStudy("");
                  }}
                >
                  + Someone new
                </Choice>
              </div>
              {newPerson && (
                <div className="grid max-w-sm gap-4 pt-2">
                  <Field label="Full name" htmlFor="person-name">
                    <Input id="person-name" value={name} onChange={(e) => setName(e.target.value)} />
                  </Field>
                  <Field label="Relationship" htmlFor="person-relation">
                    <NativeSelect id="person-relation" value={relation} onChange={(e) => setRelation(e.target.value)}>
                      {["father", "mother", "spouse", "son", "daughter", "brother", "sister", "grandparent", "friend", "other"].map((r) => (
                        <option key={r} value={r}>
                          {r === "other" ? "Other (type it)" : relationshipLabel(r)}
                        </option>
                      ))}
                    </NativeSelect>
                  </Field>
                  {relation === "other" && (
                    <Field label="What are they to you?" htmlFor="person-other">
                      <Input
                        id="person-other"
                        autoFocus
                        maxLength={64}
                        placeholder="For example, father-in-law"
                        value={other}
                        onChange={(e) => setOther(e.target.value)}
                      />
                    </Field>
                  )}
                  <Field label="Date of birth (optional)" htmlFor="person-dob">
                    <Input id="person-dob" type="date" value={dob} onChange={(e) => setDob(e.target.value)} />
                  </Field>
                  <div className="flex gap-2 pt-1">
                    <Button
                      type="button"
                      disabled={!name.trim() || pending || (relation === "other" && !customRelation)}
                      onClick={async () => {
                        setPending(true);
                        try {
                          const p = await run(() =>
                            createProfile({
                              full_name: name.trim(),
                              relationship: relation === "other" ? customRelation : relation,
                              date_of_birth: dob || null,
                            }),
                          );
                          setProfiles((prev) => [...prev, p]);
                          choosePerson(p.id);
                          reload();
                        } catch (e) {
                          setError(e instanceof Error ? e.message : "Could not add person.");
                        } finally {
                          setPending(false);
                        }
                      }}
                    >
                      Add person
                    </Button>
                    <Button variant="ghost" type="button" onClick={() => setNewPerson(false)}>
                      Cancel
                    </Button>
                  </div>
                </div>
              )}
            </Step>
            <Step
              n={2}
              title="Which study do they belong to?"
              description="A study keeps related reports together, so each test can be compared over time."
            >
              {!person ? (
                <p className="text-sm text-muted-foreground">Choose a person first.</p>
              ) : !studiesReady ? (
                <p className="text-sm text-muted-foreground">Loading {selected?.full_name.split(" ")[0]}&apos;s studies...</p>
              ) : (
                <>
                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                    {studies.map((s) => (
                      <Choice key={s.id} selected={study === s.id} onClick={() => setStudy(s.id)}>
                        <span className="font-medium">{displayStudyName(s.name)}</span>
                        <span className="text-xs text-muted-foreground">{plural(s.report_count, "report")}</span>
                      </Choice>
                    ))}
                    <Choice dashed={!!studies.length} selected={!study} onClick={() => setStudy("")}>
                      + New study
                    </Choice>
                  </div>
                  {!study && (
                    <div className="grid max-w-sm gap-4 pt-2">
                      <Field label="Study name" htmlFor="study-name">
                        <Input
                          id="study-name"
                          maxLength={60}
                          required
                          value={studyName || suggested}
                          onChange={(e) => setStudyName(e.target.value)}
                        />
                      </Field>
                      <Field label="Note (optional)" htmlFor="study-note">
                        <Textarea id="study-note" maxLength={200} value={description} onChange={(e) => setDescription(e.target.value)} />
                      </Field>
                    </div>
                  )}
                </>
              )}
            </Step>
            </>
            )}
            <Step n={editing ? 3 : 1} title="Choose the PDF files" description="Up to 20 files · 10 MB each · 25 MB in total">
              <label
                className="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-lg border-2 border-dashed p-8 text-center transition-colors hover:bg-muted/40 focus-within:ring-2 focus-within:ring-ring"
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  addFiles(Array.from(e.dataTransfer.files));
                }}
              >
                <span className="flex size-10 items-center justify-center rounded-full bg-muted">
                  <Upload className="size-5 text-muted-foreground" />
                </span>
                <span className="font-medium">Drop PDF reports here, or choose files</span>
                <span className="text-xs text-muted-foreground">
                  The PDF itself is not kept. The results, file name and lab details are saved to your account.
                </span>
                <input
                  className="sr-only"
                  type="file"
                  accept="application/pdf,.pdf"
                  multiple
                  onChange={(e) => {
                    addFiles(Array.from(e.target.files ?? []));
                    e.target.value = "";
                  }}
                />
              </label>
              {(files.length > 0 || existingDataFile) && (
                <ul className="divide-y rounded-lg border">
                  {existingDataFile && (
                    <li className="flex items-center gap-3 px-4 py-2">
                      <FileText className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                      <span className="min-w-0 flex-1 truncate text-sm">
                        {existingDataFile.name} <span className="text-muted-foreground">· spreadsheet</span>
                      </span>
                      <Button
                        variant="ghost"
                        size="icon-sm"
                        type="button"
                        aria-label={`Remove ${existingDataFile.name}`}
                        onClick={() => {
                          setExistingDataFile(null);
                          setUploadMode("new");
                        }}
                      >
                        <X />
                      </Button>
                    </li>
                  )}
                  {files.map((f) => (
                    <li className="flex items-center gap-3 px-4 py-2" key={f.name}>
                      <FileText className="size-4 shrink-0 text-muted-foreground" />
                      <span className="min-w-0 flex-1 truncate text-sm">{f.name}</span>
                      <span className="text-xs text-muted-foreground">{formatFileSize(f.size)}</span>
                      <Button
                        variant="ghost"
                        size="icon-sm"
                        type="button"
                        aria-label={`Remove ${f.name}`}
                        onClick={() => setFiles(files.filter((x) => x !== f))}
                      >
                        <X />
                      </Button>
                    </li>
                  ))}
                </ul>
              )}
              <Collapsible defaultOpen={!!existingDataFile}>
                <CollapsibleTrigger asChild>
                  <Button variant="link" type="button" className="h-auto px-0 text-muted-foreground">
                    Already have a spreadsheet of results? Add it
                  </Button>
                </CollapsibleTrigger>
                <CollapsibleContent className="mt-2 grid gap-2">
                  <Label htmlFor="sheet">Excel or CSV results</Label>
                  <Input
                    id="sheet"
                    type="file"
                    accept=".xlsx,.csv"
                    onChange={(e) => {
                      // The spreadsheet itself decides the mode, so closing this section cannot drop it silently.
                      const sheet = e.target.files?.[0] ?? null;
                      setExistingDataFile(sheet);
                      setUploadMode(sheet ? "append" : "new");
                    }}
                  />
                  <p className="text-xs text-muted-foreground">
                    One row per test, with a Test_Name column and one column of results per report, headed by its date
                    (12-01-2024). Test_Category, Unit and Reference_Ranges columns are optional.
                  </p>
                </CollapsibleContent>
              </Collapsible>
              <div className="flex items-start gap-3 rounded-lg border p-4">
                <input type="checkbox" id="consent" checked={consent} onChange={(e) => setConsent(e.target.checked)} className="mt-0.5 size-4 accent-primary" />
                <div className="grid gap-1">
                  <Label htmlFor="consent" className="text-sm leading-relaxed">
                    I have permission to upload these reports
                  </Label>
                  <p className="text-xs leading-relaxed text-muted-foreground">
                    Their text is sent to an AI service (Groq or Google Gemini) to be read. The results are not medical
                    advice.{" "}
                    <a className="underline underline-offset-4" href="/privacy" target="_blank" rel="noreferrer">
                      How your data is handled (opens in a new tab)
                    </a>
                  </p>
                </div>
              </div>
              <div className="grid gap-2">
                <Button size="lg" className="w-full" disabled={!!missing || pending}>
                  {pending
                    ? "Preparing..."
                    : files.length
                      ? `Read ${files.length} ${files.length === 1 ? "report" : "reports"}${existingDataFile ? " and 1 spreadsheet" : ""}`
                      : existingDataFile
                        ? "Read spreadsheet results"
                        : "Read reports"}
                </Button>
                {missing && <p className="text-center text-xs text-muted-foreground">{missing}</p>}
              </div>
            </Step>
          </form>
        </Card>
      )}
    </div>
  );
}
