"use client";
import { useState } from "react";
import { MoreHorizontal, Trash2, Pencil } from "lucide-react";
import { deleteStudy, renameStudy } from "@/lib/api";
import { plural } from "@/lib/format";
import { Button } from "@/components/ui/button";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

export default function StudyActions({
  id,
  title,
  count,
  run,
  deleted,
  renamed,
}: {
  id: string;
  title: string;
  count: number;
  run: <T>(f: () => Promise<T>) => Promise<T>;
  deleted: () => Promise<void>;
  renamed: () => Promise<void>;
}) {
  const [dialog, setDialog] = useState<"rename" | "delete" | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [name, setName] = useState(title);
  const open = (d: "rename" | "delete") => {
    setError("");
    setName(title);
    setDialog(d);
  };
  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button variant="ghost" size="icon" aria-label="Study actions">
            <MoreHorizontal />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          <DropdownMenuItem onSelect={() => open("rename")}>
            <Pencil />
            Rename study
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem variant="destructive" onSelect={() => open("delete")}>
            <Trash2 />
            Delete study
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <Dialog open={dialog === "rename"} onOpenChange={(o) => !o && !busy && setDialog(null)}>
        <DialogContent>
          {dialog === "rename" && (
            <form
              className="grid gap-4"
              onSubmit={async (e) => {
                e.preventDefault();
                if (busy) return;
                const next = name.trim();
                if (!next || next === title) return setDialog(null);
                setBusy(true);
                try {
                  await run(() => renameStudy(id, next));
                  await renamed();
                  setDialog(null);
                } catch (err) {
                  setError(err instanceof Error ? err.message : "Could not rename study.");
                } finally {
                  setBusy(false);
                }
              }}
            >
              <DialogHeader>
                <DialogTitle>Rename study</DialogTitle>
                <DialogDescription>A study keeps related reports together, such as one person&apos;s yearly check-ups.</DialogDescription>
              </DialogHeader>
              <div className="grid gap-2">
                <Label htmlFor="study-name">Study name</Label>
                <Input id="study-name" value={name} maxLength={60} autoFocus required onChange={(e) => setName(e.target.value)} />
              </div>
              {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
              <DialogFooter>
                <Button type="button" variant="outline" disabled={busy} onClick={() => setDialog(null)}>
                  Cancel
                </Button>
                <Button type="submit" disabled={busy}>
                  {busy ? "Saving..." : "Save"}
                </Button>
              </DialogFooter>
            </form>
          )}
        </DialogContent>
      </Dialog>
      <AlertDialog open={dialog === "delete"} onOpenChange={(o) => !o && !busy && setDialog(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete {title}?</AlertDialogTitle>
            <AlertDialogDescription>
              This removes this study, its {plural(count, "report")} and all results in those reports. The person and their other
              studies stay. This cannot be undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          {error && (
            <p role="alert" className="text-sm text-destructive">
              {error}
            </p>
          )}
          <AlertDialogFooter>
            <AlertDialogCancel disabled={busy}>Cancel</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={busy}
              onClick={async (e) => {
                e.preventDefault();
                setBusy(true);
                try {
                  await run(() => deleteStudy(id));
                  setDialog(null);
                  await deleted();
                } catch (err) {
                  setError(err instanceof Error ? err.message : "Could not delete the study. Check it is still there before trying again.");
                } finally {
                  setBusy(false);
                }
              }}
            >
              {busy ? "Deleting..." : "Delete study"}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  );
}
