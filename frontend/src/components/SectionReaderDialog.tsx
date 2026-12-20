import React, { useEffect, useRef } from "react";
import { ChevronLeft, ChevronRight, BookOpen } from "lucide-react";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import type { SectionData } from "@/types";
import { cn } from "@/lib/utils";

interface SectionReaderDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  section: SectionData | null;
  loading: boolean;
  error: string | null;
  highlightChunkIndex: number;
  onNavigateSection: (parvaNumber: number, sectionNumber: number) => void;
}

export const SectionReaderDialog: React.FC<SectionReaderDialogProps> = ({
  open,
  onOpenChange,
  section,
  loading,
  error,
  highlightChunkIndex,
  onNavigateSection,
}) => {
  const highlightRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (open && section && highlightRef.current) {
      const t = setTimeout(() => {
        highlightRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
      }, 120);
      return () => clearTimeout(t);
    }
  }, [open, section, highlightChunkIndex]);

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="flex flex-col">
        <DialogHeader className="pr-12">
          <div className="flex items-center gap-2">
            <BookOpen className="h-3.5 w-3.5 text-primary" />
            <DialogDescription>
              {section
                ? `Parva ${section.parva_number} · ${section.parva_name}`
                : "Kisari Mohan Ganguli Translation"}
            </DialogDescription>
          </div>
          <DialogTitle>
            {loading
              ? "Loading section…"
              : section
                ? section.section_heading || `Section ${section.section_number}`
                : "Section Reader"}
          </DialogTitle>
        </DialogHeader>

        <div className="flex-1 overflow-y-auto px-6 py-5 max-h-[62dvh]">
          {loading && (
            <div className="space-y-3">
              <Skeleton className="h-4 w-full" />
              <Skeleton className="h-4 w-11/12" />
              <Skeleton className="h-4 w-full" />
              <Skeleton className="h-4 w-4/5" />
              <Skeleton className="h-4 w-full" />
            </div>
          )}

          {!loading && error && (
            <div className="rounded-lg border border-primary/30 bg-primary/10 px-4 py-3 text-sm text-primary">
              {error}
            </div>
          )}

          {!loading && !error && section && (
            <div className="space-y-4 font-serif text-[17.5px] leading-[1.82] text-foreground/95">
              {section.chunks.map((c) => {
                const isHighlighted = c.chunk_index === highlightChunkIndex;
                return (
                  <div
                    key={c.chunk_index}
                    ref={isHighlighted ? highlightRef : undefined}
                    className={cn(
                      "rounded-lg px-3.5 py-2.5 transition-colors",
                      isHighlighted
                        ? "border-l-[3px] border-primary bg-primary/10 shadow-sm"
                        : "hover:bg-muted/30"
                    )}
                  >
                    {isHighlighted && (
                      <div className="mb-1 font-mono text-[10px] uppercase tracking-wider text-primary">
                        Retrieved Passage
                      </div>
                    )}
                    {c.text}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {section && !loading && (
          <div className="flex items-center justify-between border-t bg-muted/30 px-6 py-3">
            <Button
              variant="outline"
              size="sm"
              disabled={section.section_number <= 1}
              onClick={() =>
                onNavigateSection(section.parva_number, section.section_number - 1)
              }
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Section {Math.max(1, section.section_number - 1)}
            </Button>
            <span className="font-mono text-xs text-muted-foreground">
              Section {section.section_number}
            </span>
            <Button
              variant="outline"
              size="sm"
              onClick={() =>
                onNavigateSection(section.parva_number, section.section_number + 1)
              }
            >
              Section {section.section_number + 1}
              <ChevronRight className="h-3.5 w-3.5" />
            </Button>
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
};
