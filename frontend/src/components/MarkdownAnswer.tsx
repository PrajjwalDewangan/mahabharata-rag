import React from "react";
import { Badge } from "@/components/ui/badge";

interface MarkdownAnswerProps {
  text: string;
  onCitationClick: (parvaName: string, sectionNumber: number) => void;
}

function renderInline(
  line: string,
  onCitationClick: (parvaName: string, sectionNumber: number) => void
): React.ReactNode[] {
  // Tokenize citations ([Parva, Section X] or 【Parva, Section X】), **bold**, and *italic*
  const tokenRegex =
    /(?:\[|【)([^\]】]{3,85})(?:\]|】)|\*\*(.+?)\*\*|\*(.+?)\*/g;

  const nodes: React.ReactNode[] = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let keyIdx = 0;

  while ((match = tokenRegex.exec(line)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(line.slice(lastIndex, match.index));
    }

    if (match[1] !== undefined) {
      const inner = match[1].trim();
      const secMatch = inner.match(/^(.+?),\s*Section\s+(\d+)/i);
      if (secMatch) {
        const parva = secMatch[1].trim();
        const sec = parseInt(secMatch[2], 10);
        nodes.push(
          <Badge
            key={`cit-${keyIdx++}`}
            variant="citation"
            className="mx-0.5 align-baseline"
            title={`Read ${parva}, Section ${sec}`}
            onClick={() => onCitationClick(parva, sec)}
          >
            {parva}, Sec {sec}
          </Badge>
        );
      } else {
        nodes.push(
          <Badge key={`cit-${keyIdx++}`} variant="citation" className="mx-0.5 align-baseline">
            {inner}
          </Badge>
        );
      }
    } else if (match[2] !== undefined) {
      nodes.push(
        <strong key={`b-${keyIdx++}`} className="font-semibold text-foreground">
          {match[2]}
        </strong>
      );
    } else if (match[3] !== undefined) {
      nodes.push(
        <em key={`i-${keyIdx++}`} className="italic">
          {match[3]}
        </em>
      );
    }

    lastIndex = tokenRegex.lastIndex;
  }

  if (lastIndex < line.length) {
    nodes.push(line.slice(lastIndex));
  }

  return nodes;
}

export const MarkdownAnswer: React.FC<MarkdownAnswerProps> = ({
  text,
  onCitationClick,
}) => {
  if (!text) return null;

  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const blocks: React.ReactNode[] = [];
  let listType: "ul" | "ol" | null = null;
  let listItems: React.ReactNode[] = [];

  const flushList = (key: string) => {
    if (!listType || listItems.length === 0) return;
    if (listType === "ul") {
      blocks.push(
        <ul key={key} className="my-2.5 ml-5 list-disc space-y-1.5 marker:text-primary/70">
          {listItems}
        </ul>
      );
    } else {
      blocks.push(
        <ol key={key} className="my-2.5 ml-5 list-decimal space-y-1.5 marker:text-primary/80">
          {listItems}
        </ol>
      );
    }
    listType = null;
    listItems = [];
  };

  lines.forEach((rawLine, idx) => {
    const line = rawLine.trim();
    if (!line) {
      flushList(`list-${idx}`);
      return;
    }

    const ulMatch = line.match(/^[-•*]\s+(.+)$/);
    const olMatch = line.match(/^\d+\.\s+(.+)$/);
    const bqMatch = line.match(/^>\s*(.+)$/);
    const hMatch = line.match(/^#{1,3}\s+(.+)$/);

    if (ulMatch) {
      if (listType === "ol") flushList(`list-${idx}`);
      listType = "ul";
      listItems.push(<li key={`li-${idx}`}>{renderInline(ulMatch[1], onCitationClick)}</li>);
    } else if (olMatch) {
      if (listType === "ul") flushList(`list-${idx}`);
      listType = "ol";
      listItems.push(<li key={`li-${idx}`}>{renderInline(olMatch[1], onCitationClick)}</li>);
    } else if (bqMatch) {
      flushList(`list-${idx}`);
      blocks.push(
        <blockquote
          key={`bq-${idx}`}
          className="my-3 border-l-2 border-primary/60 bg-muted/40 py-2 pl-4 pr-3 font-serif italic text-muted-foreground rounded-r-md"
        >
          {renderInline(bqMatch[1], onCitationClick)}
        </blockquote>
      );
    } else if (hMatch) {
      flushList(`list-${idx}`);
      blocks.push(
        <h4 key={`h-${idx}`} className="mt-3 mb-1.5 font-serif text-lg font-semibold text-foreground">
          {renderInline(hMatch[1], onCitationClick)}
        </h4>
      );
    } else {
      flushList(`list-${idx}`);
      blocks.push(
        <p key={`p-${idx}`} className="mb-2.5 last:mb-0">
          {renderInline(line, onCitationClick)}
        </p>
      );
    }
  });

  flushList("list-end");

  return (
    <div className="font-serif text-[17.5px] leading-[1.75] text-foreground/95">
      {blocks}
    </div>
  );
};
