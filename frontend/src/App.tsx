import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  BookOpen,
  Check,
  Copy,
  Filter,
  Moon,
  PanelRightClose,
  PanelRightOpen,
  RotateCcw,
  ScrollText,
  Sparkles,
  Sun,
  X,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { MarkdownAnswer } from "@/components/MarkdownAnswer";
import { SectionReaderDialog } from "@/components/SectionReaderDialog";
import type { ChatTurn, HealthInfo, ParvaInfo, SectionData, SourceItem } from "@/types";
import { cn } from "@/lib/utils";

const STORAGE_KEY = "mahabharata_rag_v3_turns";
const THEME_KEY = "mahabharata_rag_theme";

const STARTERS = [
  {
    title: "Karna's allegiance & final battle",
    query: "Who was Karna, and why did he fight for the Kauravas?",
    tag: "Karna Parva",
  },
  {
    title: "The fateful dice match",
    query: "What happened at the dice game in the Sabha Parva?",
    tag: "Sabha Parva",
  },
  {
    title: "The fall of Bhishma",
    query: "How did Bhishma fall on the battlefield of Kurukshetra?",
    tag: "Bhishma Parva",
  },
  {
    title: "Structure of the epic",
    query: "List all 18 Parvas of the Mahabharata.",
    tag: "All 18 Parvas",
  },
];

export default function App() {
  const [dark, setDark] = useState<boolean>(() => {
    if (typeof window === "undefined") return false;
    return localStorage.getItem(THEME_KEY) === "dark";
  });

  const [turns, setTurns] = useState<ChatTurn[]>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  });

  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [streamStatus, setStreamStatus] = useState<string>("");
  const [parvas, setParvas] = useState<ParvaInfo[]>([]);
  const [parvaFilter, setParvaFilter] = useState<string>("ALL");
  const [health, setHealth] = useState<HealthInfo | null>(null);

  const [activeTurnId, setActiveTurnId] = useState<string | null>(null);
  const [sourcesOpen, setSourcesOpen] = useState<boolean>(true);
  const [mobileSourcesOpen, setMobileSourcesOpen] = useState<boolean>(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  // Full Section Reader Dialog state
  const [readerOpen, setReaderOpen] = useState(false);
  const [readerLoading, setReaderLoading] = useState(false);
  const [readerError, setReaderError] = useState<string | null>(null);
  const [readerSection, setReaderSection] = useState<SectionData | null>(null);
  const [readerHighlight, setReaderHighlight] = useState<number>(-1);

  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  // Sync theme
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem(THEME_KEY, dark ? "dark" : "light");
  }, [dark]);

  // Persist conversation per browser
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(turns.slice(-20)));
    } catch {}
  }, [turns]);

  // Load metadata
  useEffect(() => {
    Promise.all([
      fetch("/parvas").then((r) => (r.ok ? r.json() : null)),
      fetch("/health").then((r) => (r.ok ? r.json() : null)),
    ])
      .then(([pData, hData]) => {
        if (pData?.parvas) setParvas(pData.parvas);
        if (hData) setHealth(hData);
      })
      .catch(() => {});
  }, []);

  // Scroll to bottom on new output
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns, streamStatus]);

  // Active sources panel shows the selected turn or the latest turn
  const activeTurn =
    turns.find((t) => t.id === activeTurnId) ?? turns[turns.length - 1] ?? null;

  const openSection = useCallback(
    async (parvaNumber: number, sectionNumber: number, highlightChunk = -1) => {
      setReaderOpen(true);
      setReaderLoading(true);
      setReaderError(null);
      setReaderHighlight(highlightChunk);
      setMobileSourcesOpen(false);
      try {
        const res = await fetch(`/section/${parvaNumber}/${sectionNumber}`);
        if (!res.ok) throw new Error("Section not found in KMG archive.");
        const data: SectionData = await res.json();
        setReaderSection(data);
      } catch (e: unknown) {
        setReaderError(e instanceof Error ? e.message : "Could not load section.");
        setReaderSection(null);
      } finally {
        setReaderLoading(false);
      }
    },
    []
  );

  const openSectionByName = useCallback(async (parvaName: string, sectionNumber: number) => {
    setReaderOpen(true);
    setReaderLoading(true);
    setReaderError(null);
    setReaderHighlight(-1);
    try {
      const res = await fetch(
        `/section-by-name?parva=${encodeURIComponent(parvaName)}&section=${sectionNumber}`
      );
      if (!res.ok) throw new Error(`Could not find "${parvaName}, Section ${sectionNumber}".`);
      const data: SectionData = await res.json();
      setReaderSection(data);
    } catch (e: unknown) {
      setReaderError(e instanceof Error ? e.message : "Could not load section.");
      setReaderSection(null);
    } finally {
      setReaderLoading(false);
    }
  }, []);

  const sendQuery = useCallback(
    async (overrideQuery?: string) => {
      if (isLoading) return;
      const query = (overrideQuery ?? input).trim();
      if (!query) return;

      setInput("");
      if (textareaRef.current) {
        textareaRef.current.style.height = "44px";
      }

      const turnId = `t_${Date.now()}`;
      const historyPayload = turns.slice(-4).map((t) => ({
        user: t.user,
        assistant: t.assistant,
      }));

      setTurns((prev) => [
        ...prev,
        { id: turnId, user: query, assistant: "", sources: [], searchQueries: [] },
      ]);
      setActiveTurnId(turnId);
      setIsLoading(true);
      setStreamStatus("Consulting the text…");

      try {
        const res = await fetch("/chat/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query,
            history: historyPayload,
            parva_filter: parvaFilter === "ALL" ? null : parvaFilter,
          }),
        });

        if (!res.ok || !res.body) {
          const err = await res.json().catch(() => ({ detail: "Server error" }));
          setTurns((prev) =>
            prev.map((t) =>
              t.id === turnId ? { ...t, error: err.detail || "Request failed." } : t
            )
          );
          return;
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          const parts = buffer.split("\n\n");
          buffer = parts.pop() || "";

          for (const part of parts) {
            const line = part.trim();
            if (!line.startsWith("data:")) continue;
            let evt: {
              type: string;
              message?: string;
              text?: string;
              sources?: SourceItem[];
              search_queries?: string[];
            };
            try {
              evt = JSON.parse(line.slice(5).trim());
            } catch {
              continue;
            }

            if (evt.type === "status" && evt.message) {
              setStreamStatus(evt.message);
            } else if (evt.type === "sources") {
              setStreamStatus("");
              setTurns((prev) =>
                prev.map((t) =>
                  t.id === turnId
                    ? {
                        ...t,
                        sources: evt.sources || [],
                        searchQueries: evt.search_queries || [],
                      }
                    : t
                )
              );
            } else if (evt.type === "token" && evt.text) {
              setStreamStatus("");
              setTurns((prev) =>
                prev.map((t) =>
                  t.id === turnId ? { ...t, assistant: t.assistant + evt.text } : t
                )
              );
            } else if (evt.type === "error") {
              setTurns((prev) =>
                prev.map((t) =>
                  t.id === turnId ? { ...t, error: evt.message || "Error generating answer." } : t
                )
              );
            }
          }
        }
      } catch {
        setTurns((prev) =>
          prev.map((t) =>
            t.id === turnId ? { ...t, error: "Could not reach the server. Please try again." } : t
          )
        );
      } finally {
        setIsLoading(false);
        setStreamStatus("");
        textareaRef.current?.focus();
      }
    },
    [input, isLoading, parvaFilter, turns]
  );

  const handleCopy = (turn: ChatTurn) => {
    navigator.clipboard?.writeText(turn.assistant);
    setCopiedId(turn.id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const handleReset = () => {
    setTurns([]);
    setActiveTurnId(null);
    localStorage.removeItem(STORAGE_KEY);
    textareaRef.current?.focus();
  };

  const handleTextareaChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value);
    e.target.style.height = "auto";
    e.target.style.height = `${Math.min(e.target.scrollHeight, 140)}px`;
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendQuery();
    }
  };

  const renderSourcesBody = () => {
    if (!activeTurn || activeTurn.sources.length === 0) {
      return (
        <div className="flex flex-col items-center justify-center px-6 py-14 text-center">
          <ScrollText className="mb-3 h-8 w-8 text-muted-foreground/40" />
          <p className="text-sm font-medium text-foreground/80">No passages yet</p>
          <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
            Retrieved passages from the Kisari Mohan Ganguli translation will appear here. Click any
            card or inline citation to read the full section.
          </p>
        </div>
      );
    }

    return (
      <div className="space-y-3 p-4">
        {activeTurn.searchQueries && activeTurn.searchQueries.length > 1 && (
          <div className="rounded-lg border bg-background/70 p-2.5">
            <div className="mb-1.5 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
              <Sparkles className="h-3 w-3 text-primary" />
              Expanded queries
            </div>
            <div className="flex flex-wrap gap-1">
              {activeTurn.searchQueries.map((q, i) => (
                <span
                  key={i}
                  className="rounded bg-secondary px-1.5 py-0.5 text-[11px] text-secondary-foreground"
                >
                  {q}
                </span>
              ))}
            </div>
          </div>
        )}

        {activeTurn.sources.map((src, idx) => (
          <Card
            key={`${src.parva_number}-${src.section_number}-${idx}`}
            onClick={() => openSection(src.parva_number, src.section_number, src.chunk_index)}
            className="group cursor-pointer border-border/80 bg-card hover:border-primary/50 hover:shadow-md"
          >
            <CardContent className="p-3.5">
              <div className="mb-1 flex items-center justify-between gap-2">
                <span className="font-mono text-[11px] font-medium uppercase tracking-wider text-primary">
                  {src.parva_name}
                </span>
                <Badge variant="secondary" className="font-mono text-[10px]">
                  Sec {src.section_number}
                </Badge>
              </div>
              {src.section_heading && (
                <div className="mb-1.5 text-xs font-medium text-foreground/90">
                  {src.section_heading}
                </div>
              )}
              <p className="line-clamp-4 font-serif text-[14.5px] italic leading-relaxed text-muted-foreground">
                “{src.preview}”
              </p>
              <div className="mt-2.5 flex items-center gap-1 font-mono text-[11px] text-primary/80 transition-transform group-hover:translate-x-0.5 group-hover:text-primary">
                <BookOpen className="h-3 w-3" />
                Read full section →
              </div>
            </CardContent>
          </Card>
        ))}
      </div>
    );
  };

  return (
    <div className="flex h-[100dvh] flex-col bg-background text-foreground">
      {/* Top Navigation Bar */}
      <header className="sticky top-0 z-30 flex h-14 shrink-0 items-center justify-between gap-3 border-b bg-background/90 px-4 backdrop-blur md:px-6">
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-primary/12 text-primary font-serif text-lg font-bold border border-primary/20">
            ☸
          </div>
          <div className="min-w-0">
            <h1 className="truncate font-serif text-lg font-semibold leading-tight tracking-tight">
              Mahābhārata <span className="text-primary">RAG</span>
            </h1>
            <p className="hidden truncate text-[11px] text-muted-foreground sm:block">
              Kisari Mohan Ganguli Translation · 13,827 Indexed Passages
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {/* Parva Filter Select */}
          <div className="w-[155px] sm:w-[195px]">
            <Select value={parvaFilter} onValueChange={setParvaFilter}>
              <SelectTrigger aria-label="Filter by Parva">
                <span className="flex items-center gap-1.5 truncate">
                  <Filter className="h-3 w-3 shrink-0 text-primary" />
                  <SelectValue placeholder="All 18 Parvas" />
                </span>
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="ALL">All 18 Parvas</SelectItem>
                {parvas.map((p) => (
                  <SelectItem key={p.parva_number} value={p.parva_name}>
                    {p.parva_number}. {p.parva_name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <Button
            variant="outline"
            size="sm"
            onClick={handleReset}
            disabled={turns.length === 0 || isLoading}
            title="Start a new session"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">New</span>
          </Button>

          <Button
            variant="ghost"
            size="icon"
            onClick={() => setDark((d) => !d)}
            title={dark ? "Switch to Parchment Light" : "Switch to Obsidian Dark"}
          >
            {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </Button>

          {/* Desktop sidebar toggle */}
          <Button
            variant="ghost"
            size="icon"
            className="hidden lg:inline-flex"
            onClick={() => setSourcesOpen((o) => !o)}
            title={sourcesOpen ? "Hide sources panel" : "Show sources panel"}
          >
            {sourcesOpen ? (
              <PanelRightClose className="h-4 w-4" />
            ) : (
              <PanelRightOpen className="h-4 w-4" />
            )}
          </Button>

          {/* Mobile sources drawer trigger */}
          <Button
            variant="outline"
            size="sm"
            className="lg:hidden"
            onClick={() => setMobileSourcesOpen(true)}
          >
            <BookOpen className="h-3.5 w-3.5" />
            <span className="ml-1">{activeTurn?.sources.length || 0}</span>
          </Button>
        </div>
      </header>

      {/* Main Workspace */}
      <div className="flex flex-1 overflow-hidden">
        {/* Chat Column */}
        <div className="flex flex-1 flex-col overflow-hidden">
          <main className="flex-1 overflow-y-auto px-4 py-6 sm:px-8">
            <div className="mx-auto max-w-3xl">
              {turns.length === 0 ? (
                <div className="flex flex-col items-center justify-center py-10 text-center sm:py-16">
                  <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl border border-primary/20 bg-primary/10 text-3xl text-primary shadow-sm">
                    ☸
                  </div>
                  <h2 className="font-serif text-3xl font-semibold tracking-tight">
                    Explore the Mahābhārata
                  </h2>
                  <p className="mt-2 max-w-md text-sm leading-relaxed text-muted-foreground">
                    Ask any question about characters, vows, battles, or philosophy. Every answer is
                    strictly grounded in the KMG English translation with clickable section
                    citations.
                  </p>

                  <div className="mt-8 grid w-full grid-cols-1 gap-3 sm:grid-cols-2">
                    {STARTERS.map((s) => (
                      <Card
                        key={s.title}
                        onClick={() => sendQuery(s.query)}
                        className="group cursor-pointer border-border/80 bg-card/80 text-left transition-all hover:-translate-y-0.5 hover:border-primary/50 hover:shadow-md"
                      >
                        <CardContent className="p-4">
                          <div className="mb-1.5 flex items-center justify-between">
                            <span className="text-xs font-semibold text-foreground group-hover:text-primary transition-colors">
                              {s.title}
                            </span>
                            <Badge variant="secondary" className="font-mono text-[10px]">
                              {s.tag}
                            </Badge>
                          </div>
                          <p className="font-serif text-[15px] italic text-muted-foreground">
                            “{s.query}”
                          </p>
                        </CardContent>
                      </Card>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="space-y-8 pb-6">
                  {turns.map((turn, idx) => {
                    const isLast = idx === turns.length - 1;
                    const isSelected = activeTurn?.id === turn.id;
                    return (
                      <div key={turn.id} className="space-y-4">
                        {/* User Bubble */}
                        <div className="flex justify-end">
                          <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-primary px-4 py-2.5 text-sm font-medium text-primary-foreground shadow-sm">
                            {turn.user}
                          </div>
                        </div>

                        {/* Assistant Card */}
                        <div
                          onClick={() => setActiveTurnId(turn.id)}
                          className={cn(
                            "rounded-2xl border bg-card p-5 shadow-sm transition-colors",
                            isSelected && turns.length > 1
                              ? "border-primary/35 ring-1 ring-primary/15"
                              : "border-border/80"
                          )}
                        >
                          <div className="mb-3 flex items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span className="flex h-6 w-6 items-center justify-center rounded-md bg-primary/12 text-xs text-primary font-serif font-bold">
                                ☸
                              </span>
                              <span className="font-mono text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                                KMG Guide
                              </span>
                            </div>

                            {turn.assistant && (
                              <Button
                                variant="ghost"
                                size="sm"
                                className="h-7 px-2 text-xs text-muted-foreground"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  handleCopy(turn);
                                }}
                              >
                                {copiedId === turn.id ? (
                                  <>
                                    <Check className="h-3 w-3 text-emerald-600" />
                                    Copied
                                  </>
                                ) : (
                                  <>
                                    <Copy className="h-3 w-3" />
                                    Copy
                                  </>
                                )}
                              </Button>
                            )}
                          </div>

                          {turn.error ? (
                            <div className="rounded-lg border border-primary/30 bg-primary/10 px-4 py-3 text-sm text-primary">
                              {turn.error}
                            </div>
                          ) : turn.assistant ? (
                            <MarkdownAnswer
                              text={turn.assistant}
                              onCitationClick={openSectionByName}
                            />
                          ) : isLast && isLoading ? (
                            <div className="flex items-center gap-2.5 py-1 text-sm italic text-muted-foreground">
                              <span className="flex gap-1">
                                <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-primary [animation-delay:-0.2s]" />
                                <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-primary [animation-delay:-0.1s]" />
                                <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-primary" />
                              </span>
                              <span>{streamStatus || "Consulting the text…"}</span>
                            </div>
                          ) : null}

                          {/* Inline Source Chips */}
                          {turn.sources.length > 0 && (
                            <div className="mt-4 flex flex-wrap items-center gap-1.5 border-t pt-3">
                              <span className="mr-1 font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
                                Sources:
                              </span>
                              {turn.sources.map((s, sIdx) => (
                                <button
                                  key={`${s.parva_number}-${s.section_number}-${sIdx}`}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    openSection(s.parva_number, s.section_number, s.chunk_index);
                                  }}
                                  className="inline-flex items-center gap-1 rounded-md border bg-secondary/70 px-2 py-0.5 font-mono text-[11px] text-secondary-foreground transition-colors hover:border-primary/40 hover:bg-primary/10 hover:text-primary"
                                >
                                  <BookOpen className="h-2.5 w-2.5" />
                                  {s.parva_name} · {s.section_number}
                                </button>
                              ))}
                            </div>
                          )}
                        </div>
                      </div>
                    );
                  })}
                  <div ref={chatEndRef} />
                </div>
              )}
            </div>
          </main>

          {/* Floating Composer */}
          <footer className="shrink-0 border-t bg-background/95 px-4 py-3 backdrop-blur sm:px-8">
            <div className="mx-auto max-w-3xl">
              {parvaFilter !== "ALL" && (
                <div className="mb-2 flex items-center gap-1.5">
                  <Badge variant="secondary" className="gap-1.5 font-mono text-[11px]">
                    Filtering: {parvaFilter}
                    <button
                      onClick={() => setParvaFilter("ALL")}
                      className="rounded-full hover:text-primary"
                      aria-label="Clear Parva filter"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </Badge>
                </div>
              )}

              <div className="flex items-end gap-2 rounded-2xl border bg-card p-2 shadow-sm focus-within:border-primary/60 focus-within:ring-2 focus-within:ring-primary/15">
                <textarea
                  ref={textareaRef}
                  value={input}
                  onChange={handleTextareaChange}
                  onKeyDown={handleKeyDown}
                  placeholder="Ask a question about the Mahābhārata…"
                  rows={1}
                  className="max-h-[140px] min-h-[42px] flex-1 resize-none bg-transparent px-3 py-2 text-[15px] leading-relaxed text-foreground placeholder:text-muted-foreground focus:outline-none"
                />
                <Button
                  size="icon"
                  className="h-10 w-10 shrink-0 rounded-xl"
                  disabled={isLoading || !input.trim()}
                  onClick={() => sendQuery()}
                  aria-label="Send question"
                >
                  <ArrowUp className="h-4 w-4" />
                </Button>
              </div>

              <div className="mt-2 flex flex-wrap items-center justify-between gap-2 px-1 font-mono text-[10.5px] text-muted-foreground">
                <span>
                  {turns.length > 0
                    ? `${Math.min(turns.length, 4)} turn(s) in context · Enter to send`
                    : "Enter to send · Shift+Enter for new line"}
                </span>
                {health && (
                  <span className="truncate">
                    {health.model} · {health.retrieval_mode}
                  </span>
                )}
              </div>
            </div>
          </footer>
        </div>

        {/* Desktop Right Sources Sidebar */}
        {sourcesOpen && (
          <aside className="hidden w-[360px] shrink-0 flex-col border-l bg-muted/25 lg:flex">
            <div className="flex h-12 shrink-0 items-center justify-between border-b px-4">
              <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-muted-foreground">
                <ScrollText className="h-3.5 w-3.5 text-primary" />
                Retrieved Passages
              </div>
              {activeTurn && (
                <Badge variant="secondary" className="font-mono text-[10px]">
                  {activeTurn.sources.length}
                </Badge>
              )}
            </div>
            <div className="flex-1 overflow-y-auto">{renderSourcesBody()}</div>
          </aside>
        )}
      </div>

      {/* Mobile Sources Slide-Over Sheet */}
      {mobileSourcesOpen && (
        <div
          className="fixed inset-0 z-50 flex justify-end bg-black/50 backdrop-blur-[1px] lg:hidden"
          onClick={() => setMobileSourcesOpen(false)}
        >
          <div
            className="flex h-full w-[min(88vw,360px)] flex-col border-l bg-background shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex h-14 items-center justify-between border-b px-4">
              <div className="flex items-center gap-2 font-mono text-xs uppercase tracking-wider text-muted-foreground">
                <ScrollText className="h-3.5 w-3.5 text-primary" />
                Retrieved Passages ({activeTurn?.sources.length || 0})
              </div>
              <Button
                variant="ghost"
                size="icon"
                onClick={() => setMobileSourcesOpen(false)}
              >
                <X className="h-4 w-4" />
              </Button>
            </div>
            <div className="flex-1 overflow-y-auto">{renderSourcesBody()}</div>
          </div>
        </div>
      )}

      {/* Full Section Reader Dialog */}
      <SectionReaderDialog
        open={readerOpen}
        onOpenChange={setReaderOpen}
        section={readerSection}
        loading={readerLoading}
        error={readerError}
        highlightChunkIndex={readerHighlight}
        onNavigateSection={(p, s) => openSection(p, s, -1)}
      />
    </div>
  );
}
