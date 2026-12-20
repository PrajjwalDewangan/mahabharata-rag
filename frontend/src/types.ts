export interface SourceItem {
  parva_number: number;
  parva_name: string;
  section_number: number;
  section_heading: string;
  chunk_index: number;
  preview: string;
  full_chunk: string;
  retriever?: string;
}

export interface ParvaInfo {
  parva_number: number;
  parva_name: string;
  section_count: number;
  chunk_count: number;
  word_count: number;
}

export interface ChatTurn {
  id: string;
  user: string;
  assistant: string;
  sources: SourceItem[];
  searchQueries?: string[];
  error?: string;
}

export interface SectionData {
  parva_number: number;
  parva_name: string;
  section_number: number;
  section_heading: string;
  chunks: { chunk_index: number; text: string }[];
  full_text: string;
}

export interface HealthInfo {
  status: string;
  version: string;
  model: string;
  retrieval_mode: string;
  parvas: number;
}
