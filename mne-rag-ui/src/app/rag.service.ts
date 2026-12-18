import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface AskRequest {
  query: string;
  history: ChatMessage[];
  top_k?: number;
  top_n?: number;
}

export interface AskResponse {
  answer: string;
  en_query: string;
  sources: string[];
  graph_facts: string[];
  elapsed_seconds: number;
}

@Injectable({ providedIn: 'root' })
export class RagService {
  private http = inject(HttpClient);
  private apiUrl = 'http://127.0.0.1:8000';

  ask(query: string, history: ChatMessage[] = []): Observable<AskResponse> {
    const payload: AskRequest = { query, history };
    return this.http.post<AskResponse>(`${this.apiUrl}/ask`, payload);
  }
}
