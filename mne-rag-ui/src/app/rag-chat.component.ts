import { Component, ElementRef, ViewChild, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { DomSanitizer, SafeHtml } from '@angular/platform-browser';
import { Marked } from 'marked';
import hljs from 'highlight.js';
import { RagService, ChatMessage } from './rag.service';

interface DisplayMessage {
  role: 'user' | 'assistant';
  content: string;
  en_query?: string;
  sources?: string[];
  elapsed_seconds?: number;
}

@Component({
  selector: 'app-rag-chat',
  standalone: true,
  imports: [FormsModule],
  template: `
    <div class="d-flex flex-column vh-100 overflow-hidden bg-light">
      <!-- Górny navbar -->
      <header
        class="d-flex align-items-center justify-content-between px-4 py-3 bg-white border-bottom flex-shrink-0"
      >
        <div>
          <h1 class="h5 fw-semibold mb-0">MNE-Python Graph RAG</h1>
          <span class="text-muted small">Lokalny asystent dokumentacji EEG/MEG</span>
        </div>
        <button
          class="btn btn-outline-dark btn-sm px-3"
          (click)="clearChat()"
          [disabled]="loading()"
        >
          Nowy czat
        </button>
      </header>

      <!-- Dolna część: sidebar + główny obszar -->
      <div class="d-flex flex-grow-1 overflow-hidden">
        <!-- Boczny sidebar (na razie pusty) -->
        <aside
          class="bg-white border-end p-3 d-none d-md-flex flex-column flex-shrink-0"
          style="width: 260px;"
        >
          <div class="text-muted small">
            <!-- Miejsce na przyszłą listę czatów / ustawienia -->
          </div>
        </aside>

        <!-- Prawa kolumna: przewijany czat + lewitujące pole na dole -->
        <main class="d-flex flex-column flex-grow-1 overflow-hidden">
          <!-- Główna sekcja rozmowy (jedyny element ze scrollbarem) -->
          <div class="flex-grow-1 overflow-y-auto px-4 pt-4 pb-2">
            <div class="mx-auto d-flex flex-column gap-3" style="max-width: 820px;">
              @if (!messages().length && !loading()) {
                <div class="text-center text-muted py-5 my-5">
                  <p class="h5 fw-normal mb-2">Jak mogę pomóc z MNE-Python?</p>
                  <p class="small mb-0">
                    Zadaj pytanie o filtrowanie, epoki, ICA lub wizualizację danych EEG/MEG.
                  </p>
                </div>
              }

              @for (msg of messages(); track $index) {
                <div
                  class="card border-0 shadow-sm"
                  [class.bg-dark]="msg.role === 'user'"
                  [class.text-white]="msg.role === 'user'"
                  [class.align-self-end]="msg.role === 'user'"
                  [style.max-width]="msg.role === 'user' ? '80%' : '100%'"
                >
                  <div class="card-body p-3">
                    @if (msg.role === 'assistant' && msg.en_query) {
                      <div
                        class="d-flex justify-content-between align-items-center mb-2 pb-2 border-bottom"
                      >
                        <span class="small text-muted">
                          <strong>EN:</strong> {{ msg.en_query }}
                        </span>
                        <span class="badge bg-light text-secondary border">
                          {{ msg.elapsed_seconds }}s
                        </span>
                      </div>
                    }

                    @if (msg.role === 'assistant') {
                      <div
                        class="markdown-body"
                        style="line-height: 1.6; font-size: 0.96rem;"
                        [innerHTML]="renderMarkdown(msg.content)"
                      ></div>
                    } @else {
                      <div style="white-space: pre-wrap; line-height: 1.6; font-size: 0.96rem;">
                        {{ msg.content }}
                      </div>
                    }

                    @if (msg.role === 'assistant' && msg.sources?.length) {
                      <div class="pt-3 mt-3 border-top">
                        <div class="small fw-semibold text-uppercase text-muted mb-2">Źródła</div>
                        <div class="d-flex flex-wrap gap-2">
                          @for (src of msg.sources; track src) {
                            <span
                              class="badge rounded-pill bg-body-secondary text-dark fw-normal px-3 py-2"
                            >
                              {{ src }}
                            </span>
                          }
                        </div>
                      </div>
                    }
                  </div>
                </div>
              }

              @if (error()) {
                <div class="alert alert-danger border-0 shadow-sm mb-0" role="alert">
                  {{ error() }}
                </div>
              }
            </div>
          </div>

          <!-- Lewitujące pole zapytania (bez białego tła pod spodem) -->
          <div class="px-4 pb-4 pt-2 flex-shrink-0">
            <div class="mx-auto" style="max-width: 820px;">
              <div class="prompt-box d-flex align-items-end gap-2 bg-white border rounded-4 p-2 shadow-sm">
                <textarea
                  #promptInput
                  rows="1"
                  class="form-control border-0 bg-transparent shadow-none auto-resize-input"
                  [(ngModel)]="query"
                  (input)="autoResize($event)"
                  (keydown.enter)="onEnter($event)"
                  placeholder="Zadaj pytanie o MNE-Python..."
                  [disabled]="loading()"
                ></textarea>
                <button
                  class="btn btn-dark rounded-3 px-4 py-2 flex-shrink-0"
                  (click)="send()"
                  [disabled]="loading() || !query.trim()"
                >
                  @if (loading()) {
                    <span class="spinner-border spinner-border-sm me-2" role="status"></span>
                    Szukam...
                  } @else {
                    Wyślij
                  }
                </button>
              </div>
            </div>
          </div>
        </main>
      </div>
    </div>
  `,
  styles: [
    `
      .prompt-box {
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
      }

      .prompt-box:focus-within {
        border-color: #adb5bd !important;
        box-shadow: 0 0.25rem 0.75rem rgba(0, 0, 0, 0.08) !important;
      }

      .auto-resize-input {
        resize: none;
        overflow-y: hidden;
        height: 40px;
        min-height: 40px;
        max-height: 160px;
        line-height: 1.5;
        transition: height 0.08s ease-out;
      }
    `,
  ],
})
export class RagChatComponent {
  @ViewChild('promptInput') promptInput?: ElementRef<HTMLTextAreaElement>;

  private rag = inject(RagService);
  private sanitizer = inject(DomSanitizer);

  private markedInstance = new Marked({
    renderer: {
      code({ text, lang }: { text: string; lang?: string }) {
        const language = lang && hljs.getLanguage(lang) ? lang : null;
        const highlighted = language
          ? hljs.highlight(text, { language }).value
          : hljs.highlightAuto(text).value;

        return `<pre><code class="hljs language-${language ?? 'plaintext'}">${highlighted}</code></pre>`;
      },
    },
  });

  query = '';
  loading = signal(false);
  error = signal<string | null>(null);
  messages = signal<DisplayMessage[]>([]);

  renderMarkdown(text: string): SafeHtml {
    const html = this.markedInstance.parse(text, { async: false }) as string;
    return this.sanitizer.bypassSecurityTrustHtml(html);
  }

  autoResize(event: Event): void {
    const textarea = event.target as HTMLTextAreaElement;
    const maxHeight = 160;
    const prevHeight = textarea.offsetHeight;

    // Wyłączamy na chwilę transition, żeby zmierzyć docelowy scrollHeight bez skakania
    textarea.style.transition = 'none';
    textarea.style.height = 'auto';
    const nextHeight = Math.min(Math.max(textarea.scrollHeight, 40), maxHeight);

    // Wracamy do poprzedniej wysokości i wymuszamy reflow, potem płynnie przechodzimy do nowej
    textarea.style.height = `${prevHeight}px`;
    void textarea.offsetHeight;
    textarea.style.transition = 'height 0.08s ease-out';
    textarea.style.height = `${nextHeight}px`;
    textarea.style.overflowY = textarea.scrollHeight > maxHeight ? 'auto' : 'hidden';
  }

  onEnter(event: Event): void {
    const e = event as KeyboardEvent;
    if (!e.shiftKey) {
      e.preventDefault();
      if (!this.loading() && this.query.trim()) {
        this.send();
      }
    }
  }

  private resetInputHeight(): void {
    if (this.promptInput?.nativeElement) {
      const el = this.promptInput.nativeElement;
      el.style.height = '40px';
      el.style.overflowY = 'hidden';
    }
  }

  send() {
    const q = this.query.trim();
    if (!q || this.loading()) return;

    const historyToSend: ChatMessage[] = this.messages()
      .slice(-4)
      .map((m) => ({ role: m.role, content: m.content }));

    this.messages.update((msgs) => [...msgs, { role: 'user', content: q }]);
    this.query = '';
    this.resetInputHeight();
    this.loading.set(true);
    this.error.set(null);

    this.rag.ask(q, historyToSend).subscribe({
      next: (res: any) => {
        this.messages.update((msgs) => [
          ...msgs,
          {
            role: 'assistant',
            content: res.answer,
            en_query: res.en_query,
            sources: res.sources,
            elapsed_seconds: res.elapsed_seconds,
          },
        ]);
        this.loading.set(false);
      },
      error: (err: any) => {
        this.error.set('Błąd połączenia z API: ' + (err.message ?? 'nieznany błąd'));
        this.loading.set(false);
      },
    });
  }

  clearChat() {
    this.messages.set([]);
    this.error.set(null);
  }
}
