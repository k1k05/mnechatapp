import { Component } from '@angular/core';
import { RagChatComponent } from './rag-chat.component';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [RagChatComponent],
  template: `<app-rag-chat />`,
})
export class App {}
