export type SSEEvent =
  | { type: 'session'; session_id: string }
  | { type: 'step'; tool: string; summary: string }
  | { type: 'answer'; text: string }
  | { type: 'error'; message: string }
  | { type: 'done' };

export interface Step {
  tool: string;
  summary: string;
}

export interface Message {
  role: 'user' | 'agent';
  text: string;
  steps: Step[];
  isStreaming: boolean;
}
