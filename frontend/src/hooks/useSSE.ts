import { useState, useRef, useCallback } from 'react';
import type { SSEEvent, Message, Step } from '../types';

const API_URL = 'http://localhost:8000';

export function useSSE() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const sessionIdRef = useRef<string | null>(null);

  const sendMessage = useCallback(async (text: string) => {
    // Append user message
    setMessages(prev => [
      ...prev,
      { role: 'user', text, steps: [], isStreaming: false },
    ]);

    // Placeholder for agent response
    setMessages(prev => [
      ...prev,
      { role: 'agent', text: '', steps: [], isStreaming: true },
    ]);
    setIsStreaming(true);

    function handleEvent(event: SSEEvent) {
      if (event.type === 'session') {
        sessionIdRef.current = event.session_id;
      } else if (event.type === 'step') {
        const step: Step = { tool: event.tool, summary: event.summary };
        setMessages(prev => {
          const updated = [...prev];
          const last = { ...updated[updated.length - 1] };
          last.steps = [...last.steps, step];
          updated[updated.length - 1] = last;
          return updated;
        });
      } else if (event.type === 'answer') {
        setMessages(prev => {
          const updated = [...prev];
          const last = { ...updated[updated.length - 1] };
          last.text = event.text;
          updated[updated.length - 1] = last;
          return updated;
        });
      } else if (event.type === 'error') {
        setMessages(prev => {
          const updated = [...prev];
          const last = { ...updated[updated.length - 1] };
          last.text = `Error: ${event.message}`;
          updated[updated.length - 1] = last;
          return updated;
        });
      } else if (event.type === 'done') {
        setMessages(prev => {
          const updated = [...prev];
          const last = { ...updated[updated.length - 1] };
          last.isStreaming = false;
          updated[updated.length - 1] = last;
          return updated;
        });
        setIsStreaming(false);
      }
    }

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionIdRef.current,
          message: text,
        }),
      });

      if (!response.ok || !response.body) {
        throw new Error(`HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const raw = line.slice(6).trim();
          if (!raw) continue;

          const event: SSEEvent = JSON.parse(raw);
          handleEvent(event);
        }
      }
    } catch (err) {
      setMessages(prev => {
        const updated = [...prev];
        const last = { ...updated[updated.length - 1] };
        last.text = `Connection error: ${err}`;
        last.isStreaming = false;
        updated[updated.length - 1] = last;
        return updated;
      });
      setIsStreaming(false);
    }
  }, []);

  return { messages, isStreaming, sendMessage };
}
