import { useRef, useEffect, useState } from 'react';
import type { Message } from '../types';
import { MessageBubble } from './MessageBubble';

interface Props {
  messages: Message[];
  isStreaming: boolean;
  onSend: (text: string) => void;
}

export function ChatWindow({ messages, isStreaming, onSend }: Props) {
  const [input, setInput] = useState('');
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const text = input.trim();
    if (!text || isStreaming) return;
    setInput('');
    onSend(text);
  };

  return (
    <div className="chat-window">
      <div className="messages">
        {messages.length === 0 && (
          <div className="empty-state">
            <div className="empty-icon">&#9992;</div>
            <h2>Where would you like to fly?</h2>
            <p>Find the cheapest flights, compare airlines, and plan your trip.</p>
            <div className="suggestions">
              <button onClick={() => onSend('Cheapest flights from Delhi to Goa next weekend')}>
                Delhi to Goa
              </button>
              <button onClick={() => onSend('Flights from Mumbai to Bangalore tomorrow')}>
                Mumbai to Bangalore
              </button>
              <button onClick={() => onSend('Compare airlines for Chennai to Kolkata this week')}>
                Chennai to Kolkata
              </button>
            </div>
          </div>
        )}
        {messages.map((m, i) => (
          <MessageBubble key={i} message={m} />
        ))}
        <div ref={bottomRef} />
      </div>
      <form onSubmit={handleSubmit} className="input-bar">
        <input
          value={input}
          onChange={e => setInput(e.target.value)}
          placeholder="e.g. Cheapest flights from Delhi to Mumbai on March 25"
          disabled={isStreaming}
          autoFocus
        />
        <button type="submit" disabled={isStreaming || !input.trim()}>
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <line x1="22" y1="2" x2="11" y2="13" />
            <polygon points="22 2 15 22 11 13 2 9 22 2" />
          </svg>
        </button>
      </form>
    </div>
  );
}
