import { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import type { Message } from '../types';

interface Props {
  message: Message;
}

export function MessageBubble({ message }: Props) {
  const [stepsOpen, setStepsOpen] = useState(false);

  return (
    <div className={`bubble ${message.role}`}>
      {message.isStreaming && !message.text && (
        <div className="thinking">
          <span className="thinking-dot" />
          <span className="thinking-dot" />
          <span className="thinking-dot" />
        </div>
      )}
      {message.role === 'agent' && message.text ? (
        <div className="markdown-body">
          <ReactMarkdown
            remarkPlugins={[remarkGfm]}
            components={{
              a: ({ href, children }) => (
                <a href={href} target="_blank" rel="noopener noreferrer">
                  {children}
                </a>
              ),
            }}
          >
            {message.text}
          </ReactMarkdown>
        </div>
      ) : (
        message.text && <p>{message.text}</p>
      )}
      {message.steps.length > 0 && (
        <details
          open={stepsOpen}
          onToggle={e => setStepsOpen((e.target as HTMLDetailsElement).open)}
        >
          <summary>
            {message.steps.length} step{message.steps.length > 1 ? 's' : ''} taken
          </summary>
          <ol>
            {message.steps.map((s, i) => (
              <li key={i}>
                <strong>{s.tool}:</strong> {s.summary}
              </li>
            ))}
          </ol>
        </details>
      )}
    </div>
  );
}
