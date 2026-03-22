import { useSSE } from './hooks/useSSE';
import { ChatWindow } from './components/ChatWindow';
import './index.css';

export default function App() {
  const { messages, isStreaming, sendMessage } = useSSE();

  return (
    <div className="app">
      <header className="app-header">
        <h1>Flight Agent</h1>
        <span className="subtitle">Powered by GPT-4o + Live Web Search</span>
      </header>
      <div className="main-layout">
        <ChatWindow messages={messages} isStreaming={isStreaming} onSend={sendMessage} />
      </div>
    </div>
  );
}
