// ===========================================
// RAG CHATBOT — CLIENT LOGIC
// ===========================================

const API_BASE = window.location.origin;
const chatArea = document.getElementById('chat-area');
const questionInput = document.getElementById('question-input');
const sendBtn = document.getElementById('send-btn');
const welcomeScreen = document.getElementById('welcome-screen');
const typingIndicator = document.getElementById('typing-indicator');

// ---- STATE ----
let isLoading = false;
let chatHistory = [];
// ---- SEND QUESTION ----
async function askQuestion(query) {
  if (!query.trim() || isLoading) return;

  // Hide welcome screen
  if (welcomeScreen) {
    welcomeScreen.style.display = 'none';
  }

  // Add user message
  appendMessage('user', query);

  // Clear input
  questionInput.value = '';
  questionInput.focus();

  // Show typing indicator
  setLoading(true);

  try {
    const response = await fetch(`${API_BASE}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: query ,history: chatHistory}),
    });

    if (!response.ok) {
      throw new Error(`Server error: ${response.status}`);
    }

    const data = await response.json();
    chatHistory.push({
      role: "user",
      content: query
    });

    chatHistory.push({
      role: "assistant",
      content: data.answer
    });

    // Hide typing indicator
    setLoading(false);

    // Add AI response with sources
    appendMessage('ai', data.answer, data.sources || []);

  } catch (error) {
    setLoading(false);
    appendMessage('ai', `⚠️ Something went wrong.\n\n${error.message}\n\nMake sure the backend is running on ${API_BASE}`, [], true);
  }
}

// ---- APPEND MESSAGE TO CHAT ----
function appendMessage(role, text, sources = [], isError = false) {
  const messageDiv = document.createElement('div');
  messageDiv.className = `message ${role}`;

  const avatarIcon = role === 'user' ? '👤' : '🤖';

  let sourcesHTML = '';
  if (sources.length > 0) {
    const uniqueSources = [...new Set(sources)];
    sourcesHTML = `
      <div class="message-sources">
        ${uniqueSources.map(url => {
          // Extract a clean label from the URL
          const label = url.replace(/https?:\/\//, '').replace(/\/$/, '');
          return `<a href="${url}" target="_blank" rel="noopener noreferrer" class="source-tag">${truncate(label, 35)}</a>`;
        }).join('')}
      </div>
    `;
  }

  const bubbleClass = isError ? 'message-bubble error-bubble' : 'message-bubble';

  messageDiv.innerHTML = `
    <div class="message-avatar">${avatarIcon}</div>
    <div class="message-content">
      <div class="${bubbleClass}">${escapeHTML(text.trim())}</div>
      ${sourcesHTML}
    </div>
  `;

  if (typingIndicator) {
    chatArea.insertBefore(messageDiv, typingIndicator);
  } else {
    chatArea.appendChild(messageDiv);
  }
  scrollToBottom();
}

// ---- LOADING STATE ----
function setLoading(loading) {
  isLoading = loading;
  sendBtn.disabled = loading;

  if (loading) {
    typingIndicator.classList.add('visible');
    scrollToBottom();
  } else {
    typingIndicator.classList.remove('visible');
  }
}

// ---- SCROLL ----
function scrollToBottom() {
  requestAnimationFrame(() => {
    chatArea.scrollTop = chatArea.scrollHeight;
  });
}

// ---- UTILITIES ----
function escapeHTML(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

function truncate(str, max) {
  return str.length > max ? str.substring(0, max) + '…' : str;
}

// ---- EVENT LISTENERS ----

// Send button click
sendBtn.addEventListener('click', () => {
  askQuestion(questionInput.value);
});

// Enter key to send (Shift+Enter for newline)
questionInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    askQuestion(questionInput.value);
  }
});

// Suggestion chips
document.querySelectorAll('.suggestion-chip').forEach(chip => {
  chip.addEventListener('click', () => {
    const query = chip.textContent.trim();
    questionInput.value = query;
    askQuestion(query);
  });
});

// Auto-focus input on load
window.addEventListener('load', () => {
  questionInput.focus();
});
