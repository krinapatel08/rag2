from dataclasses import dataclass, field
from typing import List, Dict

# -----------------------------
# Data Models
# -----------------------------

@dataclass
class Message:
    role: str  # "user" or "assistant"
    content: str

@dataclass
class ConversationState:
    documents: List[str] = field(default_factory=list)
    topics: List[str] = field(default_factory=list)
    preferences: Dict[str, str] = field(default_factory=dict)

@dataclass
class ConversationMemory:
    summary: str = ""
    recent_messages: List[Message] = field(default_factory=list)
    state: ConversationState = field(default_factory=ConversationState)

# -----------------------------
# Conversation Manager
# -----------------------------

class ConversationManager:
    def __init__(self, max_recent: int = 5):
        self.max_recent = max_recent
        self.memory = ConversationMemory()

    # -------------------------
    # Public API
    # -------------------------

    def add_message(self, role: str, content: str):
        """Add a new message and update state"""
        self.memory.recent_messages.append(Message(role, content))
        self._update_state(content)
        self._summarize_old_messages()

    def resolve_reference(self, query: str) -> str:
        """Handle queries like 'what I asked earlier'"""
        query_lower = query.lower()
        # Check for various forms of "what did I ask earlier" / "what I asked earlier"
        if ("what" in query_lower and "asked" in query_lower and "earlier" in query_lower) or \
           "what i asked" in query_lower or "what did i ask" in query_lower or \
           "earlier" in query_lower:
            if self.memory.summary:
                return self.memory.summary
            # fallback: last few user messages
            user_msgs = [m.content for m in self.memory.recent_messages if m.role == "user"]
            if user_msgs:
                return "Earlier, user asked about: " + "; ".join(user_msgs)
            # If no messages, return summary of recent messages
            if self.memory.recent_messages:
                recent_content = "; ".join([m.content for m in self.memory.recent_messages[-3:]])
                return f"Earlier conversation included: {recent_content}"
            return "No earlier conversation found."
        return ""

    def get_memory_snapshot(self) -> Dict:
        """Return current memory snapshot"""
        return {
            "summary": self.memory.summary,
            "recent_messages": [m.content for m in self.memory.recent_messages],
            "state": {
                "documents": self.memory.state.documents,
                "topics": self.memory.state.topics,
                "preferences": self.memory.state.preferences
            }
        }

    # -------------------------
    # Internal Logic
    # -------------------------

    def _summarize_old_messages(self):
        """Summarize older messages beyond max_recent"""
        if len(self.memory.recent_messages) <= self.max_recent:
            return  # nothing to summarize yet

        # Messages older than max_recent
        old_msgs = self.memory.recent_messages[:-self.max_recent]
        user_msgs = [m.content for m in old_msgs if m.role == "user"]

        if user_msgs:
            # create or append summary
            if self.memory.summary:
                self.memory.summary += "; " + "; ".join(user_msgs)
            else:
                self.memory.summary = "Earlier, user asked about: " + "; ".join(user_msgs)

        # keep only last max_recent messages
        self.memory.recent_messages = self.memory.recent_messages[-self.max_recent:]

    def _update_state(self, content: str):
        """Track documents, topics, preferences"""
        text = content.lower()

        # Track documents - extract PDF filenames from content
        import re
        # Pattern to match PDF filenames in text (e.g., "Attendance Policy.pdf", "Refer to Leave Policy.pdf")
        # Match word characters, spaces, hyphens, underscores, ampersands, parentheses before .pdf
        pdf_pattern = r'\b([A-Za-z0-9][A-Za-z0-9\s\-_&()]+\.pdf)\b'
        pdf_matches = re.findall(pdf_pattern, content, re.IGNORECASE)
        for pdf_name in pdf_matches:
            pdf_name = pdf_name.strip()
            # Clean up common prefixes
            pdf_name = re.sub(r'^(refer to|see|check|read)\s+', '', pdf_name, flags=re.IGNORECASE).strip()
            if pdf_name and pdf_name not in self.memory.state.documents:
                self.memory.state.documents.append(pdf_name)
        
        # Also check if entire content is a PDF filename
        if content.strip().endswith(".pdf") and content.strip() not in self.memory.state.documents:
            self.memory.state.documents.append(content.strip())

        # Track topics
        if "policy" in text and "policy" not in self.memory.state.topics:
            self.memory.state.topics.append("policy")
        if "leave" in text and "leave" not in self.memory.state.topics:
            self.memory.state.topics.append("leave")
        if "work from home" in text and "wfh" not in self.memory.state.topics:
            self.memory.state.topics.append("wfh")

        # Track preferences
        if "simple" in text:
            self.memory.state.preferences["style"] = "simple"
        if "detailed" in text:
            self.memory.state.preferences["style"] = "detailed"
