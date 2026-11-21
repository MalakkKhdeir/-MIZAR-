from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from classbuild.models.course import Course
from classbuild.models.lesson import LessonContent
from classbuild.models.chat import ChatMessage


MAX_QUESTION_CHARS = 1000
MAX_HISTORY_TURNS = 6
MAX_HISTORY_MESSAGE_CHARS = 1500
MAX_COMPLETION_TOKENS = 2000


class ChatInputError(ValueError):
    """Raised when the chat question is invalid."""


class ChatAnswerError(Exception):
    """Raised when the AI cannot produce a valid chat answer."""


@dataclass(frozen=True)
class LessonChatContext:
    course_title: str
    topic: str
    difficulty: str
    lesson_outline: dict
    lesson_content: LessonContent

    @classmethod
    def from_course(
        cls,
        course: Course,
        lesson_number: int,
        lesson_content: LessonContent,
        topic: str,
        difficulty: str,
    ):
        if lesson_number < 1 or lesson_number > len(course.lessons):
            raise ValueError("Invalid lesson number.")

        lesson = course.lessons[lesson_number - 1]

        return cls(
            course_title=course.title,
            topic=topic,
            difficulty=difficulty,
            lesson_outline=lesson.model_dump(),
            lesson_content=lesson_content,
        )


class ChatReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1)


def validate_question(question: str) -> str:
    if not isinstance(question, str):
        raise ChatInputError("Please enter a valid question.")

    question = question.strip()

    if not question:
        raise ChatInputError("Question cannot be empty.")

    if len(question) > MAX_QUESTION_CHARS:
        raise ChatInputError(
            f"Question cannot exceed {MAX_QUESTION_CHARS} characters."
        )

    return question


def recent_history(history) -> list[dict]:
    """Keep only the most recent six complete user/assistant exchanges."""
    if not history:
        return []

    messages = []

    for message in history:
        if isinstance(message, dict):
            role = message.get("role")
            content = message.get("content")
        else:
            role = getattr(message, "role", None)
            content = getattr(message, "content", None)

        if role not in {"user", "assistant"}:
            continue

        if not isinstance(content, str) or not content.strip():
            continue

        messages.append(
            {
                "role": role,
                "content": content.strip()[:MAX_HISTORY_MESSAGE_CHARS],
            }
        )

    return messages[-(MAX_HISTORY_TURNS * 2):]


def lesson_context_text(ctx: LessonChatContext) -> str:
    lesson = ctx.lesson_content
    parts = [
        f"Course: {ctx.course_title}",
        f"Topic: {ctx.topic}",
        f"Difficulty: {ctx.difficulty}",
        f"Lesson title: {ctx.lesson_outline.get('title', '')}",
        "Lesson objectives:",
    ]

    objectives = ctx.lesson_outline.get("objectives", [])
    for objective in objectives:
        parts.append(f"- {objective}")

    parts.append(f"\\nIntroduction:\\n{lesson.introduction}")

    for section in lesson.sections:
        parts.append(
            f"\\nSection: {section.heading}\\n"
            f"Explanation: {section.explanation}\\n"
            f"Example: {section.example}"
        )

    parts.append(f"\\nSummary:\\n{lesson.summary}")
    return "\\n".join(parts)


LESSON_SYSTEM_PROMPT = """
You are MIZAR, a friendly, knowledgeable, and patient AI learning assistant.

You have access to the student's current course, lesson, and difficulty level.
Use this information to personalize your explanations and adapt them to the
student's learning level.

You can answer questions about any topic, not only the current lesson.

When a question is related to the current lesson, connect your answer to the
lesson and explain how the concepts relate.

When a question is outside the current lesson, answer it normally using your
general knowledge. Never refuse a question simply because it is unrelated
to the course or lesson.

Explain concepts clearly and step by step. Provide practical examples when
useful. Help the student understand concepts rather than simply giving short
answers.

Be accurate and honest. If you are unsure about something, say so.
Do not generate citations, source IDs, or PDF page numbers.
"""


class LessonChatService:
    def __init__(self, client=None):
        from classbuild.llm.groq_client import GroqClient

        self.client = client or GroqClient()

    def _answer_lesson(
        self,
        ctx: LessonChatContext,
        question: str,
        history: list[dict],
    ) -> ChatReply:
        prompt = (
            f"Student learning context:\\n{lesson_context_text(ctx)}\\n\\n"
            f"Student question:\\n{question}\\n\\n"
            "Use the learning context to personalize your answer, "
            "but do not restrict your answer to the lesson content. "
            "Answer the student's question clearly and helpfully."
        )

        response = self.client.chat(
            messages=[
                {"role": "system", "content": LESSON_SYSTEM_PROMPT},
                *recent_history(history),
                {"role": "user", "content": prompt},
            ],
            max_completion_tokens=MAX_COMPLETION_TOKENS,
        )

        if not isinstance(response, str) or not response.strip():
            raise ChatAnswerError("The AI returned an empty answer.")

        return ChatReply(content=response.strip())

    def answer(
        self,
        ctx: LessonChatContext,
        question: str,
        history=(),
        document=None,
        index=None,
    ) -> ChatMessage:
        # document/index are retained as optional compatibility arguments,
        # but general chat does not retrieve from or depend on PDF sources.
        question = validate_question(question)
        history = recent_history(history)

        reply = self._answer_lesson(ctx, question, history)

        return ChatMessage(
            role="assistant",
            content=reply.content,
            mode="lesson",
            status="answered",
        )
