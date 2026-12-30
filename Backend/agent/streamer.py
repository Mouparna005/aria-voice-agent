import os
import re
from typing import Generator, Iterable, List, Optional

# Sentence-ending marks. "." is handled separately because it also appears in
# decimals ("1.3 billion") and abbreviations ("Dr. B. R. Ambedkar").
HARD_MARKS = "।?!\n"
SOFT_MARKS = ",;:"
ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "st", "sr", "jr", "no", "vs", "etc", "prof", "smt", "shri",
}
TRAILING_CLOSERS = "।?!.\"')”’"


class SentenceStreamChunker:
    """
    Splits a stream of LLM text into speakable chunks for TTS.

    Rules:
    - Split on real sentence ends: । ? ! newline, and "." when it truly ends a sentence.
    - Never split inside decimals (1.3), thousands (1,000), times (10:30),
      abbreviations (Dr.), initials (B. R.) or hyphenated words.
    - Split on , ; : only when the clause is already long enough to speak naturally.
    - Very short sentences ("Hello!") are merged with the next one.
    """

    def __init__(
        self,
        min_words_per_chunk: Optional[int] = None,
        max_words_per_chunk: Optional[int] = None,
        min_words_hard_split: Optional[int] = None,
    ):
        self.min_words = min_words_per_chunk if min_words_per_chunk is not None else int(os.getenv("AGENT_CHUNK_MIN_WORDS", "12"))
        self.max_words = max_words_per_chunk if max_words_per_chunk is not None else int(os.getenv("AGENT_CHUNK_MAX_WORDS", "35"))
        self.min_hard = min_words_hard_split if min_words_hard_split is not None else int(os.getenv("AGENT_CHUNK_MIN_HARD", "8"))

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _is_sentence_dot(buffer: str, i: int) -> Optional[bool]:
        """True if the '.' at position i ends a sentence, None if the next word is needed to decide."""
        nxt = buffer[i + 1]
        if not nxt.isspace():
            return False  # 1.3, U.S.A, example.com
        before = buffer[:i].split()
        if not before:
            return False
        word = before[-1].strip("\"'(").lower()
        if word in ABBREVIATIONS:
            return False
        if len(word) == 1 and word.isascii() and word.isalpha():
            return False  # initials such as "B." in "B. R. Ambedkar"
        if re.fullmatch(r"(?:[a-z]\.)+[a-z]", word):
            # Dotted abbreviation: "U.X. design", "Node J.S. developer", "R.F.I.D. smart cards".
            # It ends the sentence only if the next word starts with a capital letter.
            rest = buffer[i + 1:].lstrip()
            if not rest:
                return None  # wait for the next word
            return rest[0].isupper()
        return True

    def _find_split(self, buffer: str) -> int:
        """
        Returns the index just past the best split point, or -1 if the buffer
        should keep growing.
        """
        n = len(buffer)
        for i, ch in enumerate(buffer):
            is_hard = False
            if ch in HARD_MARKS:
                is_hard = True
            elif ch == ".":
                if i + 1 >= n:
                    break  # cannot decide without the next character yet
                is_hard = self._is_sentence_dot(buffer, i)
                if is_hard is None:
                    break  # cannot decide without the next word yet

            if is_hard:
                end = i + 1
                while end < n and buffer[end] in TRAILING_CLOSERS:
                    end += 1
                if len(buffer[:end].split()) >= self.min_hard:
                    return end
                continue

            if ch in SOFT_MARKS:
                if i + 1 >= n:
                    break
                if buffer[i + 1].isspace() and len(buffer[:i].split()) >= self.min_words:
                    return i + 1

        # No punctuation: emit a long run of words so audio starts promptly.
        words = buffer.split()
        if len(words) > self.max_words:
            # Cut after max_words words, keeping the original spacing.
            pos, count = 0, 0
            for match in re.finditer(r"\S+", buffer):
                count += 1
                if count == self.max_words:
                    pos = match.end()
                    break
            return pos
        return -1

    @staticmethod
    def _speakable(text: str) -> bool:
        """A chunk must contain at least one letter or digit (drops lone '.' etc.)."""
        return any(ch.isalnum() for ch in text)

    # ------------------------------------------------------------------- public
    def stream_sentences(self, token_generator: Iterable[str], cancel_event=None) -> Generator[str, None, None]:
        buffer = ""
        is_thinking = False

        for token in token_generator:
            if cancel_event and cancel_event.is_set():
                if hasattr(token_generator, "close"):
                    token_generator.close()
                return
            buffer += token

            # Reasoning models: drop everything inside <think> ... </think> or <|channel> ... <channel|>
            if not is_thinking and ("<think>" in buffer or "<|channel>" in buffer):
                is_thinking = True
            if is_thinking:
                if "</think>" in buffer:
                    buffer = buffer.split("</think>", 1)[1]
                    is_thinking = False
                elif "<channel|>" in buffer:
                    buffer = buffer.split("<channel|>", 1)[1]
                    is_thinking = False
                else:
                    continue

            while True:
                cut = self._find_split(buffer)
                if cut <= 0:
                    break
                chunk = self._clean_for_speech(buffer[:cut])
                buffer = buffer[cut:]
                if chunk and self._speakable(chunk):
                    yield chunk

        if not is_thinking:
            chunk = self._clean_for_speech(buffer)
            if chunk and self._speakable(chunk):
                yield chunk

    def split_text(self, text: str) -> List[str]:
        """Splits a complete, already-known answer into speakable chunks."""
        return list(self.stream_sentences([text]))

    def _clean_for_speech(self, text: str) -> str:
        cleaned = re.sub(
            r"<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>|<eos>|<bos>|<start_of_turn>|<end_of_turn>|</?think>|<\|channel\>.*?<channel\|>|<\|channel\>|<channel\|>",
            "",
            text,
        )
        cleaned = re.sub(r"```[a-zA-Z]*\n?([^`]*)```", r"\1", cleaned)
        cleaned = re.sub(r"^\s*#+\s*", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"^\s*[-*•]\s+", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
        cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
        cleaned = cleaned.replace("`", "")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned