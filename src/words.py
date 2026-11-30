"""Montagem de palavras a partir das letras reconhecidas (soletração)."""
from __future__ import annotations

import time


class WordBuilder:
    """Junta letras estáveis em texto.

    - uma letra entra quando fica estável por ``hold`` quadros seguidos;
    - para repetir a mesma letra (ex.: "SS"), basta mexer a mão ou tirá-la do quadro;
    - sem mão por ``space_after`` segundos, insere um espaço.
    """

    def __init__(self, hold: int = 12, space_after: float = 1.5):
        self.hold, self.space_after = hold, space_after
        self.text = ""
        self._candidate, self._count = None, 0
        self._no_hand_since = None

    def update(self, stable: str | None, hand_visible: bool) -> bool:
        """Retorna True quando uma letra acabou de ser adicionada."""
        now = time.perf_counter()
        if not hand_visible:
            self._no_hand_since = self._no_hand_since or now
            if self.text and not self.text.endswith(" ") and now - self._no_hand_since > self.space_after:
                self.text += " "
        else:
            self._no_hand_since = None
        if stable is None or stable != self._candidate:
            self._candidate, self._count = stable, (1 if stable else 0)
            return False
        self._count += 1
        if self._count == self.hold:
            self.text += stable
            return True
        return False

    def progress(self) -> float:
        return min(1.0, self._count / self.hold) if self._candidate else 0.0

    def add_space(self):
        if self.text and not self.text.endswith(" "):
            self.text += " "

    def backspace(self):
        self.text = self.text[:-1]

    def clear(self):
        self.text = ""
        self._candidate, self._count = None, 0
