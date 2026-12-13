import os
import sys
from contextlib import contextmanager


class _Tee:
    """Escreve ao mesmo tempo no terminal e num ficheiro."""
    def __init__(self, *destinos):
        self.destinos = destinos

    def write(self, texto):
        for d in self.destinos:
            d.write(texto)

    def flush(self):
        for d in self.destinos:
            d.flush()


@contextmanager
def secao(nome, pasta_logs):
    """Tudo o que for impresso dentro do bloco vai também para pasta_logs/<nome>.txt."""
    os.makedirs(pasta_logs, exist_ok=True)
    with open(os.path.join(pasta_logs, f"{nome}.txt"), "w", encoding="utf-8") as f:
        terminal = sys.stdout
        sys.stdout = _Tee(terminal, f)
        try:
            print(f"\n{'=' * 60}\n{nome.upper()}\n{'=' * 60}")
            yield
        finally:
            sys.stdout = terminal