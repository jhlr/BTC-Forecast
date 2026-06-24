---
name: memorias-em-docs
description: As memórias do projeto btc ficam versionadas em docs/memory (não no diretório .claude)
metadata:
  type: project
---

Todas as memórias relacionadas ao projeto btc ficam em **`docs/memory/`** (no
repositório, versionadas), não no diretório de memória do `.claude`.

**How to apply:** ao salvar/atualizar uma memória deste projeto, escrever o
arquivo em `docs/memory/<slug>.md` e atualizar o índice `docs/memory/MEMORY.md`.
O `MEMORY.md` do `.claude` é só um ponteiro para cá (mantido para o auto-recall
do harness apontar o caminho).
