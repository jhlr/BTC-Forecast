---
name: feedback-commit-por-feature
description: "No projeto btc, fazer um commit por feature (não acumular várias mudanças num commit só)"
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 5e49a620-4008-4391-a5a4-6bdfaefc4ef1
---

Ordem permanente no projeto [[bitcoin-chronos-workflow]]: **cada feature é um
commit**. Não acumular várias features/mudanças num único commit.

**Why:** o usuário quer histórico granular e legível, com cada commit isolando
uma mudança coerente.

**How to apply:** ao terminar uma feature/ajuste coeso, commitar logo (mensagem
clara do que aquela feature faz). Se houver várias mudanças acumuladas sem
commit, dividir em commits lógicos por feature antes de seguir. Confirmar com o
usuário antes de `push` (commit pode ser direto quando ele pediu).
