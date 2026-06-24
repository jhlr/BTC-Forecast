---
name: user-prefere-codigo-simples
description: Usuário prefere código simples/enxuto e respostas em português
metadata: 
  node_type: memory
  type: feedback
  originSessionId: 92f41be0-4683-418f-bba2-0054d5984a65
---

O usuário prefere **código o mais simples possível** ("deixe o código o mais simples possível para que eu possa brincar", "deixe cada função mais simples") e respostas em português.

**Why:** ele quer poder mexer/experimentar sozinho sem depender de mim; valoriza legibilidade acima de robustez genérica.

**How to apply:** funções curtas, sem abstrações desnecessárias; configuração visível no topo ou via argparse simples; evitar tratamento genérico de casos que não vão ocorrer (ex.: removeu detecção genérica de colunas de CSV quando o formato é conhecido). Iterações costumam ser incrementais — ele troca um modelo/parâmetro por vez. Relacionado a [[bitcoin-chronos-workflow]].
