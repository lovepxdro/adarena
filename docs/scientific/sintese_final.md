# Síntese científica final — ADArena

**Estado:** campanha computacional encerrada no escopo executado. Documento de orientação para a redação do artigo; não substitui os relatórios experimentais. E6–E8 e extensões opcionais não executadas permanecem fora das evidências.

## 1. Pergunta integradora e contribuição

Pergunta proposta para o artigo (síntese retrospectiva, não hipótese única pré-registrada): em que medida o treinamento adversarial iterativo promove adaptação, retenção de robustez e generalização em sistemas de detecção de intrusão, e como arquiteturas alternativas podem complementar as limitações observadas?

A contribuição central é a caracterização empírica de propriedades distintas da defesa: adaptação ao ataque corrente, retenção histórica, transferência e generalização sob mudança de distribuição. A ADArena é a infraestrutura experimental para essa investigação. O desenvolvimento de GANs formais e da defesa híbrida decorreu das limitações encontradas. A avaliação não demonstra uma competição coevolutiva entre duas GANs.

## 2. Mapa de evidências

| Experimento | Evidência | Delimitação |
| --- | --- | --- |
| [E0](e0/e0.md) | 15 seeds, 300 rodadas; recall final 99,95%, FPR 3,08%; adaptação forte e retenção histórica não monotônica. | Baseline descritiva, mesma família de ataque. |
| [E1](e1/e1.md) | 60 pares controlados: ganho médio de 31,86 pp na evasão do ataque corrente (55 vitórias, 5 empates); FPR +1,27 pp frente ao controle. | Comparação em validação, orçamento igual; não implica robustez universal. |
| [E2](e2/e2.md) | 2.565 pares temporais não adjacentes e 45 replicações complementares; transferência temporal heterogênea e baixa eficácia de parte dos atacantes. | Não confundir baixa evasão com robustez quando o ataque de referência é pouco eficaz; não equiparar transferência a ameaça adaptativa. |
| [E3](e3/e3.md) | Transferência entre seeds dependente do checkpoint e do destino. | Mesmo corpus; partições sobrepostas e dependência entre pares. |
| [E4](e4/e4.md) | D20: recall 99,95% em Friday e 55,57% em Wednesday; macro 21,10% no destino. | Dia e família mudam simultaneamente; nenhum corpus externo. |
| [E5](e5/e5.md) | Comparação com controle de capacidade: a arquitetura do perturbador influencia o resultado além do número de parâmetros. | Não demonstra aumento de diversidade geral; avaliação no espaço de features. |
| [E6](e6/e6.md) | Planejamento/preflight da comparação AE/VAE. | Suspenso antes do treinamento e das avaliações planejadas. |
| E7 | Competição avançada planejada. | Suspenso; não executado. |
| E8 | Deception/honeypot planejado. | Suspenso; não executado. |
| [E9](e9/e9.md) | Piloto da GAN atacante; treinamento estável numericamente, alterações de propriedades distribucionais, limitações de suporte. | Não demonstra convergência, realismo ou validade em rede. |
| [E10](e10/e10.md) | 15 seeds: recall em Wednesday de 71,25% (AE) e 69,77% (GAN), frente a 55,57% (D20); em Friday, reconstrutivos muito inferiores em recall. | AE/GAN treinados apenas com benignos, scaler misto; comparação de GAN vs AE controla a perda adversarial; D20 é contraste de paradigmas, não ablação isolada. |
| [E11](e11/e11.md) | E11-A: robustez dos modelos congelados não acompanha necessariamente generalização; E11-B: híbridos preservam detecção no domínio original e ampliam recall global em Wednesday. | Exploratório em testes já examinados; sem robustez adversarial dos híbridos, sem treinamento competitivo Dual-GAN. |

## 3. Resultados prioritários para o artigo

| Prioridade | Experimentos | Função na narrativa |
| --- | --- | --- |
| Essencial | E0 + E1 | Estabelecer a baseline e demonstrar adaptação imediata mediante controle. Usar um gráfico temporal e a tabela de benefício do E1-B. |
| Essencial | E2 + E4 | Delimitar a retenção/transferência temporal e evidenciar a queda sob mudança de distribuição. Ressaltar a eficácia na origem como condição de interpretação. |
| Complementar | E3 | Contextualizar a transferência cross-seed; sintetizar sem repetir todas as matrizes. |
| Complementar | E5 | Evidenciar a relevância de escolhas arquiteturais e do controle de capacidade; remeter detalhes ao repositório. |
| Complementar | E9 | Relatar o piloto generativo e suas limitações; não transformar o objetivo original em conclusão pré-determinada. |
| Essencial | E10 + E11 | Contrastar paradigmas, apresentar a ablação AE/GAN e a fusão híbrida; discutir o compromisso recall/FPR e o recall macro. |
| Fora dos resultados | E6–E8 | Registrar a delimitação do escopo e, se pertinente, mencionar como trabalhos futuros. |

A seleção acima é editorial e deve ser ajustada ao limite de páginas do veículo; não excluir resultados negativos ou exceções por conveniência.

### Tabela-síntese central sugerida

Médias de 15 seeds, resultados E11-B1 (modelos individuais reproduzidos de E10-C). AP corresponde a average precision. Para o artigo, acrescentar DP e/ou resultados pareados da tabela completa em `e11/e11.md`.

| Modelo | Recall Friday | FPR Friday | Recall Wednesday | FPR Wednesday | Macro Wednesday | MCC Wednesday |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D20 | 99,95% | 3,08% | 55,57% | 3,33% | 21,10% | 0,6078 |
| AE | 14,90% | 3,08% | 71,25% | 5,37% | 58,84% | 0,6975 |
| GAN | 11,00% | 3,08% | 69,77% | 5,31% | 56,74% | 0,6870 |
| D20 + AE | 99,96% | 3,15% | 85,52% | 4,27% | 57,56% | 0,8263 |
| D20 + GAN | 99,96% | 3,15% | 84,97% | 4,28% | 54,98% | 0,8221 |

D20 + AE melhora o recall médio em Wednesday em 29,94 pp e o MCC em 0,2186, com aumento médio de FPR de 0,94 pp. O híbrido com GAN melhora recall em 29,40 pp e MCC em 0,2143, com aumento de FPR de 0,95 pp. Ambos superam o D20 nas 15 seeds em recall global e macro, MCC, F1, AUROC e AP no destino; não em FPR. A vantagem em AUROC é descritiva e não prova vantagem no mesmo FPR de teste. O AE isolado tem maior recall macro médio. A combinação AE é ligeiramente superior à combinação GAN na maioria das seeds, sem inferência de superioridade populacional.

## 4. Estrutura recomendada do artigo

1. **Introdução** — contexto IDS, motivação, diferença entre adaptação, retenção, robustez e generalização; pergunta e contribuições.
2. **Fundamentação e trabalhos relacionados** — IDS, aprendizagem adversarial, generalização, GAN/AE e fusão de detectores.
3. **Metodologia** — plataforma ADArena, arquitetura original e alternativas; corpus, partições, unidade de análise, métricas, controles e protocolos por bloco. Separar análise retrospectiva, comparações controladas e extensões exploratórias; explicitar que o E11 reutiliza testes examinados.
4. **Resultados e discussão** — adaptação (E0/E1); limites de retenção e generalização (E2/E3/E4); evolução arquitetural (E5/E9/E10); integração híbrida (E11). Apresentar tanto benefícios quanto limitações.
5. **Ameaças à validade** — ver seção 5 abaixo.
6. **Conclusão** — resposta à pergunta integradora, resultado negativo da GAN em relação ao controle AE, complementaridade e trabalhos futuros.

A ordem final depende das normas e do espaço disponível; esta é uma proposta narrativa, não uma afirmação de que todos os experimentos tiveram a mesma hipótese ou o mesmo nível de evidência.

## 5. Limitações transversais e cuidados de redação

- CIC-IDS2017: mudança conjunta de dia e família; sobreposições exatas com treino removidas em Wednesday conforme E4; coincidências com validação diagnosticadas, não eliminadas. Não há validação em corpus independente.
- Seeds variam partições e inicializações, e compartilham observações do corpus. Não tratar fluxos, réplicas e pares cruzados como independentes nem confundir ICs bootstrap exploratórios de etapas anteriores com evidência populacional.
- Perturbações no espaço de features não provam existência de fluxos de rede realizáveis. Não extrapolar para implantação ou robustez universal.
- A comparação D20 versus AE/GAN inclui diferenças de supervisão, arquitetura, quantidade de treino e critério de decisão; scaler misto. A comparação AE versus GAN é mais controlada, mas restrita a uma configuração de treinamento.
- FPR comparável na calibração, não necessariamente igual; fusão por ECDF discreta pode produzir empates. O desvio máximo foi 1,0508 pp. Análise de sensibilidade sem seeds 1 e 5 é pós-hoc.
- E11-B formulado após a inspeção de E10. Os 13 novos pares de modelos são replicações adicionais da fusão, não teste confirmatório independente. Não ajustar a regra após ler os resultados para melhorar a narrativa.
- GANs E9 e E10 foram implementadas e treinadas separadamente; E11-A avaliou checkpoints congelados. A proposta original Dual-GAN competitiva não foi plenamente realizada. A fusão D20+AE/GAN não é uma Dual-GAN.
- Robustez dos híbridos, avaliação com ameaças adaptativas diretamente direcionadas a AE/GAN, novos corpora, custo operacional e calibração sob mudança de distribuição permanecem em aberto.

## 6. Decisão de encerramento

A etapa computacional foi encerrada sem novos treinamentos. Preservar todos os resultados e versões, com o status explícito de experimentos e extensões não executadas. Priorizar a redação e a verificação de rastreabilidade antes de submissão; não afirmar que a IC está publicada ou que a revisão externa foi realizada. Uma avaliação independente da defesa híbrida é trabalho futuro, não condição para comunicar a evidência exploratória atual.

## 7. Fontes desta síntese

Relatórios E0–E6 da versão de `scientific.zip` fornecida, `e9.md` e `e10.md` consolidados, e JSONs E11-P/A/B0/B1 e E10-C. Os números E11 foram recalculados dos registros por seed; matrizes e recall/FPR reconciliados e resultados individuais comparados a E10-C. Não houve nova execução dos datasets ou checkpoints nesta consolidação. Para rastreabilidade exata do E11, consultar os hashes no relatório E11.
