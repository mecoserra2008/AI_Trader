# Geometria de mercado: formalização, testes e variantes

Dec 24, 2026 · written by the user (byline removed for the public repo)

A especificação executável para o harness, com pseudocódigo, registo de testes e gates, está em Spec para o harness.

## Âmbito e tese

O objeto de teste é a distribuição condicional de um evento de preço dado um estado geométrico, contra um null que preserva vol clustering. Um padrão só conta como edge se bater níveis placebo, sobreviver a custos e resistir à deflação pelo número de variantes testadas.

O programa separa informação de execução. Primeiro mede-se o conteúdo informativo de cada estado num event study sem regras de trading. Só depois se comparam formas de executar em torno dessa informação.

Três afirmações sustentam a intuição de trading e são testadas em separado:

1. Reação: o toque num nível produz um resultado diferente do toque num nível placebo.
2. Íman: a probabilidade de um nível ser preenchido depende do estado e não apenas da distância.
3. Regime: um trend forte anula a reação e ativa a continuação.

Cada padrão segue a mesma ficha: definição, hipóteses, estatística de teste, formas de execução e variantes. O universo de teste é cripto: spot, perps, futuros datados e opções em Binance, Bybit e outras exchanges, com barras de 5 minutos a mensais. Os futuros de dívida ficam como segundo universo, com a evidência própria que este documento já reúne.

O critério de edge é quantitativo:

```latex
\mathbb{E}\left[\text{payoff}\mid \mathcal{I},\pi\right]-c>0,\qquad \text{DSR}>0{,}95
```

Aqui I é o conjunto de informação do padrão, π a política de execução e c o custo por trade. A condição tem de se manter em subamostras e num segundo mercado.

## Setup formal

Todo o programa trabalha em log-preço e tempo intrínseco, onde o null é um movimento browniano standard. Nessa métrica as distâncias medem-se em unidades de vol e a única velocidade invariante é z.

```latex
y_t=\ln p_t,\qquad \tau(t)=\int_0^t\sigma_s^2\,ds,\qquad y(\tau)\overset{H_0}{=}W(\tau),\qquad z=\frac{\Delta y}{\sqrt{\Delta\tau}}
```

O preço p é o do contrato front não ajustado. O relógio τ é a variância realizada acumulada de retornos de 5 minutos, com a sazonalidade intradiária removida e filtro causal.

A justificação é o teorema de Dambis–Dubins–Schwarz: qualquer martingala local contínua é um browniano no relógio da sua variação quadrática. O vol clustering fica absorvido no relógio e deixa de contaminar os testes.

A simetria do null é parabólica: (y, τ) → (λy, λ²τ). O ângulo de uma trendline não é invariante a esta transformação; z é.

### Pressupostos e tratamento

| Pressuposto | Onde falha | Tratamento |
| --- | --- | --- |
| Martingala sem drift no horizonte do evento | Carry e term premium em horizontes longos | Eventos até poucos dias; drift estimado e subtraído em níveis semanais e mensais |
| Trajetória contínua | Saltos em dados macro, BCE, Fed e leilões | Relógio por bipower variation; janelas de release marcadas e testadas à parte |
| Relógio independente do browniano | Correlação entre retorno e variação de vol | Medir essa correlação; o placebo N1 usa a própria trajetória e não depende do pressuposto |
| σ conhecida em tempo real | Estimador com dados futuros | Filtro causal (EWMA de variância realizada), sem smoothing bilateral |
| Sem ruído de microestrutura | Bid-ask bounce em barras curtas | Mid-price ou amostragem de 5 minutos ou mais |
| Níveis estáveis em preço | O roll desloca a série ajustada | Contrato não ajustado; níveis transladados pelo gap de roll |

### Referências analíticas do null

Dois resultados fechados servem de referência em todo o documento. O primeiro é a sobrevivência de um nível à distância d:

```latex
P(T_d>\tau)=\operatorname{erf}\!\left(\frac{d}{\sqrt{2\tau}}\right),\qquad P(T_d<\infty\mid\mu)=e^{-2\mu d}
```

A segunda expressão vale com drift μ a afastar o preço do nível, em unidades de τ. Sem drift todos os níveis são preenchidos; com trend contrário alguns nunca são.

O segundo é a saída de um intervalo com barreiras a e b:

```latex
P(\text{atingir } +a \text{ antes de } -b)=\frac{b}{a+b}
```

Barreiras simétricas dão 1/2. Qualquer taxa de bounce tem de ser comparada com este valor antes de ser chamada edge.

## Objetos geométricos

Cinco objetos descrevem o estado: pivots, pernas, níveis, campo de confluência e envelopes. Todos são datados no momento em que ficam observáveis, nunca no momento do extremo.

### Pivots e pernas

Um pivot é confirmado quando o preço reverte δ a partir do extremo corrente (directional change). Cada pivot guarda o tempo do extremo, o tempo de confirmação, o preço e o tipo.

```latex
\ell_i=y_i-y_{i-1},\qquad z_i=\frac{\ell_i}{\sqrt{\tau_i-\tau_{i-1}}},\qquad \omega_i=|\ell_i|-\delta
```

A perna ℓ tem velocidade z e overshoot ω. Sob o null browniano o overshoot é exponencial de média δ, logo a perna média vale 2δ. É o mesmo valor da lei de escala empírica em FX ([Glattfelder e Olsen](https://arxiv.org/pdf/2406.07354)).

Com δ fixo em preço, a sequência de pivots depende só da ordem dos valores da trajetória. É invariante a qualquer mudança de relógio e imune a vol clustering por construção. Com δ indexado ao ATR a invariância passa a ser aproximada.

### Nível de origem de perna

Um nível nasce quando uma perna atinge k ATR. O preço do nível é a abertura da barra que inicia a perna, no timeframe f.

```latex
L_j=\left(o_j,\ f_j,\ \tau_j^{c},\ d_j,\ m_j\right),\qquad m_j=\frac{|\ell_j|}{\text{ATR}}
```

Os campos são preço, timeframe, tempo de confirmação, direção da perna e dimensão. Em decisões usa-se a velocidade da perna até à confirmação, porque a dimensão final só se conhece depois. O nível está vivo desde a confirmação até ao primeiro toque.

### Campo de confluência

```latex
\Lambda(y,\tau)=\sum_{j\in\mathcal{A}(\tau)} w_{f_j}\,g(m_j)\,e^{-(\tau-\tau_j^{c})/\theta}\,K_h(y-o_j)
```

A soma corre sobre os níveis vivos. O peso w depende do timeframe, g da dimensão da perna, θ controla o decaimento com a idade e K é um kernel de largura h em unidades de vol. Um cluster é um máximo local de Λ acima de um quantil fixado ex ante.

### Estrutura, envelopes e compressão

```latex
S_i=\operatorname{sign}(y_i-y_{i-2}),\qquad C(\tau_w)=\frac{R(\tau_w)}{\sqrt{8\tau_w/\pi}},\qquad \kappa=b_D-b_U
```

S compara cada extremo com o anterior do mesmo tipo: máximos e mínimos ascendentes definem estrutura de alta. C é o range observado sobre o range esperado de um browniano na mesma janela. κ mede a convergência entre a slope do envelope de mínimos (b\_D) e a do envelope de máximos (b\_U), ambas em unidades de z.

### Pressão e absorção

```latex
A_t=\frac{V_t}{\max\left(|\Delta y_t|/\sigma_t,\ \varepsilon\right)},\qquad \mathrm{Pe}_j=\frac{|F_j|}{\Lambda(o_j,\tau)}
```

A é volume por unidade de deslocamento normalizado, padronizado por hora do dia. Pe compara a pressão direcional F na aproximação ao nível com a liquidez do nível. F é o order flow imbalance acumulado quando há dados de book, ou o z da perna de aproximação quando não há.

## Protocolo comum de inferência e de execução

Cada padrão passa por duas fases: um event study sem execução e, só se este passar, a comparação de políticas de execução. A ordem evita otimizar entradas sobre um efeito que não existe.

### Outcomes sem execução

Para um evento em τ₀ medem-se três outcomes em unidades de σ. O bounce B\_k vale 1 se o preço se afasta k do nível antes de o atravessar em k. As excursões máxima favorável e adversa são medidas num horizonte H. O tempo até ao fill é medido em τ.

### Hierarquia de nulls

| Null | Construção | O que controla |
| --- | --- | --- |
| N0 analítico | Browniano em τ: bounce b/(a+b), sobrevivência erf | Valida o código e dá a referência mínima |
| N1 placebo | Níveis fictícios na mesma trajetória, emparelhados em distância, idade, timeframe e tempo que o preço passou na zona | Vol clustering, regime e ocupação de preço |
| N2 surrogate | Trajetórias com o valor absoluto dos retornos preservado e o sinal aleatorizado; pipeline completo repetido | Memória direcional, mantendo a vol realizada |
| N3 bootstrap | Stationary block bootstrap dos retornos | Dependência genérica de curto prazo |

### Estatísticas

A estatística base é a diferença de taxa de bounce contra o placebo emparelhado, com erros agrupados por dia. O tempo até ao fill entra num modelo de Cox com confluência, timeframe, idade, z do trend e regime de vol.

Um efeito real tem dose–resposta. Cada covariável é testada por quintis com um teste de tendência monótona (Jonckheere–Terpstra).

### Dependência e multiple testing

Eventos sobrepostos recebem peso por unicidade e a validação cruzada é purged com embargo. Todas as variantes ficam registadas antes de correr.

A correção faz-se em três níveis: FDR de Benjamini–Hochberg por família de hipóteses, Reality Check ou SPA para a melhor variante da família, e deflated Sharpe para a estratégia final. Os últimos 30% da amostra ficam intocados e um segundo instrumento e uma segunda exchange replicam o primário fora da amostra.

### Potência

Detetar 53% de bounce contra 50%, a 5% de significância e 80% de potência, exige cerca de 2 200 eventos efetivos. Para 55% bastam cerca de 800. Níveis semanais e mensais não chegam a estes números sem pooling entre ativos.

### Custos

Em cripto o custo base assumido é de 12 bps por round trip taker em BTC e ETH, mais o funding realizado, com sensibilidade de 6 a 24 bps. Em futuros de dívida a unidade é o tick: 1 tick por round trip no Bund, com sensibilidade de 0,5 a 2.

### Formas de execução

A mesma informação admite seis formas de execução. Cada padrão testa as que correspondem à sua hipótese.

| Código | Forma | Aposta implícita | Risco principal |
| --- | --- | --- | --- |
| E1 | Limit no nível | Reação logo no primeiro toque | Seleção adversa: a ordem enche sempre que o nível falha |
| E2 | Confirmação | A reação só conta depois de rejeição visível | Preço pior e trades perdidos |
| E3 | Nível como alvo | O nível atrai o preço | Drift contrário impede o fill |
| E4 | Stop para lá do nível | A quebra acelera por stops | Falsos breakouts |
| E5 | Fade da falsa quebra | Penetração curta seguida de reclaim | Entrar contra uma cascata real |
| E6 | Overlay | A informação só ajusta tamanho, stop ou alvo de uma posição já decidida | Ganho pequeno, sem trade novo |

As saídas têm três famílias, todas com time stop: barreira fixa em múltiplos de σ, próximo nível oposto e trailing por pivots. O sizing é risco constante em vol ou proporcional à probabilidade de um meta-label.

## Padrão A: aberturas de origem de perna não preenchidas

O padrão contém duas afirmações distintas, o íman e a reação, e cada uma tem o seu null. “O nível tende a ser preenchido” é o próprio null browniano; só um hazard diferente desse, ou uma reação diferente do placebo, constitui edge.

### Hipóteses

| Hipótese | Enunciado | Null e teste |
| --- | --- | --- |
| A1 íman | O hazard de fill excede o browniano à mesma distância | Em u = τ/d² todos os níveis colapsam numa só curva, S(u) = erf(1/√(2u)); Kaplan–Meier contra esta curva e contra N1 |
| A2 reação | No primeiro toque o bounce excede 1/2 e excede o placebo | Diferença emparelhada de B\_k contra N1; N2 para a amostra inteira |
| A3 memória | O efeito muda com o número de toques e com a idade | Bounce por ordem do toque e por quintil de idade |
| A4 hierarquia | O efeito cresce com o timeframe e com a velocidade da perna até à confirmação | Tendência monótona em f e no z da perna |
| A5 trend | Níveis deixados para trás por um trend têm probabilidade de fill inferior a 1 | P(fill) contra exp(−2μd), com μ estimado pelo z do trend |

A3 opõe duas leituras. A tese do nível não preenchido privilegia o primeiro toque. A literatura encontra o contrário em ações: bounce mais provável do que cruzamento nos níveis selecionados ([Garzarelli et al.](https://arxiv.org/abs/1110.5197)), probabilidade crescente com bounces anteriores e decrescente com a idade ([Chung e Bellotti](https://arxiv.org/abs/2101.07410)). O teste por ordem do toque decide entre as duas.

### Execução

A1 negoceia-se com E3: entrada no início da retração, com o nível vivo mais próximo como alvo. A2 negoceia-se com E1 (limit no nível, stop a k σ para lá) ou com E2 (entrada após rejeição).

E5 aplica-se quando a penetração fica abaixo de um limiar e a barra fecha de volta. E6 usa o nível só para colocar o alvo ou apertar o stop de uma posição de trend.

O contraste entre E1 e E2 mede o custo da seleção adversa. E1 enche em todas as quebras; E2 paga em preço para as evitar. A comparação reporta-se em expectância por unidade de risco, líquida de custos.

### Variantes

| Dimensão | Base | Alternativas |
| --- | --- | --- |
| Limiar da perna k | 2,0 ATR | 1,5; 2,5; 3,0 |
| Preço do nível | Abertura da barra de origem | Ponto médio do corpo; zona entre abertura e extremo; VWAP da barra |
| Confirmação da perna | Directional change δ | n barras; fecho para lá do pivot anterior |
| Definição de fill | Toque | Fecho através; penetração mínima de x ticks |
| Timeframe | 4h | 1h, diário, semanal, mensal; 5, 15 e 30 minutos |
| Medida de vol | ATR 14 | ATR 20 e 50; variância realizada |
| Relógio | Variância | Volume; calendário como controlo |

## Padrão B: confluência multi-timeframe

A confluência é uma hipótese de dose–resposta: quanto maior Λ no ponto de toque, maior a reação. O risco específico é mecânico, porque os clusters formam-se onde o preço passou mais tempo.

### Hipóteses

| Hipótese | Enunciado | Null e teste |
| --- | --- | --- |
| B1 dose–resposta | O bounce cresce com Λ no toque | Jonckheere–Terpstra por quintis de Λ; logística de B\_k em Λ |
| B2 superaditividade | Um cluster de n níveis reage mais do que o seu membro de maior timeframe sozinho | Logística com n e dummies do timeframe máximo; o coeficiente de n tem de sobreviver |
| B3 diversidade | Tipos diferentes de nível somam mais do que repetições do mesmo tipo | Número de tipos distintos como covariável, controlando n |
| B4 quebra | Um cluster que falha acelera mais do que um nível isolado que falha | Retorno pós-quebra por quintil de Λ |

Os tipos de nível em B3 são: aberturas de origem de perna, máximos e mínimos de pivot, máximo, mínimo e fecho do dia e da semana anteriores, números redondos e VWAP ancorado.

O placebo N1 tem de ser emparelhado em ocupação, medida em tempo ou volume transacionado na zona. Sem esse controlo, B1 confunde confluência com o facto de o preço ter estado ali muito tempo.

B1 e B4 têm mecanismo documentado. Os níveis de suporte e resistência coincidem com picos de depth no book ([Kavajecz e Odders-White](https://ideas.repec.org/a/oup/rfinst/v17y2004i4p1043-1071.html)). Os stop-loss aglomeram-se logo para lá dos níveis e os trends aceleram depois de os cruzar ([Osler](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr125.pdf)).

### Execução

O objeto é uma zona e não uma linha. E1 passa a ser uma escada de limits distribuída pela largura h, com stop único para lá do limite oposto. E2 exige rejeição da zona inteira.

B4 negoceia-se com E4: stop de entrada para lá da zona, na direção da quebra. A combinação de E1 com reversão em E4 testa as duas hipóteses com o mesmo risco inicial.

### Variantes

| Dimensão | Base | Alternativas |
| --- | --- | --- |
| Kernel K | Gaussiano | Retangular; triangular |
| Largura h | 0,25 σ diário | 0,10; 0,50 |
| Peso por timeframe | Proporcional à raiz do timeframe | Igual; proporcional ao timeframe |
| Decaimento θ | Meia-vida de 60 dias | Sem decaimento; 20 dias |
| Tipos incluídos | Só aberturas de origem | Mais pivots; mais dia e semana anteriores; mais números redondos |
| Quantil do cluster | 80% | 70%; 90% |

## Padrão C: estrutura de continuação e trend contra nível

Higher highs e higher lows persistem num passeio aleatório com probabilidade próxima de 0,64, não de 0,50. A estrutura só é informação acima dessa fasquia, e o teste central é a interação entre trend e nível.

### O null da estrutura

Sob o null cada perna vale δ mais um overshoot exponencial independente. Um máximo excede o anterior quando o overshoot da subida excede o da descida precedente, e o mínimo seguinte fica acima quando o overshoot seguinte é menor.

```latex
\text{HH}_i\iff\omega_i>\omega_{i-1},\qquad \text{HL}_{i+1}\iff\omega_{i+1}<\omega_i
```

Os dois eventos partilham ω\_i, logo não são independentes. Uma estrutura intacta em n pernas é uma permutação alternada de n variáveis i.i.d., com probabilidade dada pelos números de Euler E\_n.

```latex
P_n=\frac{E_n}{n!}:\ \tfrac12,\ \tfrac13,\ \tfrac{5}{24},\ \tfrac{2}{15},\dots\qquad \frac{P_{n+1}}{P_n}\longrightarrow\frac{2}{\pi}\approx 0{,}637
```

Depois de um higher high, um browniano faz um higher low com probabilidade 2/3. Um teste que use 1/2 como referência encontra persistência onde não existe.

### Hipóteses

| Hipótese | Enunciado | Null e teste |
| --- | --- | --- |
| C1 persistência | A estrutura continua mais do que no null | Taxa de continuação condicional a n pernas contra P(n+1)/P(n); validação por simulação |
| C2 overshoot | As pernas a favor da estrutura são mais longas do que o null prevê | Distribuição de ω/δ contra Exp(1), separada por pernas a favor e contra |
| C3 regime | O bounce nos níveis cai com Pe e a continuação pós-quebra sobe | Interação Λ × Pe na logística de B\_k |
| C4 pullback | Entradas em retração para um nível vivo, com estrutura intacta, batem breakouts e entradas aleatórias no mesmo estado | Expectância por unidade de risco, emparelhada por estado |
| C5 turning point | A reação nos níveis é mais forte quando a estrutura lenta e a rápida discordam | Bounce por estado: acordo de alta, correção, acordo de baixa, rebound |

C5 transpõe para pivots a classificação de [Goulding, Harvey e Mazzoleni](https://scholars.duke.edu/publication/1586630): quando os sinais de momentum lento e rápido discordam, o mercado está mais provavelmente num turning point. C3 tem um precedente em futuros: juntar changepoint detection a uma rede de momentum melhorou o Sharpe em cerca de um terço em 50 contratos entre 1990 e 2020 ([Wood, Roberts e Zohren](https://arxiv.org/abs/2105.13727)).

### Execução

Três entradas competem sobre a mesma informação de trend. O breakout usa um stop acima do último máximo (E4). O pullback usa um limit no nível vivo ou na zona do último higher low (E1). A mudança de estrutura entra contra o trend no primeiro lower high confirmado.

O stop segue o último pivot confirmado a favor e a saída é a quebra de estrutura. O pullback tem melhor preço mas falha os trends sem retração, por isso reporta-se taxa de captura além de expectância.

### Variantes

| Dimensão | Base | Alternativas |
| --- | --- | --- |
| Threshold δ | 2,0 ATR | 1,0; 1,5; 3,0 |
| Par lento / rápido | Diário / 1h | Semanal / 4h; 4h / 15 minutos |
| Horizonte do z do trend | 60 dias | 20; 250 |
| Definição de F em Pe | z da perna de aproximação | OFI acumulado; volume assinado |
| Pernas mínimas para estrutura | 3 | 2; 4 |

## Padrão D: compressão e breakout

Um triângulo junta duas coisas que se testam em separado: contração da amplitude das pernas e assimetria entre os envelopes. A contração prevê magnitude; só a assimetria pode prever direção.

### Definições

A contração é uma sequência de n pernas alternadas com amplitude estritamente decrescente, em pivots de threshold inferior ao do padrão C. Com pernas i.i.d., o null dá a uma sequência decrescente de n pernas a probabilidade 1/n!.

Os tipos distinguem-se pelas slopes dos envelopes, em unidades de z:

| Tipo | Envelope de máximos | Envelope de mínimos |
| --- | --- | --- |
| Simétrico | Negativa | Positiva |
| Ascendente | Próxima de zero | Positiva |
| Descendente | Negativa | Próxima de zero |
| Wedge | Mesmo sinal da outra, com κ positivo | Mesmo sinal da outra |

Há duas medidas de compressão que não se confundem. C mede oscilação sem progresso, ou seja, autocorrelação negativa no relógio τ. O rácio entre vol curta e vol longa mede contração de vol em tempo de calendário. Um triângulo clássico tem as duas.

### Hipóteses

| Hipótese | Enunciado | Null e teste |
| --- | --- | --- |
| D1 frequência | Contrações de n pernas ocorrem mais do que 1/n! | Contagem contra o null analítico e contra N2 |
| D2 expansão | Depois da compressão, o range seguinte excede o incondicional | Range normalizado nas k barras seguintes contra amostra emparelhada em vol |
| D3 direção | A assimetria dos envelopes prevê o sinal do breakout | Proporção no sentido previsto contra 1/2 e contra a previsão pelo trend anterior |
| D4 follow-through | Após quebra de x σ para lá do envelope, a continuação excede b/(a+b) | Triple barrier a partir da quebra; taxa de falsas quebras |

D2 é em grande parte mean reversion de vol e não constitui edge direcional. O template de teste, distribuição condicional ao padrão contra a incondicional, é o de [Lo, Mamaysky e Wang](https://www.nber.org/papers/w7613), que incluem triângulos entre os dez padrões analisados ([resumo CFA](https://rpc.cfainstitute.org/-/media/documents/article/cfa-digest/2001/dig-v31-n1-811-pdf.pdf)).

### Execução

D2 sozinho só paga com uma posição longa de gamma: stops de entrada dos dois lados ou opções. Em futuros, os dois stops perdem nas falsas quebras o que ganham na expansão, por isso dependem de D4.

D3 permite a forma com melhor relação entre risco e retorno: entrada dentro do padrão, junto ao envelope inclinado, com stop logo para lá dele. As alternativas são o stop de entrada na quebra (E4), o limit no reteste do envelope quebrado (E1) e o fade da falsa quebra (E5).

### Variantes

| Dimensão | Base | Alternativas |
| --- | --- | --- |
| Medida de compressão | Pernas decrescentes | C abaixo do percentil 20; rácio de vol curta sobre longa |
| Número de pernas n | 4 | 3; 5; 6 |
| Threshold dos pivots internos | 1,0 ATR | 0,5; 1,5 |
| Critério de quebra | Fecho para lá do envelope | 0,25 σ ou 0,5 σ para lá; toque |
| Tolerância de slope nula | Módulo abaixo de 0,1 em z | 0,05; 0,2 |
| Ajuste do envelope | Reta pelos dois últimos pivots | Regressão pelos últimos três ou quatro |

## Padrão E: absorção e extremos de volume na abertura

A afirmação é uma interação: absorção num nível prevê reversão mais do que absorção fora de nível e mais do que um toque sem absorção. Sozinha, a absorção prevê apenas ausência de movimento.

### Definição

Com dados de book, absorção é impacto abaixo do esperado: muito order flow imbalance e pouco deslocamento. A referência é a relação linear entre variação de preço e OFI, com slope inversamente proporcional à depth ([Cont, Kukanov e Stoikov](https://arxiv.org/abs/1011.6402)).

```latex
\Delta p_t=\beta_t\,\text{OFI}_t+\varepsilon_t,\qquad a_t=-\operatorname{sign}(\text{OFI}_t)\,\frac{\varepsilon_t}{\sigma_\varepsilon}
```

O score a é positivo quando o preço andou menos do que o fluxo implicava. Sem dados de book usa-se o proxy de barra A, padronizado por hora do dia.

As aberturas relevantes são fixadas ex ante: abertura da sessão europeia, abertura do cash, horas de dados US e abertura das barras de 4h, diária e semanal.

### Hipóteses

As hipóteses deste padrão levam o prefixo Abs para não colidirem com os códigos de execução.

| Hipótese | Enunciado | Null e teste |
| --- | --- | --- |
| Abs1 interação | Absorção num nível prevê bounce mais do que cada fator sozinho | Desenho 2×2 (nível sim ou não, absorção alta ou baixa); coeficiente de interação na logística |
| Abs2 origem | Níveis cuja barra de origem teve volume anormal na abertura reagem mais | Bounce por quintil do z de volume da barra de origem |
| Abs3 range | Absorção fora de nível prevê menor deslocamento por unidade de volume a seguir | Deslocamento normalizado nas k barras seguintes contra amostra emparelhada |
| Abs4 exaustão | Absorção no fim de uma perna longa prevê reversão; a meio da perna prevê continuação | Interação entre absorção e z da perna |

### Execução

A absorção é o gatilho natural de E2: substitui a rejeição visível por um critério mensurável. A entrada faz-se no fecho da barra de absorção ou em limit no seu ponto médio, com stop para lá do extremo da barra.

Esse stop é curto por construção. Melhora o rácio por trade mas aumenta a taxa de stop por ruído, por isso a variante com stop a k σ para lá do nível corre como controlo.

### Dados

As versões com OFI exigem trades e melhor bid e ask do Eurex. O proxy de barra permite um primeiro teste só com volume intradiário, que tem sazonalidade forte e distorção no período de roll.

### Variantes

| Dimensão | Base | Alternativas |
| --- | --- | --- |
| Medida | Volume sobre deslocamento normalizado | Volume sobre range; resíduo de OFI; volume assinado |
| Limiar | z acima de 2,0 | 1,5; 2,5 |
| Barra | 5 minutos | 1; 15 |
| Padronização | Hora do dia | Hora do dia e dia da semana; janela móvel de 20 dias |
| Conjunto de aberturas | Sessão europeia e barras de 4h | Mais diária e semanal; mais horas de dados US |

## Estratégias simples e robustas

As estratégias com evidência mais longa são poucas e simples: trend following de médio prazo, momentum intradiário de fecho, carry e dois efeitos de calendário em dívida. Servem de benchmark que os padrões geométricos têm de bater e de camada de contexto que dá a direção.

### Evidência

| Estratégia | Regra | Evidência | Mecanismo proposto | Fragilidade |
| --- | --- | --- | --- | --- |
| Time series momentum | Sinal do retorno dos últimos 12 meses, holding de 1 mês | Significativo nos 58 futuros testados, com persistência de 1 a 12 meses ([Moskowitz, Ooi e Pedersen](https://papers.ssrn.com/abstract=2089463)); lucrativo desde 1880 ([Hurst, Ooi e Pedersen](https://www.aqr.com/library/journal-articles/a-century-of-evidence-on-trend-following-investing)); t-stat perto de 10 desde 1800 ([Lempérière et al.](https://arxiv.org/abs/1404.3274)) | Sub-reação inicial; especuladores ganham a hedgers | Turning points; os trends curtos perderam força no período recente |
| Blend lento e rápido | Combinar sinais de 12 meses e de 1 mês; o desacordo marca turning point | Velocidades intermédias com Sharpe acima da média dos extremos ([Goulding, Harvey e Mazzoleni](https://scholars.duke.edu/publication/1586630)) | Persistência alta com ruído alto | Evidência central em ações US |
| Momentum de 1 mês em obrigações | Long depois de mês positivo, flat depois de negativo | Quase todo o retorno das Treasuries vem dos meses que seguem um mês positivo; 1971 a 2019 ([Sihvonen](https://cepr.org/index%2ephp/voxeu/columns/yield-curve-momentum-implications-theory-and-practice)) | Autocorrelação nas variações de yield | Efeito não passa do mês seguinte |
| Momentum intradiário de fecho | Nos últimos 30 minutos, posição no sinal do retorno do resto do dia | Mais de 60 futuros, incluindo obrigações, 1974 a 2020 ([Baltussen et al.](https://pure.eur.nl/en/publications/hedging-demand-and-market-intraday-momentum/)) | Hedging de gamma curto | Reverte nos dias seguintes; depende do posicionamento |
| Carry | Long carry alto, short carry baixo | Prevê retornos em todas as classes de ativos e não é explicado por momentum ([Koijen et al.](https://www.nber.org/papers/w19325)) | Prémio de risco | Perde em recessões globais |
| Ciclo de leilões | Short antes do leilão, long depois | Treasuries caem nos dias anteriores e recuperam, com custo de 9 a 18 bp do montante ([Lou, Yan e Zhang](https://researchonline.lse.ac.uk/id/eprint/46329)); ciclo de 3 a 5 dias em Alemanha e Itália ([Beetsma et al.](https://papers.tinbergen.nl/13150.pdf)) | Balanço limitado dos dealers | Amortecido pelas compras do BCE ([CEPR DP14099](https://repec.cepr.org/repec/cpr/ceprdp/DP14099.pdf)) |
| Fim de mês | Comprar nos últimos dias do mês, vender no fecho | Term premium concentrado nos últimos dias ([Hartley e Schwarz](https://rodneywhitecenter.wharton.upenn.edu/wp-content/uploads/2019/12/17-19.Schwarz.pdf)) | Rebalanceamento de índices e window dressing | Resultados ruidosos, com risco de snooping na janela ([CXO](https://www.cxoadvisory.com/bonds/term-premium-end-of-month-effect/)) |

### O que distingue as que duram

As que sobrevivem têm quatro traços: amostra de várias décadas e vários ativos, contraparte identificável que paga o prémio, um ou dois parâmetros, e turnover baixo ou concentrado em janelas líquidas.

As regras técnicas clássicas mostram o contrário. Médias móveis e trading range break tinham forte suporte no Dow de 1897 a 1986 ([Brock, Lakonishok e LeBaron](https://econpapers.repec.org/RePEc:bla:jfinan:v:47:y:1992:i:5:p:1731-64)). Com controlo de false discoveries, ninguém as teria escolhido ex ante e custos baixos anulam-nas ([Bajgrowicz e Scaillet](https://archive-ouverte.unige.ch/unige:79889)).

Desde 2002 quase nenhum mercado desenvolvido é previsível com essas regras ([estudo de 2023 sobre 41 mercados](https://link.springer.com/10.1007/s11408-023-00433-2)). O estudo de 97 preditores de [McLean e Pontiff](https://econpapers.repec.org/RePEc:bla:jfinan:v:71:y:2016:i:1:p:5-32) conclui que os investidores aprendem com a publicação e corroem o efeito.

Duas notas de cautela. O volatility targeting melhora o Sharpe em ações e crédito mas tem efeito negligenciável em obrigações; aí é controlo de risco e não edge ([Harvey et al.](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3175538)). O momentum intradiário com entradas ao longo do dia no SPY é um working paper de um só ativo desde 2007 ([Zarattini, Aziz e Barbon](https://www.alexandria.unisg.ch/handle/20.500.14171/122124)); conta como hipótese.

### Como entram no programa

Têm três funções. A primeira é o benchmark de spanning: só o alfa residual de uma estratégia geométrica conta.

```latex
r^{\text{geo}}_t=\alpha+\beta_1 r^{\text{TSMOM}}_t+\beta_2 r^{\text{intraday}}_t+\beta_3 r^{\text{carry}}_t+\gamma^{\prime}D^{\text{cal}}_t+\varepsilon_t
```

A segunda é a camada de contexto: o sinal de trend e o estado lento e rápido dão a direção, e os padrões A a E fazem timing e sizing. A terceira é o controlo: janelas de leilão, fim de mês e fecho entram como dummies em todos os event studies, porque deslocam o drift local.

### Candidatas a replicar em futuros de dívida

Cada uma usa parâmetros fixados pelos papers, sem otimização.

1. Time series momentum de 12 meses e de 1 mês em Bund, Bobl, Schatz, Buxl, TY, FV e US.
2. Últimos 30 minutos da sessão no sinal do retorno do dia.
3. Ciclo de leilões alemães e do Tesouro US, janela de 3 a 5 dias.
4. Últimos dias do mês.
5. Estado lento e rápido como filtro das quatro anteriores.

## Mini-edges adicionais

Onze efeitos pequenos e baratos de testar alargam o programa: quatro têm evidência publicada em dívida, seis vêm de outros ativos e um é hipótese própria. Cada um tem uma regra de um ou dois parâmetros e um null explícito.

### Catálogo

| ID | Regra | Evidência | Classe | Null e teste |
| --- | --- | --- | --- | --- |
| ME1 Janela FOMC | Long duration do fecho de t−2 ao fecho de t+1 em reuniões agendadas | Quase toda a descida secular das yields US desde 1989 ocorre nesta janela de três dias ([Hillenbrand](https://papers.ssrn.com/abstract=3550593)); cerca de 70% no G10 ([BIS WP 1252](https://www.bis.org/publications/working-paper-1252-monetary-policy-and-secular-decline-long-term-interest-rates-global-perspective.pdf)) | Dívida | Retorno médio dentro contra fora da janela; permutação de datas placebo |
| ME2 Drift pós-FOMC | Após surpresa no target, posição no sentido do movimento do dia durante 20 a 50 dias | Uma surpresa de 10 bp move o 10 anos 1,7 bp no dia e 14 bp ao fim de 50 dias ([Brooks, Katz e Lustig](https://www.nber.org/papers/w25127)) | Dívida | Regressão do retorno acumulado a k dias na surpresa do dia |
| ME3 Concessão intradiária de leilão | Short nas horas antes do leilão, long depois | Yields sobem nas horas anteriores e revertem, em 33 anos de dados intradiários ([Fleming, Liu e Nguyen](https://www.newyorkfed.org/research/staff_reports/sr1188.html)) | Dívida | Event study contra a mesma hora em dias sem leilão |
| ME4 Momentum pré-release | Posição no sinal do retorno dos 30 minutos antes do release, saída minutos depois | Preços movem-se no sentido certo cerca de 30 minutos antes, com perto de 40% do ajuste total, em futuros TY e S&P ([Kurov et al.](https://econpapers.repec.org/RePEc:cup:jfinqa:v:54:y:2019:i:01:p:449-479_00)) | Dívida | Regressão do retorno pós-release no pré-release; placebo em dias sem release |
| ME5 Reversão com volume | Fade do retorno diário quando o volume é anormalmente alto | A autocorrelação diária cai com o volume em índices e ações ([Campbell, Grossman e Wang](https://dash.harvard.edu/bitstream/1/3128710/2/campbell_trading.pdf)) | Outro ativo | Coeficiente de interação entre retorno e volume na previsão do dia seguinte |
| ME6 Pinning de opções | No dia de vencimento, fade dos afastamentos ao strike mais próximo | Futuros S&P puxados para o strike ATM em vencimentos de opções sobre futuros ([Golez e Jackwerth](https://econpapers.repec.org/RePEc:eee:jfinec:v:106:y:2012:i:3:p:566-585)); ausente no S&P entre 2016 e 2025 ([Elms](https://harbourfrontquant.substack.com/p/from-pinning-to-amplification-evidence)) | Outro ativo | Distância do fecho ao strike mais próximo, vencimento contra os outros dias |
| ME7 Opening range breakout | Stop de entrada fora do range dos primeiros N minutos | Testado com bootstrap em futuros de crude ([Holmberg, Lönnbark e Lundström](https://econpapers.repec.org/RePEc:eee:finlet:v:10:y:2013:i:1:p:27-33)) | Outro ativo | Continuação pós-quebra contra b/(a+b) e contra N2 |
| ME8 Sessões e reversão overnight | Retorno por sessão; fade do desequilíbrio da última hora | Em futuros S&P o retorno concentra-se na abertura europeia e reverte o order imbalance do fecho ([NY Fed SR 917](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr917.pdf)) | Outro ativo | Média por sessão com erros HAC; regressão do retorno overnight no volume assinado do fecho |
| ME9 Números redondos e níveis anteriores | Bounce em figuras redondas e no máximo, mínimo e fecho do dia anterior | Take-profits em números redondos e stops logo a seguir, em FX ([Osler](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr125.pdf)) | Outro ativo | Taxa de bounce contra níveis placebo deslocados |
| ME10 Fill do gap de abertura | Fade do gap até ao fecho anterior | Nenhuma encontrada | Hipótese | P(fill na sessão) contra 2(1−Φ(g/√τ)), com g em unidades de vol |
| ME11 Proximidade ao máximo de 252 dias | Long quando o preço está perto do máximo anual | Explica grande parte do momentum em ações ([George e Hwang](https://typeset.io/pdf/the-52-week-high-and-momentum-investing-4u9j16d52p.pdf)) | Outro ativo | Spanning contra time series momentum |

### Fragilidades conhecidas

ME1 decompõe um trend secular de descida de yields, por isso testa-se sem assumir sinal e por subamostra. O efeito concentra-se nas janelas precedidas de notícias macro ([BIS WP 1393](https://www.bis.org/publications/working-paper-1393-us-monetary-policy-macroeconomic-news-and-global-secular-decline-interest-rates.pdf)), o que dá uma versão condicional.

ME2 usa as 157 reuniões agendadas de 1988 a 2008 e precisa de replicação no período posterior. ME4 cobre 2008 a 2014 e depende das práticas de divulgação. Em ME3 a pressão não aumentou nos anos recentes, porque participantes não dealers absorvem mais oferta.

### Ligação aos padrões

ME5 e ME8 são versões diárias da absorção do padrão E. ME9 e ME10 são casos particulares do padrão A com amostra muito maior, logo bons primeiros testes da reação e do íman. ME6 é um íman com mecanismo de hedging identificado.

ME1 a ME4 entram duas vezes: como estratégia e como dummies de calendário em todos os event studies.

## Refinamentos do protocolo

Seis correções tornam os testes mais conservadores antes de irem para dados reais. Todas estão detalhadas no separador de spec.

### Monitorização discreta

Barreiras verificadas no fecho das barras são tocadas menos vezes do que o null contínuo prevê. A correção de [Broadie, Glasserman e Kou](https://econpapers.repec.org/RePEc:bla:mathfi:v:7:y:1997:i:4:p:325-349) afasta a barreira do preço numa fração fixa do desvio-padrão por intervalo.

```latex
b^{\text{adj}}=b+\beta\,\sigma\sqrt{\Delta t},\qquad \beta\approx 0{,}5826
```

Com máximo e mínimo da barra a correção dispensa-se, mas as duas barreiras podem cair na mesma barra. Resolve-se com o timeframe inferior; sem ele conta como perda e reporta-se a fração de eventos ambíguos.

### Fill de ordens limit

Uma ordem limit só conta como executada se o preço negociar pelo menos 1 tick para lá do nível. O toque exato não garante lugar na fila.

### Dois placebos

O placebo em preço desloca o nível real entre 2h e 6h para cada lado, na mesma trajetória. O placebo em tempo coloca um nível à mesma distância em σ, mas a partir de um instante sorteado com o mesmo regime de vol e hora do dia.

O primeiro controla o contexto de aproximação. O segundo controla a mecânica de uma barreira àquela distância.

### Surrogates em dois níveis

N2a aleatoriza o sinal de cada retorno de 5 minutos. N2b aleatoriza o sinal de dias inteiros, preservando a estrutura intradiária. A diferença entre os dois localiza o efeito em memória intradiária ou entre dias.

### Pooling hierárquico

```latex
\operatorname{logit}P(B=1)=\mu+\alpha_{\text{ativo}}+\gamma_{\text{timeframe}}+\beta^{\prime}x,\qquad \alpha,\gamma\sim\mathcal{N}(0,\sigma_{\cdot}^{2})
```

Os efeitos aleatórios por ativo e timeframe encolhem estimativas de células pequenas. Níveis semanais e mensais passam a usar informação dos restantes, e o viés de seleção da melhor variante diminui.

### Tamanho do efeito e uma só passagem

O resultado principal é o efeito em ticks líquidos, com intervalo de confiança por bootstrap agrupado por dia. O holdout abre uma única vez; qualquer segunda passagem conta como trial adicional.

## Universo cripto

O harness corre em cripto, o que mantém os padrões A a E e muda dados, custos e mini-edges. Três diferenças jogam a favor do programa: o mercado é contínuo, o book e as liquidações são observáveis, e há centenas de instrumentos para pooling.

### O que muda

| Dimensão | Futuros de dívida | Cripto | Consequência |
| --- | --- | --- | --- |
| Horário | Sessões e fecho | Contínuo | As aberturas relevantes são as das barras diária, semanal e mensal às 00:00 UTC; não há gaps |
| Continuidade | Rolls trimestrais | Perps sem vencimento | Os níveis não são transladados; o funding entra como custo |
| Microestrutura | Book parcial e pago | Trades, book e liquidações públicos | Padrão E testável com OFI real; cascatas de stops observáveis |
| Descoberta de preço | Um mercado central | Fragmentada | Níveis detetados no perp líder; as outras exchanges replicam |
| Custos | Ticks | Fees em bps e funding | Efeitos medidos em bps líquidos |
| Amostra | Décadas, poucos ativos | Poucos anos, centenas de ativos | Potência por pooling; universo point-in-time |
| Alavancagem | Margem institucional | Retalho alavancado com liquidação automática | Preços de liquidação funcionam como clusters de stops |

Duas destas linhas têm evidência direta. Os perps e futuros das exchanges não reguladas lideram a descoberta de preço do bitcoin, e a CME e o spot US reagem ([Alexander e Heck](https://papers.ssrn.com/author=3583843)). O funding paga-se tipicamente de 8 em 8 horas e aproxima a média do spread entre perp e spot nesse período ([He et al.](https://arxiv.org/html/2212.06888v5)).

### O que a literatura de cripto diz sobre análise técnica

A evidência é mais favorável a trend simples do que a níveis. Um estudo de quase 15 000 regras encontra previsibilidade em todas as classes de regras, mas nenhuma para o bitcoin no período fora da amostra ([Hudson e Urquhart](https://link.springer.com/article/10.1007/s10479-019-03357-1)).

Os números redondos mostram clustering forte, com mais de 10% dos preços a terminar em 00, mas sem padrão de retorno significativo a seguir ([Urquhart](https://centaur.reading.ac.uk/79176)). As anomalias de hora e de dia da semana existem pontualmente e não persistem ([Baur et al.](https://econpapers.repec.org/RePEc:eee:finlet:v:31:y:2019:i:c:p:78-92)).

### Benchmarks de cripto

| ID | Regra | Evidência |
| --- | --- | --- |
| CB1 | Time series momentum de 28 dias | Momentum de série temporal significativo à frequência diária e semanal ([Liu e Tsyvinski](https://www.nber.org/system/files/working_papers/w24877/w24877.pdf)) |
| CB2 | Média móvel de 20 dias em BTC | Regras de média móvel preveem retornos do bitcoin ([Detzel et al.](https://profiles.wustl.edu/en/publications/learning-and-predictability-via-technical-analysis-evidence-from-/)) |
| CB3 | Momentum cross-sectional de 3 semanas | Mercado, dimensão e momentum captam a cross-section dos retornos ([Liu, Tsyvinski e Wu](https://www.nber.org/papers/w25882.pdf)) |
| CB4 | Reversão de 1 dia em moedas ilíquidas | O retorno do dia anterior prevê reversão, exceto nas maiores moedas, que mostram momentum ([Zaremba et al.](https://ideas.repec.org/a/eee/finana/v78y2021ics1057521921002349.html)); a reversão concentra-se nos pares de menor atividade ([Bianchi, Babiak e Dickerson](https://www.cerge-ei.cz/pdf/wp/Wp730.pdf)) |
| CB5 | Carry de spot contra perp | Carry médio acima de 10% ao ano, ligado a procura alavancada de retalho e a capital de arbitragem escasso ([Schmeling, Schrimpf e Todorov](https://www.bis.org/publications/working-paper-1087-crypto-carry)) |
| CB6 | Momentum intradiário | Existe em bitcoin e vem de liquidity provision ([Shen, Urquhart e Wang](https://research.birmingham.ac.uk/en/publications/bitcoin-intraday-time-series-momentum/)) |

### Mini-edges de cripto

| ID | Regra | Evidência | Classe |
| --- | --- | --- | --- |
| CE1 | Fade do funding extremo | O carry tem poder preditivo sobre crashes ([BIS WP 1087](https://bis.org/publ/work1087.htm)) | Cripto |
| CE2 | Retorno em torno do timestamp de funding | Periodicidade de vol e volume dentro da hora, possivelmente ligada ao funding ([Hansen, Kim e Kimbrough](https://arxiv.org/pdf/2109.12142v2.pdf)) | Hipótese em retornos |
| CE3 | Fade depois de cascata de liquidações | As liquidações transformam quedas em vendas forçadas ([Zhang e Wang](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7718598)); os drawdowns de perps revertem depressa ([AEA 2026](https://www.aeaweb.org/conference/2026/program/paper/ByyFEfr4)) | Cripto, recente |
| CE4 | Estados de open interest contra preço | Nenhuma encontrada | Hipótese |
| CE5 | Reversão do prémio perp contra índice | Desvios aos preços de no-arbitrage dos perps ([He et al.](https://arxiv.org/abs/2212.06888)) | Cripto |
| CE6 | Lead-lag entre o perp líder e os restantes | Perps offshore lideram; CME e spot reagem ([Alexander e Heck](https://papers.ssrn.com/author=3583843)) | Cripto |
| CE7 | Pinning e max pain no vencimento | Num teste de praticante, BTC terminou mais perto do max pain em 36% dos vencimentos e ETH em 44% ([Basis](https://basischarts.com/options/bitcoin-options-expiry)) | Evidência contra |
| CE8 | Gamma dos dealers e momentum intradiário | Mecanismo documentado em futuros tradicionais | Hipótese |
| CE9 | Bounce em números redondos | Clustering sem padrão de retorno ([Urquhart](https://centaur.reading.ac.uk/79176)) | Evidência contra |
| CE10 | Fill do gap de fim de semana da CME | Taxas de fill citadas de 70% a mais de 90%; a CME passou a negociar sem pausa em 2026 ([Yahoo Finance](https://finance.yahoo.com/markets/crypto/articles/bitcoin-first-cme-gap-free-174649486.html)) | Só histórico |
| CE11 | Retorno por janela UTC e fim de semana | Anomalias pontuais sem persistência ([Baur et al.](https://econpapers.repec.org/RePEc:eee:finlet:v:31:y:2019:i:c:p:78-92)) | Evidência contra |
| CE12 | Reversão condicionada a volume e a fluxo taker | Evidência em ações ([Campbell, Grossman e Wang](https://dash.harvard.edu/bitstream/1/3128710/2/campbell_trading.pdf)) | Outro ativo |

### Leitura

Três mini-edges têm evidência contra e ficam no programa por serem baratos e por testarem diretamente a tese dos níveis. CE10 é o melhor exemplo: uma taxa de fill de 70% a 90% parece forte, mas um passeio aleatório também preenche quase todos os gaps, e só a comparação com o null de primeira passagem decide.

Cripto acrescenta dois tipos de nível ao padrão B: clusters de preços de liquidação e strikes de open interest elevado. Os mini-edges de dívida ME1 a ME11 ficam como segundo universo; em cripto, os releases macro US entram só como dummies.

## Matriz de variantes e ordem de testes

O orçamento de informação é de 147 testes registados no universo cripto: 40 especificações base (22 de padrões, 6 benchmarks e 12 mini-edges) e 107 variantes de uma dimensão de cada vez. Procura-se um planalto de resultados e não um pico.

### Orçamento por padrão

| Padrão | Hipóteses base | Perturbações | Hipótese primária | Execuções a comparar |
| --- | --- | --- | --- | --- |
| A, níveis não preenchidos | 5 | 22 | A2 reação | E1, E2, E3, E5, E6 |
| B, confluência | 4 | 13 | B1 dose–resposta | E1, E2, E4 |
| C, estrutura e regime | 5 | 11 | C3 regime | E1, E4, mudança de estrutura |
| D, compressão | 4 | 14 | D3 direção | E1, E4, E5, entrada interior |
| E, absorção | 4 | 11 | Abs1 interação | E2 com dois stops |
| Benchmarks simples | 6 | 12 | Cada um, com a regra do paper | A da própria regra |
| Mini-edges | 12 | 24 | Cada um, com a regra do paper | A da própria regra |

As perturbações aplicam-se só à hipótese primária de cada padrão. As execuções só correm para hipóteses que passam, e cada uma conta como trial adicional no deflated Sharpe.

### Regra de robustez

Uma hipótese primária passa com três condições em simultâneo. A base é significativa a FDR de 10%. Pelo menos dois terços das perturbações têm o mesmo sinal. O efeito mediano das perturbações é pelo menos metade do efeito base.

### Ordem

1. Infraestrutura: séries por instrumento e exchange, relógio τ, pivots e simuladores de null. O critério de aceitação é recuperar 1/2, 2/3 e Exp(1) num browniano simulado.
2. Benchmarks simples e mini-edges nos mesmos dados.
3. Padrão C, nulls de estrutura: maior amostra e nenhum dado adicional.
4. Padrão A no perp BTCUSDT a 1h e 4h, com replicação em ETHUSDT e na Bybit.
5. Padrão B sobre os níveis que passarem em A.
6. Padrão D.
7. Padrão E, quando houver dados de trades e de book.
8. Meta-label com as hipóteses sobreviventes, comparação de execuções e custos.
9. Holdout de 30% e paper trading.

## Riscos, viabilidade e critérios de paragem

O programa é viável como overlay de timing e sizing sobre uma direção dada pelas estratégias simples, e pouco provável como alfa autónomo de padrões. Cada padrão tem critérios de paragem fixados antes de correr.

### Critérios de paragem

Um padrão é abandonado se qualquer uma destas condições se verificar:

1. A hipótese primária não se distingue do placebo N1 a FDR de 10% na especificação base.
2. Mais de um terço das perturbações troca de sinal.
3. O efeito não replica no segundo mercado.
4. A expectância líquida ao custo base é nula ou negativa em todas as formas de execução.
5. O deflated Sharpe da melhor execução fica abaixo de 0,95.
6. O alfa na regressão de spanning não é significativo.

### Riscos

| Risco | Efeito | Mitigação |
| --- | --- | --- |
| Forking paths | Falsos positivos | Registo prévio, FDR, deflated Sharpe e holdout |
| Amostra curta em níveis semanais e mensais | Potência insuficiente | Pooling entre ativos em unidades de vol; reportar intervalos de confiança |
| Roll | Níveis deslocados | Contrato não ajustado e translação pelo gap |
| Sobrevivência dos níveis | Condicionar em “ainda não preenchido” usa informação futura | Datar na confirmação; avaliar só o toque seguinte |
| Dados de book | Padrão E limitado ao proxy | Proxy de barra primeiro; dados de book só se Abs1 passar |
| Mudança de regime | Efeito estimado num regime não vale noutro | Subamostras por regime de política do BCE e de vol |
| Decaimento | O efeito desaparece com o uso | Taxa de bounce em janela móvel contra N1 |
| Capacidade | Efeito de poucos ticks | Medir em ticks líquidos; tamanho compatível com a depth no nível |

### O que a evidência suporta

A reação intradiária em níveis tem mecanismo e evidência, mas a significância dura horas e não dias ([Osler](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr150.pdf)). A direção de médio prazo tem a evidência mais longa de todas, no trend following.

A combinação natural é usar a segunda para escolher o lado e a primeira para escolher o momento e o tamanho.

## Referências

### Padrões, inferência e validação

- Lo, Mamaysky e Wang (2000), [Foundations of Technical Analysis](https://www.nber.org/papers/w7613)
- Fu, Chung, Luk e Ng (2007), [Stock time series pattern matching](https://repository.vtc.edu.hk/ive-it-sp/4)
- Jiang, Kelly e Xiu (2023), [(Re-)Imag(in)ing Price Trends](https://papers.ssrn.com/abstract=3756587)
- Shi et al. (2025), [Kronos: A Foundation Model for the Language of Financial Markets](https://arxiv.org/abs/2508.02739)
- Brock, Lakonishok e LeBaron (1992), [Simple Technical Trading Rules](https://econpapers.repec.org/RePEc:bla:jfinan:v:47:y:1992:i:5:p:1731-64)
- Bajgrowicz e Scaillet (2012), [Technical trading revisited](https://archive-ouverte.unige.ch/unige:79889)
- McLean e Pontiff (2016), [Does Academic Research Destroy Stock Return Predictability?](https://econpapers.repec.org/RePEc:bla:jfinan:v:71:y:2016:i:1:p:5-32)
- López de Prado (2018), [Advances in Financial Machine Learning](https://toc.uni.li/FLMF049641.pdf)

### Microestrutura dos níveis

- Osler (2003), [Currency Orders and Exchange Rate Dynamics](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr125.pdf)
- Osler (2005), [Stop-Loss Orders and Price Cascades](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr150.pdf)
- Kavajecz e Odders-White (2004), [Technical Analysis and Liquidity Provision](https://ideas.repec.org/a/oup/rfinst/v17y2004i4p1043-1071.html)
- Garzarelli, Cristelli, Pompa, Zaccaria e Pietronero (2014), [Memory effects in stock price dynamics](https://arxiv.org/abs/1110.5197)
- Chung e Bellotti (2021), [Evidence and Behaviour of Support and Resistance Levels](https://arxiv.org/abs/2101.07410)
- Cont, Kukanov e Stoikov (2014), [The Price Impact of Order Book Events](https://arxiv.org/abs/1011.6402)
- Donier, Bonart, Mastromatteo e Bouchaud (2015), [A fully consistent, minimal model for non-linear market impact](https://arxiv.org/abs/1412.0141v4)

### Geometria e tempo

- Glattfelder, Dupuis e Olsen (2011), [Patterns in high-frequency FX data](https://ar5iv.labs.arxiv.org/html/0809.1040)
- Glattfelder e Olsen (2024), [The Theory of Intrinsic Time](https://arxiv.org/pdf/2406.07354)
- Gyurkó, Lyons, Kontkowski e Field (2013), [Extracting information from the signature of a financial data stream](https://arxiv.org/abs/1307.7244)
- Futter, Horvath e Wiese (2023), [Signature Trading](https://arxiv.org/pdf/2308.15135)
- Gidea e Katz (2018), [Topological Data Analysis of Financial Time Series](https://arxiv.org/abs/1703.04385v1)

### Trend e regime

- Moskowitz, Ooi e Pedersen (2012), [Time Series Momentum](https://papers.ssrn.com/abstract=2089463)
- Hurst, Ooi e Pedersen (2017), [A Century of Evidence on Trend-Following Investing](https://www.aqr.com/library/journal-articles/a-century-of-evidence-on-trend-following-investing)
- Lempérière, Deremble, Seager, Potters e Bouchaud (2014), [Two centuries of trend following](https://arxiv.org/abs/1404.3274)
- Goulding, Harvey e Mazzoleni (2023), [Momentum turning points](https://scholars.duke.edu/publication/1586630)
- Wood, Roberts e Zohren (2021), [Slow Momentum with Fast Reversion](https://arxiv.org/abs/2105.13727)
- Sihvonen (2024), [Yield curve momentum](https://cepr.org/index%2ephp/voxeu/columns/yield-curve-momentum-implications-theory-and-practice)

### Fluxos, carry e calendário

- Baltussen, Da, Lammers e Martens (2021), [Hedging demand and market intraday momentum](https://pure.eur.nl/en/publications/hedging-demand-and-market-intraday-momentum/)
- Koijen, Moskowitz, Pedersen e Vrugt (2018), [Carry](https://www.nber.org/papers/w19325)
- Lou, Yan e Zhang (2013), [Anticipated and repeated shocks in liquid markets](https://researchonline.lse.ac.uk/id/eprint/46329)
- Beetsma, Giuliodori, de Jong e Widijanto (2013), [Price Effects of Sovereign Debt Auctions in the Euro-zone](https://papers.tinbergen.nl/13150.pdf)
- Hartley e Schwarz (2019), [Predictable End-of-Month Treasury Returns](https://rodneywhitecenter.wharton.upenn.edu/wp-content/uploads/2019/12/17-19.Schwarz.pdf)
- Harvey, Hoyle, Korgaonkar, Rattray, Sargaison e Van Hemert (2018), [The Impact of Volatility Targeting](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3175538)
- Zarattini, Aziz e Barbon (2024), [Beat the Market: An Effective Intraday Momentum Strategy for SPY](https://www.alexandria.unisg.ch/handle/20.500.14171/122124)

### Mini-edges e protocolo

- Hillenbrand (2025), [The Fed and the Secular Decline in Interest Rates](https://papers.ssrn.com/abstract=3550593)
- Hofmann, Li e Wu (2026), [Monetary Policy and the Secular Decline in Long-Term Interest Rates: A Global Perspective](https://www.bis.org/publications/working-paper-1252-monetary-policy-and-secular-decline-long-term-interest-rates-global-perspective.pdf)
- BIS Working Paper 1393, [U.S. monetary policy, macroeconomic news and the global secular decline in interest rates](https://www.bis.org/publications/working-paper-1393-us-monetary-policy-macroeconomic-news-and-global-secular-decline-interest-rates.pdf)
- Brooks, Katz e Lustig (2018), [Post-FOMC Announcement Drift in U.S. Bond Markets](https://www.nber.org/papers/w25127)
- Fleming, Liu e Nguyen (2026), [Intraday Price Pressure and Order Flow Around U.S. Treasury Auctions](https://www.newyorkfed.org/research/staff_reports/sr1188.html)
- Kurov, Sancetta, Strasser e Wolfe (2019), [Price Drift Before U.S. Macroeconomic News](https://econpapers.repec.org/RePEc:cup:jfinqa:v:54:y:2019:i:01:p:449-479_00)
- Campbell, Grossman e Wang (1993), [Trading Volume and Serial Correlation in Stock Returns](https://dash.harvard.edu/bitstream/1/3128710/2/campbell_trading.pdf)
- Golez e Jackwerth (2012), [Pinning in the S&P 500 futures](https://econpapers.repec.org/RePEc:eee:jfinec:v:106:y:2012:i:3:p:566-585)
- Holmberg, Lönnbark e Lundström (2013), [Assessing the profitability of intraday opening range breakout strategies](https://econpapers.repec.org/RePEc:eee:finlet:v:10:y:2013:i:1:p:27-33)
- Federal Reserve Bank of New York, Staff Report 917, [The Overnight Drift](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr917.pdf)
- George e Hwang (2004), [The 52-Week High and Momentum Investing](https://typeset.io/pdf/the-52-week-high-and-momentum-investing-4u9j16d52p.pdf)
- Broadie, Glasserman e Kou (1997), [A Continuity Correction for Discrete Barrier Options](https://econpapers.repec.org/RePEc:bla:mathfi:v:7:y:1997:i:4:p:325-349)

### Cripto

- Liu e Tsyvinski (2018), [Risks and Returns of Cryptocurrency](https://www.nber.org/system/files/working_papers/w24877/w24877.pdf)
- Liu, Tsyvinski e Wu (2022), [Common Risk Factors in Cryptocurrency](https://www.nber.org/papers/w25882.pdf)
- Detzel, Liu, Strauss, Zhou e Zhu (2021), [Learning and predictability via technical analysis](https://profiles.wustl.edu/en/publications/learning-and-predictability-via-technical-analysis-evidence-from-/)
- Hudson e Urquhart (2021), [Technical trading and cryptocurrencies](https://link.springer.com/article/10.1007/s10479-019-03357-1)
- Schmeling, Schrimpf e Todorov (2023), [Crypto carry](https://www.bis.org/publications/working-paper-1087-crypto-carry)
- He, Manela, Ross e von Wachter (2024), [Fundamentals of Perpetual Futures](https://arxiv.org/abs/2212.06888)
- Alexander e Heck (2020), [Price Discovery in Bitcoin: The Impact of Unregulated Markets](https://papers.ssrn.com/author=3583843)
- Shen, Urquhart e Wang (2022), [Bitcoin intraday time series momentum](https://research.birmingham.ac.uk/en/publications/bitcoin-intraday-time-series-momentum/)
- Zaremba, Bilgin, Long, Mercik e Szczygielski (2021), [Up or down? Short-term reversal, momentum, and liquidity effects in cryptocurrency markets](https://ideas.repec.org/a/eee/finana/v78y2021ics1057521921002349.html)
- Bianchi, Babiak e Dickerson, [Trading Volume and Liquidity Provision in Cryptocurrency Markets](https://www.cerge-ei.cz/pdf/wp/Wp730.pdf)
- Urquhart (2017), [Price clustering in Bitcoin](https://centaur.reading.ac.uk/79176)
- Baur, Cahill, Godfrey e Liu (2019), [Bitcoin time-of-day, day-of-week and month-of-year effects](https://econpapers.repec.org/RePEc:eee:finlet:v:31:y:2019:i:c:p:78-92)
- Hansen, Kim e Kimbrough (2021), [Periodicity in Cryptocurrency Volatility and Liquidity](https://arxiv.org/pdf/2109.12142v2.pdf)
- Zhang e Wang (2026), [The Anatomy of Liquidation Cascades](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7718598)
- CME Group (2026), [Aligning Cryptocurrency Derivatives with Spot Markets](https://www.cmegroup.com/articles/2026/aligning-cryptocurrency-derivatives-with-spot-markets-measuring-the-247-trading-opportunity.html)

# Spec de teste para o harness

## 1. Mandato e regras

Este separador é a especificação executável do programa descrito no separador principal. O agente implementa os objetos, valida-os em dados simulados, corre os testes registados em dados reais e devolve resultados no formato da secção 10.

A ordem de trabalho é fixa: secção 6 (aceitação), benchmarks e mini-edges da secção 8, padrões da secção 7, execução da secção 9 e, no fim, holdout.

### Regras fixas

1. Nada usa informação futura. Todo o objeto tem um timestamp de disponibilidade `t_avail` e só entra em decisões com timestamp estritamente posterior.
2. Os testes de aceitação da secção 6 passam antes de qualquer dado real ser lido.
3. A especificação base de cada teste corre antes das variantes. As variantes correm todas, mesmo que a base falhe, e todas são reportadas.
4. Os parâmetros base não mudam depois de vistos resultados. Uma alteração cria um novo ID no ledger.
5. O holdout são os últimos 30% de cada série, por tempo. Não é lido até o gate G4 o autorizar.
6. Resultados sem custos são limite superior. O resultado base inclui os custos da secção 9.
7. Todo o resultado reporta n bruto, n efetivo, efeito, intervalo de confiança a 95%, p-value contra cada null aplicável e fração de eventos ambíguos.
8. Qualquer desvio dos dados ao contrato da secção 2 é reportado antes de correr e nunca corrigido em silêncio.
9. O código é determinístico: seeds fixas e gravadas no ledger.
10. Nenhum teste fora do registo corre sem ser acrescentado primeiro ao ledger.

### Notação

| Símbolo | Significado | Base |
| --- | --- | --- |
| f | Timeframe da barra | 4h e 1h |
| ATR\_f | Average true range de 14 barras do timeframe f, sem a barra corrente | 14 |
| σ\_d | Vol diária prevista em log-preço, causal | EWMA, meia-vida de 20 dias |
| δ | Threshold de reversão dos pivots | 2,0 ATR\_f |
| k | Limiar da perna que cria um nível | 2,0 ATR\_f |
| h | Largura do kernel de confluência | 0,25 σ\_d em preço |
| τ | Relógio de variância prevista acumulada | Secção 3 |
| B | Outcome de bounce: +1, −1 ou 0 | Barreiras de 1,0 ATR\_f, 20 barras |

## 2. Contrato de dados

O universo do harness é cripto: spot, perps, futuros datados e opções em Binance, Bybit e outras exchanges. O mínimo para correr são barras de 5 minutos por instrumento e por exchange e a tabela de instrumentos. Funding, open interest, liquidações, trades e book alargam o que pode ser testado.

### Tabelas

| Tabela | Campos | Obrigatória | Usada em |
| --- | --- | --- | --- |
| `instruments` | `venue`, `symbol`, `type`, `base`, `quote`, `settle`, `tick_size`, `contract_size`, `list_ts`, `delist_ts`, `expiry_ts`, `strike`, `cp`, `funding_interval_h`, `maker_fee_bps`, `taker_fee_bps` | Sim | Universo e custos |
| `bars_5m` | `ts_utc`, `venue`, `symbol`, `open`, `high`, `low`, `close`, `volume_base`, `volume_quote`, `n_trades`, `taker_buy_volume` | Sim | Tudo |
| `funding` | `ts_utc`, `venue`, `symbol`, `funding_rate` | Para perps | Custos, CB5, CE1, CE2 |
| `open_interest` | `ts_utc`, `venue`, `symbol`, `oi_contracts`, `oi_usd` | Não | CE4 e covariáveis |
| `liquidations` | `ts_utc`, `venue`, `symbol`, `side`, `price`, `size` | Não | CE3, B4, padrão E |
| `mark_index` | `ts_utc`, `venue`, `symbol`, `mark_price`, `index_price` | Não | CE5 |
| `trades` | `ts_utc`, `venue`, `symbol`, `price`, `size`, `aggressor_side` | Não | OFI e padrão E |
| `book_l2` | `ts_utc`, `venue`, `symbol`, níveis de bid e ask com preço e quantidade | Não | Padrão E; depth real em B1 |
| `options_chain` | `ts_utc`, `venue`, `underlying`, `expiry_ts`, `strike`, `cp`, `bid`, `ask`, `mark_iv`, `open_interest`, `volume` | Não | CE7, CE8, tipos de nível em B3 |
| `cme_bars` | Barras do futuro de bitcoin da CME até maio de 2026 | Não | CE10 |
| `cal_macro` | `date`, `time_utc`, `release`, `country`, incluindo reuniões do FOMC | Não | Dummies |
| `cal_events` | `ts_utc`, `venue`, `symbol`, `event`: listagem, deslistagem, paragem da exchange, mudança de tick ou de intervalo de funding | Sim | Exclusões |

O campo `type` distingue spot, perp linear, perp inverse, futuro linear, futuro inverse e opção.

### Universo em três níveis

| Nível | Instrumentos | Uso |
| --- | --- | --- |
| T1 | Perps lineares de BTC e ETH na Binance; o primário é BTCUSDT | Especificação base de todos os padrões |
| T2 | Os 30 perps lineares com maior mediana de volume em USD a 30 dias, recalculada mensalmente só com dados passados | Replicação e pooling hierárquico |
| T3 | Todos os instrumentos com pelo menos 180 dias de histórico e volume mediano diário acima de um limiar fixado ex ante | Testes cross-sectional |

A Bybit replica T1 e T2 nos mesmos símbolos. Spot, futuros datados e opções entram como fontes de informação: prémio, base, strikes e gamma.

### Regras de qualidade

1. Todos os timestamps estão em UTC. O dia vai das 00:00 às 24:00 UTC.
2. O universo é point-in-time: instrumentos deslistados ficam na amostra até à data de deslistagem.
3. Os primeiros 30 dias depois da listagem ficam fora dos testes de níveis.
4. Barras em períodos de paragem ou manutenção da exchange são marcadas e excluídas, nunca interpoladas.
5. Volumes de exchanges secundárias não entram em rankings de liquidez.
6. Contratos inverse registam P&L em coin e em USD.
7. O histórico começa no início de cada instrumento. Com menos de 3 anos, o agente reporta a potência disponível antes de correr.

## 3. Pré-processamento

O pré-processamento produz as séries por instrumento, a vol causal, o relógio τ, as barras de timeframe superior e as séries derivadas de perps. O mercado é contínuo: não há sessões nem gaps, e os perps não têm rolls.

### 3.1 Continuidade por tipo de instrumento

1. Spot e perps são séries contínuas. Os níveis nunca são transladados.
2. Futuros datados tratam-se por contrato. O contrato ativo é o de maior volume no dia anterior e o roll acontece quando o seguinte teve maior volume em dois dias consecutivos.
3. No roll de um futuro datado, os níveis vivos em preço são transladados pelo gap entre contratos na última barra comum. Retornos nunca cruzam contratos.
4. Mudanças de tick ou de multiplicador vêm de `cal_events` e não alteram preços.

### 3.2 Vol e relógio

```python
r[d, b]   = log(close[d, b] / close[d, b-1])        # barra b de 5 min do dia UTC d
RV[d]     = sum_b r[d, b]**2
var_d[d]  = EWMA(RV[:d], half_life=20)              # só dias anteriores a d
s[d, b]   = median(r[e, b]**2 / RV[e] for e in últimos 60 dias antes de d do mesmo tipo)
            # tipo: dia útil ou fim de semana
s[d, :]   = s[d, :] / sum_b s[d, b]                 # soma 1 ao longo do dia
v[d, b]   = var_d[d] * s[d, b]                      # variância prevista da barra
tau       = cumsum(v) ao longo de todas as barras
sigma_d[d]= sqrt(var_d[d])                          # vol diária em log-preço
```

O relógio τ é variância prevista e não realizada, logo é conhecido antes de cada barra. Uma distância em unidades de σ é `d_sigma = abs(log(p1 / p0)) / sigma_d`.

### 3.3 Barras de timeframe superior

As barras de 15 e 30 minutos, 1h, 4h, diária, semanal e mensal agregam-se das de 5 minutos, ancoradas às 00:00 UTC. As de 4h começam às 00, 04, 08, 12, 16 e 20; a semanal à segunda-feira; a mensal no dia 1.

É a convenção dos gráficos de cripto, por isso reproduz níveis marcados à mão. `ATR_f` no instante t usa as 14 barras fechadas anteriores do timeframe f.

### 3.4 Janelas e relógios de eventos

Em vez de sessões há quatro janelas em UTC e três relógios de eventos. Os valores são de configuração.

| Objeto | Por omissão |
| --- | --- |
| Janela Ásia | 00:00 a 08:00 UTC |
| Janela Europa | 08:00 a 13:00 UTC |
| Janela US | 13:00 a 21:00 UTC |
| Janela tardia | 21:00 a 24:00 UTC |
| Funding | Timestamps da tabela `funding`; tipicamente 00:00, 08:00 e 16:00 UTC |
| Vencimento de opções | `expiry_ts` de cada instrumento; 08:00 UTC na Deribit |
| Fim de semana | Sábado 00:00 a segunda-feira 00:00 UTC |

### 3.5 Séries derivadas

```python
premium   = (mark_price - index_price) / index_price
fund_ann  = funding_rate * (24 / funding_interval_h) * 365
basis_ann = (F / S - 1) * 365 / days_to_expiry                 # futuros datados
d_oi      = log(oi_usd[t] / oi_usd[t - 1])
liq_int   = liq_usd(5 min) / median(liq_usd de 5 min nos 30 dias anteriores)
taker_imb = 2 * taker_buy_volume / volume_base - 1             # entre -1 e +1
```

### 3.6 Partição da amostra e regimes

O treino são os primeiros 70% de cada série por tempo e o holdout os últimos 30%. Cinco dias de cada lado da fronteira são descartados. Dentro do treino, a validação cruzada é purged, com embargo igual ao horizonte máximo do outcome.

Os regimes são os tercis do retorno de 180 dias de BTC, com limites calculados só no treino. Todos os resultados reportam-se também por regime.

## 4. Algoritmos dos objetos

Os objetos constroem-se por esta ordem: pivots, níveis, confluência, estado de estrutura, compressão e absorção. O pseudocódigo fixa as escolhas que mudariam resultados; o resto é livre.

### 4.1 Pivots por directional change

O extremo usa máximos e mínimos; a confirmação usa o fecho. Um pivot nunca é confirmado na barra em que o extremo foi feito.

```python
def dc_pivots(bars, delta):
    # bars: barras de um timeframe f, em preço
    # delta[i]: 2.0 * ATR_f conhecido no fecho da barra i-1
    piv = []                                   # (tipo, preço, i_ext, i_conf)
    mode = None
    hi, i_hi, lo, i_lo = bars[0].high, 0, bars[0].low, 0
    for i in range(1, len(bars)):
        b, d = bars[i], delta[i]
        if mode is None:
            if b.high > hi: hi, i_hi = b.high, i
            if b.low  < lo: lo, i_lo = b.low,  i
            if i_hi < i and hi - b.close >= d:
                piv.append(("H", hi, i_hi, i)); mode = "down"
                ext, i_ext = min_low(bars, i_hi + 1, i)
            elif i_lo < i and b.close - lo >= d:
                piv.append(("L", lo, i_lo, i)); mode = "up"
                ext, i_ext = max_high(bars, i_lo + 1, i)
        elif mode == "up":
            if b.high > ext: ext, i_ext = b.high, i
            if i_ext < i and ext - b.close >= d:
                piv.append(("H", ext, i_ext, i)); mode = "down"
                ext, i_ext = min_low(bars, i_ext + 1, i)
        else:
            if b.low < ext: ext, i_ext = b.low, i
            if i_ext < i and b.close - ext >= d:
                piv.append(("L", ext, i_ext, i)); mode = "up"
                ext, i_ext = max_high(bars, i_ext + 1, i)
    return piv
```

O `t_avail` de um pivot é o fecho da barra `i_conf`. `min_low` e `max_high` devolvem o extremo e o seu índice no intervalo fechado indicado.

### 4.2 Níveis de origem de perna

Cada pivot confirmado origina uma perna no sentido oposto ao do pivot: um mínimo origina uma perna de alta. O nível é a abertura da primeira barra dessa perna.

```python
def leg_origin_levels(bars, piv, tau, k=2.0):
    out = []
    for (typ, px, i_ext, i_conf) in piv:
        dirn = +1 if typ == "L" else -1        # +1: nível de suporte
        # barra de origem: primeira em [i_ext, i_conf] que fecha no sentido da perna
        j = first(i for i in range(i_ext, i_conf + 1)
                  if dirn * (bars[i].close - bars[i].open) > 0)
        p = bars[j].open
        # nascimento: confirmação do pivot e perna com pelo menos k ATR
        i_birth = first(m for m in range(i_conf, len(bars))
                        if dirn * (bars[m].close - px) >= k * ATR[m])
        if next pivot is confirmed before i_birth: continue      # a perna nunca chegou a k ATR
        # nado-morto: o preço voltou ao nível antes de este ser conhecido
        back = [bars[m].low <= p if dirn > 0 else bars[m].high >= p
                for m in range(j + 1, i_birth + 1)]
        z_leg = log(bars[i_birth].close / px) / sqrt(tau[i_birth] - tau[i_ext])
        out.append(Level(price=p, dirn=dirn, tf=f, i_origin=j, t_avail=close_ts(i_birth),
                         z_leg=z_leg, stillborn=any(back)))
    return out
```

A dimensão final da perna só se conhece depois, por isso não entra em decisões. O que se conhece no nascimento é a velocidade `z_leg`, e é essa que substitui a dimensão nas hipóteses A4 e na confluência.

O ciclo de vida do nível segue em barras de 5 minutos:

1. Níveis nados-mortos são contados e excluídos.
2. O fill é a primeira barra depois de `t_avail` cujo mínimo toca o preço de um suporte, ou cujo máximo toca o de uma resistência.
3. Depois do fill o nível sai do conjunto vivo, mas continua seguido até ao quarto toque para a hipótese A3.
4. Um novo toque só conta depois de o preço se ter afastado pelo menos 1,0 ATR\_f do nível.

### 4.3 Campo de confluência e zonas

```python
def confluence(price, t):
    lam = 0.0
    for L in live_levels(t):                   # t_avail <= t e sem fill
        w_tf  = sqrt(L.tf_minutes / 60)        # 1h = 1, 4h = 2
        g     = min(abs(L.z_leg), 4.0) / 2.0
        decay = 0.5 ** (age_days(L, t) / 60)
        u     = (price - L.price) / h(t)       # h = 0.25 * sigma_d * preço
        lam  += w_tf * g * decay * exp(-0.5 * u * u)
    return lam
```

Uma zona é o intervalo de preço contíguo, em torno de um máximo local de `confluence`, onde o valor fica acima do percentil 80. O percentil calcula-se sobre os valores de `confluence(close, s)` nos 250 dias anteriores.

O toque numa zona é a primeira barra de 5 minutos cujo range a intersecta, depois de pelo menos uma barra inteiramente fora.

### 4.4 Estado de estrutura, trend e pressão

```python
def structure_state(piv_confirmed):            # só pivots com t_avail <= t
    H1, H2 = last two highs; L1, L2 = last two lows
    if H1 > H2 and L1 > L2: return "up"
    if H1 < H2 and L1 < L2: return "down"
    return "mixed"

z_T  = log(close[t] / close[t - T]) / sqrt(tau[t] - tau[t - T])     # T = 20, 60, 250 dias
z_app = log(price_touch / price_last_opposite_pivot) / sqrt(tau_touch - tau_pivot)
Pe   = abs(z_app) / (lam_touch / median(lam_touch nos 250 dias anteriores))
```

O par lento e rápido base é diário e 1h. Os quatro estados são: acordo de alta, correção (lento de alta, rápido de baixa), acordo de baixa e rebound.

### 4.5 Compressão e envelopes

```python
piv_in = dc_pivots(bars, delta = 1.0 * ATR_f)
contraction = last 4 legs of piv_in strictly decreasing in abs(leg)
b_U = (H1 - H2) / price / sqrt(tau[H1] - tau[H2])       # slope do envelope de máximos, em z
b_D = (L1 - L2) / price / sqrt(tau[L1] - tau[L2])
flat(b) = abs(b) < 0.1
envelope(t) = reta em (tau, log preço) pelos dois últimos pivots do mesmo tipo
breakout = primeiro fecho para lá de envelope(t)
C = (max_high - min_low em log, 20 barras) / sqrt(8 * (tau_end - tau_start) / pi)
```

### 4.6 Absorção

```python
disp = abs(log(close / open)) / sqrt(v_bar)             # deslocamento normalizado da barra
A    = volume / max(disp, 0.25)
A_z  = zscore de log(A) contra o mesmo bucket horário nos 60 dias anteriores, fora de roll_window
absorption = A_z > 2.0
```

Com `quotes_l1`, o OFI segue a definição de Cont, Kukanov e Stoikov. A regressão de variação de preço em OFI estima-se em janela móvel de 20 dias por bucket horário, e o score é o resíduo padronizado com sinal contrário ao do fluxo.

## 5. Outcomes, placebos e nulls

Todos os testes de toque partilham o mesmo outcome, os mesmos dois placebos e os mesmos dois surrogates. A comparação principal é sempre real contra placebo emparelhado.

### 5.1 Outcome de bounce

```python
def bounce_outcome(bars5, t0, level, dirn, u, k=1.0, H_bars=20, tf_minutes=240):
    # u: ATR_f no instante do toque; barreiras simétricas a k*u do nível
    up, dn = level + dirn * k * u, level - dirn * k * u
    for b in bars5 after t0 up to t0 + H_bars * tf_minutes:
        hit_up = (b.high >= up) if dirn > 0 else (b.low <= up)
        hit_dn = (b.low  <= dn) if dirn > 0 else (b.high >= dn)
        if hit_up and hit_dn: return -1, ambiguous=True     # conta como quebra
        if hit_up: return +1, ambiguous=False
        if hit_dn: return -1, ambiguous=False
    return 0, ambiguous=False                               # timeout
```

A taxa de bounce é `n(+1) / (n(+1) + n(−1))`. Os timeouts reportam-se à parte. As excursões máxima favorável e adversa medem-se em unidades de `u` no mesmo horizonte.

### 5.2 Placebos

```python
def placebo_price(level, n=10):                 # P1: mesma trajetória, preço deslocado
    for _ in range(n):
        off = choice([-1, +1]) * uniform(2 * h, 6 * h)
        p = level.price + off
        if abs(p - q.price) < h for any real live level q: redraw
        if p already traded between level.i_origin and level.t_avail: redraw
        yield Level(price=p, dirn=sign(price_at(level.t_avail) - p), t_avail=level.t_avail)

def placebo_time(level, n=10):                  # P2: mesma distância, outro instante
    d_sigma = abs(log(price_at(level.t_avail) / level.price)) / sigma_d_at(level.t_avail)
    for _ in range(n):
        t = draw timestamp: mesmo símbolo, mesmo tercil de sigma_d, mesmo bucket horário,
                            a mais de 5 dias de level.t_avail, dentro da mesma partição
        p = price_at(t) * exp(-level.dirn * d_sigma * sigma_d_at(t))
        yield Level(price=p, dirn=level.dirn, t_avail=t)
```

Cada placebo é avaliado com a mesma função de outcome, no primeiro toque depois do seu `t_avail`. Para os testes de confluência, P1 fica ainda restrito ao mesmo quintil de volume transacionado na zona.

### 5.3 Surrogates

```python
def surrogate(bars5, mode):                     # N2a: mode="bar"; N2b: mode="day"
    eps = +-1 i.i.d. por barra (N2a) ou por dia (N2b)
    for cada barra b com fecho anterior c_prev e fecho surrogate anterior c_prev_s:
        if eps == +1: copiar os log-desvios de open, high, low, close face a c_prev
        else:         refletir: open_s  = c_prev_s * exp(-log(open  / c_prev))
                                high_s  = c_prev_s * exp(-log(low   / c_prev))
                                low_s   = c_prev_s * exp(-log(high  / c_prev))
                                close_s = c_prev_s * exp(-log(close / c_prev))
    volume inalterado
```

O pipeline completo corre em cada surrogate, desde os pivots. O número base é 200 surrogates por tipo; o mínimo aceitável é 100. O p-value empírico é `(1 + n(T_s >= T_obs)) / (1 + S)`.

### 5.4 Estatísticas

| Uso | Estatística | Erro |
| --- | --- | --- |
| Reação contra placebo | Diferença entre o outcome real e a média dos seus placebos | Bootstrap de 2 000 reamostragens agrupadas por dia do toque |
| Dose–resposta | Jonckheere–Terpstra por quintis; logística com a covariável contínua | Erros robustos agrupados por dia |
| Tempo até ao fill | Kaplan–Meier e modelo de Cox, com censura no fim da amostra e no roll final do nível | Erros robustos agrupados por semana |
| Amostra inteira | Estatística observada contra a distribuição em N2a e N2b | p-value empírico |
| Família de hipóteses | Benjamini–Hochberg a 10% sobre as hipóteses base | Não se aplica às variantes |

### 5.5 Amostra efetiva

O peso de cada evento é o inverso do número de eventos do mesmo símbolo cuja janela de outcome se sobrepõe à sua. O n efetivo é a soma dos pesos e é o número usado para potência.

## 6. Testes de aceitação

O código só toca dados reais depois de recuperar, num passeio aleatório simulado, os valores analíticos da tabela. Uma falha aqui é um erro de implementação e não um resultado.

### 6.1 Simulação de referência

A trajetória é um passeio aleatório simétrico de passo 0,01 com δ fixo de 1,0. Cada tick é tratado como uma barra com abertura, máximo, mínimo e fecho iguais. O número de passos é o necessário para obter pelo menos 20 000 pivots.

### 6.2 Valores esperados

| ID | Quantidade | Valor esperado | Tolerância |
| --- | --- | --- | --- |
| T1 | Média do overshoot sobre δ | 1,000 | ± 0,03 |
| T2 | Desvio-padrão do overshoot sobre δ | 1,000 | ± 0,05 |
| T3 | P(higher high) | 0,500 | ± 0,015 |
| T4 | P(higher low dado higher high) | 0,667 | ± 0,015 |
| T5 | P(continuação dada estrutura intacta em 3 pernas) | 0,625 | ± 0,02 |
| T6 | P(continuação dada estrutura intacta em 4 pernas) | 0,640 | ± 0,02 |
| T7 | P(3 pernas estritamente decrescentes) | 0,1667 | ± 0,01 |
| T8 | Taxa de bounce com barreiras simétricas em níveis sorteados | 0,500 | ± 0,01 |
| T9 | Distância de Kolmogorov entre a sobrevivência empírica em u = τ/d² e erf(1/√(2u)) | 0 | abaixo de 0,02 |
| T10 | P(fill do gap na sessão) contra 2(1 − Φ(g/√τ)) | Igual | ± 0,01 |

O pseudocódigo da secção 4.1, corrido em 400 milhões de passos (39 165 pivots), deu 1,012 e 1,009 para T1 e T2, 0,499 para T3, 0,669 para T4, 0,625 para T5, 0,646 para T6 e 0,161 para T7. T10 deu 0,803, 0,619 e 0,313 para gaps de 0,25, 0,50 e 1,00 σ, contra 0,803, 0,617 e 0,317 analíticos.

Os empates entre overshoots inteiros explicam T7 ligeiramente abaixo do valor contínuo. Pela mesma razão, quatro pernas decrescentes deram 0,038 contra 1/24.

### 6.3 Testes de integridade

1. Invariância de prefixo: truncar os dados no instante T e recalcular dá exatamente os mesmos objetos com `t_avail <= T`. Corre em cinco valores de T.
2. Reflexão: cada barra surrogate tem o mesmo range em log e o mesmo retorno absoluto da original.
3. Tamanho do teste: em 100 trajetórias simuladas, o teste real contra placebo rejeita a 5% entre 2% e 9% das vezes.
4. Roll: um nível criado antes de um roll com gap g aparece depois deslocado exatamente g.

### 6.4 Null operacional

Em barras de 5 minutos a confirmação pelo fecho e a discretização deslocam os valores analíticos. O agente agrega a trajetória simulada em barras com o mesmo número médio de ticks por barra dos dados reais e volta a medir T1 a T10.

Esses valores simulados em barras são o null N0 usado nos testes reais. Os analíticos servem só para validar o código.

## 7. Registo de testes: padrões A a E

São 22 hipóteses base, cada uma com evento, variáveis, estatística e critério de passagem. A especificação base usa o perp BTCUSDT da Binance, timeframe de 4h, k e δ de 2,0 ATR, barreiras de 1,0 ATR e horizonte de 20 barras.

A replicação corre com os mesmos parâmetros no perp ETHUSDT da Binance e no perp BTCUSDT da Bybit, e depois em pool hierárquico nos 30 perps de T2. Todos os critérios usam FDR de 10% dentro da família do padrão, salvo indicação em contrário.

### Padrão A, níveis de origem de perna

| ID | Evento | Variáveis | Estatística | Passa se |
| --- | --- | --- | --- | --- |
| A1 | Nascimento de cada nível | Tempo até ao fill em u = τ/d² | Kaplan–Meier contra N0; hazard ratio contra P2 no Cox | Hazard ratio diferente de 1 |
| A2 | Primeiro toque | B | Diferença contra P1 e contra P2; p-value em N2a | Diferença positiva nos dois placebos e p abaixo de 0,05 em N2a |
| A3 | Toques 1 a 4 | B, ordem do toque, idade em dias | Logística de B em ordem e idade; diferença contra P1 por ordem | Algum coeficiente significativo; reporta os sinais |
| A4 | Primeiro toque, em 1h, 4h e diário | B, timeframe, z\_leg | Jonckheere–Terpstra em cada variável | Tendência positiva |
| A5 | Nascimento | Fill em 60 dias; z\_T de 60 dias orientado para longe do nível | Cox com essa covariável | Coeficiente negativo |

### Padrão B, confluência

| ID | Evento | Variáveis | Estatística | Passa se |
| --- | --- | --- | --- | --- |
| B1 | Toque em zona | B, confluência no toque | Jonckheere–Terpstra por quintis; logística; P1 emparelhado em ocupação | Tendência positiva |
| B2 | Toque em zona | B, número de níveis, dummies do timeframe máximo | Logística | Coeficiente do número de níveis positivo |
| B3 | Toque em zona | B, número de tipos distintos, número de níveis | Logística | Coeficiente dos tipos positivo |
| B4 | Quebra de zona | Retorno em ATR nas 20 barras seguintes no sentido da quebra; confluência | Regressão por quintis | Tendência positiva |

### Padrão C, estrutura e regime

| ID | Evento | Variáveis | Estatística | Passa se |
| --- | --- | --- | --- | --- |
| C1 | Pivot confirmado com estrutura intacta em 3 ou mais pernas | Continuação no extremo seguinte | Taxa contra N0 e contra N2a | Taxa acima do null |
| C2 | Cada perna | Overshoot sobre δ; a favor ou contra a estrutura | Kolmogorov–Smirnov contra N0; diferença de médias | Pernas a favor mais longas |
| C3 | Primeiro toque do padrão A | B, peso do nível, Pe | Logística com interação | Coeficiente de Pe negativo |
| C4 | Episódio de estrutura intacta | Retorno em R de pullback ao nível vivo, breakout do último extremo e entrada aleatória | Diferença de expectância emparelhada por episódio | Pullback acima das outras duas |
| C5 | Primeiro toque | B por estado lento e rápido | Diferença contra P1 por estado; igualdade entre estados | Correção e rebound acima dos estados de acordo |

### Padrão D, compressão

| ID | Evento | Variáveis | Estatística | Passa se |
| --- | --- | --- | --- | --- |
| D1 | Cada janela de 4 pernas dos pivots internos | Indicador de contração | Frequência contra 1/24 e contra N2a | Frequência acima do null |
| D2 | Fim de cada contração | Range das 20 barras seguintes sobre ATR | Diferença contra janelas emparelhadas em σ\_d e hora | Diferença positiva; informativo |
| D3 | Breakout de padrão ascendente ou descendente | Sinal do breakout contra o previsto pela assimetria | Proporção contra 1/2 e contra a previsão por z\_T de 60 dias | Acima de 1/2 e acima do trend |
| D4 | Breakout | B a partir do fecho de quebra | Taxa contra N0 e N2a | Taxa acima do null |

### Padrão E, absorção

| ID | Evento | Variáveis | Estatística | Passa se |
| --- | --- | --- | --- | --- |
| Abs1 | Barras de 5 minutos em quatro células: toque em nível ou não, absorção ou não | Retorno em ATR nas 12 barras seguintes, contra o sentido da barra | Interação na regressão | Interação positiva |
| Abs2 | Primeiro toque | B, z do volume da barra de origem | Jonckheere–Terpstra por quintis | Tendência positiva |
| Abs3 | Barras com absorção fora de nível | Deslocamento absoluto normalizado nas 12 barras seguintes | Diferença contra barras emparelhadas em hora e σ\_d | Diferença negativa |
| Abs4 | Barras com absorção | Retorno seguinte contra o sentido; z da perna em curso | Interação na regressão | Interação positiva |

### Variantes

As variantes são as das tabelas do separador principal e aplicam-se só à hipótese primária de cada padrão: A2, B1, C3, D3 e Abs1. O ID de uma variante é o da hipótese seguido da dimensão e do valor, por exemplo `A2.k=1.5`.

Com dados só diários correm apenas C1 e C2 no timeframe diário.

## 8. Registo de testes: benchmarks e mini-edges

São 6 benchmarks e 12 mini-edges de cripto, cada um com uma regra de um ou dois parâmetros e duas variantes. Os benchmarks correm primeiro, porque dão a camada de direção e validam os dados.

### Benchmarks

| ID | Dados | Regra | Estatística | Variantes |
| --- | --- | --- | --- | --- |
| CB1 | Diário, T2 | Posição igual ao sinal do retorno de 28 dias; rebalanceamento semanal; 20% de vol anual com vol de 30 dias | Sharpe e t-stat por ativo e agregado, líquidos de funding | Lookback de 7 dias; 90 dias |
| CB2 | Diário, T1 | Long quando o fecho está acima da média móvel de 20 dias, flat caso contrário | Sharpe e alfa contra buy and hold | Médias de 5 e de 100 dias |
| CB3 | Diário, T2 | Long no quintil superior e short no inferior do retorno de 3 semanas; rebalanceamento semanal | Retorno e t-stat do portfólio long-short | 1 semana; 4 semanas |
| CB4 | Diário, T3 | Na metade menos líquida, long nos perdedores e short nos vencedores do dia anterior | Retorno do portfólio por tercil de liquidez | Momentum de 1 dia nos 10 mais líquidos; reversão semanal |
| CB5 | `funding`, T2 | Long spot e short perp quando o funding anualizado médio de 3 dias excede 10%; fecha quando cai abaixo de 0 | Retorno líquido de fees nas duas pernas; drawdown | Limiar de 20%; base de futuros trimestrais em vez de funding |
| CB6 | 5 minutos, T1 | Nos últimos 30 minutos do dia UTC, posição no sinal do retorno desde as 00:00 | Regressão do retorno final no retorno do resto do dia | Primeiros 30 minutos como preditor; janela US em vez do dia UTC |

### Mini-edges

| ID | Dados | Regra | Estatística | Variantes |
| --- | --- | --- | --- | --- |
| CE1 | `funding`, T2 | Short o perp quando o funding médio de 3 dias está no decil superior dos 180 dias anteriores; long no decil inferior; holding de 3 dias | Retorno futuro por decil de funding; regressão com erros HAC | Holding de 1 dia; percentis 5 e 95 |
| CE2 | 5 minutos, `funding`, T1 | Retorno nos 30 minutos antes e nos 30 depois de cada timestamp de funding, multiplicado pelo sinal do funding | Média contra timestamps placebo às outras horas certas; por quintil do funding em módulo | Janelas de 15 e de 60 minutos; só o quintil superior |
| CE3 | 5 minutos, `liquidations`, T1 | Evento: `liq_int` acima de 10 e movimento de 15 minutos acima de 2 desvios-padrão previstos. Entrada contra o movimento no fecho da barra; saída 4 horas depois | Desenho 2×2: movimento grande com e sem liquidações; retorno em ATR | Saída a 1 hora; `liq_int` acima de 5 |
| CE4 | 1h, `open_interest`, T1 | Quatro estados pelo sinal do retorno e da variação de OI em 4 horas, ambos acima de 1 desvio-padrão | Retorno das 4 e das 24 horas seguintes por estado; teste de igualdade | Janela de 1 hora; limiar de 2 desvios |
| CE5 | `mark_index`, T2 | z do prémio contra os 7 dias anteriores; fade do perp contra o spot quando o z excede 2 em módulo | Meia-vida do prémio; retorno do spread líquido de fees | z de 3; versão direcional só no perp |
| CE6 | 1 minuto ou `trades`, T1 e T2 | Retorno do perp BTCUSDT da Binance no minuto t como preditor do retorno em t+1 de spot, da Bybit e dos perps de T2 | Correlação cruzada no lag 1; R² fora da amostra; expectância líquida | 5 minutos; ETH como líder |
| CE7 | `options_chain`, BTC e ETH | Max pain e strike de maior OI, medidos 24 horas antes de cada vencimento; fade dos afastamentos nas últimas 8 horas | Fração de vencimentos em que o índice termina mais perto; distância normalizada contra dias sem vencimento | Só vencimentos mensais e trimestrais; ponderação por gamma |
| CE8 | `options_chain`, 5 minutos | Sinal do gamma líquido dos dealers, assumindo-os short das opções compradas por clientes; interação com CB6 | Coeficiente de momentum intradiário por sinal do gamma | Só vencimentos a menos de 7 dias; limiar por tercil |
| CE9 | 5 minutos, T1 | Níveis: múltiplos de 1 000, 5 000 e 10 000 USD em BTC e grelha de 1% do preço nos outros; primeiro toque do dia; barreiras de 0,25 ATR diário | Taxa de bounce contra P1 com desvio de 0,1 a 0,4 da grelha | Só múltiplos de 10 000; barreiras de 0,5 ATR diário |
| CE10 | `cme_bars` e spot | Gaps de fim de semana da CME de dezembro de 2017 a maio de 2026; o fill é a negociação no fecho de sexta-feira | Taxa de fill em 5 dias por quintil do gap em σ, contra o null de primeira passagem e contra N2b | Fill em 1 dia; só gaps acima de 1 σ |
| CE11 | 5 minutos, T1 | Retorno médio por janela UTC e por dia da semana; breakout do range da primeira hora depois das 00:00 UTC | Médias com erros HAC e estabilidade entre subamostras anuais; continuação contra N2a | Primeira hora depois das 13:30 UTC; fim de semana contra dias úteis |
| CE12 | Diário e 1h, T2 | Regressão do retorno seguinte em r\_t, em r\_t vezes o z do volume e em r\_t vezes `taker_imb` | Coeficientes de interação com erros agrupados por data | Barras de 4h; só T1 |

### Dummies de calendário

Todos os eventos da secção 7 levam seis dummies: funding a menos de 30 minutos, vencimento de opções a menos de 8 horas, release macro US a menos de 60 minutos, fim de semana, evento de exchange e cascata de liquidações na última hora. Cada resultado reporta-se com todos os eventos e sem os eventos marcados.

### Spanning

O retorno diário de cada estratégia que passe é regredido nos retornos de CB1, CB3 e CB5, mais as dummies. Só o intercepto conta como contributo novo.

## 9. Execução, fills e custos

As seis formas de execução têm regras de entrada, fill, stop e alvo fixas, para que diferenças de resultado venham da informação e não do simulador. Só correm para hipóteses que passaram na secção 7.

### 9.1 Regras por forma

Os exemplos são para um suporte; a resistência é simétrica. `p` é o preço do nível, `u` o ATR do timeframe do nível no toque e `f/4` o timeframe quatro vezes mais curto.

| Código | Entrada | Condição de fill | Stop | Alvo | Time stop |
| --- | --- | --- | --- | --- | --- |
| E1 | Limit de compra em p, colocada em `t_avail` | Uma barra de 5 minutos com mínimo igual ou inferior a p menos 1 tick | p − 1,0 u | p + 1,0 u | 20 barras de f |
| E2 | Depois do toque, primeira barra de f/4 que fecha acima de p + 0,25 u, em até 5 barras; compra a mercado na abertura seguinte | Sempre, ao preço de abertura mais meio tick | 1 tick abaixo do mínimo desde o toque | Entrada + 1,0 u | 20 barras de f |
| E3 | Preço entre 0,5 u e 2,0 u acima de p e novo pivot de f/4 confirmado a apontar para p; venda a mercado | Sempre, mais meio tick | Entrada + 1,0 u | p + 1 tick | 40 barras de f |
| E4 | Stop de venda 1 tick abaixo de p, ou do limite inferior da zona | Barra com mínimo igual ou inferior ao stop; preço do stop menos 1 tick | p + 0,5 u | Entrada − 1,5 u | 20 barras de f |
| E5 | Penetração máxima até 0,5 u abaixo de p e fecho de uma barra de f/4 de volta acima de p em até 3 barras; compra na abertura seguinte | Sempre, mais meio tick | 1 tick abaixo do mínimo da penetração | Entrada + 1,0 u | 20 barras de f |
| E6 | E1, só quando o sentido do nível coincide com o sinal de CB1 | Como E1 | Como E1 | Como E1 | Como E1 |

### 9.2 Regras comuns

1. Stops enchem ao preço do stop menos 1 tick de slippage. Alvos são limits e exigem negociação 1 tick para lá.
2. Se stop e alvo caem na mesma barra de 5 minutos, conta o stop.
3. No máximo um trade aberto por símbolo e por forma de execução. Sinais ignorados por esse motivo são contados.
4. Em perps, o funding é debitado ou creditado em cada timestamp atravessado. Em futuros datados, as posições fecham no último fecho antes do roll.
5. Um contrato por sinal nas estatísticas por trade. Na série de P&L diário, o número de contratos é o risco fixo dividido pela distância ao stop em moeda.

### 9.3 Custos

| Componente | Base | Sensibilidade |
| --- | --- | --- |
| Fee taker | `taker_fee_bps` do instrumento; 5 bps por lado se não existir | Tier real do utilizador |
| Fee maker | `maker_fee_bps` do instrumento; 2 bps por lado se não existir | Tier real do utilizador |
| Slippage em ordens a mercado e stops | 1 bp em T1; 5 bps em T2 | Dobro durante cascatas de liquidações |
| Funding | Taxa realizada em cada timestamp atravessado | Não se aplica |
| Custo total por round trip taker em T1 | 12 bps | 6 e 24 bps |

Os valores por omissão das fees são hipóteses de trabalho e têm de ser substituídos pelos reais.

### 9.4 Métricas

Cada combinação de hipótese e execução reporta expectância em bps líquidos e em R, taxa de acerto, ganho e perda médios, taxa de captura, Sharpe anualizado do P&L diário e drawdown máximo.

O deflated Sharpe usa como N o número de linhas do ledger da mesma família.

```latex
\text{SR}_0=\sqrt{V[\widehat{\text{SR}}_n]}\left((1-\gamma)\,\Phi^{-1}\!\left(1-\tfrac{1}{N}\right)+\gamma\,\Phi^{-1}\!\left(1-\tfrac{1}{Ne}\right)\right)
```

```latex
\text{DSR}=\Phi\!\left(\frac{(\widehat{\text{SR}}-\text{SR}_0)\sqrt{T-1}}{\sqrt{1-\hat\gamma_3\widehat{\text{SR}}+\frac{\hat\gamma_4-1}{4}\widehat{\text{SR}}^2}}\right)
```

Aqui γ é a constante de Euler–Mascheroni, V a variância dos Sharpes entre trials, T o número de observações, e γ₃ e γ₄ a assimetria e a curtose dos retornos. O Sharpe entra na frequência das observações, não anualizado.

## 10. Outputs, ledger e gates

O agente entrega três ficheiros de dados e um relatório por família, e só avança de fase quando o gate anterior passa. O ledger é a fonte única do número de trials.

### 10.1 Ficheiros

| Ficheiro | Uma linha por | Campos |
| --- | --- | --- |
| `ledger.csv` | Trial | `trial_id`, `family`, `hypothesis_id`, `variant_dim`, `variant_value`, `symbol`, `tf`, `sample`, `run_ts`, `code_hash`, `seed`, `n_raw`, `n_eff`, `effect`, `ci_low`, `ci_high`, `p_n0`, `p_p1`, `p_p2`, `p_n2a`, `p_n2b`, `frac_ambiguous`, `frac_timeout`, `pass`, `notes` |
| `events.parquet` | Evento | `event_id`, `trial_id`, `symbol`, `contract`, `tf`, `level_id`, `is_placebo`, `t_avail`, `t_event`, `price`, `dirn`, `confluence`, `pe`, `z_trend_60`, `age_days`, `touch_order`, `state_slow`, `state_fast`, as seis dummies, `outcome`, `mfe`, `mae`, `t_exit`, `weight` |
| `trades.parquet` | Trade | `trade_id`, `trial_id`, `exec_code`, `symbol`, `contract`, `entry_ts`, `entry_px`, `exit_ts`, `exit_px`, `exit_reason`, `ticks_gross`, `ticks_net`, `r_multiple` |

Em cripto, o campo `contract` passa a `venue`, os campos em ticks passam a bps e os trades levam um campo adicional `funding_paid`.

### 10.2 Relatório por família

1. Uma frase com o resultado da hipótese primária: efeito, intervalo e veredicto.
2. Tabela das hipóteses base com n efetivo, efeito, intervalo e os p-values.
3. Tabela das variantes da hipótese primária, com a fração que mantém o sinal e o efeito mediano.
4. Gráficos: curva de sobrevivência contra o null, bounce por quintil da covariável, efeito por variante com intervalos, e P&L acumulado por forma de execução.
5. Resultados com e sem eventos de calendário, e por subamostra de regime.
6. Lista do que não correu e porquê.

### 10.3 Gates

| Gate | Condição para avançar | Se falhar |
| --- | --- | --- |
| G0 | Todos os testes da secção 6 dentro da tolerância | Corrigir o código; não tocar em dados reais |
| G1 | Dados conformes ao contrato; CB1 agregado com Sharpe bruto positivo no treino | Parar e reportar o problema de dados |
| G2 | Hipótese primária do padrão passa na base, mantém o sinal em dois terços das variantes e o efeito mediano das variantes é pelo menos metade do base | Fechar o padrão e reportar |
| G3 | Alguma forma de execução com expectância líquida positiva ao custo base e replicação do sinal em ETHUSDT e na Bybit | Reportar como informação sem execução viável |
| G4 | Aprovação explícita do utilizador para abrir o holdout | Não abrir |
| G5 | No holdout: mesmo sinal, deflated Sharpe acima de 0,95 e intercepto de spanning significativo | Rejeitar a estratégia |

### 10.4 Quando parar e perguntar

1. Os dados violam o contrato da secção 2 de forma que mude resultados.
2. Mais de 5% dos eventos de um teste são ambíguos.
3. O n efetivo de uma hipótese base fica abaixo de 300.
4. Uma regra desta spec tem duas leituras possíveis com resultados diferentes.

## 11. Informação em falta sobre o harness

Oito respostas fixam as escolhas que esta spec deixou em configuração. As três primeiras mudam o que pode correr.

1. Profundidade do histórico por exchange e por tipo de instrumento: barras, funding, open interest e liquidações desde quando.
2. Se existem trades e book L2, e para que instrumentos.
3. Fonte das opções (Deribit, Binance, Bybit ou OKX) e se a cadeia tem histórico de open interest por strike.
4. Linguagem e ambiente do harness, e limites de computação por corrida. Os 200 surrogates são a parte mais pesada.
5. Regra exata da barra de origem. A base é a primeira barra que fecha no sentido da perna a partir do extremo; as alternativas são a barra do extremo e a barra seguinte.
6. Tier de fees real e se as estratégias podem usar ordens maker.
7. Se o universo disponível inclui instrumentos deslistados.
8. Formato em que o harness espera receber resultados.
